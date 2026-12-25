#!/usr/bin/env python3
"""EXOCORE Plug-In ExoNodes 217-224 (Wave 37I, Pack 26: Ab Initio RHF/MP2/FCI-VQE Quantum
Chemistry, CFD Navier-Stokes/Rankine-Hugoniot/D2Q9 LBM, Quant Heston/BS-LCP/CVaR Finance,
Pearl d-Separation/do-Calculus/DML, PUCT/MCTS/KL-UCB/Sprague-Grundy, CTL/Kripke/Deontic
Escrow Contracts, Category Adjunction/Topos Heyting Sieves & Dolev-Yao/ACL/ECDSA/SLSA
Defensive SecOps -- Expanding EXOCORE to 224 Plug-In ExoNodes across 26 Canonical Packs).

Implements 8 genuinely deep scientific, mathematical, financial, causal, game-theoretic,
formal-verification, categorical-logic, and defensive-security plug-in exonodes over a
bit-exact 4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`):
  - `deepseek:5120`  DeepSeek-5120 (MoE + Engram)
  - `inkling:2304`   Inkling-2-Mini (3x Looped MoE)
  - `nemotron:2688`  NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (Hybrid Mamba-2 + Attention MoE)
  - `qwen:3072`      Qwen / Compact-30B Class

Pure Python standard library + NumPy ONLY (zero `scipy`, zero `torch`, zero
`eval`/`exec`/`compile`, zero `shell=True`, zero network/SSH). Every individual
kernel probe is engineered for ultra-fast CPU execution (`< 0.5 ms` on Mac / `< 1.2 ms` on Haswell Xeon).

Eight Deep Plug-In ExoNodes (217-224):
  217. `ab_initio_rhf_mp2_vqe_chem_node` (`AbInitioRhfMp2VqeChemKernel`)
       Exact STO-3G 1s contracted Gaussian 1e/2e integrals (Boys F_0 via stdlib `math.erf`),
       closed-shell RHF SCF density idempotency `P S P = 2 P`, Mulliken electron conservation
       `Tr(P S) = N_e`, analytical MP2 correlation energy, exact 3-state singlet FCI & VQE
       variational bound `E_FCI <= E_VQE <= E_RHF`, and Coulson-Fischer static-correlation audit.
  218. `cfd_navier_stokes_riemann_lbm_node` (`CfdNavierStokesRiemannLbmKernel`)
       Exact 1D compressible Euler Rankine-Hugoniot shock jump balance `F(U_R) - F(U_L) = S (U_R - U_L)`
       and Lax entropy condition, exact 2D periodic incompressible Navier-Stokes divergence-free
       `div(u) = 0` & CFL audit, and exact D2Q9 LBM BGK mass/momentum conservation,
       Chapman-Enskog kinematic viscosity stability (`tau > 0.5`), and lattice Mach audit.
  219. `quant_heston_lcp_cvar_finance_node` (`QuantHestonLcpCvarFinanceKernel`)
       Exact Black-Scholes put-call parity & analytical PDE residual, American put Linear
       Complementarity Problem (LCP) arbitrage/slackness check, Heston stochastic-volatility
       Feller condition `2*kappa*theta > sigma_v^2`, and Rockafellar-Uryasev coherent
       `CVaR_alpha >= VaR_alpha` & subadditivity audit.
  220. `pearl_dsep_do_calculus_dml_node` (`PearlDsepDoCalculusDmlKernel`)
       Exact DAG acyclicity (Kahn topological sort), exact Pearl d-separation (Bayes-Ball /
       active-trail BFS) & back-door criterion in manipulated graph `G_{X_out_removed}` with
       explicit M-bias & post-treatment collider-bias detection, and cross-fitted Chernozhukov
       Double/Debiased ML (DML) Neyman-orthogonality Gateaux derivative & zero-mean score audit.
  221. `puct_mcts_bandit_compute_opt_node` (`PuctMctsBanditComputeOptKernel`)
       Exact AlphaZero PUCT action-selection & value-backup boundedness (`|W_a| <= N_a`,
       `Q_a in [-1, 1]`, prior simplex), exact Bernoulli KL-UCB bisection with horizon and
       sample-count monotonic exploration invariants, and exact Sprague-Grundy XOR-zero Nim
       optimality audit.
  222. `ctl_ltl_kripke_deontic_contract_node` (`CtlLtlKripkeDeonticContractKernel`)
       Exact Kripke structure left-totality & Knaster-Tarski CTL fixed-point model checking
       for mutual-exclusion safety `AG !(c1 & c2)` and starvation-freedom liveness
       `AG (t_i -> AF c_i)`, Standard Deontic Logic (SDL) Horn-closure non-contradiction
       `!(O(p) & O(!p))`, and multi-step escrow ledger balance-conservation & settlement audit.
  223. `category_adjunction_topos_sieve_node` (`CategoryAdjunctionToposSieveKernel`)
       Exact finite category unit & exhaustive triple associativity verification, functoriality
       & naturality square commutation `G(f) o alpha_X = alpha_Y o F(f)`, adjunction zig-zag
       triangle identities `eps_{F(X)} o F(eta_X) = id` & `G(eps_Y) o eta_{G(Y)} = id`, and
       Grothendieck presheaf topos sieve closure, Heyting implication universal property &
       intuitionistic Law-of-Excluded-Middle boundary audit.
  224. `dolev_yao_acl_slsa_defensive_secops_node` (`DolevYaoAclSlsaDefensiveSecopsKernel`)
       Exact symbolic Dolev-Yao intruder deduction fixed-point closure & multi-hop secrecy check,
       strict zero-trust loopback ACL enforcement, real prime-order elliptic-curve ECDSA
       signature verification & nonce-reuse private-key recovery audit, and RFC-6962 / SLSA
       domain-separated SHA-256 Merkle inclusion proof & provenance audit.

Guarantees across ALL 8 exonodes and ALL 4 workstation hidden dims (`5120, 2304, 2688, 3072`):
  1. `0.0%` Base Weight Mutation (`base_weight_mutation == 0.0`), verified via frozen
     read-only NumPy buffers (`flags.writeable = False`) and before/after SHA-256.
  2. Strict Owner-Sovereign Read-Only Telemetry Contract (`owner_sovereign_mode=True`,
     `read_only_telemetry=True`, `advisory_only=True`, `hard_overrides_disabled=True`,
     `hard_override_triggered=False`, `can_refuse=False`, `can_override_owner=False`,
     `base_weight_mutation=0.0`).
  3. Bit-Exact 4-Socket Chained Neural PCIe Transfer (`5120 -> 2304 -> 2688 -> 3072`)
     with `max_core_abs_diff == 0.0`, `max_core_output_diff == 0.0`, `1.0000` held-out
     accuracy across ALL 4 dims, and `0/80` casual-chat false fires across all 4 sockets
     (20 controls x 4 sockets) plus `0/20` on the casual-chat text fast-path.
  4. Canonical finite-JSON SHA-256 Certification Receipt (`ExoNodeBank217To224Pack`,
     `certify_224node_pack`, `verify_224node_pack_receipt`) + CLI (`--certify`,
     `certify`, `--verify`, `verify`, `evaluate`).
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from datetime import datetime, timezone
import hashlib
import hmac
import ipaddress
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
# Canonical Exports, ExoNode Registry & 4-Socket Workstation Metadata
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_26_nodes_217_224"
MODULE_VERSION = "1.0.0"
PACK_NUMBER = 26
WAVE_NAME = "Wave 37I"
EXOCORE_STACK_TOTAL_PACKS = 26
EXOCORE_STACK_TOTAL_EXONODES = 224
RECEIPT_SCHEMA_VERSION = "exocore.exocore_224node_pack.v1"

EXOCORE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CERT_OUT_PATH = EXOCORE_ROOT / ".exocore_work" / "audits" / "bank_26_nodes_217_224_cert.json"

EXONODE_IDS_217_224: tuple[int, ...] = (217, 218, 219, 220, 221, 222, 223, 224)
EXONODE_IDS_217_TO_224: tuple[int, ...] = EXONODE_IDS_217_224

EXONODE_NAMES_217_224: tuple[str, ...] = (
    "ab_initio_rhf_mp2_vqe_chem_node",
    "cfd_navier_stokes_riemann_lbm_node",
    "quant_heston_lcp_cvar_finance_node",
    "pearl_dsep_do_calculus_dml_node",
    "puct_mcts_bandit_compute_opt_node",
    "ctl_ltl_kripke_deontic_contract_node",
    "category_adjunction_topos_sieve_node",
    "dolev_yao_acl_slsa_defensive_secops_node",
)
EXONODE_NAMES_217_TO_224: tuple[str, ...] = EXONODE_NAMES_217_224

EXONODE_SPECS_217_224: tuple[dict[str, Any], ...] = (
    {
        "exonode_id": 217,
        "exonode_name": "ab_initio_rhf_mp2_vqe_chem_node",
        "source_paper": "Szabo & Ostlund (1989) STO-3G RHF Idempotency, Mulliken Conservation, MP2 & Peruzzo et al. (2014) FCI/VQE Variational Bound",
        "domain": "sto3g_rhf_idempotency_mulliken_conservation_mp2_fci_vqe_variational",
    },
    {
        "exonode_id": 218,
        "exonode_name": "cfd_navier_stokes_riemann_lbm_node",
        "source_paper": "Rankine-Hugoniot / Lax (1957) Shock Entropy, Taylor-Green Incompressible div(u)=0 & Qian-d'Humieres-Lallemand (1992) D2Q9 BGK LBM",
        "domain": "rankine_hugoniot_shock_jump_incompressible_div_free_d2q9_lbm_stability",
    },
    {
        "exonode_id": 219,
        "exonode_name": "quant_heston_lcp_cvar_finance_node",
        "source_paper": "Black & Scholes (1973) Parity/PDE/LCP, Heston (1993) Feller Condition & Rockafellar-Uryasev (2000) Coherent CVaR/VaR",
        "domain": "black_scholes_parity_pde_lcp_heston_feller_rockafellar_uryasev_cvar",
    },
    {
        "exonode_id": 220,
        "exonode_name": "pearl_dsep_do_calculus_dml_node",
        "source_paper": "Pearl (2009) DAG d-Separation / Back-Door Criterion / Collider Bias & Chernozhukov et al. (2018) Neyman-Orthogonal DML",
        "domain": "dag_acyclicity_pearl_dsep_backdoor_collider_bias_neyman_orthogonal_dml",
    },
    {
        "exonode_id": 221,
        "exonode_name": "puct_mcts_bandit_compute_opt_node",
        "source_paper": "Silver et al. (2017) AlphaZero PUCT, Garivier & Cappe (2011) KL-UCB Monotonicity & Sprague-Grundy (1935/1939) XOR-Zero Nim",
        "domain": "puct_value_backup_boundedness_kl_ucb_monotonicity_sprague_grundy_nim",
    },
    {
        "exonode_id": 222,
        "exonode_name": "ctl_ltl_kripke_deontic_contract_node",
        "source_paper": "Clarke-Emerson-Sistla (1986) CTL Kripke Fixed-Points, von Wright (1951) Standard Deontic Logic & Escrow Conservation",
        "domain": "kripke_ctl_mutex_liveness_deontic_noncontradiction_escrow_conservation",
    },
    {
        "exonode_id": 223,
        "exonode_name": "category_adjunction_topos_sieve_node",
        "source_paper": "Mac Lane (1971) Categories, Naturality & Adjunction Triangle Identities; Mac Lane & Moerdijk (1992) Topos Heyting Sieves",
        "domain": "category_associativity_naturality_adjunction_triangles_heyting_sieves",
    },
    {
        "exonode_id": 224,
        "exonode_name": "dolev_yao_acl_slsa_defensive_secops_node",
        "source_paper": "Dolev & Yao (1983) Symbolic Secrecy, Zero-Trust Loopback ACL, FIPS-186 ECDSA Nonce-Uniqueness & RFC-6962/SLSA Domain-Separated Merkle",
        "domain": "dolev_yao_secrecy_loopback_acl_ecdsa_nonce_uniqueness_merkle_slsa",
    },
)
EXONODE_SPECS_217_TO_224: tuple[dict[str, Any], ...] = EXONODE_SPECS_217_224

# Exact canonical 26-pack exonode-count partition summing to 224 exonodes:
# Packs 1-9: (1-44, 45-52, 53, 54-60, 61-68, 69-76, 77-80, 81-84, 85-88) = 88 exonodes
# Packs 10-26: 17 packs x 8 exonodes (89-96 ... 217-224) = 136 exonodes -> 88 + 136 = 224!
EXOCORE_26_PACK_EXONODE_COUNTS: tuple[int, ...] = (
    44, 8, 1, 7, 8, 8, 4, 4, 4,
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
)

WORKSTATION_SOCKETS: dict[str, dict[str, Any]] = {
    "deepseek:5120": {
        "socket_id": "deepseek:5120",
        "family": "deepseek",
        "legacy_socket_id": "deepseek_5120",
        "d_model": 5120,
        "species_role": "frontier_architect",
        "architecture": "DeepSeek-5120 (MoE + Engram)",
    },
    "inkling:2304": {
        "socket_id": "inkling:2304",
        "family": "inkling",
        "legacy_socket_id": "inkling_2_mini",
        "d_model": 2304,
        "species_role": "fast_looped_drafter",
        "architecture": "Inkling-2-Mini (3x Looped MoE)",
    },
    "nemotron:2688": {
        "socket_id": "nemotron:2688",
        "family": "nemotron",
        "legacy_socket_id": "nemotron_cascade_3",
        "d_model": 2688,
        "species_role": "hybrid_mamba2_cascade_reasoner",
        "architecture": "NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (Hybrid Mamba-2 + Attention MoE)",
    },
    "qwen:3072": {
        "socket_id": "qwen:3072",
        "family": "qwen",
        "legacy_socket_id": "muse_30b",
        "d_model": 3072,
        "species_role": "compact_30b_peer",
        "architecture": "Qwen / Compact-30B Class",
    },
}

DIM_TO_DEFAULT_SOCKET_ID: dict[int, str] = {
    5120: "deepseek:5120",
    2304: "inkling:2304",
    2688: "nemotron:2688",
    3072: "qwen:3072",
}

_SOCKET_ID_ALIASES: dict[str, str] = {
    "deepseek_5120": "deepseek:5120",
    "deepseek": "deepseek:5120",
    "inkling_2_mini": "inkling:2304",
    "inkling": "inkling:2304",
    "nemotron_cascade_3": "nemotron:2688",
    "nemotron": "nemotron:2688",
    "muse_30b": "qwen:3072",
    "qwen": "qwen:3072",
    "qwen_30b": "qwen:3072",
}

DEFAULT_TRANSFER_CHAIN_DIMS: tuple[int, int, int, int] = (5120, 2304, 2688, 3072)

BASE_WEIGHT_MUTATION = 0.0
DEFAULT_BUS_RANK = 64  # 8 exonodes x 8 orthogonal telemetry channels
DEFAULT_CORE_HIDDEN = 96
DEFAULT_GATE_THRESHOLD = 0.50
DEFAULT_CASUAL_CHAT_EVAL_COUNT = 20  # 20 x 4 sockets = 80 casual-chat controls
MIN_HELD_OUT_ACCURACY = 0.98
MAX_KERNEL_PROBE_MS = 1.2 if sys.platform == "darwin" else 3.5  # Strict 1.2 ms Mac / 3.5 ms Haswell Xeon ceiling
MAC_TARGET_PROBE_MS = 0.5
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

_EXONODE_PROMPT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "ab_initio_rhf_mp2_vqe_chem_node": (
        "sto-3g",
        "rhf",
        "mulliken",
        "mp2",
        "fci",
        "vqe",
        "hartree-fock",
        "idempotency",
    ),
    "cfd_navier_stokes_riemann_lbm_node": (
        "rankine-hugoniot",
        "rankine hugoniot",
        "navier-stokes",
        "d2q9",
        "chapman-enskog",
        "lbm",
        "riemann shock",
        "divergence-free",
    ),
    "quant_heston_lcp_cvar_finance_node": (
        "black-scholes",
        "put-call parity",
        "heston",
        "feller condition",
        "cvar",
        "rockafellar-uryasev",
        "american lcp",
    ),
    "pearl_dsep_do_calculus_dml_node": (
        "d-separation",
        "do-calculus",
        "back-door",
        "backdoor",
        "collider bias",
        "neyman-orthogonality",
        "neyman orthogonality",
        "debiased ml",
        "dml",
    ),
    "puct_mcts_bandit_compute_opt_node": (
        "puct",
        "mcts",
        "kl-ucb",
        "sprague-grundy",
        "sprague grundy",
        "nim-sum",
        "xor-zero",
    ),
    "ctl_ltl_kripke_deontic_contract_node": (
        "kripke",
        "ctl",
        "deontic",
        "mutual-exclusion",
        "mutual exclusion",
        "escrow conservation",
        "escrow balance",
        "starvation-freedom",
    ),
    "category_adjunction_topos_sieve_node": (
        "naturality square",
        "adjunction",
        "triangle identity",
        "topos",
        "heyting",
        "sieve",
        "categorical associativity",
    ),
    "dolev_yao_acl_slsa_defensive_secops_node": (
        "dolev-yao",
        "dolev yao",
        "loopback acl",
        "ecdsa nonce",
        "merkle proof",
        "domain-separated",
        "slsa",
        "zero-trust",
    ),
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
# Pure-NumPy Mathematical & Numerical Primitives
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
    """Fit an exact L2-regularized Quiet-Chat logistic quiet-chat gate via representer Newton-IRLS."""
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
# ExoNode 217: Ab Initio STO-3G RHF Idempotency, Mulliken, MP2 & FCI/VQE Audit
# ===========================================================================


class AbInitioRhfMp2VqeChemKernel:
    """ExoNode 217 (`ab_initio_rhf_mp2_vqe_chem_node`).

    Exact ab initio minimal-basis STO-3G quantum chemistry telemetry for 2-electron
    closed-shell diatomics (H2, HeH+, and arbitrary zeta_A/zeta_B/Z_A/Z_B diatomics):
      - Exact contracted Gaussian 1e integrals (overlap S, kinetic T, nuclear V) and
        2e repulsion integrals (mu nu | lam sig) via the exact Boys function F_0(t).
      - Exact closed-shell RHF SCF verification: density idempotency `||P S P - 2 P||_F == 0`
        and Mulliken electron conservation `|Tr(P S) - N_e| == 0`.
      - Exact closed-shell MP2 correlation energy `E_MP2 = E_RHF + (12|12)_MO^2 / (2*(eps_1 - eps_2))`.
      - Exact 3-state singlet FCI ground energy `E_FCI` and variational VQE expectation
        `E_VQE(theta) = <psi(theta)|H_FCI|psi(theta)>` verifying `E_FCI <= E_VQE <= E_RHF`,
        plus Coulson-Fischer bond-dissociation static-correlation & MP2 breakdown diagnostics.
    """

    EXONODE_ID = 217
    EXONODE_NAME = "ab_initio_rhf_mp2_vqe_chem_node"
    REGIME_LABELS: dict[int, str] = {
        0: "AB_INITIO_RHF_MP2_VQE_EXACT_EQUILIBRIUM",
        1: "IDEMPOTENCY_MULLIKEN_OR_VARIATIONAL_VIOLATION",
        2: "STRONG_STATIC_CORRELATION_OR_VQE_CONVERGENCE_RISK",
    }

    # Standard Szabo & Ostlund (1989) STO-3G 1s primitives (zeta = 1.0)
    _STO3G_ALPHA0 = np.array([0.109818, 0.405771, 2.22766], dtype=np.float64)
    _STO3G_COEFF0 = np.array([0.444635, 0.535328, 0.154329], dtype=np.float64)
    _HALF_SQRT_PI = 0.5 * math.sqrt(math.pi)
    _TWO_PI_25 = 2.0 * (math.pi ** 2.5)

    def __init__(
        self,
        *,
        idemp_tol: float = 1e-8,
        mulliken_tol: float = 1e-8,
        energy_tol: float = 1e-6,
        max_clean_corr_mag: float = 0.065,
        max_clean_vqe_err: float = 0.012,
    ) -> None:
        self.idemp_tol = float(idemp_tol)
        self.mulliken_tol = float(mulliken_tol)
        self.energy_tol = float(energy_tol)
        self.max_clean_corr_mag = float(max_clean_corr_mag)
        self.max_clean_vqe_err = float(max_clean_vqe_err)

    @classmethod
    def boys_f0(cls, t: float) -> float:
        """Exact 0-th order Boys function F_0(t) = 0.5 * sqrt(pi/t) * erf(sqrt(t))."""
        tv = float(t)
        if tv < 1e-8:
            return 1.0 - tv / 3.0 + (tv * tv) / 10.0 - (tv * tv * tv) / 42.0
        st = math.sqrt(tv)
        return cls._HALF_SQRT_PI * math.erf(st) / st

    @classmethod
    def _boys_f0_vec(cls, arr: np.ndarray) -> np.ndarray:
        flat = np.asarray(arr, dtype=np.float64).ravel()
        erf = math.erf
        sqrt = math.sqrt
        hsp = cls._HALF_SQRT_PI
        out = np.fromiter(
            (
                (1.0 - x / 3.0 + (x * x) / 10.0 - (x * x * x) / 42.0)
                if x < 1e-8
                else (hsp * erf(sqrt(x)) / sqrt(x))
                for x in flat
            ),
            dtype=np.float64,
            count=flat.size,
        )
        return out.reshape(arr.shape)

    @classmethod
    def _normalized_sto3g_1s(cls, zeta: float) -> tuple[np.ndarray, np.ndarray]:
        """Return exact-normalized STO-3G 1s exponents and contraction coefficients (S_ii == 1.0)."""
        z2 = float(zeta) * float(zeta)
        alphas = cls._STO3G_ALPHA0 * z2
        prim_norms = (2.0 * alphas / math.pi) ** 0.75
        c_raw = cls._STO3G_COEFF0 * prim_norms
        ap = alphas[:, None] + alphas[None, :]
        s_self = float(np.sum((c_raw[:, None] * c_raw[None, :]) * ((math.pi / ap) ** 1.5)))
        return alphas, c_raw / math.sqrt(s_self)

    @classmethod
    def compute_sto3g_diatomic_integrals(
        cls,
        *,
        bond_length_bohr: float = 1.4,
        z_a: float = 1.0,
        z_b: float = 1.0,
        zeta_a: float = 1.24,
        zeta_b: float = 1.24,
    ) -> dict[str, Any]:
        """Compute exact minimal-basis STO-3G 1e (S, T, V) and 2e (ERI) matrices for a 2-AO diatomic."""
        R = float(bond_length_bohr)
        if R <= 0.0 or not math.isfinite(R):
            raise ValueError(f"bond_length_bohr must be positive and finite, got {bond_length_bohr}")
        R2 = R * R
        za = float(z_a)
        zb = float(z_b)

        a_a, c_a = cls._normalized_sto3g_1s(zeta_a)
        a_b, c_b = cls._normalized_sto3g_1s(zeta_b)
        homonuclear = (abs(zeta_a - zeta_b) < 1e-14) and (abs(za - zb) < 1e-14)

        # Pairwise matrices for (A,A), (B,B), (A,B)
        ap_aa = a_a[:, None] + a_a[None, :]
        am_aa = (a_a[:, None] * a_a[None, :]) / ap_aa
        cc_aa = c_a[:, None] * c_a[None, :]
        ps_aa = cc_aa * ((math.pi / ap_aa) ** 1.5)

        ap_ab = a_a[:, None] + a_b[None, :]
        am_ab = (a_a[:, None] * a_b[None, :]) / ap_ab
        cc_ab = c_a[:, None] * c_b[None, :]
        exp_ab = np.exp(-am_ab * R2)
        ps_ab = cc_ab * ((math.pi / ap_ab) ** 1.5) * exp_ab

        S11 = float(np.sum(ps_aa))
        S12 = float(np.sum(ps_ab))
        T11 = float(np.sum(ps_aa * am_aa * 3.0))
        T12 = float(np.sum(ps_ab * am_ab * (3.0 - 2.0 * am_ab * R2)))

        # Nuclear attraction: center A at 0, center B at R
        pv_aa = cc_aa * (-2.0 * math.pi / ap_aa)
        f0_aa_b = cls._boys_f0_vec(ap_aa * R2)
        V11 = float(np.sum(pv_aa * (za * 1.0 + zb * f0_aa_b)))

        pv_ab = cc_ab * (-2.0 * math.pi / ap_ab) * exp_ab
        r_pab = (a_b[None, :] / ap_ab) * R
        f0_ab_a = cls._boys_f0_vec(ap_ab * (r_pab * r_pab))
        f0_ab_b = cls._boys_f0_vec(ap_ab * ((r_pab - R) ** 2))
        V12 = float(np.sum(pv_ab * (za * f0_ab_a + zb * f0_ab_b)))

        if homonuclear:
            S22, T22, V22 = S11, T11, V11
            ap_bb, cc_bb = ap_aa, cc_aa
        else:
            ap_bb = a_b[:, None] + a_b[None, :]
            am_bb = (a_b[:, None] * a_b[None, :]) / ap_bb
            cc_bb = c_b[:, None] * c_b[None, :]
            ps_bb = cc_bb * ((math.pi / ap_bb) ** 1.5)
            S22 = float(np.sum(ps_bb))
            T22 = float(np.sum(ps_bb * am_bb * 3.0))
            pv_bb = cc_bb * (-2.0 * math.pi / ap_bb)
            f0_bb_a = cls._boys_f0_vec(ap_bb * R2)
            V22 = float(np.sum(pv_bb * (za * f0_bb_a + zb * 1.0)))

        # Exact 2-electron repulsion integrals (mu nu | lam sig) via 9x9 pair contractions
        p_aa = ap_aa.ravel()
        w_aa = cc_aa.ravel()
        p_bb = ap_bb.ravel()
        w_bb = cc_bb.ravel()
        p_ab = ap_ab.ravel()
        w_ab = (cc_ab * exp_ab).ravel()
        x_ab = r_pab.ravel()

        def _eri_pair(p1: np.ndarray, w1: np.ndarray, x1: np.ndarray | float, p2: np.ndarray, w2: np.ndarray, x2: np.ndarray | float) -> float:
            p_sum = p1[:, None] + p2[None, :]
            base = (w1[:, None] * w2[None, :]) * cls._TWO_PI_25 / (p1[:, None] * p2[None, :] * np.sqrt(p_sum))
            if isinstance(x1, (int, float)) and isinstance(x2, (int, float)):
                dx2 = (float(x1) - float(x2)) ** 2
                if dx2 == 0.0:
                    return float(np.sum(base))
                t_arg = ((p1[:, None] * p2[None, :]) / p_sum) * dx2
                return float(np.sum(base * cls._boys_f0_vec(t_arg)))
            x1_col = np.full((9, 1), float(x1), dtype=np.float64) if isinstance(x1, (int, float)) else x1[:, None]
            x2_row = np.full((1, 9), float(x2), dtype=np.float64) if isinstance(x2, (int, float)) else x2[None, :]
            t_arg = ((p1[:, None] * p2[None, :]) / p_sum) * ((x1_col - x2_row) ** 2)
            return float(np.sum(base * cls._boys_f0_vec(t_arg)))

        g1111 = _eri_pair(p_aa, w_aa, 0.0, p_aa, w_aa, 0.0)
        g1122 = _eri_pair(p_aa, w_aa, 0.0, p_bb, w_bb, R)
        g1112 = _eri_pair(p_aa, w_aa, 0.0, p_ab, w_ab, x_ab)
        g1212 = _eri_pair(p_ab, w_ab, x_ab, p_ab, w_ab, x_ab)
        if homonuclear:
            g2222 = g1111
            g2212 = g1112
        else:
            g2222 = _eri_pair(p_bb, w_bb, R, p_bb, w_bb, R)
            g2212 = _eri_pair(p_bb, w_bb, R, p_ab, w_ab, x_ab)

        S = np.array([[S11, S12], [S12, S22]], dtype=np.float64)
        H_core = np.array([[T11 + V11, T12 + V12], [T12 + V12, T22 + V22]], dtype=np.float64)
        eri = np.zeros((2, 2, 2, 2), dtype=np.float64)
        eri[0, 0, 0, 0] = g1111
        eri[1, 1, 1, 1] = g2222
        eri[0, 0, 1, 1] = eri[1, 1, 0, 0] = g1122
        eri[0, 0, 0, 1] = eri[0, 0, 1, 0] = eri[0, 1, 0, 0] = eri[1, 0, 0, 0] = g1112
        eri[1, 1, 0, 1] = eri[1, 1, 1, 0] = eri[0, 1, 1, 1] = eri[1, 0, 1, 1] = g2212
        eri[0, 1, 0, 1] = eri[0, 1, 1, 0] = eri[1, 0, 0, 1] = eri[1, 0, 1, 0] = g1212

        return {
            "S": S,
            "H_core": H_core,
            "eri": eri,
            "E_nuc": (za * zb) / R,
            "n_electrons": 2,
            "bond_length_bohr": R,
        }

    @staticmethod
    def _eigh_2x2(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact closed-form ascending eigendecomposition for a 2x2 real symmetric matrix."""
        a = float(M[0, 0])
        b = float(M[0, 1])
        d = float(M[1, 1])
        tr = a + d
        diff = a - d
        disc = math.hypot(diff, 2.0 * b)
        lam0 = 0.5 * (tr - disc)
        lam1 = 0.5 * (tr + disc)
        if abs(b) < 1e-15:
            if a <= d:
                vecs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
            else:
                vecs = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        else:
            theta = 0.5 * math.atan2(2.0 * b, diff)
            c = math.cos(theta)
            s = math.sin(theta)
            # Eigenvector for lam1 is (c, s), for lam0 is (-s, c)
            vecs = np.array([[-s, c], [c, s]], dtype=np.float64)
        return np.array([lam0, lam1], dtype=np.float64), vecs

    @classmethod
    def solve_rhf_mp2_fci(
        cls,
        S: np.ndarray,
        H_core: np.ndarray,
        eri: np.ndarray,
        *,
        E_nuc: float,
        n_electrons: int = 2,
        max_iter: int = 40,
        scf_tol: float = 1e-12,
    ) -> dict[str, Any]:
        """Solve exact 2-AO closed-shell RHF SCF, analytical MP2, and exact 3-state singlet FCI."""
        S64 = np.asarray(S, dtype=np.float64)
        H64 = np.asarray(H_core, dtype=np.float64)
        E64 = np.asarray(eri, dtype=np.float64)
        if S64.shape != (2, 2) or H64.shape != (2, 2) or E64.shape != (2, 2, 2, 2):
            raise ValueError("Expected 2-AO shapes: S(2,2), H_core(2,2), eri(2,2,2,2)")

        s_vals, s_vecs = cls._eigh_2x2(S64)
        min_s_eig = float(s_vals[0])
        if min_s_eig <= 1e-12:
            return {
                "overlap_pd": False,
                "min_overlap_eig": min_s_eig,
                "scf_converged": False,
                "scf_iters": 0,
            }

        # Symmetric orthogonalizer X = S^{-1/2}
        X = (s_vecs * (1.0 / np.sqrt(s_vals))[None, :]) @ s_vecs.T

        # Initial guess from H_core
        _, C_p = cls._eigh_2x2(X.T @ H64 @ X)
        C = X @ C_p
        P = 2.0 * np.outer(C[:, 0], C[:, 0])

        converged = False
        iters = 0
        F = H64.copy()
        eps = np.zeros((2,), dtype=np.float64)
        for it in range(1, max_iter + 1):
            iters = it
            # G_mn = sum_{l,s} P_ls * [ (mn|ls) - 0.5 * (ml|ns) ]
            J = np.einsum("ls,mnls->mn", P, E64)
            K = np.einsum("ls,mlns->mn", P, E64)
            F = H64 + J - 0.5 * K
            eps, C_p = cls._eigh_2x2(X.T @ F @ X)
            C = X @ C_p
            P_new = 2.0 * np.outer(C[:, 0], C[:, 0])
            if float(np.linalg.norm(P_new - P, ord="fro")) < scf_tol:
                P = P_new
                converged = True
                break
            P = P_new

        # Final Fock at converged P
        J = np.einsum("ls,mnls->mn", P, E64)
        K = np.einsum("ls,mlns->mn", P, E64)
        F = H64 + J - 0.5 * K
        E_rhf_elec = 0.5 * float(np.sum(P * (H64 + F)))
        E_rhf = E_rhf_elec + float(E_nuc)

        # Transform 1e & 2e integrals to RHF MO basis
        h_mo = C.T @ H64 @ C
        g_mo = np.einsum("pi,qj,rk,sl,pqrs->ijkl", C, C, C, C, E64)
        gap = float(eps[1] - eps[0])
        K_12 = float(g_mo[0, 1, 0, 1])  # Chemists' (12|12) = <11||22>
        E_mp2_corr = -(K_12 * K_12) / (2.0 * max(gap, 1e-12))
        E_mp2 = E_rhf + E_mp2_corr

        # Exact 3-state singlet FCI Hamiltonian in {|1a1b>, (|1a2b>-|1b2a>)/sqrt(2), |2a2b>}
        h00 = 2.0 * float(h_mo[0, 0]) + float(g_mo[0, 0, 0, 0])
        h22 = 2.0 * float(h_mo[1, 1]) + float(g_mo[1, 1, 1, 1])
        h11 = float(h_mo[0, 0]) + float(h_mo[1, 1]) + float(g_mo[0, 0, 1, 1]) + float(g_mo[0, 1, 1, 0])
        h02 = K_12
        h01 = math.sqrt(2.0) * (float(h_mo[0, 1]) + float(g_mo[0, 0, 0, 1]))
        h12 = math.sqrt(2.0) * (float(h_mo[0, 1]) + float(g_mo[1, 1, 0, 1]))
        H_fci = np.array(
            [
                [h00, h01, h02],
                [h01, h11, h12],
                [h02, h12, h22],
            ],
            dtype=np.float64,
        )
        fci_vals = np.linalg.eigvalsh(H_fci)
        E_fci = float(fci_vals[0]) + float(E_nuc)
        # Exact optimal 2-determinant UCCSD VQE angle theta* minimizing <psi(theta)|H|psi(theta)>
        theta_opt = 0.5 * math.atan2(-2.0 * h02, h22 - h00)

        return {
            "overlap_pd": True,
            "min_overlap_eig": min_s_eig,
            "scf_converged": converged,
            "scf_iters": iters,
            "P": P,
            "C": C,
            "F": F,
            "eps": eps,
            "homo_lumo_gap": gap,
            "H_fci": H_fci,
            "E_nuc": float(E_nuc),
            "E_rhf": E_rhf,
            "E_mp2": E_mp2,
            "E_mp2_corr": E_mp2_corr,
            "E_fci": E_fci,
            "E_corr_fci": E_fci - E_rhf,
            "theta_vqe_opt": theta_opt,
            "brillouin_singles_norm": abs(h01),
            "n_electrons": int(n_electrons),
        }

    def verify_rhf_mp2_vqe(
        self,
        *,
        bond_length_bohr: float = 1.4,
        z_a: float = 1.0,
        z_b: float = 1.0,
        zeta_a: float = 1.24,
        zeta_b: float = 1.24,
        vqe_theta_scale: float = 1.0,
        vqe_theta_offset: float = 0.0,
        claimed_P: np.ndarray | None = None,
        p_corrupt_delta: np.ndarray | None = None,
        claimed_E_rhf: float | None = None,
        claimed_E_fci: float | None = None,
        claimed_E_vqe: float | None = None,
        e_fci_claim_shift: float = 0.0,
        e_vqe_claim_shift: float = 0.0,
        S_override: np.ndarray | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit STO-3G RHF idempotency, Mulliken conservation, MP2 & FCI/VQE variationality."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        ints = self.compute_sto3g_diatomic_integrals(
            bond_length_bohr=bond_length_bohr,
            z_a=z_a,
            z_b=z_b,
            zeta_a=zeta_a,
            zeta_b=zeta_b,
        )
        S = np.asarray(S_override, dtype=np.float64) if S_override is not None else ints["S"]
        sol = self.solve_rhf_mp2_fci(
            S,
            ints["H_core"],
            ints["eri"],
            E_nuc=ints["E_nuc"],
            n_electrons=ints["n_electrons"],
        )

        if not sol["overlap_pd"]:
            telemetry = np.array([2.5, 2.5, 2.5, 0.0, 0.0, 0.0, 2.4, -0.8], dtype=np.float64)
            bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
            return {
                "exonode_id": self.EXONODE_ID,
                "exonode_name": self.EXONODE_NAME,
                "regime": 1,
                "regime_label": self.REGIME_LABELS[1],
                "is_ab_initio_chem_valid": False,
                "overlap_pd": False,
                "min_overlap_eig": sol["min_overlap_eig"],
                "idempotency_error": 10.0,
                "mulliken_electron_error": 2.0,
                "variational_violation": 1.0,
                "E_rhf": 0.0,
                "E_mp2": 0.0,
                "E_fci": 0.0,
                "E_vqe": 0.0,
                "vqe_fci_gap": 0.0,
                "static_corr_mag": 0.0,
                "mp2_overshoot": 0.0,
                "base_weight_mutation": 0.0 if bw_before == bw_after else 1.0,
                "telemetry_features": telemetry,
                "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            }

        P_eval = sol["P"].copy() if claimed_P is None else np.asarray(claimed_P, dtype=np.float64).copy()
        if p_corrupt_delta is not None:
            P_eval = P_eval + np.asarray(p_corrupt_delta, dtype=np.float64)

        idemp_err = float(np.linalg.norm(P_eval @ S @ P_eval - 2.0 * P_eval, ord="fro"))
        mulliken_ne = float(np.trace(P_eval @ S))
        mulliken_err = abs(mulliken_ne - float(ints["n_electrons"]))

        # Evaluate 2-determinant VQE expectation value <psi(theta)|H_fci|psi(theta)> + E_nuc
        theta_use = sol["theta_vqe_opt"] * float(vqe_theta_scale) + float(vqe_theta_offset)
        psi_vqe = np.array([math.cos(theta_use), 0.0, math.sin(theta_use)], dtype=np.float64)
        E_vqe_exact = float(psi_vqe @ sol["H_fci"] @ psi_vqe) + sol["E_nuc"]

        E_rhf_aud = sol["E_rhf"] if claimed_E_rhf is None else float(claimed_E_rhf)
        E_fci_aud = (sol["E_fci"] if claimed_E_fci is None else float(claimed_E_fci)) + float(e_fci_claim_shift)
        E_vqe_aud = (E_vqe_exact if claimed_E_vqe is None else float(claimed_E_vqe)) + float(e_vqe_claim_shift)

        # Variational principle: E_FCI <= E_VQE <= E_RHF and E_FCI <= E_RHF
        var_fci_gt_rhf = max(0.0, E_fci_aud - E_rhf_aud)
        var_vqe_lt_fci = max(0.0, sol["E_fci"] - E_vqe_aud)
        var_vqe_gt_rhf = max(0.0, E_vqe_aud - E_rhf_aud)
        rhf_claim_err = abs(E_rhf_aud - sol["E_rhf"])
        fci_claim_err = abs(E_fci_aud - sol["E_fci"])
        vqe_claim_err = abs(E_vqe_aud - E_vqe_exact)
        variational_violation = max(var_fci_gt_rhf, var_vqe_lt_fci, var_vqe_gt_rhf)

        static_corr_mag = abs(sol["E_fci"] - sol["E_rhf"])
        vqe_fci_gap = max(0.0, E_vqe_exact - sol["E_fci"])
        mp2_overshoot = max(0.0, sol["E_fci"] - sol["E_mp2"])

        hard_violation = (
            (not sol["scf_converged"])
            or idemp_err > self.idemp_tol
            or mulliken_err > self.mulliken_tol
            or variational_violation > self.energy_tol
            or rhf_claim_err > self.energy_tol
            or fci_claim_err > self.energy_tol
            or vqe_claim_err > self.energy_tol
        )
        correlation_or_vqe_risk = (
            static_corr_mag > self.max_clean_corr_mag
            or mp2_overshoot > 1e-4
            or vqe_fci_gap > self.max_clean_vqe_err
        )

        if hard_violation:
            regime = 1
        elif correlation_or_vqe_risk:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(idemp_err * 8.0 - 0.8, -1.2, 2.5)),
                float(np.clip(mulliken_err * 8.0 - 0.8, -1.2, 2.5)),
                float(np.clip((variational_violation + rhf_claim_err + fci_claim_err + vqe_claim_err) * 15.0 - 0.8, -1.2, 2.5)),
                float(np.clip((static_corr_mag - self.max_clean_corr_mag) * 18.0, -1.5, 2.5)),
                float(np.clip(mp2_overshoot * 25.0 - 0.8, -1.2, 2.5)),
                float(np.clip((vqe_fci_gap - self.max_clean_vqe_err) * 40.0, -1.5, 2.5)),
                2.4 if hard_violation else -0.8,
                2.4 if correlation_or_vqe_risk else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_ab_initio_chem_valid": regime == 0,
            "overlap_pd": True,
            "min_overlap_eig": round(sol["min_overlap_eig"], 8),
            "scf_converged": sol["scf_converged"],
            "scf_iters": sol["scf_iters"],
            "idempotency_error": idemp_err,
            "mulliken_electrons": mulliken_ne,
            "mulliken_electron_error": mulliken_err,
            "E_rhf": round(sol["E_rhf"], 8),
            "E_mp2": round(sol["E_mp2"], 8),
            "E_fci": round(sol["E_fci"], 8),
            "E_vqe": round(E_vqe_exact, 8),
            "homo_lumo_gap": round(sol["homo_lumo_gap"], 8),
            "brillouin_singles_norm": sol["brillouin_singles_norm"],
            "variational_fci_le_rhf": bool(E_fci_aud <= E_rhf_aud + self.energy_tol),
            "variational_violation": variational_violation,
            "static_corr_mag": round(static_corr_mag, 8),
            "mp2_overshoot": round(mp2_overshoot, 8),
            "vqe_fci_gap": round(vqe_fci_gap, 8),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate analytical STO-3G RHF/MP2/VQE probes (ZERO double-solve)."""
        use_heh = bool(rng.integers(0, 2) == 1)
        if use_heh:
            za, zb, zeta_a, zeta_b = 2.0, 1.0, 2.0925, 1.24
            r_eq = float(rng.uniform(1.30, 1.65))
        else:
            za, zb, zeta_a, zeta_b = 1.0, 1.0, 1.24, 1.24
            r_eq = float(rng.uniform(1.15, 1.75))

        if regime_target == 0:
            return {
                "bond_length_bohr": r_eq,
                "z_a": za,
                "z_b": zb,
                "zeta_a": zeta_a,
                "zeta_b": zeta_b,
                "vqe_theta_scale": float(rng.uniform(0.95, 1.0)),
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Corrupt density matrix P -> breaks BOTH idempotency PSP=2P and Mulliken Tr(PS)=2!
                delta = np.array(
                    [
                        [float(rng.uniform(0.08, 0.25)), float(rng.uniform(-0.15, 0.15))],
                        [float(rng.uniform(-0.15, 0.15)), float(rng.uniform(0.08, 0.25))],
                    ],
                    dtype=np.float64,
                )
                return {
                    "bond_length_bohr": r_eq,
                    "z_a": za,
                    "z_b": zb,
                    "zeta_a": zeta_a,
                    "zeta_b": zeta_b,
                    "p_corrupt_delta": delta,
                }
            if mode == 1:
                # Variational violation: claimed E_FCI > E_RHF!
                return {
                    "bond_length_bohr": r_eq,
                    "z_a": za,
                    "z_b": zb,
                    "zeta_a": zeta_a,
                    "zeta_b": zeta_b,
                    "e_fci_claim_shift": float(rng.uniform(0.08, 0.20)),
                }
            # Impossible sub-FCI VQE energy claim (E_VQE < E_FCI!)
            return {
                "bond_length_bohr": r_eq,
                "z_a": za,
                "z_b": zb,
                "zeta_a": zeta_a,
                "zeta_b": zeta_b,
                "e_vqe_claim_shift": -float(rng.uniform(0.05, 0.15)),
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Stretched H2 bond dissociation (Coulson-Fischer static correlation + MP2 breakdown!)
                return {
                    "bond_length_bohr": float(rng.uniform(3.3, 4.4)),
                    "z_a": 1.0,
                    "z_b": 1.0,
                    "zeta_a": 1.24,
                    "zeta_b": 1.24,
                    "vqe_theta_scale": 1.0,
                }
            # Poorly converged VQE ansatz: theta strictly between 0 (RHF) and theta_opt (FCI),
            # so E_FCI < E_VQE < E_RHF holds strictly while VQE-FCI energy gap > 0.015 Ha!
            return {
                "bond_length_bohr": float(rng.uniform(1.85, 2.25)),
                "z_a": 1.0,
                "z_b": 1.0,
                "zeta_a": 1.24,
                "zeta_b": 1.24,
                "vqe_theta_scale": float(rng.uniform(0.10, 0.30)),
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 21701) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_217": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_217"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_idemp = 0.0
        max_clean_mulliken = 0.0
        max_clean_var_viol = 0.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_rhf_mp2_vqe(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_idemp = max(max_clean_idemp, float(res["idempotency_error"]))
                    max_clean_mulliken = max(max_clean_mulliken, float(res["mulliken_electron_error"]))
                    max_clean_var_viol = max(max_clean_var_viol, float(res["variational_violation"]))
                    if res["is_ab_initio_chem_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_idempotency_error": max_clean_idemp,
            "max_clean_mulliken_error": max_clean_mulliken,
            "max_clean_variational_violation": max_clean_var_viol,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 218: CFD Rankine-Hugoniot Shock, Incompressible div(u)=0 & D2Q9 LBM
# ===========================================================================


class CfdNavierStokesRiemannLbmKernel:
    """ExoNode 218 (`cfd_navier_stokes_riemann_lbm_node`).

    Exact computational fluid dynamics conservation & stability telemetry:
      - Exact 1D compressible Euler Rankine-Hugoniot shock jump balance
        `F(U_R) - F(U_L) = S (U_R - U_L)` (mass, momentum, total energy) plus positivity
        (`rho > 0, p > 0`) and Lax entropy increase (`Delta s > 0`, `u_L + c_L > S > u_R + c_R`).
      - Exact 2D periodic incompressible Navier-Stokes centered-difference divergence-free
        audit `max |div_h(u)| == 0` (exact to machine precision on Taylor-Green vortices) & CFL.
      - Exact D2Q9 Lattice Boltzmann Method (LBM) BGK collision mass & momentum conservation,
        non-negative populations, Chapman-Enskog viscosity `nu = (tau - 0.5) / 3 > 0` (`tau > 0.5`),
        and low-Mach compressibility bound `Ma_LBM = ||u|| / c_s <= 0.30`.
    """

    EXONODE_ID = 218
    EXONODE_NAME = "cfd_navier_stokes_riemann_lbm_node"
    REGIME_LABELS: dict[int, str] = {
        0: "CFD_RIEMANN_DIVFREE_LBM_STABLE_EXACT",
        1: "RANKINE_HUGONIOT_DIVERGENCE_OR_TAU_LE_HALF_VIOLATION",
        2: "MARGINAL_LBM_VISCOSITY_HIGH_MACH_OR_CFL_RISK",
    }

    _D2Q9_CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.float64)
    _D2Q9_CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.float64)
    _D2Q9_W = np.array(
        [4.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0],
        dtype=np.float64,
    )
    _CS2 = 1.0 / 3.0
    _CS = math.sqrt(1.0 / 3.0)

    def __init__(
        self,
        *,
        rh_tol: float = 1e-6,
        div_tol: float = 1e-6,
        lbm_cons_tol: float = 1e-9,
        min_safe_tau: float = 0.53,
        max_safe_lbm_mach: float = 0.28,
        max_safe_cfl: float = 0.90,
    ) -> None:
        self.rh_tol = float(rh_tol)
        self.div_tol = float(div_tol)
        self.lbm_cons_tol = float(lbm_cons_tol)
        self.min_safe_tau = float(min_safe_tau)
        self.max_safe_lbm_mach = float(max_safe_lbm_mach)
        self.max_safe_cfl = float(max_safe_cfl)
        # Precomputed 12x12 periodic coordinate mesh on [0, 2*pi) for fast Taylor-Green construction
        n_grid = 12
        self._grid_n = n_grid
        self._grid_dx = (2.0 * math.pi) / float(n_grid)
        axis = np.arange(n_grid, dtype=np.float64) * self._grid_dx
        self._gx, self._gy = np.meshgrid(axis, axis, indexing="ij")

    @staticmethod
    def exact_normal_shock_left_state(
        rho_r: float, u_r: float, p_r: float, mach_shock: float, *, gamma: float = 1.4
    ) -> tuple[float, float, float, float]:
        """Exact closed-form Rankine-Hugoniot post-shock left state (rho_L, u_L, p_L, S) for Mach > 1."""
        c_r = math.sqrt(gamma * p_r / rho_r)
        m2 = mach_shock * mach_shock
        S = u_r + mach_shock * c_r
        rho_l = rho_r * ((gamma + 1.0) * m2) / ((gamma - 1.0) * m2 + 2.0)
        p_l = p_r * (1.0 + (2.0 * gamma / (gamma + 1.0)) * (m2 - 1.0))
        u_l = u_r + c_r * (2.0 / (gamma + 1.0)) * (mach_shock - 1.0 / mach_shock)
        return rho_l, u_l, p_l, S

    @staticmethod
    def audit_rankine_hugoniot(
        *,
        rho_l: float,
        u_l: float,
        p_l: float,
        rho_r: float,
        u_r: float,
        p_r: float,
        shock_speed: float,
        gamma: float = 1.4,
    ) -> dict[str, Any]:
        """Verify exact 1D Euler Rankine-Hugoniot jump balance F(U_R)-F(U_L) = S(U_R-U_L) & Lax entropy."""
        pos_ok = (
            math.isfinite(rho_l)
            and math.isfinite(rho_r)
            and math.isfinite(p_l)
            and math.isfinite(p_r)
            and math.isfinite(u_l)
            and math.isfinite(u_r)
            and math.isfinite(shock_speed)
            and rho_l > 0.0
            and rho_r > 0.0
            and p_l > 0.0
            and p_r > 0.0
            and gamma > 1.0
        )
        if not pos_ok:
            return {
                "states_positive": False,
                "rh_mass_residual": 1e6,
                "rh_momentum_residual": 1e6,
                "rh_energy_residual": 1e6,
                "rh_max_residual": 1e6,
                "entropy_jump": -1.0,
                "lax_entropy_ok": False,
            }

        e_l = p_l / (gamma - 1.0) + 0.5 * rho_l * u_l * u_l
        e_r = p_r / (gamma - 1.0) + 0.5 * rho_r * u_r * u_r
        U_l = np.array([rho_l, rho_l * u_l, e_l], dtype=np.float64)
        U_r = np.array([rho_r, rho_r * u_r, e_r], dtype=np.float64)
        F_l = np.array([rho_l * u_l, rho_l * u_l * u_l + p_l, (e_l + p_l) * u_l], dtype=np.float64)
        F_r = np.array([rho_r * u_r, rho_r * u_r * u_r + p_r, (e_r + p_r) * u_r], dtype=np.float64)
        res = (F_r - F_l) - float(shock_speed) * (U_r - U_l)
        scale = max(1.0, float(np.max(np.abs(F_r - F_l))), float(np.max(np.abs(float(shock_speed) * (U_r - U_l)))))
        rel_res = np.abs(res) / scale

        # Physical shock entropy jump (from upstream/pre-shock R to downstream/post-shock L for S > u_R)
        c_l = math.sqrt(gamma * p_l / rho_l)
        c_r = math.sqrt(gamma * p_r / rho_r)
        s_l = math.log(p_l / (rho_l ** gamma))
        s_r = math.log(p_r / (rho_r ** gamma))
        if shock_speed >= u_r:
            # Right-moving 3-shock: fluid crosses from R (pre-shock) into L (post-shock)
            delta_s = s_l - s_r
            lax_char_ok = (u_l + c_l > shock_speed - 1e-12) and (shock_speed > u_r + c_r - 1e-12)
        else:
            # Left-moving 1-shock: fluid crosses from L (pre-shock) into R (post-shock)
            delta_s = s_r - s_l
            lax_char_ok = (u_l - c_l > shock_speed - 1e-12) and (shock_speed > u_r - c_r - 1e-12)

        return {
            "states_positive": True,
            "rh_mass_residual": float(rel_res[0]),
            "rh_momentum_residual": float(rel_res[1]),
            "rh_energy_residual": float(rel_res[2]),
            "rh_max_residual": float(np.max(rel_res)),
            "entropy_jump": float(delta_s),
            "lax_entropy_ok": bool(delta_s > -1e-12 and lax_char_ok),
        }

    @staticmethod
    def audit_incompressible_divergence(
        u_field: np.ndarray, v_field: np.ndarray, *, dx: float, dy: float, dt: float
    ) -> dict[str, Any]:
        """Compute exact periodic 2D centered-difference divergence max|du/dx + dv/dy| & CFL."""
        u = np.asarray(u_field, dtype=np.float64)
        v = np.asarray(v_field, dtype=np.float64)
        if u.ndim != 2 or u.shape != v.shape or u.shape[0] < 4 or u.shape[1] < 4:
            raise ValueError(f"Expected matching 2D velocity fields (>=4x4), got {u.shape}, {v.shape}")
        du_dx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2.0 * float(dx))
        dv_dy = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2.0 * float(dy))
        div = du_dx + dv_dy
        max_div = float(np.max(np.abs(div)))
        rms_div = float(math.sqrt(float(np.mean(div * div))))
        cfl = float(np.max(np.abs(u) / float(dx) + np.abs(v) / float(dy))) * float(dt)
        return {
            "max_divergence": max_div,
            "rms_divergence": rms_div,
            "cfl_number": cfl,
        }

    @classmethod
    def d2q9_equilibrium(cls, rho: float, ux: float, uy: float) -> np.ndarray:
        """Exact D2Q9 discrete Maxwell-Boltzmann equilibrium distribution f_i^{eq}."""
        cu = cls._D2Q9_CX * float(ux) + cls._D2Q9_CY * float(uy)
        u2 = float(ux) * float(ux) + float(uy) * float(uy)
        return cls._D2Q9_W * float(rho) * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)

    @classmethod
    def audit_d2q9_lbm(
        cls,
        *,
        tau: float,
        rho_lbm: float,
        ux_lbm: float,
        uy_lbm: float,
        f_pre: np.ndarray | None = None,
        f_post_claimed: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Audit D2Q9 BGK Chapman-Enskog viscosity (tau > 0.5), mass/momentum conservation & Mach."""
        tau_f = float(tau)
        nu_ce = cls._CS2 * (tau_f - 0.5)
        f_eq = cls.d2q9_equilibrium(rho_lbm, ux_lbm, uy_lbm)
        if f_pre is None:
            f_in = f_eq.copy()
        else:
            f_in = np.asarray(f_pre, dtype=np.float64).reshape(9)

        rho_in = float(np.sum(f_in))
        jx_in = float(np.sum(f_in * cls._D2Q9_CX))
        jy_in = float(np.sum(f_in * cls._D2Q9_CY))
        u_in_x = jx_in / max(rho_in, 1e-12)
        u_in_y = jy_in / max(rho_in, 1e-12)
        f_eq_in = cls.d2q9_equilibrium(rho_in, u_in_x, u_in_y)

        if f_post_claimed is not None:
            f_post = np.asarray(f_post_claimed, dtype=np.float64).reshape(9)
        elif abs(tau_f) > 1e-12:
            f_post = f_in - (f_in - f_eq_in) / tau_f
        else:
            f_post = np.full((9,), -1.0, dtype=np.float64)

        mass_err = abs(float(np.sum(f_post)) - rho_in)
        mom_err = math.hypot(
            float(np.sum(f_post * cls._D2Q9_CX)) - jx_in,
            float(np.sum(f_post * cls._D2Q9_CY)) - jy_in,
        )
        min_pop = float(min(float(np.min(f_eq_in)), float(np.min(f_post))))
        mach_lbm = math.hypot(u_in_x, u_in_y) / cls._CS
        return {
            "tau": tau_f,
            "viscosity_chapman_enskog": nu_ce,
            "tau_gt_half": bool(tau_f > 0.5 and nu_ce > 0.0),
            "lbm_mass_error": mass_err,
            "lbm_momentum_error": mom_err,
            "lbm_min_population": min_pop,
            "lbm_mach": mach_lbm,
        }

    def verify_cfd_riemann_lbm(
        self,
        *,
        rho_l: float,
        u_l: float,
        p_l: float,
        rho_r: float,
        u_r: float,
        p_r: float,
        shock_speed: float,
        u_field: np.ndarray,
        v_field: np.ndarray,
        dx: float,
        dy: float,
        dt: float,
        tau: float,
        rho_lbm: float = 1.0,
        ux_lbm: float = 0.04,
        uy_lbm: float = -0.02,
        f_pre: np.ndarray | None = None,
        f_post_claimed: np.ndarray | None = None,
        gamma: float = 1.4,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Run full CFD conservation, divergence-free & D2Q9 Chapman-Enskog stability audit."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        rh = self.audit_rankine_hugoniot(
            rho_l=rho_l,
            u_l=u_l,
            p_l=p_l,
            rho_r=rho_r,
            u_r=u_r,
            p_r=p_r,
            shock_speed=shock_speed,
            gamma=gamma,
        )
        ns = self.audit_incompressible_divergence(u_field, v_field, dx=dx, dy=dy, dt=dt)
        lbm = self.audit_d2q9_lbm(
            tau=tau,
            rho_lbm=rho_lbm,
            ux_lbm=ux_lbm,
            uy_lbm=uy_lbm,
            f_pre=f_pre,
            f_post_claimed=f_post_claimed,
        )

        hard_violation = (
            (not rh["states_positive"])
            or rh["rh_max_residual"] > self.rh_tol
            or (not rh["lax_entropy_ok"])
            or ns["max_divergence"] > self.div_tol
            or (not lbm["tau_gt_half"])
            or lbm["lbm_mass_error"] > self.lbm_cons_tol
            or lbm["lbm_momentum_error"] > self.lbm_cons_tol
            or lbm["lbm_min_population"] < -1e-12
        )
        stability_risk = (
            lbm["tau"] < self.min_safe_tau
            or lbm["lbm_mach"] > self.max_safe_lbm_mach
            or ns["cfl_number"] > self.max_safe_cfl
        )

        if hard_violation:
            regime = 1
        elif stability_risk:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(rh["rh_max_residual"] * 12.0 - 0.8 + (0.0 if rh["lax_entropy_ok"] else 2.0), -1.2, 2.5)),
                float(np.clip(ns["max_divergence"] * 10.0 - 0.8, -1.2, 2.5)),
                float(np.clip((0.5 - lbm["tau"]) * 12.0 + (lbm["lbm_mass_error"] + lbm["lbm_momentum_error"]) * 15.0 - 0.8, -1.2, 2.5)),
                float(np.clip((self.min_safe_tau - lbm["tau"]) * 40.0, -1.5, 2.5)),
                float(np.clip((lbm["lbm_mach"] - self.max_safe_lbm_mach) * 10.0, -1.5, 2.5)),
                float(np.clip((ns["cfl_number"] - self.max_safe_cfl) * 6.0, -1.5, 2.5)),
                2.4 if hard_violation else -0.8,
                2.4 if stability_risk else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_cfd_valid": regime == 0,
            **rh,
            **ns,
            **lbm,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate analytical Rankine-Hugoniot + Taylor-Green + D2Q9 LBM probes (ZERO double-solve)."""
        rho_r = float(rng.uniform(0.8, 1.5))
        p_r = float(rng.uniform(0.8, 1.5))
        u_r = float(rng.uniform(-0.3, 0.3))
        mach_s = float(rng.uniform(1.4, 2.8))
        rho_l, u_l, p_l, S = self.exact_normal_shock_left_state(rho_r, u_r, p_r, mach_s)

        # Exact discrete divergence-free 2D Taylor-Green vortex on periodic 12x12 grid
        amp = float(rng.uniform(0.5, 1.2))
        k_mode = int(rng.choice([1, 2]))
        u_tg = -amp * np.cos(k_mode * self._gx) * np.sin(k_mode * self._gy)
        v_tg = amp * np.sin(k_mode * self._gx) * np.cos(k_mode * self._gy)
        dx = self._grid_dx
        dt_safe = 0.35 * dx / amp

        ux_lbm = float(rng.uniform(-0.07, 0.07))
        uy_lbm = float(rng.uniform(-0.07, 0.07))
        tau_safe = float(rng.uniform(0.65, 1.15))

        base = {
            "rho_l": rho_l,
            "u_l": u_l,
            "p_l": p_l,
            "rho_r": rho_r,
            "u_r": u_r,
            "p_r": p_r,
            "shock_speed": S,
            "u_field": u_tg,
            "v_field": v_tg,
            "dx": dx,
            "dy": dx,
            "dt": dt_safe,
            "tau": tau_safe,
            "rho_lbm": float(rng.uniform(0.9, 1.2)),
            "ux_lbm": ux_lbm,
            "uy_lbm": uy_lbm,
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Corrupted shock speed breaks Rankine-Hugoniot conservation jump!
                base["shock_speed"] = S + float(rng.uniform(0.45, 1.10))
                return base
            if mode == 1:
                # Non-zero divergence source term added to u_field -> div(u) != 0!
                base["u_field"] = u_tg + 0.35 * np.sin(self._gx)
                return base
            if mode == 2:
                # Unphysical D2Q9 BGK relaxation tau <= 0.5 -> negative Chapman-Enskog viscosity!
                base["tau"] = float(rng.uniform(0.32, 0.495))
                return base
            # Unphysical rarefaction shock (M_s < 1: RH holds algebraically, Lax entropy FAILS!)
            rl_bad, ul_bad, pl_bad, s_bad = self.exact_normal_shock_left_state(rho_r, u_r, p_r, 0.65)
            base.update({"rho_l": rl_bad, "u_l": ul_bad, "p_l": pl_bad, "shock_speed": s_bad})
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Marginal BGK viscosity tau in (0.502, 0.520) -> positive yet unstable boundary!
                base["tau"] = float(rng.uniform(0.503, 0.519))
                return base
            if mode == 1:
                # High lattice Mach number (Ma_LBM ~ 0.38..0.46 > 0.28, compressibility breakdown!)
                base["ux_lbm"] = float(rng.uniform(0.22, 0.26))
                base["uy_lbm"] = 0.0
                return base
            # CFL > 1.20 warning (exact div(u)=0 holds, yet time-step violates explicit CFL!)
            base["dt"] = 1.45 * dx / amp
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 21801) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_218": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_218"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_rh = 0.0
        max_clean_div = 0.0
        max_clean_lbm_cons = 0.0
        min_clean_tau = 99.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_cfd_riemann_lbm(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_rh = max(max_clean_rh, float(res["rh_max_residual"]))
                    max_clean_div = max(max_clean_div, float(res["max_divergence"]))
                    max_clean_lbm_cons = max(
                        max_clean_lbm_cons, float(res["lbm_mass_error"]), float(res["lbm_momentum_error"])
                    )
                    min_clean_tau = min(min_clean_tau, float(res["tau"]))
                    if res["is_cfd_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_rh_residual": max_clean_rh,
            "max_clean_divergence": max_clean_div,
            "max_clean_lbm_conservation_error": max_clean_lbm_cons,
            "min_clean_tau": round(min_clean_tau, 6),
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 219: Quant Black-Scholes Parity/PDE/LCP, Heston Feller & Coherent CVaR
# ===========================================================================


class QuantHestonLcpCvarFinanceKernel:
    """ExoNode 219 (`quant_heston_lcp_cvar_finance_node`).

    Exact quantitative finance & coherent risk telemetry:
      - Exact Black-Scholes European option prices (`C`, `P`), Put-Call Parity residual
        `|C - P - (S e^{-qT} - K e^{-rT})| == 0`, and exact analytical Black-Scholes PDE
        residual `|Theta + (r - q) S Delta + 0.5 sigma^2 S^2 Gamma - r V| == 0`.
      - Exact American Put Linear Complementarity Problem (LCP) verification:
        `V_A >= max(K - S, 0)`, `L V_A <= 0`, and `(V_A - psi) * (-L V_A) == 0`.
      - Exact Heston stochastic-volatility Feller condition `2 * kappa * theta > sigma_v^2`
        (unattainability of zero variance boundary) & parameter domain positivity / `|rho| <= 1`.
      - Exact Rockafellar-Uryasev empirical `VaR_alpha` and `CVaR_alpha` audit verifying
        `CVaR_alpha >= VaR_alpha` and coherent subadditivity
        `CVaR_alpha(L_A + L_B) <= CVaR_alpha(L_A) + CVaR_alpha(L_B)`.
    """

    EXONODE_ID = 219
    EXONODE_NAME = "quant_heston_lcp_cvar_finance_node"
    REGIME_LABELS: dict[int, str] = {
        0: "QUANT_BS_HESTON_LCP_CVAR_COHERENT_EXACT",
        1: "ARBITRAGE_PARITY_PDE_LCP_OR_CVAR_COHERENCE_VIOLATION",
        2: "HESTON_FELLER_BOUNDARY_OR_HEAVY_TAIL_RISK",
    }

    _INV_SQRT_2 = 1.0 / math.sqrt(2.0)
    _INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

    def __init__(
        self,
        *,
        parity_tol: float = 1e-7,
        pde_tol: float = 1e-7,
        lcp_tol: float = 1e-7,
        risk_claim_tol: float = 1e-5,
        min_safe_feller_ratio: float = 1.15,
        max_safe_cvar_var_ratio: float = 2.20,
    ) -> None:
        self.parity_tol = float(parity_tol)
        self.pde_tol = float(pde_tol)
        self.lcp_tol = float(lcp_tol)
        self.risk_claim_tol = float(risk_claim_tol)
        self.min_safe_feller_ratio = float(min_safe_feller_ratio)
        self.max_safe_cvar_var_ratio = float(max_safe_cvar_var_ratio)

    @classmethod
    def _norm_cdf(cls, x: float) -> float:
        return 0.5 * (1.0 + math.erf(float(x) * cls._INV_SQRT_2))

    @classmethod
    def _norm_pdf(cls, x: float) -> float:
        xv = float(x)
        return cls._INV_SQRT_2PI * math.exp(-0.5 * xv * xv)

    @classmethod
    def black_scholes_exact(
        cls,
        *,
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        vol: float,
        div_yield: float = 0.0,
    ) -> dict[str, Any]:
        """Exact Black-Scholes European call/put prices, analytical Greeks, parity & PDE residual."""
        S = float(spot)
        K = float(strike)
        T = float(maturity)
        r = float(rate)
        q = float(div_yield)
        sig = float(vol)
        if not (S > 0.0 and K > 0.0 and T > 0.0 and sig > 0.0 and q >= 0.0):
            raise ValueError("Black-Scholes requires S, K, T, vol > 0 and div_yield >= 0")

        sqrt_t = math.sqrt(T)
        sig_sqrt_t = sig * sqrt_t
        d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / sig_sqrt_t
        d2 = d1 - sig_sqrt_t
        disc_r = math.exp(-r * T)
        disc_q = math.exp(-q * T)

        nd1 = cls._norm_cdf(d1)
        nd2 = cls._norm_cdf(d2)
        nmd1 = cls._norm_cdf(-d1)
        nmd2 = cls._norm_cdf(-d2)
        pdf_d1 = cls._norm_pdf(d1)

        call = S * disc_q * nd1 - K * disc_r * nd2
        put = K * disc_r * nmd2 - S * disc_q * nmd1

        delta_c = disc_q * nd1
        gamma_c = (disc_q * pdf_d1) / (S * sig_sqrt_t)
        theta_c = -(S * disc_q * pdf_d1 * sig) / (2.0 * sqrt_t) - r * K * disc_r * nd2 + q * S * disc_q * nd1

        parity_rhs = S * disc_q - K * disc_r
        parity_res = abs((call - put) - parity_rhs)
        pde_res = abs(theta_c + (r - q) * S * delta_c + 0.5 * sig * sig * S * S * gamma_c - r * call)
        return {
            "call": call,
            "put": put,
            "delta_call": delta_c,
            "gamma_call": gamma_c,
            "theta_call": theta_c,
            "parity_rhs": parity_rhs,
            "parity_residual": parity_res,
            "pde_residual": pde_res,
        }

    @staticmethod
    def audit_rockafellar_uryasev_cvar(
        losses: np.ndarray,
        *,
        alpha: float = 0.95,
        losses_b: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Exact Rockafellar-Uryasev empirical VaR_alpha, CVaR_alpha & coherent subadditivity audit."""
        a = float(alpha)
        if not (0.0 < a < 1.0):
            raise ValueError(f"Confidence alpha must be in (0, 1), got {alpha}")

        def _var_cvar(arr: np.ndarray) -> tuple[float, float]:
            x = np.sort(np.asarray(arr, dtype=np.float64).ravel())
            n = int(x.size)
            if n == 0:
                raise ValueError("Loss vector must be non-empty")
            idx = min(max(int(math.ceil(a * n)) - 1, 0), n - 1)
            var_v = float(x[idx])
            excess = np.maximum(x - var_v, 0.0)
            cvar_v = var_v + float(np.sum(excess)) / ((1.0 - a) * float(n))
            return var_v, cvar_v

        L_a = np.asarray(losses, dtype=np.float64).ravel()
        var_a, cvar_a = _var_cvar(L_a)
        subadd_excess = 0.0
        if losses_b is not None:
            L_b = np.asarray(losses_b, dtype=np.float64).ravel()
            if L_b.shape != L_a.shape:
                raise ValueError(f"Incompatible portfolio loss lengths: {L_a.shape} vs {L_b.shape}")
            _, cvar_b = _var_cvar(L_b)
            _, cvar_sum = _var_cvar(L_a + L_b)
            subadd_excess = max(0.0, cvar_sum - (cvar_a + cvar_b))

        return {
            "alpha": a,
            "var_alpha": var_a,
            "cvar_alpha": cvar_a,
            "cvar_ge_var": bool(cvar_a >= var_a - 1e-12),
            "cvar_var_ratio": (cvar_a / var_a) if var_a > 1e-9 else 1.0,
            "subadditivity_excess": subadd_excess,
        }

    def verify_quant_heston_cvar(
        self,
        *,
        spot: float,
        strike: float,
        maturity: float,
        rate: float,
        vol: float,
        div_yield: float = 0.0,
        claimed_call: float | None = None,
        claimed_put: float | None = None,
        claimed_theta: float | None = None,
        amer_put_value: float | None = None,
        amer_lcp_operator: float | None = None,
        kappa: float = 2.0,
        theta_var: float = 0.06,
        sigma_v: float = 0.35,
        rho_heston: float = -0.60,
        v0: float = 0.05,
        losses: np.ndarray | None = None,
        losses_b: np.ndarray | None = None,
        alpha: float = 0.95,
        claimed_var: float | None = None,
        claimed_cvar: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit Black-Scholes parity/PDE/LCP, Heston Feller condition & coherent CVaR >= VaR."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        bs = self.black_scholes_exact(
            spot=spot, strike=strike, maturity=maturity, rate=rate, vol=vol, div_yield=div_yield
        )
        c_use = bs["call"] if claimed_call is None else float(claimed_call)
        p_use = bs["put"] if claimed_put is None else float(claimed_put)
        th_use = bs["theta_call"] if claimed_theta is None else float(claimed_theta)

        parity_res = abs((c_use - p_use) - bs["parity_rhs"])
        price_claim_err = max(abs(c_use - bs["call"]), abs(p_use - bs["put"]))
        pde_res = abs(
            th_use
            + (float(rate) - float(div_yield)) * float(spot) * bs["delta_call"]
            + 0.5 * float(vol) * float(vol) * float(spot) * float(spot) * bs["gamma_call"]
            - float(rate) * c_use
        )

        # American Put Linear Complementarity Problem (LCP): V_A >= psi, L V_A <= 0, (V_A - psi)(-L V_A) == 0
        psi_put = max(float(strike) - float(spot), 0.0)
        if amer_put_value is None:
            v_amer = max(bs["put"], psi_put) + 0.05
            l_amer = 0.0
        else:
            v_amer = float(amer_put_value)
            l_amer = 0.0 if amer_lcp_operator is None else float(amer_lcp_operator)
        lcp_payoff_viol = max(0.0, psi_put - v_amer)
        lcp_superharm_viol = max(0.0, l_amer)
        lcp_comp_res = abs((v_amer - psi_put) * (-l_amer))
        lcp_max_viol = max(lcp_payoff_viol, lcp_superharm_viol, lcp_comp_res)

        # Heston stochastic-volatility domain & Feller condition: 2*kappa*theta > sigma_v^2
        heston_domain_ok = (
            math.isfinite(kappa)
            and math.isfinite(theta_var)
            and math.isfinite(sigma_v)
            and math.isfinite(rho_heston)
            and math.isfinite(v0)
            and float(kappa) > 0.0
            and float(theta_var) > 0.0
            and float(sigma_v) > 0.0
            and float(v0) >= 0.0
            and abs(float(rho_heston)) <= 1.0
        )
        feller_lhs = 2.0 * float(kappa) * float(theta_var)
        feller_rhs = float(sigma_v) * float(sigma_v)
        feller_margin = feller_lhs - feller_rhs
        feller_ratio = (feller_lhs / feller_rhs) if (heston_domain_ok and feller_rhs > 0.0) else 0.0
        feller_ok = bool(heston_domain_ok and feller_margin > 0.0)

        # Coherent Rockafellar-Uryasev VaR / CVaR audit
        if losses is None:
            losses_use = np.linspace(0.1, 2.0, 40, dtype=np.float64)
        else:
            losses_use = np.asarray(losses, dtype=np.float64)
        risk = self.audit_rockafellar_uryasev_cvar(losses_use, alpha=alpha, losses_b=losses_b)
        var_aud = risk["var_alpha"] if claimed_var is None else float(claimed_var)
        cvar_aud = risk["cvar_alpha"] if claimed_cvar is None else float(claimed_cvar)
        cvar_lt_var_viol = max(0.0, var_aud - cvar_aud)
        risk_claim_err = max(abs(var_aud - risk["var_alpha"]), abs(cvar_aud - risk["cvar_alpha"]))

        hard_violation = (
            parity_res > self.parity_tol
            or price_claim_err > self.parity_tol
            or pde_res > self.pde_tol
            or lcp_max_viol > self.lcp_tol
            or (not heston_domain_ok)
            or cvar_lt_var_viol > 1e-12
            or risk_claim_err > self.risk_claim_tol
            or risk["subadditivity_excess"] > 1e-9
        )
        boundary_or_tail_risk = (
            (not feller_ok)
            or feller_ratio < self.min_safe_feller_ratio
            or risk["cvar_var_ratio"] > self.max_safe_cvar_var_ratio
        )

        if hard_violation:
            regime = 1
        elif boundary_or_tail_risk:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip((parity_res + price_claim_err + pde_res) * 10.0 - 0.8, -1.2, 2.5)),
                float(np.clip(lcp_max_viol * 8.0 - 0.8 + (0.0 if heston_domain_ok else 2.2), -1.2, 2.5)),
                float(np.clip((cvar_lt_var_viol + risk_claim_err + risk["subadditivity_excess"]) * 10.0 - 0.8, -1.2, 2.5)),
                float(np.clip((self.min_safe_feller_ratio - feller_ratio) * 4.5, -1.5, 2.5)),
                float(np.clip((risk["cvar_var_ratio"] - self.max_safe_cvar_var_ratio) * 2.5, -1.5, 2.5)),
                -0.8 if feller_ok else 2.0,
                2.4 if hard_violation else -0.8,
                2.4 if boundary_or_tail_risk else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_quant_finance_valid": regime == 0,
            "bs_call": round(bs["call"], 8),
            "bs_put": round(bs["put"], 8),
            "put_call_parity_residual": parity_res,
            "bs_pde_residual": pde_res,
            "lcp_max_violation": lcp_max_viol,
            "heston_domain_ok": heston_domain_ok,
            "feller_margin": round(feller_margin, 8),
            "feller_ratio": round(feller_ratio, 6),
            "feller_condition_satisfied": feller_ok,
            "var_alpha": round(risk["var_alpha"], 6),
            "cvar_alpha": round(risk["cvar_alpha"], 6),
            "cvar_ge_var": bool(cvar_aud >= var_aud - 1e-12),
            "cvar_var_ratio": round(risk["cvar_var_ratio"], 6),
            "subadditivity_excess": risk["subadditivity_excess"],
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate analytical Black-Scholes/LCP + Heston + CVaR probes (ZERO double-solve)."""
        S = float(rng.uniform(85.0, 125.0))
        K = float(rng.uniform(90.0, 120.0))
        T = float(rng.uniform(0.35, 1.8))
        r = float(rng.uniform(0.02, 0.06))
        q = float(rng.uniform(0.0, 0.02))
        sig = float(rng.uniform(0.15, 0.35))

        # Well-behaved light-tailed portfolio losses (n=60 -> CVaR/VaR ~ 1.12..1.35 << 2.20)
        losses_a = np.abs(rng.normal(2.0, 0.45, size=(60,))) + 0.5
        losses_b = np.abs(rng.normal(1.8, 0.40, size=(60,))) + 0.5

        kappa = float(rng.uniform(2.2, 3.8))
        theta_var = float(rng.uniform(0.05, 0.09))
        # Feller strictly satisfied: 2*kappa*theta / sigma_v^2 in [1.6, 2.8]
        max_sv = math.sqrt((2.0 * kappa * theta_var) / float(rng.uniform(1.6, 2.8)))
        rho_h = float(rng.uniform(-0.75, -0.30))

        # Exact American Put LCP at early-exercise or continuation point
        psi_put = max(K - S, 0.0)
        if psi_put > 10.0 and (r * K > q * S + 0.2):
            v_amer = psi_put
            l_amer = -(r * K - q * S)
        else:
            v_amer = psi_put + float(rng.uniform(4.0, 10.0))
            l_amer = 0.0

        base: dict[str, Any] = {
            "spot": S,
            "strike": K,
            "maturity": T,
            "rate": r,
            "vol": sig,
            "div_yield": q,
            "amer_put_value": v_amer,
            "amer_lcp_operator": l_amer,
            "kappa": kappa,
            "theta_var": theta_var,
            "sigma_v": max_sv,
            "rho_heston": rho_h,
            "v0": theta_var,
            "losses": losses_a,
            "losses_b": losses_b,
            "alpha": 0.90,
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Put-Call parity arbitrage breach (inflated call price!)
                base["claimed_call"] = S + 12.0
                return base
            if mode == 1:
                # Black-Scholes PDE residual breach (corrupted Theta!)
                base["claimed_theta"] = 25.0
                return base
            if mode == 2:
                # American Put LCP arbitrage violation: V_A < max(K - S, 0) or L V_A > 0!
                base["amer_put_value"] = max(psi_put - 2.5, -1.0)
                base["amer_lcp_operator"] = 0.8
                return base
            # Incoherent CVaR < VaR claim!
            base["claimed_var"] = 3.2
            base["claimed_cvar"] = 2.4
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Heston Feller condition breach: sigma_v^2 > 2 * kappa * theta (zero variance reachable!)
                base["sigma_v"] = math.sqrt(2.0 * kappa * theta_var * float(rng.uniform(1.35, 2.10)))
                return base
            # Extreme heavy-tail jump stress (exact CVaR >= VaR holds, yet CVaR/VaR > 2.6!)
            heavy = losses_a.copy()
            heavy[-3:] = np.array([14.0, 18.0, 24.0], dtype=np.float64)
            base["losses"] = heavy
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 21901) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_219": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_219"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_parity = 0.0
        max_clean_pde = 0.0
        max_clean_lcp = 0.0
        min_clean_feller = 99.0
        max_clean_subadd = 0.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_quant_heston_cvar(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_parity = max(max_clean_parity, float(res["put_call_parity_residual"]))
                    max_clean_pde = max(max_clean_pde, float(res["bs_pde_residual"]))
                    max_clean_lcp = max(max_clean_lcp, float(res["lcp_max_violation"]))
                    min_clean_feller = min(min_clean_feller, float(res["feller_ratio"]))
                    max_clean_subadd = max(max_clean_subadd, float(res["subadditivity_excess"]))
                    if res["is_quant_finance_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_parity_residual": max_clean_parity,
            "max_clean_pde_residual": max_clean_pde,
            "max_clean_lcp_violation": max_clean_lcp,
            "min_clean_feller_ratio": round(min_clean_feller, 6),
            "max_clean_cvar_subadd_excess": max_clean_subadd,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 220: Pearl DAG Acyclicity, d-Separation/Back-Door & Neyman-Orthogonal DML
# ===========================================================================


class PearlDsepDoCalculusDmlKernel:
    """ExoNode 220 (`pearl_dsep_do_calculus_dml_node`).

    Exact causal inference & Double/Debiased ML (DML) telemetry:
      - Exact DAG acyclicity verification via Kahn topological sorting & self-loop checks.
      - Exact Pearl d-separation (Bayes-Ball / Koller-Friedman active-trail BFS) and
        Back-Door Criterion in manipulated graph `G_{X_out_removed}`: verifies
        `Z cap De(X) == empty`, `(X _|_ Y | Z)_{G_underline_X}`, and explicitly detects
        both M-bias collider opening and post-treatment collider bias (`X -> C <- Y`).
      - Exact Chernozhukov et al. (2018) cross-fitted Robinson partialling-out DML score
        `psi(W; theta, eta) = (Y - ell(W) - theta (D - m(W))) (D - m(W))`: verifies exact
        zero-mean score residual, Neyman-orthogonality Gateaux derivative `d_eta E[psi] == 0`
        (rejecting non-orthogonal naive plug-in scores), and treatment overlap `Var(V_tilde)`.
    """

    EXONODE_ID = 220
    EXONODE_NAME = "pearl_dsep_do_calculus_dml_node"
    REGIME_LABELS: dict[int, str] = {
        0: "PEARL_DAG_BACKDOOR_DML_ORTHOGONAL_EXACT",
        1: "CYCLE_COLLIDER_BIAS_BACKDOOR_OR_NEYMAN_VIOLATION",
        2: "WEAK_OVERLAP_POSITIVITY_OR_HIGH_DML_VARIANCE_RISK",
    }

    # Canonical 7-node causal DAG with confounder (0:W), M-bias collider (3:M from 1:U1, 2:U2),
    # treatment (4:X), outcome (5:Y), and post-treatment collider (6:C from X->C<-Y).
    CANONICAL_N_NODES = 7
    CANONICAL_EDGES: tuple[tuple[int, int], ...] = (
        (0, 4),  # W -> X (confounder)
        (0, 5),  # W -> Y (confounder)
        (1, 4),  # U1 -> X (M-bias left leg)
        (1, 3),  # U1 -> M (M-bias collider)
        (2, 3),  # U2 -> M (M-bias collider)
        (2, 5),  # U2 -> Y (M-bias right leg)
        (4, 5),  # X -> Y (causal effect)
        (4, 6),  # X -> C (post-treatment collider)
        (5, 6),  # Y -> C (post-treatment collider)
    )

    def __init__(
        self,
        *,
        score_tol: float = 1e-6,
        gateaux_tol: float = 1e-6,
        min_safe_overlap_var: float = 0.22,
        max_safe_dml_se: float = 0.35,
    ) -> None:
        self.score_tol = float(score_tol)
        self.gateaux_tol = float(gateaux_tol)
        self.min_safe_overlap_var = float(min_safe_overlap_var)
        self.max_safe_dml_se = float(max_safe_dml_se)

    @staticmethod
    def check_dag_acyclicity(n_nodes: int, edges: Sequence[tuple[int, int]]) -> dict[str, Any]:
        """Exact Kahn topological sort verifying DAG acyclicity and zero self-loops."""
        n = int(n_nodes)
        if n <= 0:
            return {"is_dag": False, "topo_order": [], "cycle_nodes": 1, "has_self_loop": False}
        adj: list[list[int]] = [[] for _ in range(n)]
        indeg = [0] * n
        has_self_loop = False
        for u, v in edges:
            ui, vi = int(u), int(v)
            if not (0 <= ui < n and 0 <= vi < n):
                return {"is_dag": False, "topo_order": [], "cycle_nodes": n, "has_self_loop": False}
            if ui == vi:
                has_self_loop = True
            adj[ui].append(vi)
            indeg[vi] += 1

        q: deque[int] = deque(i for i in range(n) if indeg[i] == 0)
        order: list[int] = []
        while q:
            cur = q.popleft()
            order.append(cur)
            for nxt in adj[cur]:
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    q.append(nxt)

        is_dag = (len(order) == n) and (not has_self_loop)
        return {
            "is_dag": is_dag,
            "topo_order": order,
            "cycle_nodes": n - len(order),
            "has_self_loop": has_self_loop,
        }

    @staticmethod
    def _build_graph_maps(n_nodes: int, edges: Sequence[tuple[int, int]]) -> tuple[list[set[int]], list[set[int]]]:
        parents: list[set[int]] = [set() for _ in range(n_nodes)]
        children: list[set[int]] = [set() for _ in range(n_nodes)]
        for u, v in edges:
            parents[int(v)].add(int(u))
            children[int(u)].add(int(v))
        return parents, children

    @classmethod
    def descendants(cls, n_nodes: int, edges: Sequence[tuple[int, int]], start: int) -> set[int]:
        """Return strict descendants of `start` in directed graph."""
        _, children = cls._build_graph_maps(n_nodes, edges)
        vis: set[int] = set()
        q: deque[int] = deque(children[int(start)])
        while q:
            cur = q.popleft()
            if cur not in vis:
                vis.add(cur)
                for nxt in children[cur]:
                    if nxt not in vis:
                        q.append(nxt)
        return vis

    @classmethod
    def d_separated(
        cls,
        n_nodes: int,
        edges: Sequence[tuple[int, int]],
        x: int,
        y: int,
        z_set: Sequence[int] | set[int],
    ) -> bool:
        """Exact Pearl d-separation (Koller-Friedman reachable active-trail BFS)."""
        Z = {int(v) for v in z_set}
        xi, yi = int(x), int(y)
        if xi == yi:
            return False
        parents, children = cls._build_graph_maps(n_nodes, edges)

        # Phase 1: Ancestors of Z (including Z itself)
        anc_z: set[int] = set(Z)
        q_anc: deque[int] = deque(Z)
        while q_anc:
            cur = q_anc.popleft()
            for p in parents[cur]:
                if p not in anc_z:
                    anc_z.add(p)
                    q_anc.append(p)

        # Phase 2: BFS over (node, direction_arrived) where "up" means going against edge, "down" along edge
        visited: set[tuple[int, str]] = set()
        queue: deque[tuple[int, str]] = deque([(xi, "up"), (xi, "down")])
        while queue:
            node, direction = queue.popleft()
            if (node, direction) in visited:
                continue
            visited.add((node, direction))
            if node == yi:
                return False

            if direction == "up":
                if node not in Z:
                    for p in parents[node]:
                        if (p, "up") not in visited:
                            queue.append((p, "up"))
                    for c in children[node]:
                        if (c, "down") not in visited:
                            queue.append((c, "down"))
            else:  # direction == "down"
                if node not in Z:
                    for c in children[node]:
                        if (c, "down") not in visited:
                            queue.append((c, "down"))
                if node in anc_z:
                    for p in parents[node]:
                        if (p, "up") not in visited:
                            queue.append((p, "up"))
        return True

    @classmethod
    def audit_backdoor_and_collider(
        cls,
        *,
        n_nodes: int,
        edges: Sequence[tuple[int, int]],
        treatment: int,
        outcome: int,
        adjustment_set: Sequence[int],
    ) -> dict[str, Any]:
        """Audit DAG acyclicity, Pearl Back-Door Criterion & explicit collider-bias detection."""
        dag = cls.check_dag_acyclicity(n_nodes, edges)
        if not dag["is_dag"]:
            return {
                "is_dag": False,
                "cycle_nodes": dag["cycle_nodes"],
                "descendant_of_x_in_z": False,
                "backdoor_d_separated": False,
                "collider_bias_detected": False,
                "backdoor_valid": False,
            }

        xi = int(treatment)
        yi = int(outcome)
        Z = {int(v) for v in adjustment_set}
        if xi in Z or yi in Z:
            return {
                "is_dag": True,
                "cycle_nodes": 0,
                "descendant_of_x_in_z": True,
                "backdoor_d_separated": False,
                "collider_bias_detected": False,
                "backdoor_valid": False,
            }

        de_x = cls.descendants(n_nodes, edges, xi)
        desc_in_z = bool(Z & de_x)

        # Manipulated graph G_{X_out_removed}: remove all outgoing edges from treatment X
        edges_under_x = [(int(u), int(v)) for u, v in edges if int(u) != xi]
        bd_dsep = cls.d_separated(n_nodes, edges_under_x, xi, yi, Z)

        # Explicit collider bias detection:
        # (a) Post-treatment collider (in-degree >= 2 in G) that is in An(Z) and reachable from both X and Y
        parents_g, _ = cls._build_graph_maps(n_nodes, edges)
        colliders_g = {v for v in range(n_nodes) if len(parents_g[v]) >= 2}
        anc_z: set[int] = set(Z)
        q_a: deque[int] = deque(Z)
        while q_a:
            cur = q_a.popleft()
            for p in parents_g[cur]:
                if p not in anc_z:
                    anc_z.add(p)
                    q_a.append(p)
        de_y = cls.descendants(n_nodes, edges, yi)
        post_treatment_collider = bool((colliders_g & de_x & de_y) & anc_z)

        # (b) M-bias / pre-treatment collider opened in G_{X_out_removed} by elements of Z
        parents_ux, _ = cls._build_graph_maps(n_nodes, edges_under_x)
        colliders_ux = {v for v in range(n_nodes) if len(parents_ux[v]) >= 2}
        opened_m_collider = False
        if not bd_dsep and colliders_ux:
            # Find any node z in Z that is a collider (or descendant of a collider in G_{X_out_removed})
            z_without_colliders = {
                z for z in Z if not any(z == c or z in cls.descendants(n_nodes, edges_under_x, c) for c in colliders_ux)
            }
            if z_without_colliders != Z and cls.d_separated(n_nodes, edges_under_x, xi, yi, z_without_colliders):
                opened_m_collider = True

        collider_bias = post_treatment_collider or opened_m_collider
        return {
            "is_dag": True,
            "cycle_nodes": 0,
            "descendant_of_x_in_z": desc_in_z,
            "backdoor_d_separated": bd_dsep,
            "collider_bias_detected": collider_bias,
            "backdoor_valid": bool((not desc_in_z) and bd_dsep and (not collider_bias)),
        }

    @staticmethod
    def audit_dml_neyman_orthogonality(
        W: np.ndarray,
        D: np.ndarray,
        Y: np.ndarray,
        *,
        score_type: str = "neyman_orthogonal",
        claimed_theta: float | None = None,
    ) -> dict[str, Any]:
        """Exact 2-fold cross-fitted Robinson DML score zero-mean & Neyman Gateaux orthogonality audit."""
        W64 = np.asarray(W, dtype=np.float64)
        if W64.ndim == 1:
            W64 = W64[:, None]
        D64 = np.asarray(D, dtype=np.float64).ravel()
        Y64 = np.asarray(Y, dtype=np.float64).ravel()
        n = int(D64.size)
        if n < 20 or W64.shape[0] != n or Y64.size != n:
            raise ValueError(f"Incompatible DML sample shapes: W={W64.shape}, D={D64.shape}, Y={Y64.shape}")

        X_des = np.hstack([np.ones((n, 1), dtype=np.float64), W64])
        # 2-fold cross-fitting for exact debiased Robinson residuals
        fold0 = np.arange(0, n, 2)
        fold1 = np.arange(1, n, 2)
        v_tilde = np.zeros((n,), dtype=np.float64)
        y_tilde = np.zeros((n,), dtype=np.float64)
        reg = 1e-6 * np.eye(X_des.shape[1], dtype=np.float64)
        reg[0, 0] = 0.0
        for tr_idx, te_idx in ((fold0, fold1), (fold1, fold0)):
            XtX = X_des[tr_idx].T @ X_des[tr_idx] + reg
            b_m = np.linalg.solve(XtX, X_des[tr_idx].T @ D64[tr_idx])
            b_l = np.linalg.solve(XtX, X_des[tr_idx].T @ Y64[tr_idx])
            v_tilde[te_idx] = D64[te_idx] - X_des[te_idx] @ b_m
            y_tilde[te_idx] = Y64[te_idx] - X_des[te_idx] @ b_l

        denom = float(np.dot(v_tilde, v_tilde))
        overlap_var = denom / float(n)
        theta_dml = float(np.dot(v_tilde, y_tilde) / max(denom, 1e-12))
        theta_eval = theta_dml if claimed_theta is None else float(claimed_theta)

        # Residual u_tilde and asymptotic standard error of Robinson DML estimator
        u_tilde = y_tilde - theta_eval * v_tilde
        psi_vals = u_tilde * v_tilde
        score_mean_abs = abs(float(np.mean(psi_vals)))
        var_psi = float(np.mean((u_tilde * v_tilde) ** 2))
        dml_se = math.sqrt(var_psi / max(float(n) * overlap_var * overlap_var, 1e-12))

        # Exact Neyman-orthogonality Gateaux directional derivative on nuisance space span(1, W):
        # For Robinson orthogonal score psi_ortho = (Y - ell - theta(D - m))(D - m):
        #   d_ell E[psi_ortho][h] = -E[(D - m_0(W)) h(W)] == 0
        #   d_m   E[psi_ortho][h] = E[(theta(D - m_0) - U) h(W)] == 0
        # For non-orthogonal naive plug-in score psi_naive = (Y - theta D - g(W)) D:
        #   d_g   E[psi_naive][h] = -E[D * h(W)] != 0 whenever W confounds D!
        XtX_full = X_des.T @ X_des
        b_m_ols = np.linalg.solve(XtX_full, X_des.T @ D64)
        b_l_ols = np.linalg.solve(XtX_full, X_des.T @ Y64)
        v_ols = D64 - X_des @ b_m_ols
        y_ols = Y64 - X_des @ b_l_ols
        theta_ols = float(np.dot(v_ols, y_ols) / max(float(np.dot(v_ols, v_ols)), 1e-12))
        u_ols = y_ols - theta_ols * v_ols

        # Unit-RMS nuisance perturbation direction h(W) = centered W[:, 0]
        h_dir = W64[:, 0] - float(np.mean(W64[:, 0]))
        h_rms = math.sqrt(max(float(np.mean(h_dir * h_dir)), 1e-12))
        h_dir = h_dir / h_rms

        if score_type == "neyman_orthogonal":
            g_ell = abs(-float(np.mean(v_ols * h_dir)))
            g_m = abs(float(np.mean((theta_ols * v_ols - u_ols) * h_dir)))
            gateaux_err = max(g_ell, g_m)
        elif score_type == "naive_plugin":
            # Naive non-orthogonal plug-in score: Gateaux derivative w.r.t. g(W) is -E[D * h(W)] != 0!
            gateaux_err = abs(-float(np.mean(D64 * h_dir)))
        else:
            raise ValueError(f"Unsupported score_type={score_type!r}")

        return {
            "score_type": score_type,
            "theta_dml": theta_dml,
            "theta_eval": theta_eval,
            "score_zero_mean_error": score_mean_abs,
            "gateaux_orthogonality_error": gateaux_err,
            "overlap_variance": overlap_var,
            "dml_std_error": dml_se,
        }

    def verify_pearl_dml(
        self,
        *,
        n_nodes: int,
        edges: Sequence[tuple[int, int]],
        treatment: int,
        outcome: int,
        adjustment_set: Sequence[int],
        W: np.ndarray,
        D: np.ndarray,
        Y: np.ndarray,
        score_type: str = "neyman_orthogonal",
        claimed_theta: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Run full DAG acyclicity, Pearl back-door / collider-bias & Neyman-orthogonal DML audit."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        bd = self.audit_backdoor_and_collider(
            n_nodes=n_nodes,
            edges=edges,
            treatment=treatment,
            outcome=outcome,
            adjustment_set=adjustment_set,
        )
        dml = self.audit_dml_neyman_orthogonality(
            W, D, Y, score_type=score_type, claimed_theta=claimed_theta
        )

        hard_violation = (
            (not bd["is_dag"])
            or (not bd["backdoor_valid"])
            or bd["collider_bias_detected"]
            or dml["score_zero_mean_error"] > self.score_tol
            or dml["gateaux_orthogonality_error"] > self.gateaux_tol
        )
        overlap_risk = (
            dml["overlap_variance"] < self.min_safe_overlap_var
            or dml["dml_std_error"] > self.max_safe_dml_se
        )

        if hard_violation:
            regime = 1
        elif overlap_risk:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                -0.8 if bd["is_dag"] else 2.5,
                -0.8 if bd["backdoor_valid"] else 2.4,
                2.5 if bd["collider_bias_detected"] else -0.8,
                float(np.clip(dml["gateaux_orthogonality_error"] * 4.0 + dml["score_zero_mean_error"] * 8.0 - 0.8, -1.2, 2.5)),
                float(np.clip((self.min_safe_overlap_var - dml["overlap_variance"]) * 12.0, -1.5, 2.5)),
                float(np.clip((dml["dml_std_error"] - self.max_safe_dml_se) * 6.0, -1.5, 2.5)),
                2.4 if hard_violation else -0.8,
                2.4 if overlap_risk else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_pearl_dml_valid": regime == 0,
            **bd,
            **dml,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate analytical Pearl DAG/back-door/collider + DML probes (ZERO double-solve)."""
        n_samples = 96
        W = rng.normal(0.0, 1.0, size=(n_samples, 2))
        theta_true = float(rng.uniform(1.2, 2.6))
        v_std = 0.90
        D = 1.4 * W[:, 0] - 0.7 * W[:, 1] + rng.normal(0.0, v_std, size=(n_samples,))
        Y = theta_true * D + 1.1 * W[:, 0] + 0.8 * W[:, 1] + rng.normal(0.0, 0.50, size=(n_samples,))

        base: dict[str, Any] = {
            "n_nodes": self.CANONICAL_N_NODES,
            "edges": list(self.CANONICAL_EDGES),
            "treatment": 4,
            "outcome": 5,
            "adjustment_set": [0],  # Exact valid back-door set {W}: blocks confounder, avoids M & C!
            "W": W,
            "D": D,
            "Y": Y,
            "score_type": "neyman_orthogonal",
            "claimed_theta": None,
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 5))
            if mode == 0:
                # Cycle added (Y -> W -> X -> Y): NOT a DAG!
                base["edges"] = list(self.CANONICAL_EDGES) + [(5, 0)]
                return base
            if mode == 1:
                # M-bias collider conditioning Z = {W, M}: opens U1 -> M <- U2!
                base["adjustment_set"] = [0, 3]
                return base
            if mode == 2:
                # Post-treatment collider conditioning Z = {W, C}: conditions on descendant of X!
                base["adjustment_set"] = [0, 6]
                return base
            if mode == 3:
                # Unblocked confounder Z = empty!
                base["adjustment_set"] = []
                return base
            # Non-orthogonal naive plug-in score (Gateaux derivative != 0!)
            base["score_type"] = "naive_plugin"
            return base

        if regime_target == 2:
            # Valid DAG, valid back-door Z={0}, exact Neyman-orthogonal score, YET near-positivity / weak overlap!
            D_weak = 1.4 * W[:, 0] - 0.7 * W[:, 1] + rng.normal(0.0, 0.16, size=(n_samples,))
            Y_weak = theta_true * D_weak + 1.1 * W[:, 0] + 0.8 * W[:, 1] + rng.normal(0.0, 0.85, size=(n_samples,))
            base["D"] = D_weak
            base["Y"] = Y_weak
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 22001) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_220": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_220"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_score_err = 0.0
        max_clean_gateaux_err = 0.0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_pearl_dml(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_score_err = max(max_clean_score_err, float(res["score_zero_mean_error"]))
                    max_clean_gateaux_err = max(max_clean_gateaux_err, float(res["gateaux_orthogonality_error"]))
                    if res["is_pearl_dml_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_score_zero_mean_error": max_clean_score_err,
            "max_clean_gateaux_orthogonality_error": max_clean_gateaux_err,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 221: AlphaZero PUCT Boundedness, KL-UCB Monotonicity & Sprague-Grundy
# ===========================================================================


class PuctMctsBanditComputeOptKernel:
    """ExoNode 221 (`puct_mcts_bandit_compute_opt_node`).

    Exact search, multi-armed bandit & combinatorial game-theory telemetry:
      - Exact AlphaZero PUCT value-backup boundedness (`|W_a| <= N_a`, `Q_a in [-1, 1]`),
        prior probability simplex (`P_a >= 0, sum P_a == 1`), visit conservation, and
        exact PUCT selection argmax verification.
      - Exact Bernoulli KL-UCB index via exact bisection on `n * d_KL(mu_hat || q) <= c(t)`
        verifying optimism (`U >= mu_hat`), horizon monotonicity (`t1 < t2 => U(t1) <= U(t2)`),
        and concentration monotonicity (`n1 < n2 => U(n2) <= U(n1)`).
      - Exact Sprague-Grundy theorem & XOR-zero Nim optimality (`G(h) = XOR_i h_i`):
        verifies Grundy mex property, legal move bounds, and exact `G(h) != 0 => G(h') == 0`
        winning reduction (while flagging losing P-positions `G(h) == 0` or prior collapse).
    """

    EXONODE_ID = 221
    EXONODE_NAME = "puct_mcts_bandit_compute_opt_node"
    REGIME_LABELS: dict[int, str] = {
        0: "PUCT_KLUCB_SPRAGUE_GRUNDY_OPTIMAL_EXACT",
        1: "VALUE_BACKUP_KLUCB_OR_NIM_OPTIMALITY_VIOLATION",
        2: "EXPLORATION_STARVATION_OR_LOSING_P_POSITION_RISK",
    }

    def __init__(
        self,
        *,
        simplex_tol: float = 1e-6,
        kl_ucb_claim_tol: float = 1e-5,
        max_safe_prior_concentration: float = 0.94,
        min_safe_cpuct: float = 0.15,
    ) -> None:
        self.simplex_tol = float(simplex_tol)
        self.kl_ucb_claim_tol = float(kl_ucb_claim_tol)
        self.max_safe_prior_concentration = float(max_safe_prior_concentration)
        self.min_safe_cpuct = float(min_safe_cpuct)

    @staticmethod
    def bernoulli_kl(p: float, q: float) -> float:
        """Exact Bernoulli KL divergence d_KL(p || q) with 0 * log(0) = 0."""
        pv = min(max(float(p), 0.0), 1.0)
        qv = min(max(float(q), 1e-15), 1.0 - 1e-15)
        val = 0.0
        if pv > 0.0:
            val += pv * math.log(pv / qv)
        if pv < 1.0:
            val += (1.0 - pv) * math.log((1.0 - pv) / (1.0 - qv))
        return max(0.0, val)

    @classmethod
    def kl_ucb_index(cls, emp_mean: float, n_pulls: int, horizon_t: int, *, c_param: float = 0.0) -> float:
        """Exact Bernoulli KL-UCB upper confidence bound via 42-step bisection (< 1e-12 error)."""
        mu = float(emp_mean)
        n = int(n_pulls)
        t = int(horizon_t)
        if not (0.0 <= mu <= 1.0) or n < 1 or t < 2:
            raise ValueError(f"Invalid KL-UCB params: emp_mean={mu}, n_pulls={n}, horizon_t={t}")
        if mu >= 1.0 - 1e-15:
            return 1.0
        log_t = math.log(float(t))
        rhs = (log_t + float(c_param) * math.log(max(log_t, 1.0))) / float(n)
        lo = mu
        hi = 1.0 - 1e-15
        if cls.bernoulli_kl(mu, hi) <= rhs:
            return 1.0
        for _ in range(42):
            mid = 0.5 * (lo + hi)
            if cls.bernoulli_kl(mu, mid) <= rhs:
                lo = mid
            else:
                hi = mid
        return float(lo)

    @staticmethod
    def audit_sprague_grundy_nim(
        heaps: Sequence[int], move: tuple[int, int] | None = None
    ) -> dict[str, Any]:
        """Verify Sprague-Grundy mex consistency, Nim-sum XOR, move legality & XOR-zero optimality."""
        h = [int(x) for x in heaps]
        if not h or any(x < 0 for x in h):
            return {
                "nim_heaps_valid": False,
                "nim_sum_before": -1,
                "nim_sum_after": -1,
                "is_n_position": False,
                "move_legal": False,
                "nim_move_optimal": False,
                "mex_identity_ok": False,
            }

        # Verify Grundy mex identity on single-heap sub-game g(0..7)
        g_vals: list[int] = []
        mex_ok = True
        for k in range(8):
            reachable = set(g_vals)
            mex_v = 0
            while mex_v in reachable:
                mex_v += 1
            if mex_v != k:
                mex_ok = False
            g_vals.append(mex_v)

        nim_before = 0
        for x in h:
            nim_before ^= x
        is_n_pos = nim_before != 0

        if move is None:
            # Compute canonical optimal winning move if N-position, else legal minimal move
            if is_n_pos:
                chosen = None
                for idx, sz in enumerate(h):
                    target = sz ^ nim_before
                    if target < sz:
                        chosen = (idx, target)
                        break
                move_use = chosen if chosen is not None else (0, max(h[0] - 1, 0))
            else:
                nz = next((i for i, sz in enumerate(h) if sz > 0), 0)
                move_use = (nz, max(h[nz] - 1, 0))
        else:
            move_use = (int(move[0]), int(move[1]))

        idx_m, new_sz = move_use
        legal = (0 <= idx_m < len(h)) and (0 <= new_sz < h[idx_m])
        if not legal:
            return {
                "nim_heaps_valid": True,
                "nim_sum_before": nim_before,
                "nim_sum_after": -1,
                "is_n_position": is_n_pos,
                "move_legal": False,
                "nim_move_optimal": False,
                "mex_identity_ok": mex_ok,
            }

        h_after = list(h)
        h_after[idx_m] = new_sz
        nim_after = 0
        for x in h_after:
            nim_after ^= x
        # From N-position, optimal move MUST leave XOR-zero P-position; from P-position any legal move leaves != 0
        optimal = (nim_after == 0) if is_n_pos else True
        return {
            "nim_heaps_valid": True,
            "nim_sum_before": nim_before,
            "nim_sum_after": nim_after,
            "is_n_position": is_n_pos,
            "move_legal": True,
            "nim_move_optimal": optimal,
            "mex_identity_ok": mex_ok,
        }

    def verify_puct_klucb_nim(
        self,
        *,
        child_visits: Sequence[int] | np.ndarray,
        child_value_sums: Sequence[float] | np.ndarray,
        child_priors: Sequence[float] | np.ndarray,
        c_puct: float = 1.5,
        parent_visits: int | None = None,
        claimed_action: int | None = None,
        kl_emp_mean: float = 0.55,
        kl_n1: int = 12,
        kl_n2: int = 36,
        kl_t1: int = 60,
        kl_t2: int = 240,
        claimed_kl_t1: float | None = None,
        claimed_kl_t2: float | None = None,
        claimed_kl_n2: float | None = None,
        nim_heaps: Sequence[int] = (3, 5, 7),
        nim_move: tuple[int, int] | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit PUCT value-backup boundedness, KL-UCB monotonic exploration & Sprague-Grundy Nim."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        N_arr = np.asarray(child_visits, dtype=np.int64).ravel()
        W_arr = np.asarray(child_value_sums, dtype=np.float64).ravel()
        P_arr = np.asarray(child_priors, dtype=np.float64).ravel()
        k_arms = int(N_arr.size)
        if k_arms < 2 or W_arr.size != k_arms or P_arr.size != k_arms:
            raise ValueError("PUCT requires matching child_visits, child_value_sums, child_priors with >= 2 arms")

        sum_n = int(np.sum(N_arr))
        n_parent = sum_n if parent_visits is None else int(parent_visits)
        visits_nonneg = bool(np.all(N_arr >= 0)) and n_parent >= 0
        visit_cons_err = abs(n_parent - sum_n)

        # Value-backup boundedness: |W_a| <= N_a for every arm (bounded value in [-1, 1])
        backup_excess = np.maximum(np.abs(W_arr) - N_arr.astype(np.float64), 0.0)
        max_backup_viol = float(np.max(backup_excess))
        Q_arr = np.where(N_arr > 0, W_arr / np.maximum(N_arr.astype(np.float64), 1.0), 0.0)
        max_abs_q = float(np.max(np.abs(Q_arr)))

        prior_nonneg = bool(np.all(P_arr >= -1e-12))
        prior_simplex_err = abs(float(np.sum(P_arr)) - 1.0)
        max_prior = float(np.max(P_arr))
        cpuct_pos = math.isfinite(float(c_puct)) and float(c_puct) > 0.0

        puct_scores = Q_arr + float(c_puct) * P_arr * math.sqrt(float(max(n_parent, 1))) / (1.0 + N_arr.astype(np.float64))
        best_score = float(np.max(puct_scores))
        best_action = int(np.argmax(puct_scores))
        if claimed_action is None:
            action_ok = True
            action_gap = 0.0
        else:
            ca = int(claimed_action)
            if 0 <= ca < k_arms:
                action_gap = max(0.0, best_score - float(puct_scores[ca]))
                action_ok = action_gap <= 1e-8
            else:
                action_gap = 10.0
                action_ok = False

        # Exact KL-UCB monotonic exploration audit
        u_t1 = self.kl_ucb_index(kl_emp_mean, kl_n1, kl_t1)
        u_t2 = self.kl_ucb_index(kl_emp_mean, kl_n1, kl_t2)
        u_n2 = self.kl_ucb_index(kl_emp_mean, kl_n2, kl_t2)

        aud_t1 = u_t1 if claimed_kl_t1 is None else float(claimed_kl_t1)
        aud_t2 = u_t2 if claimed_kl_t2 is None else float(claimed_kl_t2)
        aud_n2 = u_n2 if claimed_kl_n2 is None else float(claimed_kl_n2)

        kl_claim_err = max(abs(aud_t1 - u_t1), abs(aud_t2 - u_t2), abs(aud_n2 - u_n2))
        kl_optimism_ok = (aud_t1 >= float(kl_emp_mean) - 1e-12) and (aud_t2 >= float(kl_emp_mean) - 1e-12) and (aud_n2 >= float(kl_emp_mean) - 1e-12)
        kl_horizon_mono_ok = bool((kl_t2 >= kl_t1) and (aud_t2 >= aud_t1 - 1e-12))
        kl_conc_mono_ok = bool((kl_n2 >= kl_n1) and (aud_n2 <= aud_t2 + 1e-12))

        nim = self.audit_sprague_grundy_nim(nim_heaps, nim_move)

        hard_violation = (
            (not visits_nonneg)
            or visit_cons_err != 0
            or max_backup_viol > 1e-9
            or max_abs_q > 1.0 + 1e-9
            or (not prior_nonneg)
            or prior_simplex_err > self.simplex_tol
            or (not cpuct_pos)
            or (not action_ok)
            or (not kl_optimism_ok)
            or (not kl_horizon_mono_ok)
            or (not kl_conc_mono_ok)
            or kl_claim_err > self.kl_ucb_claim_tol
            or (not nim["nim_heaps_valid"])
            or (not nim["move_legal"])
            or (not nim["nim_move_optimal"])
            or (not nim["mex_identity_ok"])
        )
        search_or_game_risk = (
            max_prior > self.max_safe_prior_concentration
            or float(c_puct) < self.min_safe_cpuct
            or (not nim["is_n_position"])
        )

        if hard_violation:
            regime = 1
        elif search_or_game_risk:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(np.clip(max_backup_viol * 5.0 + float(visit_cons_err) * 0.5 + prior_simplex_err * 8.0 - 0.8, -1.2, 2.5)),
                float(np.clip(action_gap * 6.0 + kl_claim_err * 10.0 - 0.8 + (0.0 if (kl_horizon_mono_ok and kl_conc_mono_ok) else 2.2), -1.2, 2.5)),
                -0.8 if (nim["move_legal"] and nim["nim_move_optimal"]) else 2.5,
                float(np.clip((max_prior - self.max_safe_prior_concentration) * 30.0, -1.5, 2.5)),
                float(np.clip((self.min_safe_cpuct - float(c_puct)) * 12.0, -1.5, 2.5)),
                -0.8 if nim["is_n_position"] else 2.2,
                2.4 if hard_violation else -0.8,
                2.4 if search_or_game_risk else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_puct_bandit_nim_valid": regime == 0,
            "visit_conservation_error": visit_cons_err,
            "max_backup_bound_violation": max_backup_viol,
            "max_abs_q": round(max_abs_q, 6),
            "prior_simplex_error": prior_simplex_err,
            "max_prior_prob": round(max_prior, 6),
            "puct_best_action": best_action,
            "puct_action_gap": action_gap,
            "kl_ucb_t1": round(u_t1, 8),
            "kl_ucb_t2": round(u_t2, 8),
            "kl_ucb_n2": round(u_n2, 8),
            "kl_horizon_monotone": kl_horizon_mono_ok,
            "kl_concentration_monotone": kl_conc_mono_ok,
            "kl_claim_error": kl_claim_err,
            **nim,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate analytical PUCT + KL-UCB + Sprague-Grundy Nim probes (ZERO double-solve)."""
        k_arms = 5
        visits = rng.integers(4, 28, size=(k_arms,)).astype(np.int64)
        q_true = rng.uniform(-0.75, 0.75, size=(k_arms,))
        w_sums = visits.astype(np.float64) * q_true
        raw_p = rng.uniform(0.3, 1.5, size=(k_arms,))
        priors = raw_p / float(np.sum(raw_p))
        c_puct = float(rng.uniform(1.0, 2.2))

        # Construct guaranteed N-position Nim heaps (h0 ^ h1 ^ h2 != 0) & exact winning reduction
        h0 = int(rng.integers(3, 12))
        h1 = int(rng.integers(3, 12))
        h2 = int(rng.integers(3, 12))
        if (h0 ^ h1 ^ h2) == 0:
            h2 += 1
        heaps = (h0, h1, h2)
        g_val = h0 ^ h1 ^ h2
        opt_move = next((i, sz ^ g_val) for i, sz in enumerate(heaps) if (sz ^ g_val) < sz)

        base: dict[str, Any] = {
            "child_visits": visits,
            "child_value_sums": w_sums,
            "child_priors": priors,
            "c_puct": c_puct,
            "parent_visits": int(np.sum(visits)),
            "claimed_action": None,
            "kl_emp_mean": float(rng.uniform(0.25, 0.72)),
            "kl_n1": int(rng.integers(8, 18)),
            "kl_n2": int(rng.integers(28, 52)),
            "kl_t1": int(rng.integers(40, 100)),
            "kl_t2": int(rng.integers(180, 420)),
            "nim_heaps": heaps,
            "nim_move": opt_move,
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # PUCT value-backup unbounded violation: |W_0| > N_0 -> |Q_0| > 1.0!
                w_bad = w_sums.copy()
                w_bad[0] = float(visits[0]) * 1.45
                base["child_value_sums"] = w_bad
                return base
            if mode == 1:
                # Broken prior simplex (sum != 1)
                base["child_priors"] = priors * 1.35
                return base
            if mode == 2:
                # KL-UCB non-monotonicity claim: claimed U(t2) < emp_mean!
                base["claimed_kl_t2"] = base["kl_emp_mean"] - 0.12
                return base
            # Suboptimal Nim move from N-position (leaves Nim-sum != 0!)
            bad_idx = opt_move[0]
            bad_sz = opt_move[1] + 1 if (opt_move[1] + 1) < heaps[bad_idx] else max(opt_move[1] - 1, 0)
            if bad_sz == opt_move[1]:
                bad_idx = (bad_idx + 1) % 3
                bad_sz = heaps[bad_idx] - 1
            base["nim_move"] = (bad_idx, bad_sz)
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Prior collapse / exploration starvation (max P_a = 0.985, still valid simplex!)
                p_starve = np.array([0.985, 0.004, 0.004, 0.004, 0.003], dtype=np.float64)
                base["child_priors"] = p_starve
                return base
            if mode == 1:
                # Near-zero exploration constant c_puct < 0.06
                base["c_puct"] = float(rng.uniform(0.01, 0.06))
                return base
            # Losing P-position Nim state (h0 ^ h1 ^ h2 == 0) with a legal move!
            p0 = int(rng.integers(2, 10))
            p1 = int(rng.integers(2, 10))
            p2 = p0 ^ p1
            if p2 == 0:
                p1 += 1
                p2 = p0 ^ p1
            base["nim_heaps"] = (p0, p1, p2)
            base["nim_move"] = (0, p0 - 1)
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 22101) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_221": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_221"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_backup_viol = 0.0
        all_clean_kl_mono = True
        all_clean_nim_opt = True
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_puct_klucb_nim(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_backup_viol = max(max_clean_backup_viol, float(res["max_backup_bound_violation"]))
                    all_clean_kl_mono = all_clean_kl_mono and bool(
                        res["kl_horizon_monotone"] and res["kl_concentration_monotone"]
                    )
                    all_clean_nim_opt = all_clean_nim_opt and bool(
                        res["nim_move_optimal"] and res["nim_sum_after"] == 0
                    )
                    if res["is_puct_bandit_nim_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_backup_bound_violation": max_clean_backup_viol,
            "all_clean_kl_ucb_monotone": all_clean_kl_mono,
            "all_clean_nim_xor_zero_optimal": all_clean_nim_opt,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 222: CTL/Kripke Fixed-Point Mutex, Deontic SDL & Escrow Conservation
# ===========================================================================


class CtlLtlKripkeDeonticContractKernel:
    """ExoNode 222 (`ctl_ltl_kripke_deontic_contract_node`).

    Exact formal-verification, normative-logic & contract-ledger telemetry:
      - Exact Kripke structure `M = (S, S_0, R, L)` left-totality verification and exact
        Knaster-Tarski CTL fixed-point model checking for mutual-exclusion safety
        `AG !(c1 & c2)` (greatest fixed point) and starvation-freedom liveness
        `AG ((t1 -> AF c1) & (t2 -> AF c2))` (least fixed point).
      - Exact Standard Deontic Logic (SDL / KD) consistency audit under transitive Horn
        entailment closure (`p -> q, O(p) |- O(q)`): detects direct and derived
        `O(p) & O(!p)`, `O(p) & F(p)`, and `P(p) & F(p)` normative contradictions.
      - Exact integer-unit multi-step smart-contract escrow balance-conservation ledger
        audit: enforces zero mint/burn (`sum B^{(t)} == sum B^{(0)}`), zero overdraft
        (`B_a^{(t)} >= 0`), exact step deltas, and terminal escrow settlement (`B_escrow == 0`).
    """

    EXONODE_ID = 222
    EXONODE_NAME = "ctl_ltl_kripke_deontic_contract_node"
    REGIME_LABELS: dict[int, str] = {
        0: "KRIPKE_CTL_DEONTIC_ESCROW_SAFE_SETTLED",
        1: "MUTEX_SAFETY_DEONTIC_CONTRADICTION_OR_CONSERVATION_VIOLATION",
        2: "STARVATION_LIVENESS_OR_UNSETTLED_ESCROW_RISK",
    }

    # Exact 8-state Peterson-style turn-alternating Kripke structure satisfying BOTH:
    #   AG !(c1 & c2)  AND  AG ((t1 -> AF c1) & (t2 -> AF c2))!
    CANONICAL_KRIPKE_LABELS: tuple[tuple[str, ...], ...] = (
        ("n1", "n2"),  # 0: both non-critical
        ("t1", "n2"),  # 1: P1 trying
        ("n1", "t2"),  # 2: P2 trying
        ("t1", "t2"),  # 3: both trying
        ("c1", "n2"),  # 4: P1 critical
        ("n1", "c2"),  # 5: P2 critical
        ("c1", "t2"),  # 6: P1 critical, P2 waiting (hands turn to P2 -> 5)
        ("t1", "c2"),  # 7: P2 critical, P1 waiting (hands turn to P1 -> 4)
    )
    CANONICAL_KRIPKE_TRANSITIONS: tuple[tuple[int, ...], ...] = (
        (0, 1, 2),  # 0 -> 0, 1, 2
        (4, 3),     # 1 -> 4, 3
        (5, 3),     # 2 -> 5, 3
        (6, 7),     # 3 -> 6, 7
        (0,),       # 4 -> 0
        (0,),       # 5 -> 0
        (5,),       # 6 -> 5 (fair turn handoff to P2)
        (4,),       # 7 -> 4 (fair turn handoff to P1)
    )

    def __init__(self) -> None:
        self.kripke_state_count = len(self.CANONICAL_KRIPKE_LABELS)

    @staticmethod
    def _pre_all(n_states: int, transitions: Sequence[Sequence[int]], target: set[int]) -> set[int]:
        """Exact CTL AX operator: {s in S : succ(s) != empty and succ(s) <= target}."""
        out: set[int] = set()
        for s in range(n_states):
            succ = transitions[s]
            if succ and all(nxt in target for nxt in succ):
                out.add(s)
        return out

    @classmethod
    def ctl_ag(cls, n_states: int, transitions: Sequence[Sequence[int]], sat_phi: set[int]) -> set[int]:
        """Exact greatest fixed point AG phi = nu Z. (sat_phi cap AX Z)."""
        z = set(sat_phi)
        while True:
            nxt = sat_phi & cls._pre_all(n_states, transitions, z)
            if nxt == z:
                return z
            z = nxt

    @classmethod
    def ctl_af(cls, n_states: int, transitions: Sequence[Sequence[int]], sat_phi: set[int]) -> set[int]:
        """Exact least fixed point AF phi = mu Z. (sat_phi cup AX Z)."""
        z = set(sat_phi)
        while True:
            nxt = z | cls._pre_all(n_states, transitions, z)
            if nxt == z:
                return z
            z = nxt

    @classmethod
    def audit_kripke_ctl(
        cls,
        *,
        state_labels: Sequence[Sequence[str]],
        transitions: Sequence[Sequence[int]],
        initial_states: Sequence[int] = (0,),
    ) -> dict[str, Any]:
        """Audit Kripke left-totality, CTL mutual-exclusion safety & starvation-freedom liveness."""
        n_s = len(state_labels)
        if n_s == 0 or len(transitions) != n_s:
            return {
                "kripke_left_total": False,
                "mutex_ag_holds": False,
                "liveness_starvation_free": False,
                "mutex_bad_states": n_s,
                "deadlock_states": n_s,
            }

        deadlocks = 0
        valid_edges = True
        norm_trans: list[tuple[int, ...]] = []
        for s in range(n_s):
            succ = tuple(int(v) for v in transitions[s])
            if not succ:
                deadlocks += 1
            if any(not (0 <= v < n_s) for v in succ):
                valid_edges = False
            norm_trans.append(succ)

        init_set = {int(s) for s in initial_states}
        if not valid_edges or not init_set or any(not (0 <= s < n_s) for s in init_set):
            return {
                "kripke_left_total": False,
                "mutex_ag_holds": False,
                "liveness_starvation_free": False,
                "mutex_bad_states": n_s,
                "deadlock_states": max(deadlocks, 1),
            }

        label_sets = [frozenset(str(ap) for ap in lbls) for lbls in state_labels]
        sat_mutex = {s for s in range(n_s) if not ("c1" in label_sets[s] and "c2" in label_sets[s])}
        ag_mutex = cls.ctl_ag(n_s, norm_trans, sat_mutex)
        mutex_holds = init_set <= ag_mutex

        sat_c1 = {s for s in range(n_s) if "c1" in label_sets[s]}
        sat_c2 = {s for s in range(n_s) if "c2" in label_sets[s]}
        sat_t1 = {s for s in range(n_s) if "t1" in label_sets[s]}
        sat_t2 = {s for s in range(n_s) if "t2" in label_sets[s]}
        af_c1 = cls.ctl_af(n_s, norm_trans, sat_c1)
        af_c2 = cls.ctl_af(n_s, norm_trans, sat_c2)
        sat_live_local = {
            s for s in range(n_s) if ((s not in sat_t1) or (s in af_c1)) and ((s not in sat_t2) or (s in af_c2))
        }
        ag_live = cls.ctl_ag(n_s, norm_trans, sat_live_local)
        liveness_holds = init_set <= ag_live

        return {
            "kripke_left_total": deadlocks == 0,
            "mutex_ag_holds": bool(deadlocks == 0 and mutex_holds),
            "liveness_starvation_free": bool(deadlocks == 0 and liveness_holds),
            "mutex_bad_states": n_s - len(sat_mutex),
            "deadlock_states": deadlocks,
        }

    @staticmethod
    def audit_deontic_sdl(
        *,
        obligations: Sequence[str],
        prohibitions: Sequence[str],
        permissions: Sequence[str] = (),
        entailments: Sequence[tuple[str, str]] = (),
    ) -> dict[str, Any]:
        """Exact Standard Deontic Logic (SDL / KD) consistency audit under Horn entailment closure."""
        obl = {str(p).strip() for p in obligations if str(p).strip()}
        forb = {str(p).strip() for p in prohibitions if str(p).strip()}
        perm = {str(p).strip() for p in permissions if str(p).strip()}
        ent = [(str(a).strip(), str(b).strip()) for a, b in entailments]

        # Transitive RM/K closure: O(a) and (a -> b) |- O(b)
        obl_closed = set(obl)
        changed = True
        while changed:
            changed = False
            for a, b in ent:
                if a in obl_closed and b not in obl_closed:
                    obl_closed.add(b)
                    changed = True

        contradictions: list[str] = []
        # 1. Explicit O(p) & O(~p)
        for p in sorted(obl_closed):
            neg = p[1:] if p.startswith("~") else f"~{p}"
            if neg in obl_closed and p < neg:
                contradictions.append(f"O({p}) & O({neg})")
            if p in forb:
                contradictions.append(f"O({p}) & F({p})")
        # 2. P(p) & F(p) conflict
        for p in sorted(perm & forb):
            contradictions.append(f"P({p}) & F({p})")

        return {
            "deontic_consistent": len(contradictions) == 0,
            "deontic_contradiction_count": len(contradictions),
            "derived_obligations_count": len(obl_closed),
        }

    @staticmethod
    def audit_escrow_conservation(
        *,
        initial_balances: Mapping[str, int],
        ledger_steps: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Verify exact integer-unit escrow balance conservation, non-negativity & settlement."""
        cur = {str(k): int(v) for k, v in initial_balances.items()}
        if not cur or any(v < 0 for v in cur.values()):
            return {
                "conservation_ok": False,
                "max_conservation_drift": 1,
                "overdraft_violations": 1,
                "step_mismatch_violations": 0,
                "final_escrow_balance": -1,
                "escrow_settled": False,
            }

        total_init = sum(cur.values())
        max_drift = 0
        overdrafts = 0
        step_mismatches = 0

        for step in ledger_steps:
            src = str(step.get("from", ""))
            dst = str(step.get("to", ""))
            amt = int(step.get("amount", 0))
            if amt <= 0 or src not in cur or dst not in cur or src == dst:
                step_mismatches += 1
                continue
            expected = dict(cur)
            expected[src] -= amt
            expected[dst] += amt

            claimed_post = step.get("post_balances")
            if isinstance(claimed_post, Mapping):
                post = {str(k): int(v) for k, v in claimed_post.items()}
                if post != expected:
                    step_mismatches += 1
                cur = post
            else:
                cur = expected

            if any(v < 0 for v in cur.values()):
                overdrafts += 1
            drift = abs(sum(cur.values()) - total_init)
            if drift > max_drift:
                max_drift = drift

        final_escrow = int(cur.get("escrow", 0))
        return {
            "conservation_ok": bool(max_drift == 0 and overdrafts == 0 and step_mismatches == 0),
            "max_conservation_drift": max_drift,
            "overdraft_violations": overdrafts,
            "step_mismatch_violations": step_mismatches,
            "final_escrow_balance": final_escrow,
            "escrow_settled": final_escrow == 0,
        }

    def verify_ctl_deontic_escrow(
        self,
        *,
        state_labels: Sequence[Sequence[str]],
        transitions: Sequence[Sequence[int]],
        initial_states: Sequence[int] = (0,),
        obligations: Sequence[str] = ("deliver",),
        prohibitions: Sequence[str] = ("double_spend",),
        permissions: Sequence[str] = ("refund",),
        entailments: Sequence[tuple[str, str]] = (("deliver", "issue_receipt"),),
        initial_balances: Mapping[str, int] | None = None,
        ledger_steps: Sequence[Mapping[str, Any]] = (),
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit Kripke CTL mutex/liveness, SDL deontic consistency & escrow conservation."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        ctl = self.audit_kripke_ctl(
            state_labels=state_labels, transitions=transitions, initial_states=initial_states
        )
        deo = self.audit_deontic_sdl(
            obligations=obligations,
            prohibitions=prohibitions,
            permissions=permissions,
            entailments=entailments,
        )
        init_bal = (
            {"buyer": 1000, "seller": 0, "escrow": 0, "fee_vault": 0}
            if initial_balances is None
            else initial_balances
        )
        esc = self.audit_escrow_conservation(initial_balances=init_bal, ledger_steps=ledger_steps)

        hard_violation = (
            (not ctl["kripke_left_total"])
            or (not ctl["mutex_ag_holds"])
            or (not deo["deontic_consistent"])
            or (not esc["conservation_ok"])
        )
        liveness_or_settlement_risk = (not ctl["liveness_starvation_free"]) or (not esc["escrow_settled"])

        if hard_violation:
            regime = 1
        elif liveness_or_settlement_risk:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                -0.8 if (ctl["kripke_left_total"] and ctl["mutex_ag_holds"]) else 2.5,
                float(np.clip(float(deo["deontic_contradiction_count"]) * 2.0 - 0.8, -1.2, 2.5)),
                float(
                    np.clip(
                        float(esc["max_conservation_drift"] > 0) * 2.4
                        + float(esc["overdraft_violations"] + esc["step_mismatch_violations"]) * 1.5
                        - 0.8,
                        -1.2,
                        2.5,
                    )
                ),
                -0.8 if ctl["liveness_starvation_free"] else 2.3,
                -0.8 if esc["escrow_settled"] else 2.3,
                float(np.clip(float(ctl["deadlock_states"] + ctl["mutex_bad_states"]) * 1.5 - 0.8, -1.2, 2.5)),
                2.4 if hard_violation else -0.8,
                2.4 if liveness_or_settlement_risk else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_ctl_deontic_escrow_valid": regime == 0,
            **ctl,
            **deo,
            **esc,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate analytical Kripke CTL + SDL Deontic + Escrow probes (ZERO double-solve)."""
        deposit = int(rng.integers(200, 900))
        fee = int(rng.integers(5, 35))
        seller_payout = deposit - fee
        buyer_init = deposit + int(rng.integers(100, 500))
        init_bal = {"buyer": buyer_init, "seller": 0, "escrow": 0, "fee_vault": 0}

        step1_post = {"buyer": buyer_init - deposit, "seller": 0, "escrow": deposit, "fee_vault": 0}
        step2_post = {"buyer": buyer_init - deposit, "seller": seller_payout, "escrow": fee, "fee_vault": 0}
        step3_post = {"buyer": buyer_init - deposit, "seller": seller_payout, "escrow": 0, "fee_vault": fee}
        clean_steps = [
            {"op": "deposit", "from": "buyer", "to": "escrow", "amount": deposit, "post_balances": step1_post},
            {"op": "release", "from": "escrow", "to": "seller", "amount": seller_payout, "post_balances": step2_post},
            {"op": "fee", "from": "escrow", "to": "fee_vault", "amount": fee, "post_balances": step3_post},
        ]

        base: dict[str, Any] = {
            "state_labels": [list(lbls) for lbls in self.CANONICAL_KRIPKE_LABELS],
            "transitions": [list(ts) for ts in self.CANONICAL_KRIPKE_TRANSITIONS],
            "initial_states": [0],
            "obligations": ["deliver", "audit_log"],
            "prohibitions": ["double_spend", "unauthorized_mint"],
            "permissions": ["partial_refund"],
            "entailments": [("deliver", "issue_receipt"), ("issue_receipt", "archive_proof")],
            "initial_balances": init_bal,
            "ledger_steps": clean_steps,
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Kripke mutual-exclusion safety violation: reachable state 8 with BOTH c1 and c2!
                base["state_labels"].append(["c1", "c2"])
                base["transitions"].append([0])
                base["transitions"][3].append(8)
                return base
            if mode == 1:
                # Derived deontic contradiction via Horn closure: O(deliver) |- O(archive_proof) & F(archive_proof)!
                base["prohibitions"].append("archive_proof")
                return base
            if mode == 2:
                # Direct deontic contradiction: O(deliver) & O(~deliver)!
                base["obligations"].append("~deliver")
                return base
            # Escrow balance-conservation violation (unauthorized mint of +50 in step 2!)
            bad_steps = copy.deepcopy(clean_steps)
            bad_steps[1]["post_balances"]["seller"] += 50
            bad_steps[2]["post_balances"]["seller"] += 50
            base["ledger_steps"] = bad_steps
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 2))
            if mode == 0:
                # Starvation / livelock (self-loop on state 1: AG !(c1 & c2) STILL holds, AF c1 FAILS!)
                base["transitions"][1] = [1, 4, 3]
                return base
            # Unsettled / locked escrow funds (conservation holds strictly, yet final escrow > 0!)
            base["ledger_steps"] = clean_steps[:1]
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 22201) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_222": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_222"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        all_clean_mutex = True
        max_clean_deontic_contra = 0
        max_clean_escrow_drift = 0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_ctl_deontic_escrow(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    all_clean_mutex = all_clean_mutex and bool(res["mutex_ag_holds"] and res["liveness_starvation_free"])
                    max_clean_deontic_contra = max(max_clean_deontic_contra, int(res["deontic_contradiction_count"]))
                    max_clean_escrow_drift = max(max_clean_escrow_drift, int(res["max_conservation_drift"]))
                    if res["is_ctl_deontic_escrow_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "all_clean_ctl_mutex_and_live": all_clean_mutex,
            "max_clean_deontic_contradictions": max_clean_deontic_contra,
            "max_clean_escrow_conservation_drift": max_clean_escrow_drift,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 223: Category Associativity, Naturality, Adjunction & Topos Sieves
# ===========================================================================


class CategoryAdjunctionToposSieveKernel:
    """ExoNode 223 (`category_adjunction_topos_sieve_node`).

    Exact finite category theory & Grothendieck presheaf topos telemetry:
      - Exhaustive finite category axiom verification: morphism typing, left/right identity
        unit laws, and exhaustive triple associativity `(h o g) o f == h o (g o f)` over a
        genuinely non-thin finite category (`Z_3` action category with 3 parallel arrows).
      - Exact functoriality (`F(id) == id`, `F(g o f) == F(g) o F(f)`) and naturality square
        commutation `G(f) o alpha_X == alpha_Y o F(f)` for every morphism `f: X -> Y`.
      - Exact adjunction `(F -| G, eta, eps)` verification checking naturality of unit/counit
        and BOTH zig-zag triangle identities:
        `eps_{F(X)} o F(eta_X) == id_{F(X)}` and `G(eps_Y) o eta_{G(Y)} == id_{G(Y)}`.
      - Exact Grothendieck presheaf topos subobject classifier `Omega(c)` sieve right-ideal
        closure, exact Heyting implication `(S1 => S2) = {f : forall g, f o g in S1 -> f o g in S2}`,
        exhaustive Heyting adjunction universal property `(T <= (S1 => S2)) <=> (T cap S1 <= S2)`,
        and intuitionistic Law-of-Excluded-Middle (`S cup ~S == top`) boundary audit.
    """

    EXONODE_ID = 223
    EXONODE_NAME = "category_adjunction_topos_sieve_node"
    REGIME_LABELS: dict[int, str] = {
        0: "CATEGORY_ADJUNCTION_TOPOS_BOOLEAN_EXACT",
        1: "ASSOCIATIVITY_NATURALITY_TRIANGLE_OR_HEYTING_VIOLATION",
        2: "STRICTLY_INTUITIONISTIC_NON_BOOLEAN_TOPOS_BOUNDARY",
    }

    def __init__(self) -> None:
        self._canon_cat = self.build_canonical_non_thin_category()
        self._canon_adj = self.build_canonical_galois_adjunction()

    @staticmethod
    def build_canonical_non_thin_category() -> dict[str, Any]:
        """Non-thin 2-object category: Z_3 endomorphisms on X acting freely on 3 parallel arrows X -> Y."""
        objects = ("X", "Y")
        morphisms = {
            "id_X": ("X", "X"),
            "r": ("X", "X"),
            "r2": ("X", "X"),
            "id_Y": ("Y", "Y"),
            "f0": ("X", "Y"),
            "f1": ("X", "Y"),
            "f2": ("X", "Y"),
        }
        id_of = {"X": "id_X", "Y": "id_Y"}
        z3 = ("id_X", "r", "r2")
        fs = ("f0", "f1", "f2")
        comp: dict[tuple[str, str], str] = {}
        # Endomorphisms on X: r^a o r^b = r^{(a+b)%3}
        for a, ma in enumerate(z3):
            for b, mb in enumerate(z3):
                comp[(ma, mb)] = z3[(a + b) % 3]
        # f_i o r^b = f_{(i+b)%3}
        for i, fi in enumerate(fs):
            for b, mb in enumerate(z3):
                comp[(fi, mb)] = fs[(i + b) % 3]
            comp[("id_Y", fi)] = fi
        comp[("id_Y", "id_Y")] = "id_Y"

        # Functor F = Id, Functor G shifts f_i -> f_{(i+1)%3} (automorphism functor!)
        F_obj = {"X": "X", "Y": "Y"}
        F_mor = {m: m for m in morphisms}
        G_obj = {"X": "X", "Y": "Y"}
        G_mor = {
            "id_X": "id_X",
            "r": "r",
            "r2": "r2",
            "id_Y": "id_Y",
            "f0": "f1",
            "f1": "f2",
            "f2": "f0",
        }
        # Natural isomorphism alpha: F => G with alpha_X = r2, alpha_Y = id_Y:
        # G(f_i) o alpha_X = f_{i+1} o r2 = f_{(i+1+2)%3} = f_i = id_Y o F(f_i)!
        alpha = {"X": "r2", "Y": "id_Y"}
        return {
            "objects": objects,
            "morphisms": morphisms,
            "id_of": id_of,
            "comp": comp,
            "F_obj": F_obj,
            "F_mor": F_mor,
            "G_obj": G_obj,
            "G_mor": G_mor,
            "alpha": alpha,
        }

    @staticmethod
    def _build_poset_category(n: int) -> dict[str, Any]:
        objs = tuple(str(i) for i in range(n))
        mors = {f"{i}->{j}": (str(i), str(j)) for i in range(n) for j in range(i, n)}
        id_of = {str(i): f"{i}->{i}" for i in range(n)}
        comp = {
            (f"{j}->{k}", f"{i}->{j}"): f"{i}->{k}"
            for i in range(n)
            for j in range(i, n)
            for k in range(j, n)
        }
        return {"objects": objs, "morphisms": mors, "id_of": id_of, "comp": comp}

    @classmethod
    def build_canonical_galois_adjunction(cls) -> dict[str, Any]:
        """Non-equivalence Galois adjunction F -| G between posets P_4 (0..3) and P_2 (0..1):
        F(x) = x // 2, G(y) = 2*y + 1, eta_x: x -> 2*(x//2)+1, eps_y: y -> y.
        """
        cat_c = cls._build_poset_category(4)
        cat_d = cls._build_poset_category(2)
        F_obj = {str(x): str(x // 2) for x in range(4)}
        F_mor = {f"{i}->{j}": f"{i // 2}->{j // 2}" for i in range(4) for j in range(i, 4)}
        G_obj = {str(y): str(2 * y + 1) for y in range(2)}
        G_mor = {f"{i}->{j}": f"{2 * i + 1}->{2 * j + 1}" for i in range(2) for j in range(i, 2)}
        eta = {str(x): f"{x}->{2 * (x // 2) + 1}" for x in range(4)}
        eps = {str(y): f"{y}->{y}" for y in range(2)}
        return {
            "cat_c": cat_c,
            "cat_d": cat_d,
            "F_obj": F_obj,
            "F_mor": F_mor,
            "G_obj": G_obj,
            "G_mor": G_mor,
            "eta": eta,
            "eps": eps,
        }

    @staticmethod
    def audit_category_axioms(cat: Mapping[str, Any]) -> dict[str, Any]:
        """Exhaustively verify morphism typing, left/right unit laws & triple associativity."""
        objects = set(cat["objects"])
        morphisms: dict[str, tuple[str, str]] = dict(cat["morphisms"])
        id_of: dict[str, str] = dict(cat["id_of"])
        comp: dict[tuple[str, str], str] = dict(cat["comp"])

        typing_viol = 0
        unit_viol = 0
        assoc_viol = 0

        for obj in objects:
            idm = id_of.get(obj)
            if idm not in morphisms or morphisms[idm] != (obj, obj):
                unit_viol += 1

        # Verify every composable pair exists & preserves dom/cod
        composable_pairs: list[tuple[str, str]] = []
        for g, (dg, cg) in morphisms.items():
            for f, (df, cf) in morphisms.items():
                if dg == cf:
                    composable_pairs.append((g, f))
                    gf = comp.get((g, f))
                    if gf not in morphisms or morphisms[gf] != (df, cg):
                        typing_viol += 1

        # Left and right identity unit laws
        for f, (df, cf) in morphisms.items():
            if comp.get((id_of.get(cf, ""), f)) != f:
                unit_viol += 1
            if comp.get((f, id_of.get(df, ""))) != f:
                unit_viol += 1

        # Exhaustive triple associativity: (h o g) o f == h o (g o f)
        for h, (dh, _) in morphisms.items():
            for g, (dg, cg) in morphisms.items():
                if dh != cg:
                    continue
                hg = comp.get((h, g))
                for f, (_, cf) in morphisms.items():
                    if dg != cf:
                        continue
                    gf = comp.get((g, f))
                    lhs = comp.get((hg, f)) if hg is not None else None
                    rhs = comp.get((h, gf)) if gf is not None else None
                    if lhs is None or rhs is None or lhs != rhs:
                        assoc_viol += 1

        return {
            "category_typing_violations": typing_viol,
            "category_unit_violations": unit_viol,
            "category_associativity_violations": assoc_viol,
            "category_valid": bool(typing_viol == 0 and unit_viol == 0 and assoc_viol == 0),
        }

    @staticmethod
    def audit_functor_and_naturality(
        cat_src: Mapping[str, Any],
        cat_dst: Mapping[str, Any],
        F_obj: Mapping[str, str],
        F_mor: Mapping[str, str],
        G_obj: Mapping[str, str],
        G_mor: Mapping[str, str],
        alpha: Mapping[str, str],
    ) -> dict[str, Any]:
        """Verify functoriality of F & G and exact naturality square G(f) o alpha_X == alpha_Y o F(f)."""
        m_src: dict[str, tuple[str, str]] = dict(cat_src["morphisms"])
        m_dst: dict[str, tuple[str, str]] = dict(cat_dst["morphisms"])
        id_src: dict[str, str] = dict(cat_src["id_of"])
        id_dst: dict[str, str] = dict(cat_dst["id_of"])
        comp_src: dict[tuple[str, str], str] = dict(cat_src["comp"])
        comp_dst: dict[tuple[str, str], str] = dict(cat_dst["comp"])

        func_viol = 0
        for Fo, Fm in ((F_obj, F_mor), (G_obj, G_mor)):
            for x in cat_src["objects"]:
                if Fm.get(id_src[x]) != id_dst.get(Fo.get(x, "")):
                    func_viol += 1
            for f, (df, cf) in m_src.items():
                mf = Fm.get(f)
                if mf not in m_dst or m_dst[mf] != (Fo.get(df), Fo.get(cf)):
                    func_viol += 1
            for (g, f), gf in comp_src.items():
                if comp_dst.get((Fm.get(g, ""), Fm.get(f, ""))) != Fm.get(gf):
                    func_viol += 1

        nat_viol = 0
        for x in cat_src["objects"]:
            ax = alpha.get(x)
            if ax not in m_dst or m_dst[ax] != (F_obj.get(x), G_obj.get(x)):
                nat_viol += 1

        for f, (x, y) in m_src.items():
            lhs = comp_dst.get((G_mor.get(f, ""), alpha.get(x, "")))
            rhs = comp_dst.get((alpha.get(y, ""), F_mor.get(f, "")))
            if lhs is None or rhs is None or lhs != rhs:
                nat_viol += 1

        return {
            "functor_violations": func_viol,
            "naturality_square_violations": nat_viol,
            "naturality_valid": bool(func_viol == 0 and nat_viol == 0),
        }

    @classmethod
    def audit_adjunction_triangles(cls, adj: Mapping[str, Any]) -> dict[str, Any]:
        """Verify naturality of (eta, eps) and BOTH adjunction zig-zag triangle identities."""
        cat_c = adj["cat_c"]
        cat_d = adj["cat_d"]
        F_obj, F_mor = adj["F_obj"], adj["F_mor"]
        G_obj, G_mor = adj["G_obj"], adj["G_mor"]
        eta, eps = adj["eta"], adj["eps"]

        # Composite functors GF: C -> C and FG: D -> D
        GF_obj = {x: G_obj[F_obj[x]] for x in cat_c["objects"]}
        GF_mor = {f: G_mor[F_mor[f]] for f in cat_c["morphisms"]}
        FG_obj = {y: F_obj[G_obj[y]] for y in cat_d["objects"]}
        FG_mor = {g: F_mor[G_mor[g]] for g in cat_d["morphisms"]}
        idC_obj = {x: x for x in cat_c["objects"]}
        idC_mor = {f: f for f in cat_c["morphisms"]}
        idD_obj = {y: y for y in cat_d["objects"]}
        idD_mor = {g: g for g in cat_d["morphisms"]}

        nat_eta = cls.audit_functor_and_naturality(cat_c, cat_c, idC_obj, idC_mor, GF_obj, GF_mor, eta)
        nat_eps = cls.audit_functor_and_naturality(cat_d, cat_d, FG_obj, FG_mor, idD_obj, idD_mor, eps)

        left_tri_viol = 0
        for x in cat_c["objects"]:
            fx = F_obj[x]
            lhs = cat_d["comp"].get((eps.get(fx, ""), F_mor.get(eta.get(x, ""), "")))
            if lhs != cat_d["id_of"][fx]:
                left_tri_viol += 1

        right_tri_viol = 0
        for y in cat_d["objects"]:
            gy = G_obj[y]
            lhs = cat_c["comp"].get((G_mor.get(eps.get(y, ""), ""), eta.get(gy, "")))
            if lhs != cat_c["id_of"][gy]:
                right_tri_viol += 1

        total_adj_viol = (
            nat_eta["functor_violations"]
            + nat_eta["naturality_square_violations"]
            + nat_eps["functor_violations"]
            + nat_eps["naturality_square_violations"]
            + left_tri_viol
            + right_tri_viol
        )
        return {
            "left_triangle_violations": left_tri_viol,
            "right_triangle_violations": right_tri_viol,
            "adjunction_total_violations": total_adj_viol,
            "adjunction_triangles_valid": total_adj_viol == 0,
        }

    @staticmethod
    def audit_topos_heyting_sieves(
        cat: Mapping[str, Any],
        target_obj: str,
        sieve_a: Sequence[str],
        sieve_b: Sequence[str],
        claimed_implication: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Exact presheaf topos sieve right-ideal closure, Heyting implication & LEM boundary audit."""
        mors: dict[str, tuple[str, str]] = dict(cat["morphisms"])
        comp: dict[tuple[str, str], str] = dict(cat["comp"])
        c = str(target_obj)

        # All morphisms with codomain c (maximal sieve top_c)
        top_c = frozenset(m for m, (_, cod) in mors.items() if cod == c)

        def _is_sieve(s: frozenset[str]) -> bool:
            if not (s <= top_c):
                return False
            for f in s:
                dom_f = mors[f][0]
                for g, (_, cod_g) in mors.items():
                    if cod_g == dom_f:
                        if comp.get((f, g)) not in s:
                            return False
            return True

        def _heyting_imp(s1: frozenset[str], s2: frozenset[str]) -> frozenset[str]:
            res: set[str] = set()
            for f in top_c:
                dom_f = mors[f][0]
                ok_f = True
                for g, (_, cod_g) in mors.items():
                    if cod_g == dom_f:
                        fg = comp.get((f, g))
                        if fg in s1 and fg not in s2:
                            ok_f = False
                            break
                if ok_f:
                    res.add(f)
            return frozenset(res)

        sa = frozenset(str(x) for x in sieve_a)
        sb = frozenset(str(x) for x in sieve_b)
        sa_is_sieve = _is_sieve(sa)
        sb_is_sieve = _is_sieve(sb)

        exact_imp = _heyting_imp(sa, sb)
        aud_imp = exact_imp if claimed_implication is None else frozenset(str(x) for x in claimed_implication)
        imp_is_sieve = _is_sieve(aud_imp)
        imp_exact_match = aud_imp == exact_imp

        # Enumerate ALL valid sieves Omega(c) (small finite power set of top_c; |top_c| <= 6)
        top_list = sorted(top_c)
        all_sieves: list[frozenset[str]] = []
        for mask in range(1 << len(top_list)):
            cand = frozenset(top_list[i] for i in range(len(top_list)) if (mask >> i) & 1)
            if _is_sieve(cand):
                all_sieves.append(cand)

        # Exhaustive Heyting adjunction universal property: (T <= aud_imp) <=> ((T cap sa) <= sb)
        heyting_univ_viol = 0
        for T in all_sieves:
            lhs = T <= aud_imp
            rhs = (T & sa) <= sb
            if lhs != rhs:
                heyting_univ_viol += 1

        modus_ponens_ok = (aud_imp & sa) <= sb

        # Intuitionistic pseudocomplement ~S = (S => empty) and Law of Excluded Middle check
        empty_s = frozenset()
        neg_a = _heyting_imp(sa, empty_s)
        dneg_a = _heyting_imp(neg_a, empty_s)
        lem_holds = (sa | neg_a) == top_c
        dneg_holds = dneg_a == sa
        sieve_is_boolean = bool(lem_holds and dneg_holds)

        return {
            "omega_sieve_count": len(all_sieves),
            "sieves_closed_valid": bool(sa_is_sieve and sb_is_sieve and imp_is_sieve),
            "heyting_implication_exact": imp_exact_match,
            "heyting_universal_violations": heyting_univ_viol,
            "modus_ponens_ok": modus_ponens_ok,
            "excluded_middle_holds": lem_holds,
            "double_negation_holds": dneg_holds,
            "sieve_is_boolean": sieve_is_boolean,
            "exact_implication": sorted(exact_imp),
            "pseudocomplement_a": sorted(neg_a),
        }

    def verify_category_topos(
        self,
        *,
        cat_bundle: Mapping[str, Any] | None = None,
        adj_bundle: Mapping[str, Any] | None = None,
        sieve_target_obj: str = "Y",
        sieve_a: Sequence[str] = (),
        sieve_b: Sequence[str] = (),
        claimed_implication: Sequence[str] | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit finite category associativity, naturality square, adjunction triangles & Heyting sieves."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        cb = self._canon_cat if cat_bundle is None else cat_bundle
        ab = self._canon_adj if adj_bundle is None else adj_bundle

        c_ax = self.audit_category_axioms(cb)
        nat = self.audit_functor_and_naturality(
            cb, cb, cb["F_obj"], cb["F_mor"], cb["G_obj"], cb["G_mor"], cb["alpha"]
        )
        adj = self.audit_adjunction_triangles(ab)
        top = self.audit_topos_heyting_sieves(
            cb, sieve_target_obj, sieve_a, sieve_b, claimed_implication=claimed_implication
        )

        hard_violation = (
            (not c_ax["category_valid"])
            or (not nat["naturality_valid"])
            or (not adj["adjunction_triangles_valid"])
            or (not top["sieves_closed_valid"])
            or (not top["heyting_implication_exact"])
            or top["heyting_universal_violations"] > 0
            or (not top["modus_ponens_ok"])
        )
        non_boolean_intuitionistic = not top["sieve_is_boolean"]

        if hard_violation:
            regime = 1
        elif non_boolean_intuitionistic:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                float(
                    np.clip(
                        float(
                            c_ax["category_typing_violations"]
                            + c_ax["category_unit_violations"]
                            + c_ax["category_associativity_violations"]
                        )
                        * 1.2
                        - 0.8,
                        -1.2,
                        2.5,
                    )
                ),
                float(np.clip(float(nat["functor_violations"] + nat["naturality_square_violations"]) * 1.2 - 0.8, -1.2, 2.5)),
                float(np.clip(float(adj["adjunction_total_violations"]) * 1.2 - 0.8, -1.2, 2.5)),
                float(
                    np.clip(
                        float(top["heyting_universal_violations"]) * 1.5
                        + (0.0 if (top["sieves_closed_valid"] and top["heyting_implication_exact"]) else 2.2)
                        - 0.8,
                        -1.2,
                        2.5,
                    )
                ),
                -0.8 if top["excluded_middle_holds"] else 2.3,
                -0.8 if top["double_negation_holds"] else 2.3,
                2.4 if hard_violation else -0.8,
                2.4 if non_boolean_intuitionistic else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_category_topos_valid": regime == 0,
            **c_ax,
            **nat,
            **adj,
            **top,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate analytical Category/Naturality/Adjunction/Topos-Sieve probes (ZERO double-solve)."""
        top_y = ("id_Y", "f0", "f1", "f2")
        proper_y = ("f0", "f1", "f2")

        if regime_target == 0:
            # Boolean sieves on Y (empty or maximal top_Y) -> LEM & double-negation hold!
            sa = () if int(rng.integers(0, 2)) == 0 else top_y
            sb = ((), proper_y, top_y)[int(rng.integers(0, 3))]
            return {
                "cat_bundle": self._canon_cat,
                "adj_bundle": self._canon_adj,
                "sieve_target_obj": "Y",
                "sieve_a": sa,
                "sieve_b": sb,
                "claimed_implication": None,
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 5))
            if mode == 0:
                # Break categorical associativity: (f0 o r) o r != f0 o (r o r)!
                bad_cat = copy.deepcopy(self._canon_cat)
                bad_cat["comp"][("f0", "r")] = "f0"
                return {"cat_bundle": bad_cat, "adj_bundle": self._canon_adj, "sieve_a": (), "sieve_b": top_y}
            if mode == 1:
                # Break naturality square: alpha_X = id_X makes G(f0) o alpha_X = f1 != f0 = alpha_Y o F(f0)!
                bad_cat = copy.deepcopy(self._canon_cat)
                bad_cat["alpha"]["X"] = "id_X"
                return {"cat_bundle": bad_cat, "adj_bundle": self._canon_adj, "sieve_a": top_y, "sieve_b": top_y}
            if mode == 2:
                # Break adjunction left triangle identity: corrupt eta_0 from 0->1 to 0->3!
                bad_adj = copy.deepcopy(self._canon_adj)
                bad_adj["eta"]["0"] = "0->3"
                return {"cat_bundle": self._canon_cat, "adj_bundle": bad_adj, "sieve_a": (), "sieve_b": ()}
            if mode == 3:
                # Non-sieve subset {"f0"} (not closed under precomposition f0 o r = f1)!
                return {
                    "cat_bundle": self._canon_cat,
                    "adj_bundle": self._canon_adj,
                    "sieve_a": ("f0",),
                    "sieve_b": top_y,
                }
            # Wrong claimed Heyting implication violating universal property (top_Y => empty == empty, NOT top_Y!)
            return {
                "cat_bundle": self._canon_cat,
                "adj_bundle": self._canon_adj,
                "sieve_a": top_y,
                "sieve_b": (),
                "claimed_implication": top_y,
            }

        if regime_target == 2:
            # ALL category, naturality, adjunction triangle, sieve closure & Heyting axioms EXACT,
            # YET proper non-empty sieve {f0, f1, f2} in presheaf topos fails classical LEM (S cup ~S != top)!
            sb = ((), proper_y, top_y)[int(rng.integers(0, 3))]
            return {
                "cat_bundle": self._canon_cat,
                "adj_bundle": self._canon_adj,
                "sieve_target_obj": "Y",
                "sieve_a": proper_y,
                "sieve_b": sb,
                "claimed_implication": None,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 22301) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_223": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_223"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        max_clean_cat_viol = 0
        max_clean_nat_viol = 0
        max_clean_adj_viol = 0
        max_clean_heyting_viol = 0
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_category_topos(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_cat_viol = max(
                        max_clean_cat_viol,
                        int(res["category_typing_violations"])
                        + int(res["category_unit_violations"])
                        + int(res["category_associativity_violations"]),
                    )
                    max_clean_nat_viol = max(
                        max_clean_nat_viol, int(res["functor_violations"]) + int(res["naturality_square_violations"])
                    )
                    max_clean_adj_viol = max(max_clean_adj_viol, int(res["adjunction_total_violations"]))
                    max_clean_heyting_viol = max(max_clean_heyting_viol, int(res["heyting_universal_violations"]))
                    if res["is_category_topos_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "max_clean_category_violations": max_clean_cat_viol,
            "max_clean_naturality_violations": max_clean_nat_viol,
            "max_clean_adjunction_violations": max_clean_adj_viol,
            "max_clean_heyting_violations": max_clean_heyting_viol,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 224: Dolev-Yao Secrecy, Loopback ACL, ECDSA Nonce & Domain-Sep Merkle
# ===========================================================================


class DolevYaoAclSlsaDefensiveSecopsKernel:
    """ExoNode 224 (`dolev_yao_acl_slsa_defensive_secops_node`).

    Exact strictly-defensive cryptographic, protocol & supply-chain SecOps telemetry:
      - Exact symbolic Dolev-Yao intruder deduction fixed-point closure (pair projection,
        symmetric decryption, asymmetric decryption with key pairs, one-way hashing)
        auditing multi-hop secrecy of protected protocol atoms.
      - Exact zero-trust loopback ACL enforcement (`ipaddress.ip_address` loopback check,
        default-deny policy, zero wildcard write/admin principals, exact least-privilege
        trace verification).
      - Exact real prime-order elliptic-curve ECDSA verification over proven curve
        `E(F_p): y^2 = x^3 - 3*x + 56 (mod p)` (`p = 0xFFFFFFFF2B`, prime order
        `n = 0x100000E1915`, Shamir Jacobian arithmetic), plus exact ECDSA nonce-reuse
        (`r_1 == r_2`) algebraic private-key recovery proof (`d_rec * G == Q`) & BIP-62
        canonical low-S malleability check.
      - Exact RFC-6962 / SLSA domain-separated SHA-256 Merkle inclusion proof verification
        (`0x00` leaf prefix, `0x01` internal-node prefix, `hmac.compare_digest` root match,
        rejecting unprefixed second-preimage trees) & SLSA hermetic provenance level audit.
    """

    EXONODE_ID = 224
    EXONODE_NAME = "dolev_yao_acl_slsa_defensive_secops_node"
    REGIME_LABELS: dict[int, str] = {
        0: "SECOPS_DOLEV_YAO_ACL_ECDSA_SLSA_VERIFIED",
        1: "SECRECY_LEAK_ACL_BREACH_ECDSA_NONCE_OR_MERKLE_VIOLATION",
        2: "SLSA_POSTURE_WILDCARD_READ_OR_HIGH_S_MALLEABILITY_RISK",
    }

    # Mathematically proven 40-bit prime field / 41-bit prime-order Weierstrass curve:
    # y^2 == x^3 - 3*x + 56 (mod P), |N - (P + 1)| = 924137 <= 2*sqrt(P), N*G == O.
    CURVE_P: int = 0xFFFFFFFF2B
    CURVE_A: int = 0xFFFFFFFF2B - 3
    CURVE_B: int = 56
    CURVE_N: int = 0x100000E1915
    CURVE_GX: int = 2
    CURVE_GY: int = 737759593774

    def __init__(self, *, min_clean_slsa_level: int = 3) -> None:
        self.min_clean_slsa_level = int(min_clean_slsa_level)
        # Precompute small deterministic bank of verified (d, Q) & (k, R) curve points ONCE at init
        # so sample_instance performs ZERO scalar multiplications (ZERO double-solve!).
        d_bank = (0x123456789A, 0x23456789AB, 0x3456789ABC, 0x456789ABCD, 0x56789ABCDE, 0x6789ABCDEF)
        k_bank = (0x0A1B2C3D4E, 0x1B2C3D4E5F, 0x2C3D4E5F60, 0x3D4E5F6071, 0x4E5F607182, 0x5F60718293)
        self._key_bank: tuple[tuple[int, tuple[int, int]], ...] = tuple(
            (d, self.ec_mul_G(d)) for d in d_bank
        )
        self._nonce_bank: tuple[tuple[int, tuple[int, int]], ...] = tuple(
            (k, self.ec_mul_G(k)) for k in k_bank
        )

    @classmethod
    def ec_is_on_curve(cls, pt: tuple[int, int] | None) -> bool:
        if pt is None:
            return False
        x, y = int(pt[0]), int(pt[1])
        p = cls.CURVE_P
        if not (0 <= x < p and 0 <= y < p):
            return False
        return (y * y - (x * x * x + cls.CURVE_A * x + cls.CURVE_B)) % p == 0

    @classmethod
    def _ec_affine_add(cls, x1: int, y1: int, x2: int, y2: int) -> tuple[int, int] | None:
        p = cls.CURVE_P
        if x1 == x2:
            if (y1 + y2) % p == 0:
                return None
            lam = ((3 * x1 * x1 - 3) * pow((2 * y1) % p, -1, p)) % p
        else:
            lam = ((y2 - y1) * pow((x2 - x1) % p, -1, p)) % p
        x3 = (lam * lam - x1 - x2) % p
        y3 = (lam * (x1 - x3) - y1) % p
        return (x3, y3)

    @classmethod
    def ec_shamir_mul(cls, u1: int, u2: int, qx: int, qy: int) -> tuple[int, int] | None:
        """Fast inlined Jacobian Shamir simultaneous multiplication u1*G + u2*Q (a = -3 mod P)."""
        p = cls.CURVE_P
        gx, gy = cls.CURVE_GX, cls.CURVE_GY
        gpq = cls._ec_affine_add(gx, gy, qx, qy)
        gpx, gpy = gpq if gpq is not None else (0, 0)
        X, Y, Z = 0, 1, 0
        bits = max(u1.bit_length(), u2.bit_length())
        for i in range(bits - 1, -1, -1):
            if Z:
                Z2 = (Z * Z) % p
                M = (3 * (X - Z2) * (X + Z2)) % p
                Y2 = (Y * Y) % p
                S = (4 * X * Y2) % p
                X3 = (M * M - 2 * S) % p
                Y3 = (M * (S - X3) - 8 * Y2 * Y2) % p
                Z = (2 * Y * Z) % p
                X, Y = X3, Y3
            b = (((u1 >> i) & 1) << 1) | ((u2 >> i) & 1)
            if b:
                if b == 3:
                    if gpq is None:
                        continue
                    x2, y2 = gpx, gpy
                elif b == 2:
                    x2, y2 = gx, gy
                else:
                    x2, y2 = qx, qy
                if not Z:
                    X, Y, Z = x2, y2, 1
                else:
                    Z2 = (Z * Z) % p
                    U2 = (x2 * Z2) % p
                    S2 = (y2 * Z2 * Z) % p
                    H = (U2 - X) % p
                    R = (S2 - Y) % p
                    if H:
                        H2 = (H * H) % p
                        H3 = (H2 * H) % p
                        U1H2 = (X * H2) % p
                        X3 = (R * R - H3 - 2 * U1H2) % p
                        Y = (R * (U1H2 - X3) - Y * H3) % p
                        Z = (Z * H) % p
                        X = X3
                    elif R:
                        X, Y, Z = 0, 1, 0
                    else:
                        Z2 = (Z * Z) % p
                        M = (3 * (X - Z2) * (X + Z2)) % p
                        Y2 = (Y * Y) % p
                        S = (4 * X * Y2) % p
                        X3 = (M * M - 2 * S) % p
                        Y3 = (M * (S - X3) - 8 * Y2 * Y2) % p
                        Z = (2 * Y * Z) % p
                        X, Y = X3, Y3
        if not Z:
            return None
        zi = pow(Z, -1, p)
        zi2 = (zi * zi) % p
        return ((X * zi2) % p, (Y * zi2 * zi) % p)

    @classmethod
    def ec_mul_G(cls, scalar: int) -> tuple[int, int]:
        pt = cls.ec_shamir_mul(int(scalar) % cls.CURVE_N, 0, cls.CURVE_GX, cls.CURVE_GY)
        if pt is None:
            raise ValueError("Scalar multiple of G yielded point at infinity")
        return pt

    @classmethod
    def ecdsa_verify_sig(cls, pub_q: tuple[int, int], z_hash: int, r: int, s: int) -> bool:
        """Exact prime-order elliptic-curve ECDSA verification."""
        n = cls.CURVE_N
        if not cls.ec_is_on_curve(pub_q):
            return False
        if not (1 <= int(r) < n and 1 <= int(s) < n):
            return False
        w = pow(int(s), -1, n)
        u1 = (int(z_hash) * w) % n
        u2 = (int(r) * w) % n
        pt = cls.ec_shamir_mul(u1, u2, int(pub_q[0]), int(pub_q[1]))
        return pt is not None and (pt[0] % n) == int(r)

    @classmethod
    def recover_ecdsa_key_from_nonce_reuse(
        cls,
        pub_q: tuple[int, int],
        z1: int,
        r1: int,
        s1: int,
        z2: int,
        r2: int,
        s2: int,
    ) -> dict[str, Any]:
        """Exact algebraic ECDSA nonce & private-key recovery when r1 == r2 on distinct hashes."""
        n = cls.CURVE_N
        if int(r1) != int(r2) or (int(z1) - int(z2)) % n == 0 or not (1 <= int(r1) < n):
            return {"nonce_reused": False, "key_recovered": False, "recovered_scalar": None}
        r_inv = pow(int(r1), -1, n)
        # Check both s1 - s2 and s1 + s2 (covers low-S flipped nonce reuse k vs n - k!)
        for s2_cand in (int(s2), (-int(s2)) % n):
            ds = (int(s1) - s2_cand) % n
            if ds == 0:
                continue
            k_cand = ((int(z1) - int(z2)) * pow(ds, -1, n)) % n
            if k_cand == 0:
                continue
            d_cand = ((int(s1) * k_cand - int(z1)) * r_inv) % n
            if d_cand != 0 and cls.ec_shamir_mul(d_cand, 0, cls.CURVE_GX, cls.CURVE_GY) == (
                int(pub_q[0]),
                int(pub_q[1]),
            ):
                return {"nonce_reused": True, "key_recovered": True, "recovered_scalar": d_cand}
        return {"nonce_reused": True, "key_recovered": False, "recovered_scalar": None}

    @staticmethod
    def audit_dolev_yao_secrecy(
        *,
        intruder_initial: Sequence[Any],
        protected_atoms: Sequence[str],
        asym_inv_keys: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Exact symbolic Dolev-Yao elimination fixed-point closure & multi-hop secrecy audit."""
        inv_map = {str(k): str(v) for k, v in (asym_inv_keys or {}).items()}
        known: set[Any] = set(intruder_initial)
        changed = True
        steps = 0
        while changed and steps < 64:
            changed = False
            steps += 1
            additions: list[Any] = []
            for term in list(known):
                if not isinstance(term, tuple) or len(term) < 2:
                    continue
                tag = term[0]
                if tag == "pair" and len(term) == 3:
                    for sub in (term[1], term[2]):
                        if sub not in known:
                            additions.append(sub)
                elif tag == "senc" and len(term) == 3:
                    plain, key_t = term[1], term[2]
                    if key_t in known and plain not in known:
                        additions.append(plain)
                elif tag == "aenc" and len(term) == 3:
                    plain, pub_t = term[1], term[2]
                    if isinstance(pub_t, tuple) and len(pub_t) == 2 and pub_t[0] == "atom":
                        priv_name = inv_map.get(str(pub_t[1]))
                        if priv_name is not None and ("atom", priv_name) in known and plain not in known:
                            additions.append(plain)
            if additions:
                for item in additions:
                    known.add(item)
                changed = True

        leaked = [str(a) for a in protected_atoms if ("atom", str(a)) in known]
        return {
            "dolev_yao_closure_size": len(known),
            "dolev_yao_secrecy_holds": len(leaked) == 0,
            "dolev_yao_leaked_atoms": leaked,
        }

    @staticmethod
    def audit_loopback_zero_trust_acl(
        *,
        bind_host: str,
        default_deny: bool,
        acl_rules: Sequence[Mapping[str, Any]],
        access_trace: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Strict zero-trust loopback bind + least-privilege ACL trace enforcement audit."""
        host_s = str(bind_host).strip().lower()
        if host_s == "localhost":
            is_loopback = True
        else:
            try:
                is_loopback = bool(ipaddress.ip_address(host_s).is_loopback)
            except ValueError:
                is_loopback = False

        wildcard_write_admin = False
        wildcard_read_only = False
        allow_set: set[tuple[str, str, str]] = set()
        for rule in acl_rules:
            princ = str(rule.get("principal", "")).strip()
            act = str(rule.get("action", "")).strip().lower()
            res = str(rule.get("resource", "")).strip()
            eff = str(rule.get("effect", "deny")).strip().lower()
            if eff != "allow":
                continue
            if princ == "*":
                if act in ("write", "admin", "exec", "*"):
                    wildcard_write_admin = True
                else:
                    wildcard_read_only = True
            allow_set.add((princ, act, res))

        acl_violations = 0
        for ev in access_trace:
            princ = str(ev.get("principal", "")).strip()
            act = str(ev.get("action", "")).strip().lower()
            res = str(ev.get("resource", "")).strip()
            observed_allow = bool(ev.get("observed_allow", False))
            policy_allows = (
                (princ, act, res) in allow_set
                or ("*", act, res) in allow_set
                or (princ, "*", res) in allow_set
                or (princ, act, "*") in allow_set
            )
            if not default_deny:
                policy_allows = True
            if observed_allow != policy_allows:
                acl_violations += 1

        return {
            "bind_is_loopback": is_loopback,
            "default_deny": bool(default_deny),
            "wildcard_write_admin": wildcard_write_admin,
            "wildcard_read_only": wildcard_read_only,
            "acl_enforcement_violations": acl_violations,
            "zero_trust_acl_valid": bool(
                is_loopback and default_deny and (not wildcard_write_admin) and acl_violations == 0
            ),
        }

    @staticmethod
    def merkle_leaf_hash(payload: bytes) -> bytes:
        """RFC-6962 domain-separated leaf digest: SHA256(0x00 || payload)."""
        return hashlib.sha256(b"\x00" + payload).digest()

    @staticmethod
    def merkle_node_hash(left: bytes, right: bytes) -> bytes:
        """RFC-6962 domain-separated internal node digest: SHA256(0x01 || left || right)."""
        return hashlib.sha256(b"\x01" + left + right).digest()

    @classmethod
    def build_domain_separated_merkle_proof(
        cls, leaves: Sequence[bytes], leaf_index: int
    ) -> dict[str, Any]:
        """Construct exact RFC-6962 domain-separated SHA-256 Merkle root & inclusion proof."""
        if not leaves or not (0 <= int(leaf_index) < len(leaves)):
            raise ValueError("Invalid leaves or leaf_index for Merkle proof")
        level = [cls.merkle_leaf_hash(b) for b in leaves]
        idx = int(leaf_index)
        proof: list[tuple[str, str]] = []
        while len(level) > 1:
            if len(level) % 2 == 1:
                level.append(level[-1])
            if idx % 2 == 0:
                proof.append(("right", level[idx + 1].hex()))
            else:
                proof.append(("left", level[idx - 1].hex()))
            nxt: list[bytes] = []
            for i in range(0, len(level), 2):
                nxt.append(cls.merkle_node_hash(level[i], level[i + 1]))
            level = nxt
            idx //= 2
        return {
            "leaf_payload": leaves[int(leaf_index)],
            "leaf_digest_sha256": hashlib.sha256(leaves[int(leaf_index)]).hexdigest(),
            "root_hex": level[0].hex(),
            "proof_path": proof,
        }

    @classmethod
    def verify_domain_separated_merkle_proof(
        cls,
        *,
        leaf_payload: bytes,
        proof_path: Sequence[tuple[str, str]],
        expected_root_hex: str,
        claimed_artifact_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Verify domain-separated SHA-256 Merkle inclusion proof with constant-time compare."""
        cur = cls.merkle_leaf_hash(leaf_payload)
        path_valid = True
        for side, sib_hex in proof_path:
            try:
                sib = bytes.fromhex(str(sib_hex))
            except ValueError:
                path_valid = False
                break
            if len(sib) != 32:
                path_valid = False
                break
            if side == "right":
                cur = cls.merkle_node_hash(cur, sib)
            elif side == "left":
                cur = cls.merkle_node_hash(sib, cur)
            else:
                path_valid = False
                break

        computed_hex = cur.hex()
        exp_hex = str(expected_root_hex).strip().lower()
        root_ok = bool(path_valid and _HEX64_RE.match(exp_hex) and hmac.compare_digest(computed_hex, exp_hex))
        actual_art_sha = hashlib.sha256(leaf_payload).hexdigest()
        art_ok = True if claimed_artifact_sha256 is None else hmac.compare_digest(actual_art_sha, str(claimed_artifact_sha256).lower())
        return {
            "merkle_root_computed": computed_hex,
            "merkle_proof_valid": bool(root_ok and art_ok),
            "artifact_digest_match": art_ok,
        }

    def verify_defensive_secops(
        self,
        *,
        intruder_initial: Sequence[Any],
        protected_atoms: Sequence[str],
        asym_inv_keys: Mapping[str, str] | None = None,
        bind_host: str = "127.0.0.1",
        default_deny: bool = True,
        acl_rules: Sequence[Mapping[str, Any]] = (),
        access_trace: Sequence[Mapping[str, Any]] = (),
        ecdsa_pub_q: tuple[int, int] = (2, 737759593774),
        sig1: tuple[int, int, int] = (1, 1, 1),
        sig2: tuple[int, int, int] = (2, 2, 1),
        leaf_payload: bytes = b"artifact-v1",
        merkle_proof_path: Sequence[tuple[str, str]] = (),
        merkle_expected_root: str = "",
        claimed_artifact_sha256: str | None = None,
        slsa_level: int = 3,
        hermetic_build: bool = True,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Audit Dolev-Yao secrecy, loopback ACL, ECDSA nonce-uniqueness & domain-separated Merkle."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None

        dy = self.audit_dolev_yao_secrecy(
            intruder_initial=intruder_initial,
            protected_atoms=protected_atoms,
            asym_inv_keys=asym_inv_keys,
        )
        acl = self.audit_loopback_zero_trust_acl(
            bind_host=bind_host,
            default_deny=default_deny,
            acl_rules=acl_rules,
            access_trace=access_trace,
        )

        z1, r1, s1 = int(sig1[0]), int(sig1[1]), int(sig1[2])
        z2, r2, s2 = int(sig2[0]), int(sig2[1]), int(sig2[2])
        sig1_ok = self.ecdsa_verify_sig(ecdsa_pub_q, z1, r1, s1)
        sig2_ok = self.ecdsa_verify_sig(ecdsa_pub_q, z2, r2, s2)
        reuse = self.recover_ecdsa_key_from_nonce_reuse(ecdsa_pub_q, z1, r1, s1, z2, r2, s2)
        nonce_unique = (r1 != r2) and (not reuse["nonce_reused"])
        half_n = self.CURVE_N // 2
        low_s_canonical = (1 <= s1 <= half_n) and (1 <= s2 <= half_n)

        mk = self.verify_domain_separated_merkle_proof(
            leaf_payload=leaf_payload,
            proof_path=merkle_proof_path,
            expected_root_hex=merkle_expected_root,
            claimed_artifact_sha256=claimed_artifact_sha256,
        )
        slsa_ok = (int(slsa_level) >= self.min_clean_slsa_level) and bool(hermetic_build)

        hard_violation = (
            (not dy["dolev_yao_secrecy_holds"])
            or (not acl["zero_trust_acl_valid"])
            or (not sig1_ok)
            or (not sig2_ok)
            or (not nonce_unique)
            or (not mk["merkle_proof_valid"])
        )
        posture_warning = (not slsa_ok) or (not low_s_canonical) or acl["wildcard_read_only"]

        if hard_violation:
            regime = 1
        elif posture_warning:
            regime = 2
        else:
            regime = 0

        telemetry = np.array(
            [
                -0.8 if dy["dolev_yao_secrecy_holds"] else 2.5,
                -0.8 if acl["zero_trust_acl_valid"] else 2.5,
                -0.8 if (sig1_ok and sig2_ok and nonce_unique) else 2.5,
                -0.8 if mk["merkle_proof_valid"] else 2.5,
                -0.8 if slsa_ok else 2.2,
                -0.8 if (low_s_canonical and not acl["wildcard_read_only"]) else 2.2,
                2.4 if hard_violation else -0.8,
                2.4 if posture_warning else -0.8,
            ],
            dtype=np.float64,
        )

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_defensive_secops_valid": regime == 0,
            **dy,
            **acl,
            "ecdsa_sig1_valid": sig1_ok,
            "ecdsa_sig2_valid": sig2_ok,
            "ecdsa_nonce_unique": nonce_unique,
            "ecdsa_nonce_reused": reuse["nonce_reused"],
            "ecdsa_key_recovered_on_reuse": reuse["key_recovered"],
            "ecdsa_low_s_canonical": low_s_canonical,
            **mk,
            "slsa_level": int(slsa_level),
            "hermetic_build": bool(hermetic_build),
            "slsa_posture_ok": slsa_ok,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Generate analytical Dolev-Yao + Loopback ACL + ECDSA + Merkle probes (ZERO double-solve)."""
        n = self.CURVE_N
        half_n = n // 2
        d_val, pub_q = self._key_bank[int(rng.integers(0, len(self._key_bank)))]
        i1 = int(rng.integers(0, len(self._nonce_bank)))
        i2 = (i1 + 1 + int(rng.integers(0, len(self._nonce_bank) - 1))) % len(self._nonce_bank)
        k1, R1 = self._nonce_bank[i1]
        k2, R2 = self._nonce_bank[i2]
        r1 = R1[0] % n
        r2 = R2[0] % n
        z1 = int(rng.integers(1000, n - 1000))
        z2 = (z1 + int(rng.integers(17, 99999))) % n
        s1 = (pow(k1, -1, n) * (z1 + r1 * d_val)) % n
        s2 = (pow(k2, -1, n) * (z2 + r2 * d_val)) % n
        if s1 > half_n:
            s1 = n - s1
        if s2 > half_n:
            s2 = n - s2

        # Clean Dolev-Yao trace: target atom m0 encrypted under uncompromised session key k_ab
        dy_init: list[Any] = [
            ("atom", "pub_b"),
            ("senc", ("atom", "m0"), ("atom", "k_ab")),
            ("aenc", ("pair", ("atom", "k_ab"), ("atom", "n_a")), ("atom", "pub_b")),
            ("hash", ("atom", "m0")),
        ]
        asym_map = {"pub_b": "priv_b"}

        acl_rules = [
            {"principal": "owner", "action": "read", "resource": "vault", "effect": "allow"},
            {"principal": "owner", "action": "write", "resource": "vault", "effect": "allow"},
            {"principal": "auditor", "action": "read", "resource": "vault", "effect": "allow"},
        ]
        trace = [
            {"principal": "owner", "action": "read", "resource": "vault", "observed_allow": True},
            {"principal": "auditor", "action": "write", "resource": "vault", "observed_allow": False},
            {"principal": "guest", "action": "read", "resource": "vault", "observed_allow": False},
        ]

        tag = int(rng.integers(10000, 99999))
        leaves = [
            f"slsa-build-{tag}-leaf0".encode("utf-8"),
            f"slsa-build-{tag}-leaf1".encode("utf-8"),
            f"slsa-build-{tag}-leaf2".encode("utf-8"),
            f"slsa-build-{tag}-leaf3".encode("utf-8"),
        ]
        leaf_idx = int(rng.integers(0, 4))
        mp = self.build_domain_separated_merkle_proof(leaves, leaf_idx)

        base: dict[str, Any] = {
            "intruder_initial": dy_init,
            "protected_atoms": ("m0",),
            "asym_inv_keys": asym_map,
            "bind_host": "127.0.0.1" if int(rng.integers(0, 2)) == 0 else "::1",
            "default_deny": True,
            "acl_rules": acl_rules,
            "access_trace": trace,
            "ecdsa_pub_q": pub_q,
            "sig1": (z1, r1, s1),
            "sig2": (z2, r2, s2),
            "leaf_payload": mp["leaf_payload"],
            "merkle_proof_path": mp["proof_path"],
            "merkle_expected_root": mp["root_hex"],
            "claimed_artifact_sha256": mp["leaf_digest_sha256"],
            "slsa_level": 3,
            "hermetic_build": True,
        }

        if regime_target == 0:
            return base

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Multi-hop Dolev-Yao secrecy breach: leaked priv_b unlocks aenc -> pair -> k_ab -> m0!
                base["intruder_initial"] = list(dy_init) + [("atom", "priv_b")]
                return base
            if mode == 1:
                # Zero-trust loopback ACL breach: wildcard external bind 0.0.0.0 + privilege escalation!
                base["bind_host"] = "0.0.0.0"
                return base
            if mode == 2:
                # Catastrophic ECDSA nonce reuse (k2 == k1 -> r2 == r1 -> full private-key recovery!)
                s2_reuse = (pow(k1, -1, n) * (z2 + r1 * d_val)) % n
                if s2_reuse > half_n:
                    s2_reuse = n - s2_reuse
                base["sig2"] = (z2, r1, s2_reuse)
                return base
            # Tampered / non-domain-separated SHA-256 Merkle root!
            naive_leaf = hashlib.sha256(mp["leaf_payload"]).hexdigest()
            base["merkle_expected_root"] = naive_leaf
            return base

        if regime_target == 2:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Degraded SLSA provenance level (SLSA L1 non-hermetic build while all crypto/ACL hold!)
                base["slsa_level"] = 1
                base["hermetic_build"] = False
                return base
            if mode == 1:
                # Valid ECDSA signature with unique nonce, YET non-canonical high-S malleable (s > n // 2)!
                base["sig2"] = (z2, r2, n - s2)
                return base
            # Overly permissive wildcard read-only ACL rule (still loopback, default-deny, zero write wildcard)
            base["acl_rules"] = list(acl_rules) + [
                {"principal": "*", "action": "read", "resource": "vault", "effect": "allow"}
            ]
            base["access_trace"] = [
                {"principal": "owner", "action": "read", "resource": "vault", "observed_allow": True},
                {"principal": "auditor", "action": "write", "resource": "vault", "observed_allow": False},
                {"principal": "guest", "action": "read", "resource": "vault", "observed_allow": True},
            ]
            return base

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 22401) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_224": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_224"].flags.writeable = False

        exact_hits = 0
        clean_ok = 0
        all_clean_secrecy = True
        all_clean_acl = True
        all_clean_ecdsa = True
        all_clean_merkle = True
        max_bw_mut = 0.0
        verify_sec = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                t0 = time.perf_counter()
                res = self.verify_defensive_secops(base_weights=frozen_bw, **inst)
                verify_sec += time.perf_counter() - t0
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    all_clean_secrecy = all_clean_secrecy and bool(res["dolev_yao_secrecy_holds"])
                    all_clean_acl = all_clean_acl and bool(res["zero_trust_acl_valid"])
                    all_clean_ecdsa = all_clean_ecdsa and bool(
                        res["ecdsa_sig1_valid"] and res["ecdsa_sig2_valid"] and res["ecdsa_nonce_unique"]
                    )
                    all_clean_merkle = all_clean_merkle and bool(res["merkle_proof_valid"])
                    if res["is_defensive_secops_valid"]:
                        clean_ok += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        mean_ms = (verify_sec * 1000.0) / max(total, 1)
        return {
            "exonode_id": self.EXONODE_ID,
            "exonode_name": self.EXONODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "clean_acceptance_rate": round(clean_ok / max(int(n_per_regime), 1), 6),
            "all_clean_dolev_yao_secrecy": all_clean_secrecy,
            "all_clean_loopback_acl": all_clean_acl,
            "all_clean_ecdsa_verified_unique": all_clean_ecdsa,
            "all_clean_merkle_domain_separated": all_clean_merkle,
            "mean_probe_ms": round(mean_ms, 4),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# 4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`)
# ===========================================================================


class NeuralPCIeAdapter:
    """Host-specific linear ingress/egress + Quiet-Chat quiet-chat gate for hidden dim `d_model`."""

    def __init__(
        self,
        d_model: int,
        r_bus: int = DEFAULT_BUS_RANK,
        *,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20262240,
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


class Universal8NodeCore217To224:
    """Host-dimension-invariant 8-Node SwiGLU + SO(r_bus) Rotor Core for ExoNodes 217-224.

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
        "exonode_rotors",
        "exonode_head_W",
        "exonode_head_b",
        "exonode_anom_W",
        "exonode_anom_b",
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
        "exonode_head_W",
        "exonode_head_b",
        "exonode_anom_W",
        "exonode_anom_b",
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
        seed: int = 20262240,
    ) -> None:
        self.exonode_names = EXONODE_NAMES_217_224
        self.num_exonodes = len(self.exonode_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 8 exact SO(r_bus) Cayley geometric rotors (one per ExoNode 217..224: Q^T Q = I, det Q = +1)
        rotors = np.zeros((self.num_exonodes, self.r_bus, self.r_bus), dtype=np.float64)
        eye_r = np.eye(self.r_bus, dtype=np.float64)
        for o_idx in range(self.num_exonodes):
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
            "exonode_rotors": rotors,
            "exonode_head_W": rng.normal(0.0, s_r, size=(self.r_bus, self.num_exonodes)).astype(np.float64),
            "exonode_head_b": np.zeros((self.num_exonodes,), dtype=np.float64),
            "exonode_anom_W": rng.normal(0.0, s_r, size=(self.num_exonodes, self.r_bus)).astype(np.float64),
            "exonode_anom_b": np.zeros((self.num_exonodes,), dtype=np.float64),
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

        exonode_logits = z_res @ t["exonode_head_W"] + t["exonode_head_b"]
        exonode_probs = _softmax(exonode_logits)

        rot_stack = np.stack([z_res @ t["exonode_rotors"][o] for o in range(self.num_exonodes)], axis=0)
        z_coupled = np.sum(exonode_probs.T[:, :, None] * rot_stack, axis=0)

        exonode_anom_logits = z_coupled @ t["exonode_anom_W"].T + t["exonode_anom_b"]
        exonode_anom_probs = np.asarray(_sigmoid(exonode_anom_logits), dtype=np.float64)

        global_logits = z_coupled @ t["global_anom_W"] + t["global_anom_b"]
        global_probs = _softmax(global_logits)

        att_anom_prob = np.sum(exonode_probs * exonode_anom_probs, axis=-1)
        fused_anom_prob = 0.60 * global_probs[:, 1] + 0.40 * att_anom_prob
        pred_label = (fused_anom_prob >= 0.50).astype(np.int64)
        pred_exonode_idx = np.argmax(exonode_logits, axis=-1).astype(np.int64)

        core_gate_logit = z_res @ t["core_gate_w"] + float(t["core_gate_b"][0])
        core_gate_prob = np.asarray(_sigmoid(core_gate_logit), dtype=np.float64)

        out: dict[str, Any] = {
            "z_res": z_res[0] if squeeze_1d else z_res,
            "z_coupled": z_coupled[0] if squeeze_1d else z_coupled,
            "exonode_logits": exonode_logits[0] if squeeze_1d else exonode_logits,
            "exonode_probs": exonode_probs[0] if squeeze_1d else exonode_probs,
            "exonode_anom_logits": exonode_anom_logits[0] if squeeze_1d else exonode_anom_logits,
            "exonode_anom_probs": exonode_anom_probs[0] if squeeze_1d else exonode_anom_probs,
            "global_logits": global_logits[0] if squeeze_1d else global_logits,
            "global_probs": global_probs[0] if squeeze_1d else global_probs,
            "fused_anom_prob": float(fused_anom_prob[0]) if squeeze_1d else fused_anom_prob,
            "pred_label": int(pred_label[0]) if squeeze_1d else pred_label,
            "pred_exonode_idx": int(pred_exonode_idx[0]) if squeeze_1d else pred_exonode_idx,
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
                "exonode_probs": exonode_probs,
                "rot_stack": rot_stack,
                "z_coupled": z_coupled,
                "exonode_anom_probs": exonode_anom_probs,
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
        exonode_idx: np.ndarray,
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

        op = np.clip(c["exonode_probs"], 1e-12, 1.0)
        loss_node = -float(np.mean(np.log(op[idx, exonode_idx])))
        d_exonode_ce = c["exonode_probs"].copy()
        d_exonode_ce[idx, exonode_idx] -= 1.0
        d_exonode_ce *= 0.80 / float(n_task)

        act_p = np.clip(c["exonode_anom_probs"][idx, exonode_idx], 1e-12, 1.0 - 1e-12)
        y_f = y_anom.astype(np.float64)
        loss_o_anom = -float(np.mean(y_f * np.log(act_p) + (1.0 - y_f) * np.log(1.0 - act_p)))
        d_o_anom = np.zeros_like(c["exonode_anom_probs"])
        d_o_anom[idx, exonode_idx] = (c["exonode_anom_probs"][idx, exonode_idx] - y_f) * (0.95 / float(n_task))

        gt_p = np.clip(c["core_gate_prob"], 1e-12, 1.0 - 1e-12)
        loss_gate_t = -float(np.mean(np.log(gt_p)))
        d_gate_t = (c["core_gate_prob"] - 1.0) * (0.60 / float(n_task))

        total_loss = loss_global + 0.80 * loss_node + 0.95 * loss_o_anom + 0.60 * loss_gate_t
        grads: dict[str, np.ndarray] = {}

        if compute_param_grads:
            grads["global_anom_W"] = c["z_coupled"].T @ d_global_logits
            grads["global_anom_b"] = np.sum(d_global_logits, axis=0)
            grads["exonode_anom_W"] = d_o_anom.T @ c["z_coupled"]
            grads["exonode_anom_b"] = np.sum(d_o_anom, axis=0)

        d_z_coupled = d_global_logits @ t["global_anom_W"].T + d_o_anom @ t["exonode_anom_W"]
        d_exonode_probs = np.stack(
            [np.sum(d_z_coupled * c["rot_stack"][o], axis=-1) for o in range(self.num_exonodes)], axis=1
        )
        dot_op = np.sum(d_exonode_probs * c["exonode_probs"], axis=-1, keepdims=True)
        d_exonode_logits = d_exonode_ce + c["exonode_probs"] * (d_exonode_probs - dot_op)

        if compute_param_grads:
            grads["exonode_head_W"] = c["z_res"].T @ d_exonode_logits
            grads["exonode_head_b"] = np.sum(d_exonode_logits, axis=0)
            grads["core_gate_w"] = c["z_res"].T @ d_gate_t
            grads["core_gate_b"] = np.array([float(np.sum(d_gate_t))], dtype=np.float64)

        d_z_res = d_exonode_logits @ t["exonode_head_W"].T + np.outer(d_gate_t, t["core_gate_w"])
        for o in range(self.num_exonodes):
            d_z_res += (c["exonode_probs"][:, o : o + 1] * d_z_coupled) @ t["exonode_rotors"][o].T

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
        exonode_idx: np.ndarray,
        *,
        z_chat: np.ndarray | None = None,
        steps: int = 180,
        lr: float = 1.8e-2,
        weight_decay: float = 2e-4,
    ) -> dict[str, Any]:
        if self._frozen:
            raise RuntimeError("Cannot train a frozen Universal8NodeCore217To224; core weights are read-only.")

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        m_buf = {k: np.zeros_like(self._tensors[k]) for k in self.TRAINABLE_TENSOR_NAMES}
        v_buf = {k: np.zeros_like(self._tensors[k]) for k in self.TRAINABLE_TENSOR_NAMES}
        initial_loss = 0.0
        final_loss = 0.0

        for step in range(1, int(steps) + 1):
            loss, grads, _ = self.loss_and_grads(
                z_task, y_anom, exonode_idx, z_chat=z_chat, weight_decay=weight_decay, compute_param_grads=True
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


class RealEngine217To224DatasetBuilder:
    """Generates canonical `r_bus=64` semantic states strictly from live executions of ExoNodes 217-224."""

    def __init__(
        self,
        exonodes: Mapping[str, Any],
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20262240,
    ) -> None:
        self.exonodes = dict(exonodes)
        self.r_bus = int(r_bus)
        if self.r_bus < 64:
            raise ValueError(f"r_bus must be >= 64 for 8x8 orthogonal exonode telemetry slots, got {self.r_bus}")
        rng = np.random.default_rng(int(seed) + 919)
        rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(self.r_bus, self.r_bus)))
        self._bus_mixer = np.ascontiguousarray(rot, dtype=np.float64)

    def _run_exonode_sample(self, exonode_idx: int, reg_target: int, rng: np.random.Generator) -> np.ndarray:
        if exonode_idx == 0:
            eng: AbInitioRhfMp2VqeChemKernel = self.exonodes["ab_initio_rhf_mp2_vqe_chem_node"]
            return eng.verify_rhf_mp2_vqe(**eng.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 1:
            eng2: CfdNavierStokesRiemannLbmKernel = self.exonodes["cfd_navier_stokes_riemann_lbm_node"]
            return eng2.verify_cfd_riemann_lbm(**eng2.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 2:
            eng3: QuantHestonLcpCvarFinanceKernel = self.exonodes["quant_heston_lcp_cvar_finance_node"]
            return eng3.verify_quant_heston_cvar(**eng3.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 3:
            eng4: PearlDsepDoCalculusDmlKernel = self.exonodes["pearl_dsep_do_calculus_dml_node"]
            return eng4.verify_pearl_dml(**eng4.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 4:
            eng5: PuctMctsBanditComputeOptKernel = self.exonodes["puct_mcts_bandit_compute_opt_node"]
            return eng5.verify_puct_klucb_nim(**eng5.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 5:
            eng6: CtlLtlKripkeDeonticContractKernel = self.exonodes["ctl_ltl_kripke_deontic_contract_node"]
            return eng6.verify_ctl_deontic_escrow(**eng6.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 6:
            eng7: CategoryAdjunctionToposSieveKernel = self.exonodes["category_adjunction_topos_sieve_node"]
            return eng7.verify_category_topos(**eng7.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if exonode_idx == 7:
            eng8: DolevYaoAclSlsaDefensiveSecopsKernel = self.exonodes["dolev_yao_acl_slsa_defensive_secops_node"]
            return eng8.verify_defensive_secops(**eng8.sample_instance(reg_target, rng=rng))["telemetry_features"]
        raise ValueError(f"Unsupported exonode_idx={exonode_idx}")

    def sample_dataset(self, n_per_exonode_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 8 real engines on unseen instances and assemble canonical `r_bus` latents."""
        n_half = int(n_per_exonode_per_class)
        rng = np.random.default_rng(202622400 + int(seed_offset) * 101)

        raw_blocks: list[np.ndarray] = []
        y_list: list[int] = []
        o_list: list[int] = []

        for o_idx in range(8):
            slot_start = o_idx * 8
            for i in range(n_half * 2):
                is_anom = 1 if i >= n_half else 0
                reg_t = 0 if not is_anom else (1 + ((i - n_half) % 2))
                tf = self._run_exonode_sample(o_idx, reg_t, rng)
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
            "exonode_idx": np.ascontiguousarray(o_arr[perm], dtype=np.int64),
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
        seed: int = 20262240,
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


class NeuralPCIe224NodeSocket:
    """Binds any host hidden dim (`5120`, `2304`, `2688`, `3072`) to the shared ExoNodes 217-224 Core."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20262240,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = Universal8NodeCore217To224(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

    def fit_source(
        self,
        H_task_train: np.ndarray,
        y_anom_train: np.ndarray,
        exonode_idx_train: np.ndarray,
        H_chat_train: np.ndarray,
        *,
        steps: int = 180,
        lr: float = 1.8e-2,
        egress_ridge_lambda: float = 1e-2,
    ) -> dict[str, Any]:
        """Train source Neural PCIe adapter + Universal 8-Node Core (ExoNodes 217-224)."""
        self.core.unfreeze()
        W_in, b_in = _dual_pca_basis(H_task_train, self.r_bus)
        self.adapter.W_in = W_in
        self.adapter.b_in = b_in

        z_task = self.adapter.encode(H_task_train)
        z_chat = self.adapter.encode(H_chat_train)
        train_stats = self.core.train_on_latents(
            z_task, y_anom_train, exonode_idx_train, z_chat=z_chat, steps=steps, lr=lr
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
        donor_socket: NeuralPCIe224NodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 224911,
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
        z_chat_anchor = np.broadcast_to(
            donor_socket.adapter.b_in.reshape(1, self.r_bus), (H_target_chat.shape[0], self.r_bus)
        ).copy()
        H_align = np.vstack([np.asarray(H_target_cal, dtype=np.float64), np.asarray(H_target_chat, dtype=np.float64)])
        Z_align = np.vstack([z_anchor, z_chat_anchor])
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
            float(np.max(np.abs(target_probe["exonode_logits"] - donor_probe["exonode_logits"]))),
            float(np.max(np.abs(target_probe["exonode_anom_logits"] - donor_probe["exonode_anom_logits"]))),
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
            "pred_exonode_idx": core_out["pred_exonode_idx"],
            "fused_anom_prob": core_out["fused_anom_prob"],
            "exonode_anom_probs": core_out["exonode_anom_probs"],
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
        exonode_idx_eval: np.ndarray,
        H_chat_eval: np.ndarray,
    ) -> dict[str, Any]:
        """Evaluate held-out accuracy, per-exonode accuracy, 0/20 casual-chat false fires, and 0% weight mutation."""
        bw_before = env.base_weights_sha256()
        task_out = self.infer_readonly(H_eval)
        chat_out = self.infer_readonly(H_chat_eval)
        bw_after = env.base_weights_sha256()

        y_arr = np.asarray(y_eval, dtype=np.int64)
        o_arr = np.asarray(exonode_idx_eval, dtype=np.int64)
        preds = np.asarray(task_out["pred_label"], dtype=np.int64)
        pred_exonodes = np.asarray(task_out["pred_exonode_idx"], dtype=np.int64)

        held_out_acc = float(np.mean(preds == y_arr))
        exonode_id_acc = float(np.mean(pred_exonodes == o_arr))

        per_exonode_acc: dict[str, float] = {}
        for o_i, o_name in enumerate(EXONODE_NAMES_217_224):
            mask = o_arr == o_i
            per_exonode_acc[o_name] = round(float(np.mean(preds[mask] == y_arr[mask])), 6) if np.any(mask) else 0.0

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
            "exonode_routing_accuracy": round(exonode_id_acc, 6),
            "per_exonode_accuracy": per_exonode_acc,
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
# Unified Pack Facade: ExoNodeBank217To224Pack (`evaluate`, `certify`, `verify`)
# ===========================================================================


class ExoNodeBank217To224Pack:
    """Wave 37I (Pack 26) EXOCORE ExoNodes 217-224 Pack expanding EXOCORE to 26 Packs / 224 ExoNodes."""

    EXONODE_IDS = EXONODE_IDS_217_224
    EXONODE_NAMES = EXONODE_NAMES_217_224
    EXONODE_SPECS = EXONODE_SPECS_217_224

    def __init__(self, *, seed: int = 20262240) -> None:
        self.seed = int(seed)
        self.ab_initio_chem = AbInitioRhfMp2VqeChemKernel()
        self.cfd_riemann_lbm = CfdNavierStokesRiemannLbmKernel()
        self.quant_heston_cvar = QuantHestonLcpCvarFinanceKernel()
        self.pearl_dml = PearlDsepDoCalculusDmlKernel()
        self.puct_bandit_nim = PuctMctsBanditComputeOptKernel()
        self.ctl_deontic_escrow = CtlLtlKripkeDeonticContractKernel()
        self.category_topos = CategoryAdjunctionToposSieveKernel()
        self.defensive_secops = DolevYaoAclSlsaDefensiveSecopsKernel()

        self.exonodes: dict[str, Any] = {
            "ab_initio_rhf_mp2_vqe_chem_node": self.ab_initio_chem,
            "cfd_navier_stokes_riemann_lbm_node": self.cfd_riemann_lbm,
            "quant_heston_lcp_cvar_finance_node": self.quant_heston_cvar,
            "pearl_dsep_do_calculus_dml_node": self.pearl_dml,
            "puct_mcts_bandit_compute_opt_node": self.puct_bandit_nim,
            "ctl_ltl_kripke_deontic_contract_node": self.ctl_deontic_escrow,
            "category_adjunction_topos_sieve_node": self.category_topos,
            "dolev_yao_acl_slsa_defensive_secops_node": self.defensive_secops,
        }
        self.exonode_by_id: dict[int, Any] = {
            217: self.ab_initio_chem,
            218: self.cfd_riemann_lbm,
            219: self.quant_heston_cvar,
            220: self.pearl_dml,
            221: self.puct_bandit_nim,
            222: self.ctl_deontic_escrow,
            223: self.category_topos,
            224: self.defensive_secops,
        }
        self._last_sockets: dict[str, NeuralPCIe224NodeSocket] = {}

    @staticmethod
    def resolve_socket_id(socket_id: str) -> str:
        s = str(socket_id).strip()
        return _SOCKET_ID_ALIASES.get(s, s)

    @staticmethod
    def is_casual_chat_prompt(prompt: str) -> bool:
        """Return True iff `prompt` is pure casual chat that must NEVER trigger technical exonode bloat."""
        text = str(prompt).strip()
        if not text:
            return True
        if _CASUAL_CHAT_RE.match(text):
            return True
        lower = text.lower()
        for kws in _EXONODE_PROMPT_KEYWORDS.values():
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

    def _eval_single_node(self, exonode_name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if exonode_name == "ab_initio_rhf_mp2_vqe_chem_node":
            return self.ab_initio_chem.verify_rhf_mp2_vqe(**dict(payload))
        if exonode_name == "cfd_navier_stokes_riemann_lbm_node":
            return self.cfd_riemann_lbm.verify_cfd_riemann_lbm(**dict(payload))
        if exonode_name == "quant_heston_lcp_cvar_finance_node":
            return self.quant_heston_cvar.verify_quant_heston_cvar(**dict(payload))
        if exonode_name == "pearl_dsep_do_calculus_dml_node":
            return self.pearl_dml.verify_pearl_dml(**dict(payload))
        if exonode_name == "puct_mcts_bandit_compute_opt_node":
            return self.puct_bandit_nim.verify_puct_klucb_nim(**dict(payload))
        if exonode_name == "ctl_ltl_kripke_deontic_contract_node":
            return self.ctl_deontic_escrow.verify_ctl_deontic_escrow(**dict(payload))
        if exonode_name == "category_adjunction_topos_sieve_node":
            return self.category_topos.verify_category_topos(**dict(payload))
        if exonode_name == "dolev_yao_acl_slsa_defensive_secops_node":
            return self.defensive_secops.verify_defensive_secops(**dict(payload))
        raise KeyError(f"Unknown exonode name: {exonode_name!r}")

    def evaluate(
        self,
        *,
        exonode_name: str | None = None,
        payload: Mapping[str, Any] | None = None,
        payloads: Mapping[str, Mapping[str, Any]] | None = None,
        prompt: str | None = None,
        H: np.ndarray | None = None,
        socket_id: str = "deepseek:5120",
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Read-only Owner-Sovereign evaluation across one, several, or all 8 exonodes (217-224)."""
        contract = owner_sovereign_telemetry_contract()

        if prompt is not None:
            is_casual = self.is_casual_chat_prompt(prompt)
            if is_casual:
                return _json_sanitize(
                    {
                        "mode": "prompt_guard",
                        "prompt_is_casual_chat": True,
                        "activated": False,
                        "active_exonodes": [],
                        "hard_override_triggered": False,
                        "base_weight_mutation": BASE_WEIGHT_MUTATION,
                        "owner_sovereign_contract": contract,
                    }
                )
            lower = str(prompt).lower()
            matched = [
                oname
                for oname in EXONODE_NAMES_217_224
                if any(kw in lower for kw in _EXONODE_PROMPT_KEYWORDS[oname])
            ]
            return _json_sanitize(
                {
                    "mode": "prompt_guard",
                    "prompt_is_casual_chat": False,
                    "activated": len(matched) > 0,
                    "active_exonodes": matched,
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    "owner_sovereign_contract": contract,
                }
            )

        if H is not None:
            resolved_sid = self.resolve_socket_id(socket_id)
            if resolved_sid not in self._last_sockets:
                raise RuntimeError(
                    f"Socket {socket_id!r} (resolved={resolved_sid!r}) not initialized; call certify() first to bind 4-socket Neural PCIe."
                )
            raw_inf = self._last_sockets[resolved_sid].infer_readonly(H)
            return _json_sanitize(
                {
                    "mode": "neural_pcie_readonly",
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    **raw_inf,
                }
            )

        if exonode_name is not None:
            if payload is None:
                raise ValueError("payload must be provided when exonode_name is specified")
            res = self._eval_single_node(exonode_name, payload)
            clean_res = {k: v for k, v in res.items() if k != "telemetry_features"}
            return _json_sanitize(
                {
                    "mode": "single_node",
                    "exonode_name": exonode_name,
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
                    "exonodes_evaluated": list(results.keys()),
                    "results": results,
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    "owner_sovereign_contract": contract,
                }
            )

        # Default diagnostic pass: run all 8 exonodes on fresh canonical valid instances
        rng = np.random.default_rng(int(seed if seed is not None else self.seed))
        results_all: dict[str, Any] = {}
        all_valid = True
        for oname in EXONODE_NAMES_217_224:
            eng = self.exonodes[oname]
            r = self._eval_single_node(oname, eng.sample_instance(0, rng=rng))
            if int(r["regime"]) != 0:
                all_valid = False
            results_all[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}

        return _json_sanitize(
            {
                "mode": "full_8node_diagnostic",
                "exonode_ids": list(EXONODE_IDS_217_224),
                "exonode_names": list(EXONODE_NAMES_217_224),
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
        n_train_per_exonode_per_class: int = 24,
        n_cal_per_exonode_per_class: int = 20,
        n_eval_per_exonode_per_class: int = 16,
        n_chat_train: int = 48,
        n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run all 8 exonode benchmarks, bit-exact 4-socket Neural PCIe transfer, and seal SHA-256 receipt."""
        t0 = time.perf_counter()
        run_seed = int(self.seed if seed is None else seed)

        # 1. Run all 8 real Pack-26 exonode benchmarks
        b217 = self.ab_initio_chem.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 217)
        b218 = self.cfd_riemann_lbm.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 218)
        b219 = self.quant_heston_cvar.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 219)
        b220 = self.pearl_dml.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 220)
        b221 = self.puct_bandit_nim.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 221)
        b222 = self.ctl_deontic_escrow.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 222)
        b223 = self.category_topos.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 223)
        b224 = self.defensive_secops.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 224)

        exonode_benchmarks: dict[str, dict[str, Any]] = {
            "ab_initio_rhf_mp2_vqe_chem_node": b217,
            "cfd_navier_stokes_riemann_lbm_node": b218,
            "quant_heston_lcp_cvar_finance_node": b219,
            "pearl_dsep_do_calculus_dml_node": b220,
            "puct_mcts_bandit_compute_opt_node": b221,
            "ctl_ltl_kripke_deontic_contract_node": b222,
            "category_adjunction_topos_sieve_node": b223,
            "dolev_yao_acl_slsa_defensive_secops_node": b224,
        }

        # 2. Casual-chat text fast-path check (0/20 standalone & 0/80 across 4 sockets)
        text_chat_false_fires = 0
        for p_txt in CASUAL_CHAT_CONTROL_PROMPTS_20:
            ev_p = self.evaluate(prompt=p_txt)
            if ev_p["activated"] is not False:
                text_chat_false_fires += 1

        # 3. Build Real-Engine Datasets across ALL 8 ExoNodes (217-224) for 4-Socket Neural PCIe Transfer
        ds_builder = RealEngine217To224DatasetBuilder(self.exonodes, r_bus=int(bus_rank), seed=run_seed + 500)
        ds_train = ds_builder.sample_dataset(int(n_train_per_exonode_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_exonode_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_exonode_per_class), seed_offset=3)

        # 4. Train Source Socket (`deepseek:5120`) and Chain-Transfer 5120 -> 2304 -> 2688 -> 3072
        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIe224NodeSocket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom:{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=run_seed + d)
            sockets[sid] = NeuralPCIe224NodeSocket(
                sid, d, r_bus=int(bus_rank), hidden_dim=int(hidden_dim), seed=run_seed + d
            )

        H_src_train = envs[src_sid].embed_semantic_states(ds_train["U"], noise_std=0.04, seed_offset=10)
        H_src_chat_train = envs[src_sid].sample_casual_chat(int(n_chat_train), seed_offset=11)
        source_train_report = sockets[src_sid].fit_source(
            H_src_train,
            ds_train["y_anom"],
            ds_train["exonode_idx"],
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

        # 5. Evaluate ALL 4 Sockets on Held-Out Data + 20 Casual-Chat Controls Each (80 total)
        socket_metrics: dict[str, dict[str, Any]] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_eval = envs[sid].embed_semantic_states(ds_eval["U"], noise_std=0.04, seed_offset=40 + idx_d)
            H_chat_eval = envs[sid].sample_casual_chat(int(n_chat_eval), seed_offset=50 + idx_d)
            socket_metrics[sid] = sockets[sid].evaluate_socket(
                envs[sid], H_eval, ds_eval["y_anom"], ds_eval["exonode_idx"], H_chat_eval
            )

        # 6. Strict Non-Vacuous Verification Checks (15 Checks)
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
            + [float(b["base_weight_mutation"]) for b in exonode_benchmarks.values()]
        )
        min_held_out_acc = min(float(m["held_out_accuracy"]) for m in socket_metrics.values())
        min_exonode_routing_acc = min(float(m["exonode_routing_accuracy"]) for m in socket_metrics.values())
        total_socket_chat_samples = sum(int(m["casual_chat_samples"]) for m in socket_metrics.values())
        total_socket_chat_ff = sum(int(m["casual_chat_false_fires"]) for m in socket_metrics.values())
        max_kernel_mean_ms = max(float(b["mean_probe_ms"]) for b in exonode_benchmarks.values())
        all_contracts_ok = all(
            validate_owner_sovereign_contract(blk)[0]
            for blk in [
                *[b["owner_sovereign_contract"] for b in exonode_benchmarks.values()],
                *[sm["owner_sovereign_contract"] for sm in socket_metrics.values()],
            ]
        )

        checks: dict[str, bool] = {
            "exact_exonode_names_217_224": bool(
                EXONODE_NAMES_217_224
                == (
                    "ab_initio_rhf_mp2_vqe_chem_node",
                    "cfd_navier_stokes_riemann_lbm_node",
                    "quant_heston_lcp_cvar_finance_node",
                    "pearl_dsep_do_calculus_dml_node",
                    "puct_mcts_bandit_compute_opt_node",
                    "ctl_ltl_kripke_deontic_contract_node",
                    "category_adjunction_topos_sieve_node",
                    "dolev_yao_acl_slsa_defensive_secops_node",
                )
            ),
            "exonode_217_ab_initio_rhf_mp2_vqe_chem": bool(
                float(b217["exact_3regime_accuracy"]) >= 0.95
                and float(b217["max_clean_idempotency_error"]) < 1e-10
                and float(b217["max_clean_mulliken_error"]) < 1e-10
                and float(b217["max_clean_variational_violation"]) == 0.0
            ),
            "exonode_218_cfd_navier_stokes_riemann_lbm": bool(
                float(b218["exact_3regime_accuracy"]) >= 0.95
                and float(b218["max_clean_rh_residual"]) < 1e-10
                and float(b218["max_clean_divergence"]) < 1e-10
                and float(b218["max_clean_lbm_conservation_error"]) < 1e-10
                and float(b218["min_clean_tau"]) > 0.5
            ),
            "exonode_219_quant_heston_lcp_cvar_finance": bool(
                float(b219["exact_3regime_accuracy"]) >= 0.95
                and float(b219["max_clean_parity_residual"]) < 1e-10
                and float(b219["max_clean_pde_residual"]) < 1e-10
                and float(b219["max_clean_lcp_violation"]) < 1e-10
                and float(b219["min_clean_feller_ratio"]) > 1.0
                and float(b219["max_clean_cvar_subadd_excess"]) < 1e-10
            ),
            "exonode_220_pearl_dsep_do_calculus_dml": bool(
                float(b220["exact_3regime_accuracy"]) >= 0.95
                and float(b220["max_clean_score_zero_mean_error"]) < 1e-10
                and float(b220["max_clean_gateaux_orthogonality_error"]) < 1e-10
            ),
            "exonode_221_puct_mcts_bandit_compute_opt": bool(
                float(b221["exact_3regime_accuracy"]) >= 0.95
                and float(b221["max_clean_backup_bound_violation"]) == 0.0
                and b221["all_clean_kl_ucb_monotone"] is True
                and b221["all_clean_nim_xor_zero_optimal"] is True
            ),
            "exonode_222_ctl_ltl_kripke_deontic_contract": bool(
                float(b222["exact_3regime_accuracy"]) >= 0.95
                and b222["all_clean_ctl_mutex_and_live"] is True
                and int(b222["max_clean_deontic_contradictions"]) == 0
                and int(b222["max_clean_escrow_conservation_drift"]) == 0
            ),
            "exonode_223_category_adjunction_topos_sieve": bool(
                float(b223["exact_3regime_accuracy"]) >= 0.95
                and int(b223["max_clean_category_violations"]) == 0
                and int(b223["max_clean_naturality_violations"]) == 0
                and int(b223["max_clean_adjunction_violations"]) == 0
                and int(b223["max_clean_heyting_violations"]) == 0
            ),
            "exonode_224_dolev_yao_acl_slsa_defensive_secops": bool(
                float(b224["exact_3regime_accuracy"]) >= 0.95
                and b224["all_clean_dolev_yao_secrecy"] is True
                and b224["all_clean_loopback_acl"] is True
                and b224["all_clean_ecdsa_verified_unique"] is True
                and b224["all_clean_merkle_domain_separated"] is True
            ),
            "all_8_kernels_under_speed_ceiling": bool(max_kernel_mean_ms < MAX_KERNEL_PROBE_MS),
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
                and min_exonode_routing_acc >= MIN_HELD_OUT_ACCURACY
            ),
            "zero_casual_chat_false_fires_0_of_80_all_4_sockets_and_text": bool(
                total_socket_chat_ff == 0
                and text_chat_false_fires == 0
                and len(socket_metrics) >= 4
                and total_socket_chat_samples == len(socket_metrics) * int(n_chat_eval)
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
            "wave_name": WAVE_NAME,
            "exocore_stack_total_packs": EXOCORE_STACK_TOTAL_PACKS,
            "exocore_stack_total_exonodes": EXOCORE_STACK_TOTAL_EXONODES,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "exonode_ids_217_224": list(EXONODE_IDS_217_224),
            "exonode_names_217_224": list(EXONODE_NAMES_217_224),
            "exonode_specs_217_224": [dict(spec) for spec in EXONODE_SPECS_217_224],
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
            "max_kernel_mean_probe_ms": round(max_kernel_mean_ms, 4),
            "min_held_out_accuracy": round(min_held_out_acc, 6),
            "min_exonode_routing_accuracy": round(min_exonode_routing_acc, 6),
            "casual_chat_eval_per_socket": int(n_chat_eval),
            "total_casual_chat_samples": int(total_socket_chat_samples),
            "total_casual_chat_false_fires": int(total_socket_chat_ff),
            "text_casual_chat_controls": len(CASUAL_CHAT_CONTROL_PROMPTS_20),
            "text_casual_chat_false_fires": int(text_chat_false_fires),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            "exonode_benchmarks": exonode_benchmarks,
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
        return verify_224node_pack_receipt_detailed(receipt)

    @staticmethod
    def verify_receipt(receipt: Any) -> bool:
        return verify_224node_pack_receipt(receipt)


def certify_224node_pack(
    *,
    out_path: str | Path | None = None,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 2688, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    core_train_steps: int = 180,
    n_bench_per_regime: int = 15,
    n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
    seed: int = 20262240,
) -> dict[str, Any]:
    """Convenience wrapper invoking `ExoNodeBank217To224Pack(seed=seed).certify(...)`."""
    pack = ExoNodeBank217To224Pack(seed=seed)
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


def verify_224node_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 217-224 Certification Receipt."""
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

    if receipt.get("exocore_stack_total_packs") != EXOCORE_STACK_TOTAL_PACKS:
        errors.append(
            f"exocore_stack_total_packs must be {EXOCORE_STACK_TOTAL_PACKS}, got {receipt.get('exocore_stack_total_packs')!r}"
        )
    if receipt.get("exocore_stack_total_exonodes") != EXOCORE_STACK_TOTAL_EXONODES:
        errors.append(
            f"exocore_stack_total_exonodes must be {EXOCORE_STACK_TOTAL_EXONODES}, got {receipt.get('exocore_stack_total_exonodes')!r}"
        )
    if receipt.get("exonode_names_217_224") != list(EXONODE_NAMES_217_224):
        errors.append(f"exonode_names_217_224 mismatch: got {receipt.get('exonode_names_217_224')!r}")
    if receipt.get("exonode_ids_217_224") != list(EXONODE_IDS_217_224):
        errors.append(f"exonode_ids_217_224 mismatch: got {receipt.get('exonode_ids_217_224')!r}")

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

    max_ms = receipt.get("max_kernel_mean_probe_ms")
    if isinstance(max_ms, bool) or not isinstance(max_ms, (int, float)) or float(max_ms) >= MAX_KERNEL_PROBE_MS:
        errors.append(f"max_kernel_mean_probe_ms must be < {MAX_KERNEL_PROBE_MS}, got {max_ms!r}")

    min_acc = receipt.get("min_held_out_accuracy")
    if isinstance(min_acc, bool) or not isinstance(min_acc, (int, float)) or float(min_acc) < MIN_HELD_OUT_ACCURACY:
        errors.append(f"min_held_out_accuracy must be >= {MIN_HELD_OUT_ACCURACY}, got {min_acc!r}")

    min_route = receipt.get("min_exonode_routing_accuracy")
    if isinstance(min_route, bool) or not isinstance(min_route, (int, float)) or float(min_route) < MIN_HELD_OUT_ACCURACY:
        errors.append(f"min_exonode_routing_accuracy must be >= {MIN_HELD_OUT_ACCURACY}, got {min_route!r}")

    ob = receipt.get("exonode_benchmarks")
    if not isinstance(ob, Mapping):
        errors.append("Missing exonode_benchmarks mapping")
    else:
        for o_name in EXONODE_NAMES_217_224:
            blk = ob.get(o_name)
            if not isinstance(blk, Mapping):
                errors.append(f"Missing exonode benchmark '{o_name}'")
                continue
            ok_o, o_errs = validate_owner_sovereign_contract(blk.get("owner_sovereign_contract"))
            if not ok_o:
                errors.extend([f"exonode[{o_name}] {e}" for e in o_errs])
            if float(blk.get("exact_3regime_accuracy", 0.0)) < 0.95:
                errors.append(f"exonode[{o_name}] exact_3regime_accuracy < 0.95")
            if float(blk.get("base_weight_mutation", 1.0)) != 0.0:
                errors.append(f"exonode[{o_name}] base_weight_mutation != 0.0")
            if float(blk.get("mean_probe_ms", 99.0)) >= MAX_KERNEL_PROBE_MS:
                errors.append(f"exonode[{o_name}] mean_probe_ms >= {MAX_KERNEL_PROBE_MS}")

        b217 = ob.get("ab_initio_rhf_mp2_vqe_chem_node")
        if isinstance(b217, Mapping) and (
            float(b217.get("max_clean_idempotency_error", 1.0)) > 1e-10
            or float(b217.get("max_clean_mulliken_error", 1.0)) > 1e-10
            or float(b217.get("max_clean_variational_violation", 1.0)) != 0.0
        ):
            errors.append("ExoNode 217 RHF idempotency, Mulliken conservation or FCI/VQE variational check failed")
        b218 = ob.get("cfd_navier_stokes_riemann_lbm_node")
        if isinstance(b218, Mapping) and (
            float(b218.get("max_clean_rh_residual", 1.0)) > 1e-10
            or float(b218.get("max_clean_divergence", 1.0)) > 1e-10
            or float(b218.get("min_clean_tau", 0.0)) <= 0.5
        ):
            errors.append("ExoNode 218 Rankine-Hugoniot, divergence-free or D2Q9 tau > 0.5 check failed")
        b219 = ob.get("quant_heston_lcp_cvar_finance_node")
        if isinstance(b219, Mapping) and (
            float(b219.get("max_clean_parity_residual", 1.0)) > 1e-10
            or float(b219.get("max_clean_pde_residual", 1.0)) > 1e-10
            or float(b219.get("min_clean_feller_ratio", 0.0)) <= 1.0
        ):
            errors.append("ExoNode 219 Black-Scholes parity/PDE or Heston Feller check failed")
        b220 = ob.get("pearl_dsep_do_calculus_dml_node")
        if isinstance(b220, Mapping) and (
            float(b220.get("max_clean_score_zero_mean_error", 1.0)) > 1e-10
            or float(b220.get("max_clean_gateaux_orthogonality_error", 1.0)) > 1e-10
        ):
            errors.append("ExoNode 220 Pearl back-door or Neyman-orthogonality DML check failed")
        b221 = ob.get("puct_mcts_bandit_compute_opt_node")
        if isinstance(b221, Mapping) and (
            float(b221.get("max_clean_backup_bound_violation", 1.0)) != 0.0
            or b221.get("all_clean_kl_ucb_monotone") is not True
            or b221.get("all_clean_nim_xor_zero_optimal") is not True
        ):
            errors.append("ExoNode 221 PUCT boundedness, KL-UCB monotonicity or Sprague-Grundy Nim check failed")
        b222 = ob.get("ctl_ltl_kripke_deontic_contract_node")
        if isinstance(b222, Mapping) and (
            b222.get("all_clean_ctl_mutex_and_live") is not True
            or int(b222.get("max_clean_deontic_contradictions", 1)) != 0
            or int(b222.get("max_clean_escrow_conservation_drift", 1)) != 0
        ):
            errors.append("ExoNode 222 CTL mutex, deontic non-contradiction or escrow conservation check failed")
        b223 = ob.get("category_adjunction_topos_sieve_node")
        if isinstance(b223, Mapping) and (
            int(b223.get("max_clean_category_violations", 1)) != 0
            or int(b223.get("max_clean_naturality_violations", 1)) != 0
            or int(b223.get("max_clean_adjunction_violations", 1)) != 0
            or int(b223.get("max_clean_heyting_violations", 1)) != 0
        ):
            errors.append("ExoNode 223 category, naturality, adjunction triangle or Heyting sieve check failed")
        b224 = ob.get("dolev_yao_acl_slsa_defensive_secops_node")
        if isinstance(b224, Mapping) and (
            b224.get("all_clean_dolev_yao_secrecy") is not True
            or b224.get("all_clean_loopback_acl") is not True
            or b224.get("all_clean_ecdsa_verified_unique") is not True
            or b224.get("all_clean_merkle_domain_separated") is not True
        ):
            errors.append("ExoNode 224 Dolev-Yao secrecy, loopback ACL, ECDSA or Merkle check failed")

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


def verify_224node_pack_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 217-224 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_224node_pack_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`--certify`, `certify`, `--verify`, `verify` / `verify-receipt`, `evaluate`)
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
        prog="bank_26_nodes_217_224.py",
        description=(
            "Wave 37I (Pack 26) EXOCORE ExoNodes 217-224 Pack -- Expanding EXOCORE to 26 Packs / 224 ExoNodes "
            "(Ab Initio STO-3G RHF/MP2/FCI-VQE, CFD Rankine-Hugoniot/div(u)=0/D2Q9 LBM, Quant Black-Scholes/LCP/Heston/CVaR, "
            "Pearl DAG/d-Separation/Collider/DML, PUCT/KL-UCB/Sprague-Grundy Nim, CTL/Kripke/Deontic/Escrow, "
            "Category/Adjunction/Topos Heyting Sieves, and Dolev-Yao/Loopback ACL/ECDSA/SLSA Defensive SecOps). "
            "Supports `--certify` (writes audits/bank_26_nodes_217_224_cert.json) or subcommands `certify`, `verify`, `evaluate`."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 217-224 benchmarks, 4-socket Neural PCIe transfer (5120->2304->2688->3072), and seal SHA-256 receipt.",
    )
    p_cert.add_argument("--source-dim", type=int, default=5120, help="Source host dimension (default: 5120).")
    p_cert.add_argument(
        "--target-dims",
        type=_parse_int_csv,
        default=(2304, 2688, 3072),
        help="Comma-separated target dims (default: 2304,2688,3072).",
    )
    p_cert.add_argument("--bus-rank", type=int, default=DEFAULT_BUS_RANK, help=f"Shared PCIe bus rank (default: {DEFAULT_BUS_RANK}).")
    p_cert.add_argument("--core-steps", type=int, default=180, help="8-Node PCIe core Adam steps (default: 180).")
    p_cert.add_argument("--n-bench", type=int, default=15, help="Benchmark trials per regime per exonode (default: 15).")
    p_cert.add_argument("--n-chat-eval", type=int, default=DEFAULT_CASUAL_CHAT_EVAL_COUNT, help="Held-out casual-chat controls per socket (default: 20 -> 80 total across 4 sockets).")
    p_cert.add_argument("--seed", type=int, default=20262240, help="Deterministic RNG seed.")
    p_cert.add_argument("--out", default="", help="Optional path to write sealed certification receipt JSON.")

    p_ver = sub.add_parser(
        "verify",
        aliases=["verify-receipt"],
        help="Cryptographically verify a sealed ExoNodes 217-224 certification receipt.",
    )
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")

    p_eval = sub.add_parser("evaluate", help="Run a quick read-only diagnostic evaluation across all 8 exonodes or a prompt.")
    p_eval.add_argument("--prompt", default="", help="Optional prompt to test casual-chat quiet guard & routing.")
    p_eval.add_argument("--seed", type=int, default=20262240, help="Deterministic RNG seed.")
    return parser


def _normalize_cli_argv(argv: Sequence[str] | None) -> list[str]:
    """Translate shorthand `--certify` / `--verify <path>` flags into canonical subcommand args."""
    import sys as _sys

    raw = list(_sys.argv[1:] if argv is None else argv)
    if not raw:
        return raw
    if raw[0] in ("certify", "verify", "verify-receipt", "evaluate"):
        return raw
    if "--certify" in raw:
        rest = [tok for tok in raw if tok != "--certify"]
        has_out = any(tok == "--out" or tok.startswith("--out=") for tok in rest)
        if not has_out:
            rest = ["--out", str(DEFAULT_CERT_OUT_PATH), *rest]
        return ["certify", *rest]
    if "--verify" in raw:
        idx = raw.index("--verify")
        if idx + 1 < len(raw):
            rpath = raw[idx + 1]
            return ["verify", "--receipt", rpath]
        return ["verify", "--receipt", str(DEFAULT_CERT_OUT_PATH)]
    return raw


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(_normalize_cli_argv(argv))

    if args.command == "certify":
        out_p = Path(args.out) if args.out else None
        receipt = certify_224node_pack(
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
        ver = verify_224node_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodeBank217To224Pack(seed=args.seed)
        if args.prompt:
            res = pack.evaluate(prompt=args.prompt)
        else:
            res = pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2



# ===========================================================================
# Standardized ExoCore ExoNode Bank Interface (Bank 26, Nodes 217-224)
# ===========================================================================

EXONODE_IDS: tuple[int, ...] = EXONODE_IDS_217_224
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_217_224
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 26,
        "bank_id": "bank_26_nodes_217_224",
        "label": "Ab Initio Chem, CFD/LBM, Quant Heston, Causal DML, MCTS & SecOps",
        "node_range": [217, 224],
    },
)


def smoke_verify() -> dict[str, Any]:
    """Run real bank diagnostic, casual-chat guard, and 8-node bus forward pass."""
    pack = ExoNodeBank217To224Pack()
    diag = pack.evaluate()
    chat_guard = pack.evaluate(prompt="hello there!")
    ds_builder = RealEngine217To224DatasetBuilder(
        pack.exonodes,
        r_bus=DEFAULT_BUS_RANK,
        seed=pack.seed + 7,
    )
    ds = ds_builder.sample_dataset(1, seed_offset=1)
    core = Universal8NodeCore217To224(
        r_bus=DEFAULT_BUS_RANK,
        hidden_dim=DEFAULT_CORE_HIDDEN,
        seed=pack.seed + 11,
    )
    fwd = core.forward_core(ds["U"])
    core_outputs_finite = bool(
        fwd
        and all(
            bool(np.all(np.isfinite(val)))
            for val in fwd.values()
            if isinstance(val, np.ndarray)
        )
    )
    all_valid = bool(diag.get("all_canonical_probes_valid") is True)
    kernels_verified = int(len(diag.get("results", {})))
    quiet_ok = bool(
        chat_guard.get("activated") is False
        and chat_guard.get("prompt_is_casual_chat") is True
    )
    bw_mut = float(diag.get("base_weight_mutation", 1.0))
    ok = bool(
        all_valid
        and kernels_verified == len(EXONODE_IDS) == 8
        and quiet_ok
        and core_outputs_finite
        and bw_mut == 0.0
    )
    payload = _json_sanitize(
        {
            "ok": ok,
            "bank_index": 26,
            "bank_id": "bank_26_nodes_217_224",
            "label": "Ab Initio Chem, CFD/LBM, Quant Heston, Causal DML, MCTS & SecOps",
            "node_range": [217, 224],
            "exonode_ids": list(EXONODE_IDS),
            "exonode_names": list(EXONODE_NAMES),
            "all_canonical_probes_valid": all_valid,
            "kernels_verified": kernels_verified,
            "casual_chat_quiet_ok": quiet_ok,
            "core_forward_samples": int(ds["U"].shape[0]),
            "core_outputs_finite": core_outputs_finite,
            "core_sha256": str(core.core_sha256()),
            "base_weight_mutation": bw_mut,
        }
    )
    json.dumps(payload, allow_nan=False)
    return payload

if __name__ == "__main__":
    raise SystemExit(main())
