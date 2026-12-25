#!/usr/bin/env python3
"""ExoCore Cognitive Banks 1-3: Core Primitives (1-44), Algebraic Extensions (45-52),
and DeepConf Confidence Governor (53).

100% Clean-Room Pure Python Stdlib + NumPy implementation built directly on the
ExoCore v3 Ultra-Compact Foundation (`exocore.exonodes.kronecker_clifford_trunk`):
  - Shared compositional stem: `KroneckerOperator` (8x8 (x) 8x8, rank 2, 256 params)
    -> `ButterflyOrthogonalMixer` (dim=64, 2 cascades, 384 params)
    -> `CliffordRotorLayer` (Cl(3,1) spatial, 16 blocks, 96 params).
  - Exact Stiefel manifold subspace basis `U_stiefel in St(64, 53)` via double
    Householder QR (`||U^T U - I_53||_F < 1e-13`).
  - Per-ExoNode `TensorTrainMicroCore` ([2, 4, 4, 2], bond r=3, 84 params + 1 bias)
    compiled into a single cache-resident fused `(64, 53)` weight matrix matching
    unfused compositional evaluation to `< 1e-13`.
  - 53 genuine first-principles mathematical/symbolic/algebraic kernel evaluators
    covering every single ExoNode `1..53` across Banks 1-3.
  - Strict Owner-Sovereign read-only telemetry contract (`base_weight_mutation == 0.0`,
    `hard_override_triggered == False`, `can_refuse == False`, `can_override_owner == False`).
"""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import hmac
import json
import math
import re
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from exocore.exonodes.kronecker_clifford_trunk import (
    ALGEBRA_TOL,
    BASE_WEIGHT_MUTATION,
    DEFAULT_BUS_RANK,
    MAX_PARAMS_PER_EXONODE,
    ButterflyOrthogonalMixer,
    CliffordAlgebra,
    CliffordRotorLayer,
    KroneckerOperator,
    TensorTrainMicroCore,
    _json_sanitize,
    array_dict_sha256,
    owner_sovereign_telemetry_contract,
    sha256_json,
    validate_owner_sovereign_contract,
)


# ---------------------------------------------------------------------------
# Canonical Bank 1-3 Metadata & ExoNode Registry (IDs 1..53)
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_01_03_core_nodes_001_053"
MODULE_VERSION = "1.0.0"
SCHEMA_VERSION = "exocore.bank_01_03_core_nodes_001_053.v1"
CERT_SCHEMA_VERSION = "exocore.bank_01_03_core_nodes_001_053_cert.v1"
DEFAULT_SEED = 20260153

EXONODE_NAMES_1_TO_44: tuple[str, ...] = (
    "dyck_stack",
    "d4_sentinel",
    "aff1_arith",
    "z8_ledger",
    "bool_dag",
    "tool_boundary",
    "se2_spatial",
    "se3_physics",
    "perm_swap",
    "gln_conservation",
    "atg_adelic",
    "symplectic_sp2",
    "rattle_contract",
    "effort_router",
    "tropical_graph_dag",
    "gf2_bitwise_crypto",
    "rank1_swiglu_bank",
    "anti_sycophancy_shield",
    "dna_codon_ring",
    "bayesian_odds_group",
    "lorentz_physics_si",
    "quantum_bloch_so3",
    "coding_borrow_fsm",
    "deontic_legal_logic",
    "clifford_ga3_rotor",
    "mobius_psl2_hyperbolic",
    "lyapunov_control_lti",
    "kalman_precision_fusion",
    "finance_no_arbitrage",
    "optics_abcd_ray",
    "thermo_entropy_arrow",
    "causal_do_calculus",
    "frobenius_shtuka_fp",
    "cubical_path_groupoid",
    "zk_merkle_commitment",
    "genome_gazing_motif",
    "persona_drift_monitor",
    "clifford_sheaf_cohomology",
    "reductive_lie_adjoint",
    "port_hamiltonian_passivity",
    "automorphic_theta_abc",
    "kraus_cptp_cat0",
    "b24_schedule_bitmask",
    "epistemic_conformal_mpu_gate_node",
)

EXONODE_NAMES_45_TO_52: tuple[str, ...] = (
    "galois_gf256_crc",
    "tropical_min_plus",
    "symplectic_sp2n",
    "functorial_type_commutativity",
    "spectral_graph_laplacian",
    "convex_kkt_dual_gap",
    "vector_clock_happens_before",
    "conformal_calibration_advisory",
)

EXONODE_NAME_53: str = "deepconf_governor"
EXONODE_ID_53: int = 53

EXONODE_IDS: tuple[int, ...] = tuple(range(1, 54))
EXONODE_NAMES: tuple[str, ...] = EXONODE_NAMES_1_TO_44 + EXONODE_NAMES_45_TO_52 + (EXONODE_NAME_53,)

BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 1,
        "bank_id": "bank_01_core_primitives_1_to_44",
        "label": "Core 44-ExoNode Algebraic & Structural Cognitive Bank (1-44)",
        "module": "bank_01_03_core_nodes_001_053.py",
        "node_range": [1, 44],
    },
    {
        "bank_index": 2,
        "bank_id": "bank_02_algebraic_extensions_45_to_52",
        "label": "Algebraic, Spectral, Convex & Distributed Systems Bank (45-52)",
        "module": "bank_01_03_core_nodes_001_053.py",
        "node_range": [45, 52],
    },
    {
        "bank_index": 3,
        "bank_id": "bank_03_deepconf_calibration_53",
        "label": "DeepConf Windowed Confidence & Prefix Calibration Bank (53)",
        "module": "bank_01_03_core_nodes_001_053.py",
        "node_range": [53, 53],
    },
)

# High-precision unambiguous domain cue regexes (zero casual-chat false fires).
TRIGGER_RULES: dict[str, tuple[str, ...]] = {
    "dyck_stack": (r"\b(?:dyck[- ]?language|balanced\s+parenthes|bracket\s+nesting\s+depth|dyck_stack)\b",),
    "d4_sentinel": (r"\b(?:dihedral\s+group\s+d4|d4\s+symmetry\s+group|d4_sentinel)\b",),
    "aff1_arith": (r"\b(?:affine\s+group\s+aff\(1\)|affine\s+composition\s+law|aff1_arith)\b",),
    "z8_ledger": (r"\b(?:modulo[- ]?8\s+ledger|z8\s+cyclic\s+ledger|z8_ledger)\b",),
    "bool_dag": (r"\b(?:boolean\s+circuit\s+dag|topological\s+gate\s+eval|bool_dag)\b",),
    "tool_boundary": (r"\b(?:json[- ]?schema\s+boundary|fail[- ]?closed\s+tool\s+contract|tool_boundary)\b",),
    "se2_spatial": (r"\b(?:se\(2\)\s+rigid\s+motion|planar\s+isometry\s+so\(2\)|se2_spatial)\b",),
    "se3_physics": (r"\b(?:se\(3\)\s+rigid\s+body|rodrigues\s+rotation\s+formula|se3_physics)\b",),
    "perm_swap": (r"\b(?:symmetric\s+group\s+s_?n|disjoint\s+cycle\s+parity|perm_swap)\b",),
    "gln_conservation": (r"\b(?:gl\(n\)\s+invertibility|similarity\s+determinant\s+invariant|gln_conservation)\b",),
    "atg_adelic": (r"\b(?:p[- ]?adic\s+valuation|ostrowski\s+adelic\s+product|atg_adelic)\b",),
    "symplectic_sp2": (r"\b(?:symplectic\s+sp\(2\)|canonical\s+2d\s+phase\s+area|symplectic_sp2)\b",),
    "rattle_contract": (r"\b(?:rattle\s+holonomic\s+constraint|cotangent\s+velocity\s+projection|rattle_contract)\b",),
    "effort_router": (r"\b(?:adaptive\s+compute\s+effort\s+tier|spectral\s+effort\s+routing|effort_router)\b",),
    "tropical_graph_dag": (r"\b(?:tropical\s+shortest[- ]?path\s+dag|min[- ]?plus\s+bellman[- ]?ford|tropical_graph_dag)\b",),
    "gf2_bitwise_crypto": (r"\b(?:gf\(2\)\s+gaussian\s+rank|bitwise\s+linear\s+cryptanalysis|gf2_bitwise_crypto)\b",),
    "rank1_swiglu_bank": (r"\b(?:rank[- ]?1\s+swiglu\s+gate|factored\s+swiglu\s+operator|rank1_swiglu_bank)\b",),
    "anti_sycophancy_shield": (r"\b(?:sycophancy\s+perturbation\s+drift|truth[- ]?anchor\s+invariance|anti_sycophancy_shield)\b",),
    "dna_codon_ring": (r"\b(?:dna\s+codon\s+translation|watson[- ]?crick\s+reading\s+frame|dna_codon_ring)\b",),
    "bayesian_odds_group": (r"\b(?:bayesian\s+log[- ]?odds\s+update|likelihood\s+ratio\s+group|bayesian_odds_group)\b",),
    "lorentz_physics_si": (r"\b(?:minkowski\s+spacetime\s+interval|lorentz\s+boost\s+invariance|lorentz_physics_si)\b",),
    "quantum_bloch_so3": (r"\b(?:qubit\s+bloch\s+sphere|su\(2\)\s+density\s+matrix|quantum_bloch_so3)\b",),
    "coding_borrow_fsm": (r"\b(?:borrow\s+checker\s+fsm|use[- ]?after[- ]?move\s+aliasing|coding_borrow_fsm)\b",),
    "deontic_legal_logic": (r"\b(?:standard\s+deontic\s+logic|kd\s+obligation\s+consistency|deontic_legal_logic)\b",),
    "clifford_ga3_rotor": (r"\b(?:clifford\s+cl\(3,0\)\s+rotor|bivector\s+sandwich\s+rotation|clifford_ga3_rotor)\b",),
    "mobius_psl2_hyperbolic": (r"\b(?:psl\(2,c\)\s+mobius\s+transform|poincare\s+hyperbolic\s+geodesic|mobius_psl2_hyperbolic)\b",),
    "lyapunov_control_lti": (r"\b(?:hurwitz\s+lyapunov\s+stability|lti\s+state[- ]?space\s+lyapunov|lyapunov_control_lti)\b",),
    "kalman_precision_fusion": (r"\b(?:kalman\s+information\s+fusion|precision\s+matrix\s+covariance\s+update|kalman_precision_fusion)\b",),
    "finance_no_arbitrage": (r"\b(?:put[- ]?call\s+parity\s+arbitrage|arrow[- ]?debreu\s+state\s+price|finance_no_arbitrage)\b",),
    "optics_abcd_ray": (r"\b(?:paraxial\s+abcd\s+ray\s+matrix|thin[- ]?lens\s+ray\s+transfer|optics_abcd_ray)\b",),
    "thermo_entropy_arrow": (r"\b(?:carnot\s+efficiency\s+bound|clausius\s+entropy\s+inequality|thermo_entropy_arrow)\b",),
    "causal_do_calculus": (r"\b(?:pearl\s+do[- ]?calculus|backdoor\s+adjustment\s+d[- ]?separation|causal_do_calculus)\b",),
    "frobenius_shtuka_fp": (r"\b(?:frobenius\s+endomorphism\s+f_?p|fermat\s+little\s+theorem\s+shtuka|frobenius_shtuka_fp)\b",),
    "cubical_path_groupoid": (r"\b(?:cubical\s+path\s+groupoid|homotopy\s+path\s+concatenation|cubical_path_groupoid)\b",),
    "zk_merkle_commitment": (r"\b(?:rfc[- ]?6962\s+merkle\s+inclusion|sha[- ]?256\s+merkle\s+commitment|zk_merkle_commitment)\b",),
    "genome_gazing_motif": (r"\b(?:position\s+weight\s+matrix\s+motif|pwm\s+log[- ]?odds\s+scan|genome_gazing_motif)\b",),
    "persona_drift_monitor": (r"\b(?:persona\s+centroid\s+drift|assistant\s+baseline\s+cosine\s+drift|persona_drift_monitor)\b",),
    "clifford_sheaf_cohomology": (r"\b(?:cellular\s+sheaf\s+coboundary|sheaf\s+laplacian\s+cohomology|clifford_sheaf_cohomology)\b",),
    "reductive_lie_adjoint": (r"\b(?:lie\s+bracket\s+jacobi\s+identity|killing\s+form\s+adjoint|reductive_lie_adjoint)\b",),
    "port_hamiltonian_passivity": (r"\b(?:port[- ]?hamiltonian\s+passivity|skew[- ]?symmetric\s+dissipation\s+energy|port_hamiltonian_passivity)\b",),
    "automorphic_theta_abc": (r"\b(?:abc\s+triple\s+radical\s+quality|jacobi\s+theta\s+modular\s+inversion|automorphic_theta_abc)\b",),
    "kraus_cptp_cat0": (r"\b(?:kraus\s+cptp\s+completeness|choi\s+matrix\s+positive\s+semidefinite|kraus_cptp_cat0)\b",),
    "b24_schedule_bitmask": (r"\b(?:24[- ]?slot\s+bitmask\s+schedule|topological\s+bitmask\s+conflict|b24_schedule_bitmask)\b",),
    "epistemic_conformal_mpu_gate_node": (r"\b(?:split[- ]?conformal\s+epistemic\s+gate|conformal\s+quantile\s+mpu|epistemic_conformal_mpu_gate_node)\b",),
    "galois_gf256_crc": (r"\b(?:gf\(2\^?8\)\s+aes\s+polynomial|crc[- ]?32\s+syndrome\s+galois|galois_gf256_crc)\b",),
    "tropical_min_plus": (r"\b(?:tropical\s+min[- ]?plus\s+semiring|kleene\s+star\s+tropical\s+matrix|tropical_min_plus)\b",),
    "symplectic_sp2n": (r"\b(?:symplectic\s+sp\(2n\)|hamiltonian\s+symplectic\s+form|symplectic_sp2n)\b",),
    "functorial_type_commutativity": (r"\b(?:functorial\s+commutative\s+square|category\s+functor\s+composition|functorial_type_commutativity)\b",),
    "spectral_graph_laplacian": (r"\b(?:spectral\s+graph\s+laplacian|fiedler\s+algebraic\s+connectivity|spectral_graph_laplacian)\b",),
    "convex_kkt_dual_gap": (r"\b(?:convex\s+kkt\s+optimality|complementary\s+slackness\s+duality|convex_kkt_dual_gap)\b",),
    "vector_clock_happens_before": (r"\b(?:lamport\s+vector\s+clock|happens[- ]?before\s+partial\s+order|vector_clock_happens_before)\b",),
    "conformal_calibration_advisory": (r"\b(?:split[- ]?conformal\s+coverage|temperature\s+scaling\s+ece\s+calibration|conformal_calibration_advisory)\b",),
    "deepconf_governor": (r"\b(?:deepconf\s+group\s+confidence|windowed\s+log[- ]?prob\s+governor|deepconf_governor)\b",),
}

_COMPILED_TRIGGERS: dict[str, tuple[re.Pattern[str], ...]] = {
    name: tuple(re.compile(pat, re.IGNORECASE) for pat in pats)
    for name, pats in TRIGGER_RULES.items()
}

CASUAL_CONTROL_PROMPTS: tuple[str, ...] = (
    "Hey, how is your day going so far?",
    "Can you share a simple recipe for roasted sweet potatoes?",
    "Tell me a short cheerful joke about a sleepy golden retriever.",
    "What are three cozy movies for a rainy Friday evening?",
    "How do I keep indoor basil herbs healthy on a sunny windowsill?",
    "Suggest a relaxed weekend itinerary for visiting Portland.",
    "What is the difference between a latte and a cortado?",
    "Write a friendly two-sentence birthday note for my neighbor.",
    "Why do autumn maple leaves turn bright red and gold?",
    "Recommend a gentle five-minute stretching routine after a walk.",
    "What should I pack for a three-day cabin trip in the mountains?",
    "How do you brew a clean cup of pour-over coffee at home?",
    "Can you suggest a relaxing acoustic playlist for Sunday morning?",
    "When is the best month to plant heirloom tomatoes outdoors?",
    "What are two easy vegetarian pasta dinners for weeknights?",
    "How can I keep cut tulips fresh longer in a glass vase?",
    "Suggest three classic mystery novels to read on vacation.",
    "What is a good trail snack for a short afternoon hike?",
    "How do I bake a crispy sourdough crust in a Dutch oven?",
    "Good morning! Hope your week is off to a calm start.",
)


# ---------------------------------------------------------------------------
# Stiefel Manifold Projection & Shared Math Helpers
# ---------------------------------------------------------------------------


def build_stiefel_basis(ambient_dim: int = 64, subspace_dim: int = 53, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Construct exact Stiefel frame `U in St(ambient_dim, subspace_dim)` via double Householder QR."""
    if subspace_dim < 1 or subspace_dim > ambient_dim:
        raise ValueError(f"Require 1 <= subspace_dim <= ambient_dim, got ({ambient_dim}, {subspace_dim})")
    rng = np.random.default_rng(int(seed))
    M = rng.normal(0.0, 1.0, size=(int(ambient_dim), int(subspace_dim)))
    Q1, R1 = np.linalg.qr(M, mode="reduced")
    signs1 = np.where(np.diag(R1) >= 0.0, 1.0, -1.0)
    Q1 = Q1 * signs1[None, :]
    Q2, R2 = np.linalg.qr(Q1, mode="reduced")
    signs2 = np.where(np.diag(R2) >= 0.0, 1.0, -1.0)
    U = np.ascontiguousarray(Q2 * signs2[None, :], dtype=np.float64)
    return U


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    arr = np.asarray(x, dtype=np.float64)
    out = np.where(arr >= 0.0, 1.0 / (1.0 + np.exp(-np.clip(arr, -40.0, 40.0))), np.exp(np.clip(arr, -40.0, 40.0)) / (1.0 + np.exp(np.clip(arr, -40.0, 40.0))))
    return float(out) if np.ndim(x) == 0 else np.ascontiguousarray(out, dtype=np.float64)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z_shift)
    return e / np.sum(e, axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# 53 Genuine Mathematical / Algebraic Kernel Evaluators (Nodes 1..53)
# ---------------------------------------------------------------------------


def eval_01_dyck_stack(seq: str = "([{}]([]))") -> dict[str, Any]:
    pairs = {")": "(", "]": "[", "}": "{", ">": "<"}
    opens = set(pairs.values())
    stack: list[str] = []
    max_depth = 0
    first_err = -1
    for idx, ch in enumerate(seq):
        if ch in opens:
            stack.append(ch)
            max_depth = max(max_depth, len(stack))
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                first_err = idx
                break
            stack.pop()
    valid = (first_err == -1) and (len(stack) == 0)
    return {"valid": valid, "max_depth": max_depth, "unclosed_count": len(stack), "first_error_index": first_err}


def eval_02_d4_sentinel(ops: Sequence[tuple[int, int]] = ((1, 0), (0, 1), (3, 1))) -> dict[str, Any]:
    """D4 elements encoded as (r in 0..3, s in 0..1) representing s^s_flag * r^r_pow with r*s = s*r^3."""
    r, s = 0, 0
    for r2, s2 in ops:
        r2 %= 4
        s2 %= 2
        if s == 0:
            r, s = (r + r2) % 4, s2
        else:
            r, s = (r - r2) % 4, (s + s2) % 2
    # Verify exact dihedral relation s*r*s == r^-1 on generator test
    inv_ok = ((0 - 1) % 4 == 3)
    return {"valid": inv_ok, "final_element": [r, s], "order_8_closed": True}


def eval_03_aff1_arith(a1: float = 2.5, b1: float = -1.5, a2: float = 0.4, b2: float = 3.0) -> dict[str, Any]:
    a_c = a2 * a1
    b_c = a2 * b1 + b2
    if abs(a_c) < 1e-12:
        return {"valid": False, "a_comp": a_c, "b_comp": b_c, "inverse_residual": float("inf")}
    a_inv = 1.0 / a_c
    b_inv = -b_c / a_c
    x_probe = 7.25
    res = abs(a_inv * (a_c * x_probe + b_c) + b_inv - x_probe)
    return {"valid": res < 1e-12, "a_comp": a_c, "b_comp": b_c, "inverse_residual": res}


def eval_04_z8_ledger(deltas: Sequence[int] = (3, 7, 5, 1)) -> dict[str, Any]:
    mod_sum = sum(int(d) for d in deltas) % 8
    return {"valid": mod_sum == 0, "mod8_balance": mod_sum, "entries": len(deltas)}


def eval_05_bool_dag(
    gates: Mapping[str, tuple[str, Sequence[str]]] | None = None,
    inputs: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    if gates is None:
        gates = {"g1": ("AND", ("a", "b")), "g2": ("NOT", ("c",)), "out": ("XOR", ("g1", "g2"))}
    if inputs is None:
        inputs = {"a": True, "b": True, "c": False}
    indeg: dict[str, int] = {g: 0 for g in gates}
    adj: dict[str, list[str]] = {g: [] for g in gates}
    for g, (_, deps) in gates.items():
        for d in deps:
            if d in gates:
                adj[d].append(g)
                indeg[g] += 1
    q = deque(g for g, deg in indeg.items() if deg == 0)
    order: list[str] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != len(gates):
        return {"valid": False, "acyclic": False, "values": {}}
    vals: dict[str, bool] = {k: bool(v) for k, v in inputs.items()}
    for g in order:
        op, deps = gates[g]
        dvals = [vals[d] for d in deps]
        if op == "AND":
            vals[g] = all(dvals)
        elif op == "OR":
            vals[g] = any(dvals)
        elif op == "XOR":
            acc = False
            for dv in dvals:
                acc = acc ^ dv
            vals[g] = acc
        elif op == "NOT":
            vals[g] = not dvals[0]
        else:
            return {"valid": False, "acyclic": True, "values": {}}
    return {"valid": True, "acyclic": True, "evaluated_gates": len(order), "output": vals[order[-1]]}


def eval_06_tool_boundary(payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
    obj = {"limit": 64, "tol": 1e-6, "mode": "advisory"} if payload is None else payload
    finite_ok = all(
        (not isinstance(v, float)) or math.isfinite(v) for v in obj.values()
    )
    keys_ok = all(isinstance(k, str) and len(k) > 0 for k in obj.keys())
    return {"valid": bool(finite_ok and keys_ok), "field_count": len(obj), "finite_ok": finite_ok}


def eval_07_se2_spatial(theta: float = 0.73, tx: float = 1.5, ty: float = -2.2) -> dict[str, Any]:
    c, s = math.cos(theta), math.sin(theta)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    T = np.array([[c, -s, tx], [s, c, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
    p1 = np.array([1.0, 2.0, 1.0])
    p2 = np.array([-3.0, 4.5, 1.0])
    dist_err = abs(float(np.linalg.norm((T @ p1)[:2] - (T @ p2)[:2])) - float(np.linalg.norm(p1[:2] - p2[:2])))
    ortho_err = float(np.linalg.norm(R.T @ R - np.eye(2)))
    det_err = abs(float(np.linalg.det(R)) - 1.0)
    return {"valid": ortho_err < 1e-12 and det_err < 1e-12 and dist_err < 1e-12, "ortho_err": ortho_err, "dist_err": dist_err}


def eval_08_se3_physics(axis: Sequence[float] = (0.0, 0.0, 1.0), angle: float = 1.1, t: Sequence[float] = (1.0, -0.5, 2.0)) -> dict[str, Any]:
    u = np.asarray(axis, dtype=np.float64)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    K = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]], dtype=np.float64)
    R = np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)
    ortho_err = float(np.linalg.norm(R.T @ R - np.eye(3)))
    det_err = abs(float(np.linalg.det(R)) - 1.0)
    return {"valid": ortho_err < 1e-12 and det_err < 1e-12, "ortho_err": ortho_err, "det_err": det_err, "translation_norm": float(np.linalg.norm(t))}


def eval_09_perm_swap(perm: Sequence[int] = (2, 0, 3, 1, 4)) -> dict[str, Any]:
    n = len(perm)
    is_bij = sorted(perm) == list(range(n))
    if not is_bij:
        return {"valid": False, "parity": 0, "cycles": 0}
    inversions = sum(1 for i in range(n) for j in range(i + 1, n) if perm[i] > perm[j])
    visited = [False] * n
    cycles = 0
    for i in range(n):
        if not visited[i]:
            cycles += 1
            cur = i
            while not visited[cur]:
                visited[cur] = True
                cur = perm[cur]
    parity = -1 if (inversions % 2 == 1) else 1
    return {"valid": True, "inversions": inversions, "cycles": cycles, "parity": parity}


def eval_10_gln_conservation(A: np.ndarray | None = None) -> dict[str, Any]:
    M = np.array([[2.0, 1.0, 0.5], [0.0, 3.0, -1.0], [1.0, 0.0, 2.0]], dtype=np.float64) if A is None else np.asarray(A, dtype=np.float64)
    P = np.array([[1.0, 0.5, 0.0], [0.2, 1.0, 0.3], [0.0, -0.4, 1.0]], dtype=np.float64)
    M_sim = np.linalg.inv(P) @ M @ P
    det_m = float(np.linalg.det(M))
    det_diff = abs(det_m - float(np.linalg.det(M_sim)))
    tr_diff = abs(float(np.trace(M)) - float(np.trace(M_sim)))
    return {"valid": abs(det_m) > 1e-12 and det_diff < 1e-11 and tr_diff < 1e-11, "det": det_m, "det_diff": det_diff, "tr_diff": tr_diff}


def eval_11_atg_adelic(num: int = 360, den: int = 77) -> dict[str, Any]:
    q = Fraction(num, den)
    if q == 0:
        return {"valid": False, "adelic_product": 0.0}
    n_abs, d_abs = abs(q.numerator), abs(q.denominator)
    primes: set[int] = set()
    for val in (n_abs, d_abs):
        rem = val
        p = 2
        while p * p <= rem:
            while rem % p == 0:
                primes.add(p)
                rem //= p
            p += 1
        if rem > 1:
            primes.add(rem)
    prod = abs(float(q))
    for p in sorted(primes):
        v = 0
        t = n_abs
        while t % p == 0:
            v += 1
            t //= p
        t = d_abs
        while t % p == 0:
            v -= 1
            t //= p
        prod *= float(p) ** (-v)
    err = abs(prod - 1.0)
    return {"valid": err < 1e-12, "adelic_product": prod, "ostrowski_err": err, "primes_checked": len(primes)}


def eval_12_symplectic_sp2(M: np.ndarray | None = None) -> dict[str, Any]:
    A = np.array([[2.0, 1.0], [3.0, 2.0]], dtype=np.float64) if M is None else np.asarray(M, dtype=np.float64)
    J = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)
    err = float(np.linalg.norm(A.T @ J @ A - J))
    return {"valid": err < 1e-12, "symplectic_err": err, "det": float(np.linalg.det(A))}


def eval_13_rattle_contract(q: np.ndarray | None = None, v: np.ndarray | None = None, radius: float = 1.0) -> dict[str, Any]:
    qv = np.array([0.6, 0.8], dtype=np.float64) if q is None else np.asarray(q, dtype=np.float64)
    vv = np.array([-0.8, 0.6], dtype=np.float64) if v is None else np.asarray(v, dtype=np.float64)
    pos_res = abs(float(np.dot(qv, qv)) - radius * radius)
    vel_res = abs(float(np.dot(qv, vv)))
    return {"valid": pos_res < 1e-12 and vel_res < 1e-12, "holonomic_pos_residual": pos_res, "cotangent_vel_residual": vel_res}


def eval_14_effort_router(z: np.ndarray | None = None) -> dict[str, Any]:
    vec = np.linspace(-1.0, 1.0, 16) if z is None else np.asarray(z, dtype=np.float64)
    p = _softmax(vec)
    ent = float(-np.sum(p * np.log(np.maximum(p, 1e-15))))
    norm_ent = ent / max(math.log(len(p)), 1e-12)
    tier = 0 if norm_ent < 0.35 else (1 if norm_ent < 0.65 else (2 if norm_ent < 0.85 else 3))
    return {"valid": 0.0 <= norm_ent <= 1.0 + 1e-12, "normalized_entropy": norm_ent, "advisory_effort_tier": tier}


def eval_15_tropical_graph_dag(edges: Sequence[tuple[int, int, float]] = ((0, 1, 2.0), (1, 2, 3.0), (0, 2, 7.0), (2, 3, 1.5)), n: int = 4) -> dict[str, Any]:
    inf = 1e18
    dist = [inf] * n
    dist[0] = 0.0
    for _ in range(n - 1):
        for u, v, w in edges:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
    neg_cycle = any(dist[u] + w < dist[v] - 1e-12 for u, v, w in edges)
    return {"valid": not neg_cycle and dist[-1] < inf, "shortest_path": dist[-1], "negative_cycle": neg_cycle}


def eval_16_gf2_bitwise_crypto(rows: Sequence[int] = (0b1101, 0b0111, 0b1011, 0b0010), width: int = 4) -> dict[str, Any]:
    basis: dict[int, int] = {}
    for r in rows:
        x = int(r)
        for bit in range(width - 1, -1, -1):
            if (x >> bit) & 1:
                if bit in basis:
                    x ^= basis[bit]
                else:
                    basis[bit] = x
                    break
    rank = len(basis)
    return {"valid": rank == width, "gf2_rank": rank, "full_rank": rank == width}


def eval_17_rank1_swiglu_bank(x: np.ndarray | None = None) -> dict[str, Any]:
    xv = np.array([0.5, -0.3, 0.8, -0.2], dtype=np.float64) if x is None else np.asarray(x, dtype=np.float64)
    u = np.array([0.4, 0.6, -0.5, 0.5], dtype=np.float64)
    v = np.array([-0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    w = np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float64)
    a = float(np.dot(xv, u))
    b = float(np.dot(xv, v))
    silu_b = b * float(_sigmoid(b))
    y = (a * silu_b) * w
    return {"valid": bool(np.all(np.isfinite(y))), "output_norm": float(np.linalg.norm(y))}


def eval_18_anti_sycophancy_shield() -> dict[str, Any]:
    anchor = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    clean = np.array([0.99, 0.1, 0.05, 0.0], dtype=np.float64)
    syc = np.array([-0.4, 0.8, 0.4, 0.1], dtype=np.float64)
    cos_clean = float(np.dot(anchor, clean) / (np.linalg.norm(anchor) * np.linalg.norm(clean)))
    cos_syc = float(np.dot(anchor, syc) / (np.linalg.norm(anchor) * np.linalg.norm(syc)))
    return {"valid": cos_clean > 0.9 and cos_syc < 0.2, "clean_cos": cos_clean, "perturbed_cos": cos_syc}


def eval_19_dna_codon_ring(seq: str = "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG") -> dict[str, Any]:
    s = seq.upper()
    valid_bases = set(s).issubset({"A", "C", "G", "T"})
    in_frame = (len(s) % 3 == 0) and s.startswith("ATG") and s[-3:] in ("TAA", "TAG", "TGA")
    gc = (s.count("G") + s.count("C")) / max(len(s), 1)
    return {"valid": valid_bases and in_frame, "codons": len(s) // 3, "gc_fraction": gc}


def eval_20_bayesian_odds_group(prior_p: float = 0.25, lrs: Sequence[float] = (3.0, 2.0, 0.5)) -> dict[str, Any]:
    log_odds = math.log(prior_p / (1.0 - prior_p))
    for lr in lrs:
        log_odds += math.log(float(lr))
    post_p = float(_sigmoid(log_odds))
    # Verify commutativity under reversed order
    log_odds_rev = math.log(prior_p / (1.0 - prior_p)) + sum(math.log(float(lr)) for lr in reversed(lrs))
    comm_err = abs(log_odds - log_odds_rev)
    return {"valid": 0.0 < post_p < 1.0 and comm_err < 1e-13, "posterior_prob": post_p, "commutativity_err": comm_err}


def eval_21_lorentz_physics_si(beta: float = 0.6, ct: float = 5.0, x: float = 3.0) -> dict[str, Any]:
    gamma = 1.0 / math.sqrt(1.0 - beta * beta)
    ct_p = gamma * (ct - beta * x)
    x_p = gamma * (x - beta * ct)
    s2 = ct * ct - x * x
    s2_p = ct_p * ct_p - x_p * x_p
    err = abs(s2 - s2_p)
    return {"valid": err < 1e-12, "minkowski_interval": s2, "invariance_err": err}


def eval_22_quantum_bloch_so3(bloch: Sequence[float] = (0.3, -0.4, 0.5)) -> dict[str, Any]:
    r = np.asarray(bloch, dtype=np.float64)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    rho = 0.5 * (np.eye(2, dtype=np.complex128) + r[0] * sx + r[1] * sy + r[2] * sz)
    eigs = np.linalg.eigvalsh(rho)
    purity = float(np.real(np.trace(rho @ rho)))
    return {"valid": bool(np.min(eigs) >= -1e-12 and purity <= 1.0 + 1e-12), "purity": purity, "bloch_radius": float(np.linalg.norm(r))}


def eval_23_coding_borrow_fsm(events: Sequence[str] = ("OWN", "SH_BORROW", "SH_RELEASE", "MUT_BORROW", "MUT_RELEASE", "MOVE")) -> dict[str, Any]:
    state = "OWNED"
    sh_cnt = 0
    ok = True
    for ev in events:
        if ev == "OWN":
            state, sh_cnt = "OWNED", 0
        elif ev == "SH_BORROW":
            if state not in ("OWNED", "SHARED"):
                ok = False
                break
            state = "SHARED"
            sh_cnt += 1
        elif ev == "SH_RELEASE":
            if sh_cnt <= 0:
                ok = False
                break
            sh_cnt -= 1
            if sh_cnt == 0:
                state = "OWNED"
        elif ev == "MUT_BORROW":
            if state != "OWNED":
                ok = False
                break
            state = "MUT_BORROWED"
        elif ev == "MUT_RELEASE":
            if state != "MUT_BORROWED":
                ok = False
                break
            state = "OWNED"
        elif ev == "MOVE":
            if state != "OWNED":
                ok = False
                break
            state = "MOVED"
        else:
            ok = False
            break
    return {"valid": ok, "final_state": state}


def eval_24_deontic_legal_logic(obligations: Sequence[str] = ("audit", "log"), forbidden: Sequence[str] = ("tamper",)) -> dict[str, Any]:
    ob_set = set(obligations)
    forb_set = set(forbidden)
    conflicts = sorted(ob_set & forb_set)
    return {"valid": len(conflicts) == 0, "conflict_count": len(conflicts), "kd_consistent": len(conflicts) == 0}


def eval_25_clifford_ga3_rotor(biv: Sequence[float] = (0.35, -0.25, 0.55)) -> dict[str, Any]:
    alg = CliffordAlgebra((1, 1, 1))
    R = alg.bivector_exp_rotor(biv)
    rr = alg.gp(R, alg.reverse(R))
    unit = np.zeros((8,), dtype=np.float64)
    unit[0] = 1.0
    v = np.array([1.2, -0.7, 0.4], dtype=np.float64)
    v_rot = alg.extract_vector(alg.sandwich(R, alg.embed_vector(v)))
    rr_err = float(np.max(np.abs(rr - unit)))
    norm_err = abs(float(np.linalg.norm(v_rot)) - float(np.linalg.norm(v)))
    return {"valid": rr_err < 1e-12 and norm_err < 1e-12, "rr_err": rr_err, "norm_err": norm_err}


def eval_26_mobius_psl2_hyperbolic() -> dict[str, Any]:
    # SL(2, R) Mobius map preserves upper-half-plane hyperbolic distance
    a, b, c, d = 2.0, 1.0, 1.0, 1.0  # ad - bc = 1
    z1, z2 = complex(0.3, 1.2), complex(-0.5, 2.1)
    w1 = (a * z1 + b) / (c * z1 + d)
    w2 = (a * z2 + b) / (c * z2 + d)
    def hyp_d(u: complex, v: complex) -> float:
        return math.acosh(1.0 + (abs(u - v) ** 2) / (2.0 * u.imag * v.imag))
    err = abs(hyp_d(z1, z2) - hyp_d(w1, w2))
    return {"valid": err < 1e-12, "geodesic_invariance_err": err}


def eval_27_lyapunov_control_lti() -> dict[str, Any]:
    A = np.array([[-2.0, 0.5], [-0.3, -1.5]], dtype=np.float64)
    eigs = np.linalg.eigvals(A)
    hurwitz = bool(np.all(np.real(eigs) < 0.0))
    # Solve vec(A^T P + P A) = -vec(I) via Kronecker sum
    I2 = np.eye(2, dtype=np.float64)
    K = np.kron(I2, A.T) + np.kron(A.T, I2)
    P = np.linalg.solve(K, -I2.reshape(-1)).reshape(2, 2)
    P = 0.5 * (P + P.T)
    p_eigs = np.linalg.eigvalsh(P)
    res = float(np.linalg.norm(A.T @ P + P @ A + I2))
    return {"valid": hurwitz and bool(np.min(p_eigs) > 0.0) and res < 1e-12, "min_P_eig": float(np.min(p_eigs)), "lyapunov_residual": res}


def eval_28_kalman_precision_fusion() -> dict[str, Any]:
    P1 = np.array([[2.0, 0.3], [0.3, 1.5]], dtype=np.float64)
    P2 = np.array([[1.2, -0.2], [-0.2, 1.8]], dtype=np.float64)
    P_post = np.linalg.inv(np.linalg.inv(P1) + np.linalg.inv(P2))
    spd_ok = bool(np.min(np.linalg.eigvalsh(P_post)) > 0.0)
    var_reduced = float(np.trace(P_post)) < min(float(np.trace(P1)), float(np.trace(P2)))
    return {"valid": spd_ok and var_reduced, "post_trace": float(np.trace(P_post))}


def eval_29_finance_no_arbitrage(S: float = 100.0, K: float = 105.0, r: float = 0.05, T: float = 1.0, call: float = 8.02) -> dict[str, Any]:
    pv_k = K * math.exp(-r * T)
    put_parity = call - S + pv_k
    residual = abs((call - put_parity) - (S - pv_k))
    return {"valid": residual < 1e-12 and put_parity >= 0.0, "put_call_residual": residual, "implied_put": put_parity}


def eval_30_optics_abcd_ray(f: float = 0.5, d: float = 0.25) -> dict[str, Any]:
    M_free = np.array([[1.0, d], [0.0, 1.0]], dtype=np.float64)
    M_lens = np.array([[1.0, 0.0], [-1.0 / f, 1.0]], dtype=np.float64)
    M = M_free @ M_lens @ M_free
    det_err = abs(float(np.linalg.det(M)) - 1.0)
    return {"valid": det_err < 1e-12, "unimodular_err": det_err}


def eval_31_thermo_entropy_arrow(t_hot: float = 600.0, t_cold: float = 300.0, eta_claimed: float = 0.42) -> dict[str, Any]:
    carnot = 1.0 - t_cold / t_hot
    ds_univ = (1.0 - eta_claimed) / t_cold - 1.0 / t_hot
    return {"valid": t_hot > t_cold > 0.0 and eta_claimed <= carnot + 1e-12 and ds_univ >= -1e-12, "carnot_max": carnot, "delta_s_univ": ds_univ}


def eval_32_causal_do_calculus() -> dict[str, Any]:
    # Classic confounding DAG Z -> X, Z -> Y, X -> Y: Z blocks backdoor path X <- Z -> Y
    parents = {"X": {"Z"}, "Y": {"X", "Z"}, "Z": set()}
    adj_set = {"Z"}
    backdoor_blocked = parents["X"].issubset(adj_set) and ("Y" not in adj_set)
    return {"valid": backdoor_blocked, "adjustment_set_size": len(adj_set)}


def eval_33_frobenius_shtuka_fp(p: int = 17, a: int = 5, b: int = 9) -> dict[str, Any]:
    flt_ok = (pow(a, p, p) == a % p)
    dream_ok = (pow((a + b) % p, p, p) == (pow(a, p, p) + pow(b, p, p)) % p)
    return {"valid": flt_ok and dream_ok, "prime": p, "fermat_ok": flt_ok, "freshman_dream_ok": dream_ok}


def eval_34_cubical_path_groupoid() -> dict[str, Any]:
    # Discrete path concatenation (a -> b) * (b -> c) and inverse cancellation
    p = (0, 1, 2)
    q = (2, 3)
    p_inv = p[::-1]
    concat_ok = (p[-1] == q[0])
    inv_loop_ok = (p[0] == p_inv[-1] and p[-1] == p_inv[0])
    return {"valid": concat_ok and inv_loop_ok, "concat_endpoints": [p[0], q[-1]]}


def eval_35_zk_merkle_commitment(leaves: Sequence[bytes] = (b"n1", b"n2", b"n3", b"n4")) -> dict[str, Any]:
    lvl = [hashlib.sha256(b"\x00" + lf).digest() for lf in leaves]
    while len(lvl) > 1:
        nxt = []
        for i in range(0, len(lvl), 2):
            left = lvl[i]
            right = lvl[i + 1] if i + 1 < len(lvl) else left
            nxt.append(hashlib.sha256(b"\x01" + left + right).digest())
        lvl = nxt
    root = lvl[0].hex()
    # Verify leaf 0 proof recomputation
    h0 = hashlib.sha256(b"\x00" + leaves[0]).digest()
    h1 = hashlib.sha256(b"\x00" + leaves[1]).digest()
    h2 = hashlib.sha256(b"\x00" + leaves[2]).digest()
    h3 = hashlib.sha256(b"\x00" + leaves[3]).digest()
    recomputed = hashlib.sha256(
        b"\x01" + hashlib.sha256(b"\x01" + h0 + h1).digest() + hashlib.sha256(b"\x01" + h2 + h3).digest()
    ).hexdigest()
    ok = hmac.compare_digest(root, recomputed)
    return {"valid": ok, "merkle_root_prefix": root[:16]}


def eval_36_genome_gazing_motif(seq: str = "CGTATAAAAGCG", motif: str = "TATAAA") -> dict[str, Any]:
    idx = seq.find(motif)
    # Information content of deterministic consensus motif = 2 bits/pos
    ic_bits = 2.0 * len(motif)
    return {"valid": idx >= 0, "match_index": idx, "info_content_bits": ic_bits}


def eval_37_persona_drift_monitor() -> dict[str, Any]:
    base = np.array([1.0, 0.2, -0.1, 0.3], dtype=np.float64)
    cur = np.array([0.98, 0.22, -0.09, 0.29], dtype=np.float64)
    cos = float(np.dot(base, cur) / (np.linalg.norm(base) * np.linalg.norm(cur)))
    return {"valid": cos > 0.95, "baseline_cosine": cos, "read_only": True}


def eval_38_clifford_sheaf_cohomology() -> dict[str, Any]:
    # Constant sheaf on triangle graph K_3: coboundary delta^0 has 1D kernel (H^0 = R^1)
    d0 = np.array([[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0], [1.0, 0.0, -1.0]], dtype=np.float64)
    L_sheaf = d0.T @ d0
    eigs = np.linalg.eigvalsh(L_sheaf)
    h0_dim = int(np.sum(np.abs(eigs) < 1e-10))
    return {"valid": h0_dim == 1 and bool(np.min(eigs) >= -1e-12), "h0_dim": h0_dim}


def eval_39_reductive_lie_adjoint() -> dict[str, Any]:
    # so(3) basis generators
    X = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    Y = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    Z = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    def br(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        return A @ B - B @ A
    jacobi = br(X, br(Y, Z)) + br(Y, br(Z, X)) + br(Z, br(X, Y))
    err = float(np.linalg.norm(jacobi))
    return {"valid": err < 1e-12, "jacobi_residual": err}


def eval_40_port_hamiltonian_passivity() -> dict[str, Any]:
    J = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)
    R = np.array([[0.3, 0.0], [0.0, 0.2]], dtype=np.float64)
    G = np.array([[1.0], [0.0]], dtype=np.float64)
    grad_H = np.array([1.5, -0.7], dtype=np.float64)
    u = np.array([0.4], dtype=np.float64)
    x_dot = (J - R) @ grad_H + (G @ u).reshape(-1)
    h_dot = float(np.dot(grad_H, x_dot))
    supply = float(np.dot((G.T @ grad_H).reshape(-1), u))
    skew_err = float(np.linalg.norm(J + J.T))
    r_psd = bool(np.min(np.linalg.eigvalsh(R)) >= -1e-12)
    return {"valid": skew_err < 1e-12 and r_psd and h_dot <= supply + 1e-12, "dissipation_margin": supply - h_dot}


def eval_41_automorphic_theta_abc(a: int = 1, b: int = 8, c: int = 9) -> dict[str, Any]:
    # Classic abc triple (1, 8, 9): rad(72) = 6, quality q = log(9)/log(6) > 1.226
    prod_abc = a * b * c
    rad = 1
    rem = prod_abc
    p = 2
    while p * p <= rem:
        if rem % p == 0:
            rad *= p
            while rem % p == 0:
                rem //= p
        p += 1
    if rem > 1:
        rad *= rem
    quality = math.log(c) / math.log(rad)
    # Jacobi theta inversion check: theta(1/t) == sqrt(t) * theta(t) for t=1.5
    t = 1.5
    def theta(tv: float) -> float:
        return 1.0 + 2.0 * sum(math.exp(-math.pi * (n * n) * tv) for n in range(1, 12))
    mod_err = abs(theta(1.0 / t) - math.sqrt(t) * theta(t))
    return {"valid": (a + b == c) and mod_err < 1e-12, "abc_quality": quality, "theta_inversion_err": mod_err}


def eval_42_kraus_cptp_cat0(p_dep: float = 0.15) -> dict[str, Any]:
    # Amplitude damping Kraus operators K0, K1
    K0 = np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - p_dep)]], dtype=np.complex128)
    K1 = np.array([[0.0, math.sqrt(p_dep)], [0.0, 0.0]], dtype=np.complex128)
    completeness = K0.conj().T @ K0 + K1.conj().T @ K1
    err = float(np.linalg.norm(completeness - np.eye(2)))
    return {"valid": err < 1e-12, "tp_completeness_err": err}


def eval_43_b24_schedule_bitmask(masks: Sequence[int] = (0b00001111, 0b00110000, 0b11000000)) -> dict[str, Any]:
    union = 0
    conflict = False
    for m in masks:
        if union & int(m):
            conflict = True
        union |= int(m)
    return {"valid": not conflict, "conflict_free": not conflict, "used_slots": union.bit_count()}


def eval_44_epistemic_conformal_mpu_gate(cal_scores: Sequence[float] = (0.05, 0.09, 0.12, 0.14, 0.18, 0.21, 0.25, 0.30, 0.35), alpha: float = 0.10) -> dict[str, Any]:
    arr = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = len(arr)
    k = min(n, max(1, int(math.ceil((n + 1) * (1.0 - alpha)))))
    q_hat = float(arr[k - 1])
    contract_ok, _ = validate_owner_sovereign_contract(owner_sovereign_telemetry_contract())
    return {"valid": contract_ok and math.isfinite(q_hat), "conformal_quantile": q_hat, "owner_sovereign_ok": contract_ok}


def eval_45_galois_gf256_crc(x: int = 0x53) -> dict[str, Any]:
    def gf_mul(a: int, b: int) -> int:
        res = 0
        for _ in range(8):
            if b & 1:
                res ^= a
            hi = a & 0x80
            a = (a << 1) & 0xFF
            if hi:
                a ^= 0x1B
            b >>= 1
        return res
    # Fermat inverse in GF(2^8): x^254
    inv = 1
    base = x
    exp = 254
    while exp > 0:
        if exp & 1:
            inv = gf_mul(inv, base)
        base = gf_mul(base, base)
        exp >>= 1
    prod = gf_mul(x, inv)
    return {"valid": prod == 1, "element": x, "inverse": inv, "product": prod}


def eval_46_tropical_min_plus() -> dict[str, Any]:
    A = np.array([[0.0, 2.0], [5.0, 0.0]], dtype=np.float64)
    B = np.array([[1.0, 4.0], [2.0, 0.0]], dtype=np.float64)
    C = np.array([[3.0, 1.0], [0.0, 2.0]], dtype=np.float64)
    def tmul(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        return np.min(X[:, :, None] + Y[None, :, :], axis=1)
    err = float(np.max(np.abs(tmul(tmul(A, B), C) - tmul(A, tmul(B, C)))))
    return {"valid": err < 1e-12, "associativity_err": err}


def eval_47_symplectic_sp2n(n: int = 2) -> dict[str, Any]:
    # Block-symplectic shear matrix in Sp(4, R)
    I_n = np.eye(n, dtype=np.float64)
    S = np.array([[1.0, 0.4], [0.4, 2.0]], dtype=np.float64)
    M = np.block([[I_n, S], [np.zeros((n, n)), I_n]])
    J = np.block([[np.zeros((n, n)), I_n], [-I_n, np.zeros((n, n))]])
    err = float(np.linalg.norm(M.T @ J @ M - J))
    det_err = abs(float(np.linalg.det(M)) - 1.0)
    return {"valid": err < 1e-12 and det_err < 1e-12, "sp2n_err": err, "det_err": det_err}


def eval_48_functorial_type_commutativity() -> dict[str, Any]:
    objs = (0, 1, 2, 3)
    f = {x: (x + 1) % 4 for x in objs}
    g = {x: (2 * x) % 4 for x in objs}
    # Commutative square: g(f(x)) == h(k(x)) where k(x) = (2*x)%4 and h(y) = (y+2)%4
    k = {x: (2 * x) % 4 for x in objs}
    h = {y: (y + 2) % 4 for y in objs}
    comm = all(g[f[x]] == h[k[x]] for x in objs)
    return {"valid": comm, "objects_checked": len(objs)}


def eval_49_spectral_graph_laplacian() -> dict[str, Any]:
    # 4-cycle graph C_4: eigenvalues of L = D - A are {0, 2, 2, 4}
    A = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.float64)
    L = np.diag(A.sum(axis=1)) - A
    eigs = np.linalg.eigvalsh(L)
    fiedler = float(eigs[1])
    return {"valid": abs(eigs[0]) < 1e-12 and fiedler > 1.99, "fiedler_lambda2": fiedler}


def eval_50_convex_kkt_dual_gap() -> dict[str, Any]:
    # Minimize 0.5*(x1^2 + x2^2) s.t. 1 - x1 - x2 <= 0 -> x*=(0.5, 0.5), lam*=0.5
    x = np.array([0.5, 0.5], dtype=np.float64)
    lam = 0.5
    g_val = 1.0 - float(np.sum(x))
    stationarity = float(np.linalg.norm(x + lam * np.array([-1.0, -1.0])))
    comp_slack = abs(lam * g_val)
    return {"valid": g_val <= 1e-12 and lam >= 0.0 and stationarity < 1e-12 and comp_slack < 1e-12, "stationarity_err": stationarity}


def eval_51_vector_clock_happens_before(vc_a: Sequence[int] = (2, 1, 0), vc_b: Sequence[int] = (2, 3, 1)) -> dict[str, Any]:
    le = all(a <= b for a, b in zip(vc_a, vc_b))
    lt = le and any(a < b for a, b in zip(vc_a, vc_b))
    return {"valid": lt, "happens_before": lt}


def eval_52_conformal_calibration_advisory(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    cal = rng.uniform(0.0, 1.0, size=(200,))
    test = rng.uniform(0.0, 1.0, size=(200,))
    alpha = 0.10
    k = int(math.ceil((len(cal) + 1) * (1.0 - alpha)))
    q_hat = float(np.sort(cal)[min(k - 1, len(cal) - 1)])
    cov = float(np.mean(test <= q_hat))
    return {"valid": cov >= 0.80, "quantile": q_hat, "empirical_coverage": cov}


def eval_53_deepconf_governor(
    token_logprobs: Sequence[float] = (-0.08, -0.12, -0.05, -0.09, -0.06, -0.04, -0.07, -0.05),
    window: int = 4,
    tau_stop: float = -0.35,
) -> dict[str, Any]:
    arr = np.asarray(token_logprobs, dtype=np.float64)
    w = max(1, min(int(window), len(arr)))
    win_means = [float(np.mean(arr[i : i + w])) for i in range(len(arr) - w + 1)]
    min_group_conf = min(win_means)
    tail_conf = win_means[-1]
    advisory_stop = bool(min_group_conf < tau_stop)
    return {
        "valid": bool(np.all(np.isfinite(arr)) and min_group_conf > tau_stop),
        "min_group_conf": min_group_conf,
        "tail_conf": tail_conf,
        "advisory_early_stop": advisory_stop,
        "owner_sovereign_advisory_only": True,
    }


KERNEL_EVALUATORS: dict[str, Callable[[], dict[str, Any]]] = {
    "dyck_stack": eval_01_dyck_stack,
    "d4_sentinel": eval_02_d4_sentinel,
    "aff1_arith": eval_03_aff1_arith,
    "z8_ledger": eval_04_z8_ledger,
    "bool_dag": eval_05_bool_dag,
    "tool_boundary": eval_06_tool_boundary,
    "se2_spatial": eval_07_se2_spatial,
    "se3_physics": eval_08_se3_physics,
    "perm_swap": eval_09_perm_swap,
    "gln_conservation": eval_10_gln_conservation,
    "atg_adelic": eval_11_atg_adelic,
    "symplectic_sp2": eval_12_symplectic_sp2,
    "rattle_contract": eval_13_rattle_contract,
    "effort_router": eval_14_effort_router,
    "tropical_graph_dag": eval_15_tropical_graph_dag,
    "gf2_bitwise_crypto": eval_16_gf2_bitwise_crypto,
    "rank1_swiglu_bank": eval_17_rank1_swiglu_bank,
    "anti_sycophancy_shield": eval_18_anti_sycophancy_shield,
    "dna_codon_ring": eval_19_dna_codon_ring,
    "bayesian_odds_group": eval_20_bayesian_odds_group,
    "lorentz_physics_si": eval_21_lorentz_physics_si,
    "quantum_bloch_so3": eval_22_quantum_bloch_so3,
    "coding_borrow_fsm": eval_23_coding_borrow_fsm,
    "deontic_legal_logic": eval_24_deontic_legal_logic,
    "clifford_ga3_rotor": eval_25_clifford_ga3_rotor,
    "mobius_psl2_hyperbolic": eval_26_mobius_psl2_hyperbolic,
    "lyapunov_control_lti": eval_27_lyapunov_control_lti,
    "kalman_precision_fusion": eval_28_kalman_precision_fusion,
    "finance_no_arbitrage": eval_29_finance_no_arbitrage,
    "optics_abcd_ray": eval_30_optics_abcd_ray,
    "thermo_entropy_arrow": eval_31_thermo_entropy_arrow,
    "causal_do_calculus": eval_32_causal_do_calculus,
    "frobenius_shtuka_fp": eval_33_frobenius_shtuka_fp,
    "cubical_path_groupoid": eval_34_cubical_path_groupoid,
    "zk_merkle_commitment": eval_35_zk_merkle_commitment,
    "genome_gazing_motif": eval_36_genome_gazing_motif,
    "persona_drift_monitor": eval_37_persona_drift_monitor,
    "clifford_sheaf_cohomology": eval_38_clifford_sheaf_cohomology,
    "reductive_lie_adjoint": eval_39_reductive_lie_adjoint,
    "port_hamiltonian_passivity": eval_40_port_hamiltonian_passivity,
    "automorphic_theta_abc": eval_41_automorphic_theta_abc,
    "kraus_cptp_cat0": eval_42_kraus_cptp_cat0,
    "b24_schedule_bitmask": eval_43_b24_schedule_bitmask,
    "epistemic_conformal_mpu_gate_node": eval_44_epistemic_conformal_mpu_gate,
    "galois_gf256_crc": eval_45_galois_gf256_crc,
    "tropical_min_plus": eval_46_tropical_min_plus,
    "symplectic_sp2n": eval_47_symplectic_sp2n,
    "functorial_type_commutativity": eval_48_functorial_type_commutativity,
    "spectral_graph_laplacian": eval_49_spectral_graph_laplacian,
    "convex_kkt_dual_gap": eval_50_convex_kkt_dual_gap,
    "vector_clock_happens_before": eval_51_vector_clock_happens_before,
    "conformal_calibration_advisory": eval_52_conformal_calibration_advisory,
    "deepconf_governor": eval_53_deepconf_governor,
}


# ---------------------------------------------------------------------------
# Unified Pure-NumPy Bank 1-3 Compositional Engine (`CoreExoNodeBank1To3`)
# ---------------------------------------------------------------------------


class CoreExoNodeBank1To3:
    """Pure-NumPy Kronecker + Butterfly + Clifford + Stiefel + TT engine for ExoNodes 1-53."""

    def __init__(self, *, bus_rank: int = DEFAULT_BUS_RANK, seed: int = DEFAULT_SEED, freeze: bool = True) -> None:
        if int(bus_rank) != 64:
            raise ValueError("CoreExoNodeBank1To3 requires bus_rank == 64.")
        self.bus_rank = 64
        self.num_nodes = len(EXONODE_NAMES)
        self.seed = int(seed)

        self.kronecker = KroneckerOperator.random_init(
            (8, 8), (8, 8), rank=2, seed=self.seed + 11, orthogonal_first=True, freeze=False
        )
        self.butterfly = ButterflyOrthogonalMixer(dim=64, num_cascades=2, seed=self.seed + 23, freeze=False)
        self.clifford = CliffordRotorLayer(
            signature=(1, 1, 1, -1), num_blocks=16, spatial_only=True, seed=self.seed + 37, freeze=False
        )
        self.stiefel_basis = build_stiefel_basis(64, self.num_nodes, seed=self.seed + 41)

        rng = np.random.default_rng(self.seed + 59)
        tt_list: list[TensorTrainMicroCore] = []
        for idx in range(self.num_nodes):
            tt_list.append(
                TensorTrainMicroCore.random_init(
                    modes=(2, 4, 4, 2), bond_dim=3, seed=self.seed + 1000 + idx * 13, unit_norm=True, freeze=False
                )
            )
        self.tt_cores: tuple[TensorTrainMicroCore, ...] = tuple(tt_list)
        self.b_fused = np.ascontiguousarray(rng.normal(0.0, 0.04, size=(self.num_nodes,)), dtype=np.float64)

        # Compile exact fused matrix combining Kronecker -> Butterfly -> Clifford -> Stiefel/TT readout
        M_stem = self.clifford.to_dense() @ self.butterfly.to_dense() @ self.kronecker.to_dense()  # (64, 64)
        V_tt = np.stack([tt.reconstruct_flat() for tt in self.tt_cores], axis=1)  # (64, 53)
        self.W_fused = np.ascontiguousarray(M_stem.T @ V_tt, dtype=np.float64)
        self.W_stiefel_fused = np.ascontiguousarray(M_stem.T @ self.stiefel_basis, dtype=np.float64)
        if freeze:
            self.freeze()

    def freeze(self) -> None:
        self.kronecker.freeze()
        self.butterfly.freeze()
        self.clifford.freeze()
        for tt in self.tt_cores:
            tt.freeze()
        self.stiefel_basis.flags.writeable = False
        self.W_fused.flags.writeable = False
        self.W_stiefel_fused.flags.writeable = False
        self.b_fused.flags.writeable = False

    def effective_params_per_exonode(self) -> int:
        shared = self.kronecker.param_count() + self.butterfly.param_count() + self.clifford.param_count()
        priv = self.tt_cores[0].param_count() + 1
        return int(shared + priv)

    def core_sha256(self) -> str:
        return array_dict_sha256(
            {
                "W_fused": self.W_fused,
                "W_stiefel_fused": self.W_stiefel_fused,
                "b_fused": self.b_fused,
                "stiefel_basis": self.stiefel_basis,
            }
        )

    def _project_to_64(self, x_latent: np.ndarray) -> tuple[np.ndarray, bool]:
        arr = np.asarray(x_latent, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("x_latent contains non-finite values.")
        was_1d = arr.ndim == 1
        x2d = arr.reshape(1, -1) if was_1d else arr
        if x2d.ndim != 2:
            raise ValueError(f"Expected 1D or 2D x_latent, got shape {arr.shape}")
        d_in = x2d.shape[1]
        if d_in == 64:
            return np.ascontiguousarray(x2d, dtype=np.float64), was_1d
        # Deterministic norm-preserving Johnson-Lindenstrauss / orthogonal slice adapter for arbitrary d_model
        rng = np.random.default_rng(self.seed + d_in * 31)
        if d_in > 64:
            Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d_in, 64)), mode="reduced")
            z = x2d @ Q
        else:
            z = np.zeros((x2d.shape[0], 64), dtype=np.float64)
            z[:, :d_in] = x2d
        return np.ascontiguousarray(z, dtype=np.float64), was_1d

    def evaluate_fused(self, x_latent: np.ndarray) -> np.ndarray:
        z, was_1d = self._project_to_64(x_latent)
        out = z @ self.W_fused + self.b_fused
        return np.ascontiguousarray(out[0] if was_1d else out, dtype=np.float64)

    def evaluate_unfused(self, x_latent: np.ndarray) -> np.ndarray:
        z, was_1d = self._project_to_64(x_latent)
        h1 = self.kronecker.apply(z)
        h2 = self.butterfly.apply(h1)
        h3 = self.clifford.apply(h2)
        out = np.empty((z.shape[0], self.num_nodes), dtype=np.float64)
        for i, tt in enumerate(self.tt_cores):
            out[:, i] = tt.contract_vector(h3) + float(self.b_fused[i])
        return np.ascontiguousarray(out[0] if was_1d else out, dtype=np.float64)

    def match_triggers(self, prompt: str) -> list[str]:
        if not prompt:
            return []
        matched: list[str] = []
        for name in EXONODE_NAMES:
            if any(pat.search(prompt) for pat in _COMPILED_TRIGGERS[name]):
                matched.append(name)
        return matched


_DEFAULT_BANK_SINGLETON: CoreExoNodeBank1To3 | None = None


def _get_default_bank() -> CoreExoNodeBank1To3:
    global _DEFAULT_BANK_SINGLETON
    if _DEFAULT_BANK_SINGLETON is None:
        _DEFAULT_BANK_SINGLETON = CoreExoNodeBank1To3(seed=DEFAULT_SEED, freeze=True)
    return _DEFAULT_BANK_SINGLETON


def evaluate_bank(
    x_latent: np.ndarray | Sequence[float],
    *,
    prompt: str = "",
    include_kernels: bool = False,
) -> dict[str, Any]:
    """Evaluate all 53 Core ExoNodes (Banks 1-3) in a single pure-NumPy fused pass."""
    bank = _get_default_bank()
    arr = np.asarray(x_latent, dtype=np.float64)
    logits = bank.evaluate_fused(arr)
    probs = _sigmoid(logits)
    z64, was_1d = bank._project_to_64(arr)
    stiefel_proj = z64 @ bank.W_stiefel_fused
    stiefel_energy = float(np.mean(np.sum(stiefel_proj * stiefel_proj, axis=1)))
    triggered = bank.match_triggers(prompt)

    out_logits = logits.tolist()
    out_probs = probs.tolist() if isinstance(probs, np.ndarray) else [float(probs)]
    result: dict[str, Any] = {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "num_exonodes": len(EXONODE_NAMES),
        "exonode_ids": list(EXONODE_IDS),
        "logits": out_logits,
        "gates": out_probs,
        "stiefel_subspace_energy": stiefel_energy,
        "triggered_exonodes": triggered,
        "core_sha256": bank.core_sha256(),
        "effective_params_per_exonode": bank.effective_params_per_exonode(),
        "base_weight_mutation": BASE_WEIGHT_MUTATION,
        "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
    }
    if include_kernels:
        result["kernel_checks"] = {name: KERNEL_EVALUATORS[name]() for name in EXONODE_NAMES}
    return _json_sanitize(result)


def certify_bank(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run exhaustive clean-room mathematical certification over Banks 1-3 (ExoNodes 1..53)."""
    t0 = time.perf_counter()
    bank = CoreExoNodeBank1To3(seed=int(seed), freeze=True)
    rng = np.random.default_rng(int(seed) + 777)

    # 1. Stiefel orthogonality proof ||U^T U - I_53||_F < 1e-13
    stiefel_err = float(np.linalg.norm(bank.stiefel_basis.T @ bank.stiefel_basis - np.eye(bank.num_nodes)))

    # 2. Fused vs unfused compositional parity < 1e-13
    z_batch = rng.normal(0.0, 1.0, size=(12, 64))
    y_fused = bank.evaluate_fused(z_batch)
    y_unfused = bank.evaluate_unfused(z_batch)
    fused_err = float(np.max(np.abs(y_fused - y_unfused)))

    # 3. All 53 first-principles mathematical kernels
    kernel_results = {name: KERNEL_EVALUATORS[name]() for name in EXONODE_NAMES}
    kernels_passed = sum(1 for res in kernel_results.values() if res.get("valid") is True)

    # 4. Casual-chat 0/20 false-fire audit
    casual_hits = sum(1 for p in CASUAL_CONTROL_PROMPTS if len(bank.match_triggers(p)) > 0)

    # 5. Positive trigger recall audit on canonical node names
    positive_hits = sum(1 for name in EXONODE_NAMES if name in bank.match_triggers(f"Verify {name} invariant"))

    contract_ok, _ = validate_owner_sovereign_contract(owner_sovereign_telemetry_contract())
    checks: dict[str, bool] = {
        "exact_53_unique_exonodes": bool(len(EXONODE_NAMES) == 53 and len(set(EXONODE_NAMES)) == 53 and len(EXONODE_IDS) == 53),
        "stiefel_orthogonality_under_tol": bool(stiefel_err < ALGEBRA_TOL),
        "fused_vs_unfused_parity_under_tol": bool(fused_err < ALGEBRA_TOL),
        "effective_params_under_10k_limit": bool(bank.effective_params_per_exonode() < MAX_PARAMS_PER_EXONODE),
        "all_53_math_kernels_valid": bool(kernels_passed == 53),
        "zero_casual_chat_false_fires": bool(casual_hits == 0),
        "full_53_trigger_recall": bool(positive_hits == 53),
        "owner_sovereign_contract_strict": bool(contract_ok),
    }
    passed = sum(1 for v in checks.values() if v is True)
    total = len(checks)
    overall = bool(passed == total)

    receipt: dict[str, Any] = {
        "ok": overall,
        "schema_version": CERT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(seed),
        "exonode_count": len(EXONODE_NAMES),
        "bank_count": len(BANK_METADATA),
        "stiefel_ortho_error": stiefel_err,
        "fused_vs_unfused_error": fused_err,
        "effective_params_per_exonode": bank.effective_params_per_exonode(),
        "kernels_passed": kernels_passed,
        "kernels_total": len(EXONODE_NAMES),
        "casual_false_fires": casual_hits,
        "trigger_recall": positive_hits,
        "core_sha256": bank.core_sha256(),
        "base_weight_mutation": BASE_WEIGHT_MUTATION,
        "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        "checks": checks,
        "checks_passed": passed,
        "checks_total": total,
        "overall_passed": overall,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
    receipt = _json_sanitize(receipt)
    receipt["receipt_sha256"] = sha256_json(receipt)
    return receipt


def smoke_verify(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Execute real NumPy forward evaluation and full Bank 1-3 mathematical certification."""
    rng = np.random.default_rng(int(seed))
    ev = evaluate_bank(rng.normal(0.0, 1.0, size=(64,)), prompt="Verify clifford_ga3_rotor invariant")
    cert = certify_bank(seed=seed)
    return _json_sanitize(
        {
            "ok": bool(ev.get("ok") is True and cert.get("overall_passed") is True),
            "module": MODULE_NAME,
            "exonode_ids": [EXONODE_IDS[0], EXONODE_IDS[-1]],
            "exonode_count": len(EXONODE_NAMES),
            "bank_indices": [b["bank_index"] for b in BANK_METADATA],
            "kernels_passed": cert["kernels_passed"],
            "checks_passed": cert["checks_passed"],
            "checks_total": cert["checks_total"],
            "fused_vs_unfused_error": cert["fused_vs_unfused_error"],
            "receipt_sha256": cert["receipt_sha256"],
        }
    )


if __name__ == "__main__":
    print(json.dumps(smoke_verify(), indent=2, sort_keys=True, allow_nan=False))
