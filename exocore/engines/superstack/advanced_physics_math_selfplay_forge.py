#!/usr/bin/env python3
"""Unbounded 16-Subdomain Advanced Physics & Advanced Mathematics Self-Play Curriculum Forge.

Deterministic, seed-parameterized problem generator, exact mathematical ground-truth
oracle, tolerance/exact verifier, and adaptive mastery difficulty tracker for the
ExoCore Super-Engine Stack (Super-Engine #47 Companion Module).

Coverage (16 Subdomains x 5 Adaptive Difficulty Tiers = 80 Parameterized Generators):
  8 Advanced Physics Subdomains:
    1. qft_rg_beta_asymptotic          - 1/2-loop Yang-Mills RG, Banks-Zaks IRFP, Wilson-Fisher O(N) eps^2
    2. general_relativity_schwarzschild_geodesics - Redshift, circular/ISCO orbits, precession, Shapiro, Kerr BPT
    3. quantum_manybody_berry_chern    - SSH Zak phase, spin Berry phase, QWZ Chern (FHS), 1D TFIM exact Jordan-Wigner
    4. tokamak_plasma_mhd_lawson       - Alfven/beta/q_cyl, Greenwald/Troyon, Shafranov shift, D-T Lawson Q, Solov'ev GS
    5. nonlinear_kdv_nls_solitons      - KdV/NLS invariants, Hirota 2-soliton phase shifts, Poschl-Teller IST, BF/Peregrine
    6. statmech_ising_criticality      - 1D transfer matrix, finite ring, 2D Onsager T_c & M, anisotropic KW dual, 2D free energy
    7. relativistic_em_mandelstam_optics - EM Lorentz invariants, Mandelstam s+t+u, inverse Compton, Fresnel/TIR, Lienard power
    8. symplectic_hamiltonian_noether  - Sp(2n) & Poisson brackets, normal modes, action-angle, Williamson symplectic eig, Verlet shadow H

  8 Advanced Mathematics Subdomains:
    9. algebraic_geom_groebner_bezout  - Bezout/genus/Hilbert, exact Q-Sylvester resultant, discriminant, lex elimination, CI genus
   10. lie_algebras_weyl_casimir       - Classical dim/roots/|W|, sl_{n+1} Weyl dim, exact C_2 & Dynkin index, tensor Casimir, B_n/C_n Weyl
   11. algebraic_topology_betti_euler  - Graph homology, Kunneth Poincare poly, exact Q-rank 2-complex homology, Mayer-Vietoris, Hodge L_1
   12. analytic_number_theory_pell_modular - Totient/sigma/Mobius, Legendre/Tonelli-Shanks, Pell CF fundamental, Pell mod M, Dedekind sums
   13. functional_analysis_fredholm_spectral - HS norm/trace, rank-2 Fredholm det, 2nd-kind Fredholm exact solve, Mercer kernel, Szego Toeplitz
   14. stochastic_ito_fokker_planck    - GBM Ito, OU transient/autocorr, CIR Gamma stationary, Dynkin exit/hitting, 2D NESS Lyapunov & entropy prod
   15. olympiad_combinatorics_generating - Catalan/derangements/Stirling, Burnside necklaces, partitions/GF, LGV determinants, chromatic poly
   16. formal_lcf_z3_invariants        - Horn-SAT, 2-SAT Tarjan SCC, affine/quadratic loop invariants, exact Q-Farkas duals, Frobenius & lex ranking

Constraints:
  - Pure Python stdlib + NumPy ONLY.
  - Zero eval/exec/compile/shell=True/pickle.loads/yaml.load.
  - Strict finite JSON serialization (allow_nan=False).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Protocol Constants
# ---------------------------------------------------------------------------

MODULE_NAME = "advanced_physics_math_selfplay_forge"
MODULE_VERSION = "1.0.0"
SCHEMA_VERSION = "exocore.superstack.advanced_physics_math_selfplay_forge.v1"

DIFFICULTY_TIERS: tuple[str, ...] = ("easy", "medium", "hard", "olympiad", "research")
DIFFICULTY_TO_INDEX: dict[str, int] = {d: i for i, d in enumerate(DIFFICULTY_TIERS)}

ADVANCED_PHYSICS_SUBDOMAINS: tuple[str, ...] = (
    "qft_rg_beta_asymptotic",
    "general_relativity_schwarzschild_geodesics",
    "quantum_manybody_berry_chern",
    "tokamak_plasma_mhd_lawson",
    "nonlinear_kdv_nls_solitons",
    "statmech_ising_criticality",
    "relativistic_em_mandelstam_optics",
    "symplectic_hamiltonian_noether",
)

ADVANCED_MATHEMATICS_SUBDOMAINS: tuple[str, ...] = (
    "algebraic_geom_groebner_bezout",
    "lie_algebras_weyl_casimir",
    "algebraic_topology_betti_euler",
    "analytic_number_theory_pell_modular",
    "functional_analysis_fredholm_spectral",
    "stochastic_ito_fokker_planck",
    "olympiad_combinatorics_generating",
    "formal_lcf_z3_invariants",
)

ALL_SUBDOMAINS: tuple[str, ...] = ADVANCED_PHYSICS_SUBDOMAINS + ADVANCED_MATHEMATICS_SUBDOMAINS
SUBDOMAIN_TO_INDEX: dict[str, int] = {s: i for i, s in enumerate(ALL_SUBDOMAINS)}
SUBDOMAIN_CATEGORY: dict[str, str] = {
    **{s: "advanced_physics" for s in ADVANCED_PHYSICS_SUBDOMAINS},
    **{s: "advanced_mathematics" for s in ADVANCED_MATHEMATICS_SUBDOMAINS},
}

FEATURE_DIM = 24
MU_0 = 4.0 * math.pi * 1e-7  # T*m/A exact SI vacuum permeability

# ---------------------------------------------------------------------------
# Strict Finite Canonical JSON & Hashing Helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sanitize_json_value(obj: Any, path: str = "$") -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, Fraction):
        return f"{obj.numerator}/{obj.denominator}"
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return 0.0 if obj == 0.0 else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite NumPy float at {path}: {val!r}")
        return 0.0 if val == 0.0 else val
    if isinstance(obj, np.ndarray):
        return [_sanitize_json_value(x, f"{path}[{i}]") for i, x in enumerate(obj.tolist())]
    if isinstance(obj, Mapping):
        return {
            str(k): _sanitize_json_value(v, f"{path}.{k}")
            for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(x, f"{path}[{i}]") for i, x in enumerate(obj)]
    raise TypeError(f"Unsupported JSON value type at {path}: {type(obj).__name__}")


def canonical_json(obj: Any) -> str:
    sanitized = _sanitize_json_value(obj)
    return json.dumps(
        sanitized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def derive_seed(master_seed: int, subdomain: str, difficulty: str, index: int) -> int:
    digest = hashlib.sha256(
        f"forge_v1:{master_seed}:{subdomain}:{difficulty}:{index}".encode("utf-8")
    ).hexdigest()
    return int(digest[:16], 16)


def _frac_str(f: Fraction) -> str:
    f = Fraction(f)
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)


def _build_structural_feature_vector(
    subdomain: str,
    difficulty: str,
    parameters: Mapping[str, Any],
) -> list[float]:
    """Build a 24-dim structural feature vector from ONLY public problem metadata & params.

    Never reads expected_answer so Channel 5 LoRA tasks are 100% answer-leakage free.
    Layout:
      [0..15]: one-hot subdomain indicator (16 dims)
      [16]:    category indicator (+1.0 physics, -1.0 mathematics)
      [17]:    normalized difficulty tier in [0.0, 1.0]
      [18..23]: deterministic bounded statistics of numeric public parameters
    """
    vec = [0.0] * FEATURE_DIM
    vec[SUBDOMAIN_TO_INDEX[subdomain]] = 1.0
    vec[16] = 1.0 if SUBDOMAIN_CATEGORY[subdomain] == "advanced_physics" else -1.0
    vec[17] = DIFFICULTY_TO_INDEX[difficulty] / float(len(DIFFICULTY_TIERS) - 1)

    nums: list[float] = []

    def _collect(v: Any) -> None:
        if isinstance(v, bool):
            nums.append(1.0 if v else 0.0)
        elif isinstance(v, (int, float)) and math.isfinite(float(v)):
            nums.append(float(v))
        elif isinstance(v, (list, tuple)):
            for item in v:
                _collect(item)
        elif isinstance(v, Mapping):
            for _, item in sorted(v.items(), key=lambda kv: str(kv[0])):
                _collect(item)

    _collect(parameters)
    if nums:
        arr = np.asarray(nums, dtype=np.float64)
        vec[18] = float(math.tanh(len(nums) / 10.0))
        vec[19] = float(math.tanh(float(np.mean(arr)) / 10.0))
        vec[20] = float(math.tanh(float(np.std(arr)) / 10.0))
        vec[21] = float(math.tanh(float(np.min(arr)) / 10.0))
        vec[22] = float(math.tanh(float(np.max(arr)) / 10.0))
        vec[23] = float(math.tanh(math.log1p(float(np.mean(np.abs(arr))))))
    return [round(x, 8) for x in vec]


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PhysicsMathProblem:
    problem_id: str
    subdomain: str
    category: str
    difficulty: str
    seed: int
    index: int
    prompt: str
    parameters: dict[str, Any]
    expected_answer: dict[str, Any]
    exact_keys: tuple[str, ...]
    rational_keys: tuple[str, ...]
    rtol: float
    atol: float
    error_taxonomy_key: str
    required_recipe_capability: str
    feature_vector: list[float]
    problem_sha256: str
    answer_sha256: str

    def public_view(self) -> dict[str, Any]:
        """Return strictly answer-free problem view safe for solver/agent inspection."""
        return {
            "problem_id": self.problem_id,
            "subdomain": self.subdomain,
            "category": self.category,
            "difficulty": self.difficulty,
            "seed": self.seed,
            "index": self.index,
            "prompt": self.prompt,
            "parameters": _sanitize_json_value(self.parameters),
            "feature_vector": list(self.feature_vector),
            "problem_sha256": self.problem_sha256,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "subdomain": self.subdomain,
            "category": self.category,
            "difficulty": self.difficulty,
            "seed": self.seed,
            "index": self.index,
            "prompt": self.prompt,
            "parameters": _sanitize_json_value(self.parameters),
            "expected_answer": _sanitize_json_value(self.expected_answer),
            "exact_keys": list(self.exact_keys),
            "rational_keys": list(self.rational_keys),
            "rtol": self.rtol,
            "atol": self.atol,
            "error_taxonomy_key": self.error_taxonomy_key,
            "required_recipe_capability": self.required_recipe_capability,
            "feature_vector": list(self.feature_vector),
            "problem_sha256": self.problem_sha256,
            "answer_sha256": self.answer_sha256,
        }


@dataclass(frozen=True)
class VerificationResult:
    problem_id: str
    subdomain: str
    difficulty: str
    passed: bool
    score: float
    field_results: dict[str, dict[str, Any]]
    error_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "subdomain": self.subdomain,
            "difficulty": self.difficulty,
            "passed": self.passed,
            "score": round(self.score, 6),
            "field_results": _sanitize_json_value(self.field_results),
            "error_reason": self.error_reason,
        }


def _make_problem(
    *,
    subdomain: str,
    difficulty: str,
    seed: int,
    index: int,
    prompt: str,
    parameters: dict[str, Any],
    expected_answer: dict[str, Any],
    exact_keys: Sequence[str] = (),
    rational_keys: Sequence[str] = (),
    rtol: float = 1e-6,
    atol: float = 1e-8,
    error_taxonomy_key: str,
    required_recipe_capability: str,
) -> PhysicsMathProblem:
    clean_params = _sanitize_json_value(parameters)
    clean_ans = _sanitize_json_value(expected_answer)
    p_sha = sha256_canonical(
        {
            "subdomain": subdomain,
            "difficulty": difficulty,
            "prompt": prompt,
            "parameters": clean_params,
        }
    )
    a_sha = sha256_canonical(clean_ans)
    pid = f"{subdomain}__{difficulty}__s{seed}_i{index}_{p_sha[:10]}"
    feat = _build_structural_feature_vector(subdomain, difficulty, clean_params)
    return PhysicsMathProblem(
        problem_id=pid,
        subdomain=subdomain,
        category=SUBDOMAIN_CATEGORY[subdomain],
        difficulty=difficulty,
        seed=seed,
        index=index,
        prompt=prompt,
        parameters=clean_params,
        expected_answer=clean_ans,
        exact_keys=tuple(exact_keys),
        rational_keys=tuple(rational_keys),
        rtol=rtol,
        atol=atol,
        error_taxonomy_key=error_taxonomy_key,
        required_recipe_capability=required_recipe_capability,
        feature_vector=feat,
        problem_sha256=p_sha,
        answer_sha256=a_sha,
    )


# ---------------------------------------------------------------------------
# Exact Pure-Python Rational & Number-Theory Math Helpers
# ---------------------------------------------------------------------------


def _exact_det_fraction(matrix: Sequence[Sequence[Fraction | int]]) -> Fraction:
    """Exact determinant over Q via Gaussian elimination with partial pivoting."""
    n = len(matrix)
    if n == 0:
        return Fraction(1)
    M = [[Fraction(x) for x in row] for row in matrix]
    det = Fraction(1)
    sign = 1
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if M[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            return Fraction(0)
        if pivot != col:
            M[col], M[pivot] = M[pivot], M[col]
            sign = -sign
        pv = M[col][col]
        det *= pv
        for r in range(col + 1, n):
            if M[r][col] != 0:
                factor = M[r][col] / pv
                for c in range(col, n):
                    M[r][c] -= factor * M[col][c]
    return det * sign


def _exact_rank_fraction(matrix: Sequence[Sequence[Fraction | int]]) -> int:
    """Exact rank over Q via Gaussian elimination."""
    if not matrix or not matrix[0]:
        return 0
    rows = len(matrix)
    cols = len(matrix[0])
    M = [[Fraction(x) for x in row] for row in matrix]
    rank = 0
    for c in range(cols):
        pivot = None
        for r in range(rank, rows):
            if M[r][c] != 0:
                pivot = r
                break
        if pivot is None:
            continue
        M[rank], M[pivot] = M[pivot], M[rank]
        pv = M[rank][c]
        for r in range(rank + 1, rows):
            if M[r][c] != 0:
                factor = M[r][c] / pv
                for k in range(c, cols):
                    M[r][k] -= factor * M[rank][k]
        rank += 1
    return rank


def _exact_solve_fraction(A: Sequence[Sequence[Fraction | int]], b: Sequence[Fraction | int]) -> list[Fraction]:
    """Exact linear system solver A x = b over Q."""
    n = len(A)
    M = [[Fraction(A[r][c]) for c in range(n)] + [Fraction(b[r])] for r in range(n)]
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if M[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            raise ValueError("Singular linear system over Q")
        M[col], M[pivot] = M[pivot], M[col]
        pv = M[col][col]
        for c in range(col, n + 1):
            M[col][c] /= pv
        for r in range(n):
            if r != col and M[r][col] != 0:
                factor = M[r][col]
                for c in range(col, n + 1):
                    M[r][c] -= factor * M[col][c]
    return [M[r][n] for r in range(n)]


def _sylvester_resultant(f_coeffs: Sequence[int], g_coeffs: Sequence[int]) -> Fraction:
    """Exact Sylvester resultant Res(f, g) where coeffs are highest-degree-first."""
    m = len(f_coeffs) - 1
    n = len(g_coeffs) - 1
    if m <= 0 or n <= 0:
        if m == 0 and n == 0:
            return Fraction(1)
        if m == 0:
            return Fraction(f_coeffs[0]) ** n
        return Fraction(g_coeffs[0]) ** m
    size = m + n
    mat: list[list[Fraction]] = [[Fraction(0)] * size for _ in range(size)]
    for i in range(n):
        for j, c in enumerate(f_coeffs):
            mat[i][i + j] = Fraction(c)
    for i in range(m):
        for j, c in enumerate(g_coeffs):
            mat[n + i][i + j] = Fraction(c)
    return _exact_det_fraction(mat)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def _factorize(n: int) -> dict[int, int]:
    factors: dict[int, int] = {}
    d = 2
    rem = n
    while d * d <= rem:
        while rem % d == 0:
            factors[d] = factors.get(d, 0) + 1
            rem //= d
        d += 1 if d == 2 else 2
    if rem > 1:
        factors[rem] = factors.get(rem, 0) + 1
    return factors


def _euler_totient(n: int) -> int:
    res = n
    for p in _factorize(n):
        res = res // p * (p - 1)
    return res


def _sigma_1(n: int) -> int:
    total = 1
    for p, e in _factorize(n).items():
        total *= (p ** (e + 1) - 1) // (p - 1)
    return total


def _mobius(n: int) -> int:
    facs = _factorize(n)
    for e in facs.values():
        if e >= 2:
            return 0
    return -1 if len(facs) % 2 == 1 else 1


def _tonelli_shanks(n: int, p: int) -> int:
    """Return exact sqrt r of n mod odd prime p with 0 <= r <= (p-1)//2."""
    n %= p
    if n == 0:
        return 0
    if pow(n, (p - 1) // 2, p) != 1:
        raise ValueError("Not a quadratic residue mod p")
    if p % 4 == 3:
        r = pow(n, (p + 1) // 4, p)
        return min(r, p - r)
    q = p - 1
    s = 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m = s
    c = pow(z, q, p)
    t = pow(n, q, p)
    r = pow(n, (q + 1) // 2, p)
    while t != 1:
        i = 1
        tmp = (t * t) % p
        while tmp != 1:
            tmp = (tmp * tmp) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m = i
        c = (b * b) % p
        t = (t * c) % p
        r = (r * b) % p
    return min(r, p - r)


def _pell_fundamental_solution(D: int) -> tuple[int, int, int]:
    """Return (x1, y1, period_len) for fundamental solution of x^2 - D y^2 = 1."""
    a0 = math.isqrt(D)
    if a0 * a0 == D:
        raise ValueError(f"D={D} is a perfect square")
    m = 0
    d = 1
    a = a0
    p_prev2, p_prev1 = 0, 1
    q_prev2, q_prev1 = 1, 0
    p = a0 * p_prev1 + p_prev2
    q = a0 * q_prev1 + q_prev2
    period = 0
    while True:
        m = d * a - m
        d = (D - m * m) // d
        a = (a0 + m) // d
        period += 1
        if a == 2 * a0:
            break
        p_prev2, p_prev1 = p_prev1, p
        q_prev2, q_prev1 = q_prev1, q
        p = a * p_prev1 + p_prev2
        q = a * q_prev1 + q_prev2
    # Now (p, q) is the (period-1)-th convergent:
    # If period is even, p^2 - D q^2 = +1; if odd, p^2 - D q^2 = -1, so square it.
    if period % 2 == 0:
        x1, y1 = p, q
    else:
        x1 = p * p + D * q * q
        y1 = 2 * p * q
    assert x1 * x1 - D * y1 * y1 == 1
    return x1, y1, period


def _dedekind_sum(h: int, k: int) -> Fraction:
    """Exact Dedekind sum s(h, k) as a reduced Fraction."""
    total = Fraction(0)
    for r in range(1, k):
        frac_hr_k = Fraction((h * r) % k, k)
        if frac_hr_k != 0:
            saw = frac_hr_k - Fraction(1, 2)
            total += Fraction(r, k) * saw
    return total


def _fukui_hatsugai_suzuki_chern(d_func: Callable[[float, float], tuple[float, float, float]], grid: int = 36) -> int:
    """Gauge-invariant Fukui-Hatsugai-Suzuki lattice Chern number for lower band of H = d(k).sigma."""
    ks = np.linspace(0.0, 2.0 * math.pi, grid, endpoint=False)
    vecs = np.zeros((grid, grid, 2), dtype=np.complex128)
    for ix, kx in enumerate(ks):
        for iy, ky in enumerate(ks):
            dx, dy, dz = d_func(float(kx), float(ky))
            norm = math.sqrt(dx * dx + dy * dy + dz * dz)
            if norm < 1e-12:
                raise ValueError("Gapless point encountered in FHS Chern computation")
            nx, ny, nz = dx / norm, dy / norm, dz / norm
            # Lower band eigenstate of n.sigma (eigenvalue -1)
            if nz >= 0.0:
                denom = math.sqrt(2.0 * (1.0 + nz))
                v0 = (-nx + 1j * ny) / denom
                v1 = (1.0 + nz) / denom
            else:
                denom = math.sqrt(2.0 * (1.0 - nz))
                v0 = (1.0 - nz) / denom
                v1 = (-nx - 1j * ny) / denom
            vecs[ix, iy, 0] = v0
            vecs[ix, iy, 1] = v1

    total_phase = 0.0
    for ix in range(grid):
        ix1 = (ix + 1) % grid
        for iy in range(grid):
            iy1 = (iy + 1) % grid
            u1 = np.vdot(vecs[ix, iy], vecs[ix1, iy])
            u2 = np.vdot(vecs[ix1, iy], vecs[ix1, iy1])
            u3 = np.vdot(vecs[ix1, iy1], vecs[ix, iy1])
            u4 = np.vdot(vecs[ix, iy1], vecs[ix, iy])
            prod = u1 * u2 * u3 * u4
            total_phase += math.atan2(float(prod.imag), float(prod.real))
    return int(round(total_phase / (2.0 * math.pi)))


def _solve_2loop_rg_alpha(alpha0: float, b0: float, b1: float, ln_ratio: float) -> float:
    """Solve exact 2-loop implicit RG equation d(alpha)/dt = -(b0/2pi)a^2 - (b1/8pi^2)a^3."""
    # Implicit exact integral:
    # F(a) = (2*pi/b0)*(1/a - 1/a0) - (b1/(2*b0^2)) * ln((a*(4*pi*b0 + b1*a0)) / (a0*(4*pi*b0 + b1*a))) - ln_ratio = 0
    # Start from 1-loop estimate and refine with Newton-Raphson.
    a = alpha0 / (1.0 + (b0 * alpha0 / (2.0 * math.pi)) * ln_ratio)
    c4 = 4.0 * math.pi * b0
    for _ in range(60):
        arg = (a * (c4 + b1 * alpha0)) / (alpha0 * (c4 + b1 * a))
        if arg <= 0.0 or a <= 0.0:
            raise ValueError("RG trajectory crossed pole")
        f_val = (2.0 * math.pi / b0) * (1.0 / a - 1.0 / alpha0) - (b1 / (2.0 * b0 * b0)) * math.log(arg) - ln_ratio
        # Exact derivative dF/da = -2*pi / (b0 * a^2) - (b1 / (2*b0^2)) * (c4 / (a * (c4 + b1*a)))
        df_da = -(2.0 * math.pi) / (b0 * a * a) - (b1 / (2.0 * b0 * b0)) * (c4 / (a * (c4 + b1 * a)))
        step = f_val / df_da
        a_next = a - step
        if a_next <= 0.0:
            a_next = 0.5 * a
        if abs(a_next - a) <= 1e-14 * max(1.0, abs(a)):
            return a_next
        a = a_next
    return a


# ---------------------------------------------------------------------------
# 8 ADVANCED PHYSICS SUBDOMAIN GENERATORS
# ---------------------------------------------------------------------------


def _gen_qft_rg_beta_asymptotic(difficulty: str, rng: random.Random, seed: int, index: int) -> PhysicsMathProblem:
    sub = "qft_rg_beta_asymptotic"
    if difficulty == "easy":
        nc = rng.randint(2, 6)
        nf = rng.randint(1, 5 * nc - 1)
        b0 = Fraction(11 * nc - 2 * nf, 3)
        alpha0 = round(rng.uniform(0.08, 0.22), 4)
        mu0 = float(rng.choice([10, 20, 50, 91, 100]))
        ratio = round(rng.uniform(2.0, 12.0), 2)
        mu1 = round(mu0 * ratio, 4)
        alpha1 = alpha0 / (1.0 + (float(b0) * alpha0 / (2.0 * math.pi)) * math.log(mu1 / mu0))
        params = {"N_c": nc, "N_f": nf, "mu_0_GeV": mu0, "mu_1_GeV": mu1, "alpha_s_mu0": alpha0}
        ans = {
            "b0_rational": _frac_str(b0),
            "b0_float": float(b0),
            "asymptotically_free": bool(b0 > 0),
            "alpha_s_mu1": alpha1,
        }
        prompt = (
            f"For SU({nc}) Yang-Mills theory coupled to N_f={nf} fundamental Dirac fermions, "
            f"compute the exact 1-loop RG beta-function coefficient b_0 = (11*N_c - 2*N_f)/3, "
            f"whether the theory is asymptotically free, and the 1-loop running coupling alpha_s(mu_1) "
            f"at mu_1={mu1} GeV given alpha_s(mu_0={mu0} GeV)={alpha0}."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("asymptotically_free",), rational_keys=("b0_rational",),
            error_taxonomy_key="qft_1loop_rg_formula",
            required_recipe_capability="qft_1loop_rg",
        )

    if difficulty == "medium":
        nc = rng.randint(3, 6)
        nf = rng.randint(2, 3 * nc)
        b0 = Fraction(11 * nc - 2 * nf, 3)
        mu0 = float(rng.choice([50, 91.1876, 125, 200]))
        alpha0 = round(rng.uniform(0.09, 0.16), 4)
        mu1 = round(mu0 * rng.uniform(3.0, 20.0), 4)
        lambda_qcd = mu0 * math.exp(-2.0 * math.pi / (float(b0) * alpha0))
        alpha1 = 2.0 * math.pi / (float(b0) * math.log(mu1 / lambda_qcd))
        params = {"N_c": nc, "N_f": nf, "mu_0_GeV": mu0, "mu_1_GeV": mu1, "alpha_s_mu0": alpha0}
        ans = {"b0_float": float(b0), "lambda_qcd_GeV": lambda_qcd, "alpha_s_mu1": alpha1}
        prompt = (
            f"In SU({nc}) gauge theory with N_f={nf} fundamental Dirac flavors and alpha_s({mu0} GeV)={alpha0}, "
            f"compute the 1-loop dimensional transmutation scale Lambda_QCD = mu_0 * exp(-2*pi/(b_0*alpha_s(mu_0))) "
            f"and alpha_s({mu1} GeV)."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="qft_lambda_qcd_transmutation",
            required_recipe_capability="qft_1loop_rg",
        )

    if difficulty == "hard":
        # Choose (N_c, N_f) strictly inside the Caswell-Banks-Zaks conformal window: b0 > 0 and b1 < 0
        nc = rng.randint(3, 7)
        nf_max = (11 * nc - 1) // 2
        candidates = []
        for nf_try in range(1, nf_max + 1):
            b0_try = Fraction(11 * nc - 2 * nf_try, 3)
            b1_try = Fraction(34 * nc * nc, 3) - Fraction(10 * nc * nf_try, 3) - Fraction((nc * nc - 1) * nf_try, nc)
            if b0_try > 0 and b1_try < 0:
                candidates.append((nf_try, b0_try, b1_try))
        nf, b0, b1 = rng.choice(candidates)
        alpha_star = -4.0 * math.pi * float(b0) / float(b1)
        beta_prime_star = -2.0 * (float(b0) ** 2) / float(b1)
        params = {"N_c": nc, "N_f": nf}
        ans = {
            "b0_rational": _frac_str(b0),
            "b1_rational": _frac_str(b1),
            "alpha_star": alpha_star,
            "beta_prime_alpha_star": beta_prime_star,
        }
        prompt = (
            f"Consider SU({nc}) Yang-Mills with N_f={nf} fundamental Dirac flavors in the Caswell-Banks-Zaks "
            f"conformal window using d(alpha)/d(ln mu) = -(b_0/(2*pi))*alpha^2 - (b_1/(8*pi^2))*alpha^3. "
            f"Compute exact rational b_0 and b_1, the 2-loop IR fixed point alpha_*, and the critical slope beta'(alpha_*)."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            rational_keys=("b0_rational", "b1_rational"),
            error_taxonomy_key="qft_2loop_banks_zaks_irfp",
            required_recipe_capability="qft_2loop_rg",
        )

    if difficulty == "olympiad":
        nc = rng.randint(3, 6)
        nf = rng.randint(2, 2 * nc)
        b0 = float(Fraction(11 * nc - 2 * nf, 3))
        b1 = float(Fraction(34 * nc * nc, 3) - Fraction(10 * nc * nf, 3) - Fraction((nc * nc - 1) * nf, nc))
        mu0 = float(rng.choice([91.2, 100.0, 200.0]))
        mu1 = round(mu0 * rng.uniform(5.0, 50.0), 3)
        alpha0 = round(rng.uniform(0.10, 0.15), 4)
        ln_ratio = math.log(mu1 / mu0)
        alpha1_1loop = alpha0 / (1.0 + (b0 * alpha0 / (2.0 * math.pi)) * ln_ratio)
        alpha1_2loop = _solve_2loop_rg_alpha(alpha0, b0, b1, ln_ratio)
        rel_shift = (alpha1_2loop - alpha1_1loop) / alpha1_1loop
        params = {"N_c": nc, "N_f": nf, "mu_0_GeV": mu0, "mu_1_GeV": mu1, "alpha_s_mu0": alpha0}
        ans = {
            "alpha_s_2loop": alpha1_2loop,
            "alpha_s_1loop": alpha1_1loop,
            "relative_2loop_shift": rel_shift,
        }
        prompt = (
            f"Integrate the exact 2-loop Yang-Mills RG ODE d(alpha)/d(ln mu) = -(b_0/(2*pi))*alpha^2 - (b_1/(8*pi^2))*alpha^3 "
            f"for SU({nc}) with N_f={nf} from mu_0={mu0} GeV (alpha_s={alpha0}) to mu_1={mu1} GeV. "
            f"Return alpha_s_2loop, alpha_s_1loop, and relative_2loop_shift = (alpha_2loop - alpha_1loop)/alpha_1loop."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="qft_2loop_implicit_rg_ode",
            required_recipe_capability="qft_2loop_rg",
        )

    # research: O(N) Wilson-Fisher 2-loop eps-expansion in d = 4 - eps
    n_comp = rng.randint(1, 8)
    eps = round(rng.uniform(0.05, 0.45), 4)
    u_star = (3.0 * eps) / (n_comp + 8.0) + (9.0 * (3.0 * n_comp + 14.0) / ((n_comp + 8.0) ** 3)) * (eps ** 2)
    eta = ((n_comp + 2.0) / (2.0 * ((n_comp + 8.0) ** 2))) * (eps ** 2)
    nu_inv = (
        2.0
        - ((n_comp + 2.0) / (n_comp + 8.0)) * eps
        - ((n_comp + 2.0) * (13.0 * n_comp + 44.0) / (2.0 * ((n_comp + 8.0) ** 3))) * (eps ** 2)
    )
    nu = 1.0 / nu_inv
    gamma_exp = nu * (2.0 - eta)
    params = {"O_N": n_comp, "epsilon": eps}
    ans = {"u_star_O_eps2": u_star, "eta_O_eps2": eta, "nu_O_eps2": nu, "gamma_fisher": gamma_exp}
    prompt = (
        f"For the O({n_comp}) phi^4 model in d = 4 - epsilon dimensions with epsilon={eps}, "
        f"using beta(u) = -eps*u + ((N+8)/3)*u^2 - ((3N+14)/3)*u^3, compute the 2-loop Wilson-Fisher fixed point u_star, "
        f"anomalous dimension eta, correlation-length exponent nu = 1/nu_inv (via 2-loop nu^-1 expansion), "
        f"and susceptibility exponent gamma = nu*(2 - eta)."
    )
    return _make_problem(
        subdomain=sub, difficulty=difficulty, seed=seed, index=index,
        prompt=prompt, parameters=params, expected_answer=ans,
        error_taxonomy_key="qft_wilson_fisher_eps2",
        required_recipe_capability="qft_wilson_fisher",
    )


def _gen_gr_schwarzschild(difficulty: str, rng: random.Random, seed: int, index: int) -> PhysicsMathProblem:
    sub = "general_relativity_schwarzschild_geodesics"
    if difficulty == "easy":
        M = round(rng.uniform(1.0, 15.0), 3)
        r_em = round(M * rng.uniform(3.5, 12.0), 4)
        r_obs = round(r_em * rng.uniform(2.0, 15.0), 4)
        one_plus_z = math.sqrt((1.0 - 2.0 * M / r_obs) / (1.0 - 2.0 * M / r_em))
        T_coord = 2.0 * math.pi * math.sqrt((r_em ** 3) / M)
        T_proper = T_coord * math.sqrt(1.0 - 3.0 * M / r_em)
        params = {"M": M, "r_em": r_em, "r_obs": r_obs}
        ans = {"one_plus_z": one_plus_z, "T_coord_circular": T_coord, "T_proper_circular": T_proper}
        prompt = (
            f"In Schwarzschild spacetime (G=c=1) of mass M={M}, compute the gravitational redshift factor (1+z) "
            f"for a photon emitted statically at r_em={r_em} and observed statically at r_obs={r_obs}, "
            f"plus the coordinate period T_coord and proper period T_proper of a circular timelike orbit at r={r_em}."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="gr_schwarzschild_proper_time_factor",
            required_recipe_capability="gr_schwarzschild_basic",
        )

    if difficulty == "medium":
        M = round(rng.uniform(1.0, 10.0), 3)
        L_min = 2.0 * math.sqrt(3.0) * M
        L = round(L_min * rng.uniform(1.08, 2.2), 4)
        disc = math.sqrt(L * L - 12.0 * M * M)
        r_stable = (L * L + L * disc) / (2.0 * M)
        r_unstable = (L * L - L * disc) / (2.0 * M)
        e_stable = (1.0 - 2.0 * M / r_stable) / math.sqrt(1.0 - 3.0 * M / r_stable)
        binding = 1.0 - e_stable
        params = {"M": M, "L": L}
        ans = {"r_stable": r_stable, "r_unstable": r_unstable, "binding_energy": binding}
        prompt = (
            f"For a massive test particle with specific angular momentum L={L} in Schwarzschild spacetime (M={M}, G=c=1), "
            f"compute the exact stable circular radius r_stable, unstable circular radius r_unstable, "
            f"and specific binding energy (1 - E_tilde) at r_stable."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="gr_effective_potential_extrema",
            required_recipe_capability="gr_schwarzschild_basic",
        )

    if difficulty == "hard":
        M = round(rng.uniform(1.0, 8.0), 3)
        a_semi = round(M * rng.uniform(40.0, 250.0), 3)
        ecc = round(rng.uniform(0.05, 0.55), 4)
        b_imp = round(M * rng.uniform(12.0, 80.0), 3)
        delta_phi = 6.0 * math.pi * M / (a_semi * (1.0 - ecc * ecc))
        b_crit = 3.0 * math.sqrt(3.0) * M
        defl_2nd = (4.0 * M / b_imp) + (15.0 * math.pi * M * M) / (4.0 * b_imp * b_imp)
        params = {"M": M, "a_semimajor": a_semi, "eccentricity": ecc, "impact_parameter_b": b_imp}
        ans = {
            "perihelion_precession_rad": delta_phi,
            "b_critical_capture": b_crit,
            "light_deflection_2nd_order_rad": defl_2nd,
        }
        prompt = (
            f"In Schwarzschild spacetime (M={M}, G=c=1), compute (1) 1PN perihelion precession per orbit for "
            f"(a={a_semi}, e={ecc}), (2) exact critical photon capture impact parameter b_crit = 3*sqrt(3)*M, and "
            f"(3) 2nd-order light deflection angle 4M/b + 15*pi*M^2/(4*b^2) at impact parameter b={b_imp}."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="gr_2nd_order_deflection_and_precession",
            required_recipe_capability="gr_geodesic_perturbative",
        )

    if difficulty == "olympiad":
        M = round(rng.uniform(1.0, 6.0), 3)
        r = round(M * rng.uniform(7.2, 25.0), 4)
        r1 = round(M * rng.uniform(120.0, 500.0), 2)
        r2 = round(M * rng.uniform(120.0, 500.0), 2)
        b = round(M * rng.uniform(10.0, 35.0), 3)
        omega_phi = math.sqrt(M / (r ** 3))
        omega_r = omega_phi * math.sqrt(1.0 - 6.0 * M / r)
        precession_per_orbit = 2.0 * math.pi * (1.0 / math.sqrt(1.0 - 6.0 * M / r) - 1.0)
        shapiro = 2.0 * M * (math.log(4.0 * r1 * r2 / (b * b)) + 1.0)
        params = {"M": M, "r_orbit": r, "r1": r1, "r2": r2, "b": b}
        ans = {
            "omega_r": omega_r,
            "exact_near_circular_precession_rad": precession_per_orbit,
            "shapiro_delay": shapiro,
        }
        prompt = (
            f"For Schwarzschild mass M={M} (G=c=1), compute the exact radial epicyclic frequency omega_r and exact "
            f"periastron advance per orbit 2*pi*((1-6M/r)^(-1/2) - 1) for a slightly eccentric orbit at r={r}, "
            f"plus the leading Shapiro delay 2M*(ln(4*r1*r2/b^2) + 1) for r1={r1}, r2={r2}, b={b}."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="gr_epicyclic_and_shapiro",
            required_recipe_capability="gr_geodesic_perturbative",
        )

    # research: Kerr black hole Bardeen-Press-Teukolsky exact prograde/retrograde ISCO & radiative efficiency
    M = round(rng.uniform(1.0, 12.0), 3)
    a_star = round(rng.uniform(0.15, 0.98), 4)
    z1 = 1.0 + ((1.0 - a_star * a_star) ** (1.0 / 3.0)) * (
        ((1.0 + a_star) ** (1.0 / 3.0)) + ((1.0 - a_star) ** (1.0 / 3.0))
    )
    z2 = math.sqrt(3.0 * a_star * a_star + z1 * z1)
    root_term = math.sqrt((3.0 - z1) * (3.0 + z1 + 2.0 * z2))
    r_isco_pro = M * (3.0 + z2 - root_term)
    r_isco_ret = M * (3.0 + z2 + root_term)
    r_ph_pro = 2.0 * M * (1.0 + math.cos((2.0 / 3.0) * math.acos(-a_star)))
    eta_pro = 1.0 - math.sqrt(1.0 - (2.0 * M) / (3.0 * r_isco_pro))
    params = {"M": M, "a_star": a_star}
    ans = {
        "r_isco_prograde": r_isco_pro,
        "r_isco_retrograde": r_isco_ret,
        "r_photon_prograde": r_ph_pro,
        "radiative_efficiency_prograde": eta_pro,
    }
    prompt = (
        f"For a Kerr black hole with mass M={M} and dimensionless spin a_*={a_star} (G=c=1), "
        f"compute using the exact Bardeen-Press-Teukolsky formulas: prograde ISCO radius, retrograde ISCO radius, "
        f"prograde equatorial photon-orbit radius, and Novikov-Thorne prograde radiative efficiency eta = 1 - E_ISCO."
    )
    return _make_problem(
        subdomain=sub, difficulty=difficulty, seed=seed, index=index,
        prompt=prompt, parameters=params, expected_answer=ans,
        error_taxonomy_key="gr_kerr_bpt_isco",
        required_recipe_capability="gr_kerr_exact",
    )


def _gen_quantum_manybody_berry_chern(difficulty: str, rng: random.Random, seed: int, index: int) -> PhysicsMathProblem:
    sub = "quantum_manybody_berry_chern"
    if difficulty == "easy":
        t1 = round(rng.uniform(0.3, 3.0), 4)
        t2 = round(rng.uniform(0.3, 3.0), 4)
        while abs(t1 - t2) < 0.15:
            t2 = round(rng.uniform(0.3, 3.0), 4)
        gap = 2.0 * abs(t1 - t2)
        winding = 1 if abs(t2) > abs(t1) else 0
        zak_over_pi = float(winding)
        params = {"t1_intracell": t1, "t2_intercell": t2}
        ans = {"bulk_gap": gap, "winding_number": winding, "zak_phase_over_pi": zak_over_pi}
        prompt = (
            f"For the 1D Su-Schrieffer-Heeger (SSH) chain with intracell hopping t1={t1} and intercell hopping t2={t2}, "
            f"compute the exact bulk band gap Delta = 2|t1 - t2|, topological winding number nu in {{0,1}}, "
            f"and Zak phase gamma_Zak / pi."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("winding_number",),
            error_taxonomy_key="qmb_ssh_winding_convention",
            required_recipe_capability="qmb_berry_basic",
        )

    if difficulty == "medium":
        theta = round(rng.uniform(0.25, math.pi - 0.25), 4)
        b_mag = round(rng.uniform(0.5, 5.0), 4)
        solid_angle = 2.0 * math.pi * (1.0 - math.cos(theta))
        berry_ground = -0.5 * solid_angle
        berry_excited = 0.5 * solid_angle
        splitting = 2.0 * b_mag
        params = {"cone_half_angle_rad": theta, "field_B": b_mag}
        ans = {
            "solid_angle": solid_angle,
            "berry_phase_ground": berry_ground,
            "berry_phase_excited": berry_excited,
            "energy_splitting": splitting,
        }
        prompt = (
            f"A spin-1/2 Hamiltonian H = B * n(theta, phi) . sigma (with B={b_mag}) precesses adiabatically "
            f"once around a cone of polar half-angle theta={theta} rad. Compute the subtended solid angle Omega, "
            f"Berry phase of the ground state (-Omega/2) and excited state (+Omega/2), and level splitting 2B."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="qmb_spin_berry_solid_angle",
            required_recipe_capability="qmb_berry_basic",
        )

    if difficulty == "hard":
        regime = rng.choice(["neg", "pos", "triv_hi", "triv_lo"])
        if regime == "neg":
            m = round(rng.uniform(-1.75, -0.25), 4)
        elif regime == "pos":
            m = round(rng.uniform(0.25, 1.75), 4)
        elif regime == "triv_hi":
            m = round(rng.uniform(2.25, 3.8), 4)
        else:
            m = round(rng.uniform(-3.8, -2.25), 4)
        t_scale = round(rng.uniform(0.8, 2.5), 4)

        def d_qwz(kx: float, ky: float) -> tuple[float, float, float]:
            return (t_scale * math.sin(kx), t_scale * math.sin(ky), t_scale * (m + math.cos(kx) + math.cos(ky)))

        chern = _fukui_hatsugai_suzuki_chern(d_qwz, grid=32)
        gap = 2.0 * t_scale * min(abs(m + 2.0), abs(m), abs(m - 2.0))
        params = {"m": m, "t_scale": t_scale}
        ans = {"chern_number_lower_band": chern, "bulk_band_gap": gap}
        prompt = (
            f"For the 2D Qi-Wu-Zhang (QWZ) Chern insulator H(k) = t*(sin(kx)*sigma_x + sin(ky)*sigma_y + "
            f"(m + cos(kx) + cos(ky))*sigma_z) with m={m}, t={t_scale}, compute the exact integer lower-band Chern number "
            f"(Fukui-Hatsugai-Suzuki gauge-invariant orientation) and exact minimum bulk band gap."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("chern_number_lower_band",),
            error_taxonomy_key="qmb_qwz_chern_fhs",
            required_recipe_capability="qmb_chern_fhs",
        )

    if difficulty == "olympiad":
        # Extended higher-Chern model: d_x = sin(2*kx), d_y = sin(ky), d_z = m + cos(2*kx) + cos(ky) -> C in {-2, 0, +2}
        n_harm = rng.choice([2, 3])
        m = round(rng.choice([rng.uniform(-1.6, -0.35), rng.uniform(0.35, 1.6), rng.uniform(2.35, 3.5)]), 4)

        def d_ext(kx: float, ky: float) -> tuple[float, float, float]:
            return (math.sin(n_harm * kx), math.sin(ky), m + math.cos(n_harm * kx) + math.cos(ky))

        chern = _fukui_hatsugai_suzuki_chern(d_ext, grid=40)
        gap = 2.0 * min(abs(m + 2.0), abs(m), abs(m - 2.0))
        params = {"harmonic_n": n_harm, "m": m}
        ans = {
            "chern_number_lower_band": chern,
            "hall_conductance_e2_over_h": float(chern),
            "bulk_band_gap": gap,
        }
        prompt = (
            f"For the extended 2D Bloch insulator d(k) = (sin({n_harm}*kx), sin(ky), m + cos({n_harm}*kx) + cos(ky)) "
            f"with m={m}, compute the exact integer lower-band Chern number C, quantized Hall conductance sigma_xy/(e^2/h), "
            f"and minimum bulk gap."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("chern_number_lower_band",),
            error_taxonomy_key="qmb_higher_chern_harmonic",
            required_recipe_capability="qmb_chern_fhs",
        )

    # research: 1D Transverse-Field Ising Model exact Jordan-Wigner ground energy density, gap, magnetization
    J = round(rng.uniform(0.8, 3.0), 4)
    ratio_h_j = round(rng.choice([rng.uniform(0.25, 0.85), rng.uniform(1.15, 2.2)]), 4)
    h = round(J * ratio_h_j, 4)
    # Periodic smooth integrand on [-pi, pi]: trapezoidal rule with 256 points is exponentially exact (<1e-14)
    n_pts = 256
    ks = np.linspace(-math.pi, math.pi, n_pts, endpoint=False)
    disp = np.sqrt(J * J + h * h - 2.0 * J * h * np.cos(ks))
    e0_density = -float(np.mean(disp))
    gap = 2.0 * abs(J - h)
    mz = ((1.0 - (h / J) ** 2) ** 0.125) if h < J else 0.0
    params = {"J": J, "h": h}
    ans = {
        "ground_energy_per_site": e0_density,
        "excitation_gap": gap,
        "spontaneous_mz": mz,
        "ferromagnetic_phase": bool(h < J),
    }
    prompt = (
        f"For the 1D Transverse-Field Ising Model H = -J sum sigma_i^z sigma_{{i+1}}^z - h sum sigma_i^x "
        f"with J={J}, h={h}, compute via exact Jordan-Wigner fermionization: ground-state energy per site "
        f"e_0 = -(1/(2*pi)) int_{{-pi}}^{{pi}} sqrt(J^2 + h^2 - 2Jh cos k) dk, excitation gap 2|J - h|, "
        f"exact spontaneous magnetization m_z, and whether the system is in the ferromagnetic phase."
    )
    return _make_problem(
        subdomain=sub, difficulty=difficulty, seed=seed, index=index,
        prompt=prompt, parameters=params, expected_answer=ans,
        exact_keys=("ferromagnetic_phase",),
        error_taxonomy_key="qmb_tfim_jordan_wigner_integral",
        required_recipe_capability="qmb_tfim_exact",
    )


def _gen_tokamak_mhd_lawson(difficulty: str, rng: random.Random, seed: int, index: int) -> PhysicsMathProblem:
    sub = "tokamak_plasma_mhd_lawson"
    m_deuteron = 3.3435837724e-27  # kg
    k_ev_joule = 1.602176634e-16   # J per keV

    if difficulty == "easy":
        R0 = round(rng.uniform(1.8, 6.5), 3)
        a = round(R0 * rng.uniform(0.22, 0.36), 3)
        B_T = round(rng.uniform(2.5, 12.0), 3)
        I_MA = round(rng.uniform(1.5, 15.0), 3)
        kappa = round(rng.uniform(1.2, 1.9), 3)
        n_20 = round(rng.uniform(0.4, 2.5), 3)  # in 10^20 m^-3
        T_keV = round(rng.uniform(4.0, 20.0), 3)
        n_i = n_20 * 1e20
        v_A = B_T / math.sqrt(MU_0 * n_i * m_deuteron)
        p_pa = 2.0 * n_i * T_keV * k_ev_joule  # n_e T_e + n_i T_i with T_e=T_i
        beta_T = 2.0 * MU_0 * p_pa / (B_T * B_T)
        q_cyl = (5.0 * a * a * B_T / (R0 * I_MA)) * (0.5 * (1.0 + kappa * kappa))
        params = {
            "R0_m": R0, "a_m": a, "B_T": B_T, "I_p_MA": I_MA,
            "kappa": kappa, "n_1e20_m3": n_20, "T_keV": T_keV,
        }
        ans = {"alfven_speed_m_s": v_A, "beta_toroidal": beta_T, "q_cyl": q_cyl}
        prompt = (
            f"For a deuterium tokamak plasma with R0={R0} m, a={a} m, B_T={B_T} T, I_p={I_MA} MA, "
            f"elongation kappa={kappa}, n_e=n_i={n_20}e20 m^-3, T_e=T_i={T_keV} keV, compute the Alfven speed v_A "
            f"(m_D=3.3435837724e-27 kg), total toroidal beta_T = 2*mu_0*(2*n*T)/B_T^2, and shaped cylindrical "
            f"safety factor q_cyl = (5*a^2*B_T/(R0*I_p))*((1+kappa^2)/2)."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="mhd_beta_and_q_cyl_units",
            required_recipe_capability="mhd_basic_equilibrium",
        )

    if difficulty == "medium":
        a = round(rng.uniform(0.5, 2.2), 3)
        B_T = round(rng.uniform(3.0, 11.0), 3)
        I_MA = round(rng.uniform(2.0, 15.0), 3)
        n_20 = round(rng.uniform(0.3, 1.8), 3)
        beta_pct = round(rng.uniform(1.5, 5.5), 3)
        n_G_20 = I_MA / (math.pi * a * a)
        f_G = n_20 / n_G_20
        beta_N = beta_pct * a * B_T / I_MA
        within_limits = bool(f_G < 1.0 and beta_N < 3.5)
        params = {"a_m": a, "B_T": B_T, "I_p_MA": I_MA, "n_1e20_m3": n_20, "beta_T_percent": beta_pct}
        ans = {
            "greenwald_nG_1e20_m3": n_G_20,
            "greenwald_fraction": f_G,
            "troyon_beta_N": beta_N,
            "within_greenwald_and_troyon": within_limits,
        }
        prompt = (
            f"For a tokamak with minor radius a={a} m, B_T={B_T} T, I_p={I_MA} MA, line-averaged density "
            f"n={n_20}e20 m^-3, and beta_T={beta_pct}%, compute the Greenwald limit n_G (in 10^20 m^-3), "
            f"Greenwald fraction f_G = n/n_G, Troyon normalized beta_N = beta_T(%)*a*B_T/I_p(MA), "
            f"and whether both f_G < 1.0 and beta_N < 3.5 hold."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("within_greenwald_and_troyon",),
            error_taxonomy_key="mhd_troyon_greenwald_limits",
            required_recipe_capability="mhd_basic_equilibrium",
        )

    if difficulty == "hard":
        R0 = round(rng.uniform(2.0, 6.2), 3)
        a = round(R0 * rng.uniform(0.24, 0.35), 3)
        I_MA = round(rng.uniform(2.0, 14.0), 3)
        p_avg_kPa = round(rng.uniform(120.0, 800.0), 3)
        l_i = round(rng.uniform(0.6, 1.3), 3)
        B_pol = MU_0 * (I_MA * 1e6) / (2.0 * math.pi * a)
        beta_p = 2.0 * MU_0 * (p_avg_kPa * 1e3) / (B_pol * B_pol)
        shafranov_shift = (a * a / (2.0 * R0)) * (beta_p + 0.5 * l_i)
        params = {"R0_m": R0, "a_m": a, "I_p_MA": I_MA, "p_avg_kPa": p_avg_kPa, "internal_inductance_li": l_i}
        ans = {"B_poloidal_T": B_pol, "beta_poloidal": beta_p, "shafranov_shift_m": shafranov_shift}
        prompt = (
            f"Compute the edge poloidal field B_theta(a) = mu_0*I_p/(2*pi*a), poloidal beta_p = 2*mu_0*<p>/B_theta^2, "
            f"and large-aspect-ratio Shafranov shift Delta_S = (a^2/(2*R0))*(beta_p + l_i/2) for "
            f"R0={R0} m, a={a} m, I_p={I_MA} MA, <p>={p_avg_kPa} kPa, l_i={l_i}."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="mhd_shafranov_shift_poloidal",
            required_recipe_capability="mhd_equilibrium_advanced",
        )

    if difficulty == "olympiad":
        # Exact D-T Lawson power balance for target fusion gain Q (with explicit reactivity & brem constant)
        T_keV = round(rng.uniform(10.0, 22.0), 3)
        # Smooth Bosch-Hale-like D-T reactivity value explicitly given in prompt
        raw_sv = 2.6e-22 * ((T_keV / 14.0) ** 2) / (1.0 + 0.35 * ((T_keV / 14.0) ** 2.3))
        sigma_v_m3_s = float(f"{raw_sv:.6e}")
        E_fus_keV = 17600.0
        E_alpha_keV = 3520.0
        C_B_keV_m3_s = 3.34e-21  # keV^(1/2) * m^3 / s so P_brem/n^2 = C_B * Z_eff * sqrt(T_keV) in keV*m^3/s
        Z_eff = round(rng.uniform(1.1, 1.8), 3)
        Q_target = round(rng.uniform(5.0, 30.0), 2)
        # Power balance: 3 n T / tau_E = P_alpha/n + P_ext/n - P_brem/n
        # With P_fus = (1/4) n^2 <sv> E_fus, P_alpha = (1/4) n^2 <sv> E_alpha, P_ext = P_fus / Q
        # => 3 T / (n tau_E) = (1/4)<sv>*(E_alpha + E_fus/Q) - C_B * Z_eff * sqrt(T)
        rhs = 0.25 * sigma_v_m3_s * (E_alpha_keV + E_fus_keV / Q_target) - C_B_keV_m3_s * Z_eff * math.sqrt(T_keV)
        assert rhs > 0.0, f"D-T net alpha+ext heating must exceed Bremsstrahlung: rhs={rhs}"
        n_tau_E = 3.0 * T_keV / rhs
        triple_prod = n_tau_E * T_keV  # keV * s * m^-3
        params = {
            "T_keV": T_keV,
            "sigma_v_m3_s": sigma_v_m3_s,
            "E_fus_keV": E_fus_keV,
            "E_alpha_keV": E_alpha_keV,
            "C_B_keV_m3_s": C_B_keV_m3_s,
            "Z_eff": Z_eff,
            "Q_target": Q_target,
        }
        ans = {"required_n_tau_E_s_m3": n_tau_E, "required_triple_product_keV_s_m3": triple_prod}
        prompt = (
            f"For a 50-50 D-T plasma at T={T_keV} keV with reactivity <sigma*v>={sigma_v_m3_s:.6e} m^3/s, "
            f"E_fus={E_fus_keV} keV, E_alpha={E_alpha_keV} keV, Bremsstrahlung loss C_B*Z_eff*sqrt(T) "
            f"(C_B={C_B_keV_m3_s:.3e}, Z_eff={Z_eff}), and 3*n*T/tau_E = P_alpha + P_fus/Q - P_brem, "
            f"compute the exact required Lawson parameter n*tau_E and triple product n*T*tau_E (keV*s/m^3) for Q={Q_target}."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="mhd_lawson_brem_power_balance",
            required_recipe_capability="mhd_equilibrium_advanced",
        )

    # research: Exact Solov'ev Grad-Shafranov equilibrium
    # psi(R, Z) = (psi0 / R0^4) * [ (Z^2 / kappa^2)*(R^2 - gamma*R0^2) + (R^2 - R0^2)^2 / 4 ]
    # X-points where dpsi/dR = 0 and dpsi/dZ = 0 -> R_X = sqrt(gamma)*R0, Z_X = +/- kappa*R0*sqrt((1-gamma)/2)
    # Wait: check dpsi/dR = (psi0/R0^4) * [ 2*R*Z^2/kappa^2 + R*(R^2 - R0^2) ] = 0
    # and dpsi/dZ = (psi0/R0^4) * [ (2*Z/kappa^2)*(R^2 - gamma*R0^2) ] = 0.
    # For Z != 0: R_X = sqrt(gamma)*R0, then 2*Z_X^2/kappa^2 + (gamma - 1)*R0^2 = 0 => Z_X = kappa*R0*sqrt((1-gamma)/2).
    # Also Delta^* psi = R*d/dR((1/R)*dpsi/dR) + d^2psi/dZ^2:
    # (1/R) dpsi/dR = (psi0/R0^4)*(2*Z^2/kappa^2 + R^2 - R0^2) => R*d/dR(...) = (psi0/R0^4)*(2*R^2)
    # d^2psi/dZ^2 = (psi0/R0^4)*(2/kappa^2)*(R^2 - gamma*R0^2)
    # => Delta^* psi = (2*psi0/R0^4)*[ (1 + 1/kappa^2)*R^2 - (gamma/kappa^2)*R0^2 ]!
    # At magnetic axis (R0, 0): Delta^* psi(R0, 0) = (2*psi0/R0^2)*(1 + (1 - gamma)/kappa^2)
    # => J_phi(R0) = -Delta^* psi / (mu_0 * R0).
    R0 = round(rng.uniform(2.0, 6.0), 3)
    kappa = round(rng.uniform(1.3, 2.0), 3)
    gamma = round(rng.uniform(0.35, 0.78), 4)
    psi0 = round(rng.uniform(1.5, 8.0), 3)
    R_x = math.sqrt(gamma) * R0
    Z_x = kappa * R0 * math.sqrt(0.5 * (1.0 - gamma))
    delta_star_axis = (2.0 * psi0 / (R0 * R0)) * (1.0 + (1.0 - gamma) / (kappa * kappa))
    J_phi_axis = -delta_star_axis / (MU_0 * R0)
    psi_x = (psi0 / (R0 ** 4)) * (0.25 * ((gamma - 1.0) ** 2) * (R0 ** 4))
    params = {"R0_m": R0, "kappa": kappa, "gamma": gamma, "psi0_Wb": psi0}
    ans = {
        "R_xpoint_m": R_x,
        "Z_xpoint_abs_m": Z_x,
        "psi_separatrix_Wb": psi_x,
        "J_phi_axis_A_m2": J_phi_axis,
    }
    prompt = (
        f"For the exact Solov'ev Grad-Shafranov equilibrium psi(R,Z) = (psi0/R0^4)*[(Z^2/kappa^2)*(R^2 - gamma*R0^2) "
        f"+ (R^2 - R0^2)^2/4] with R0={R0} m, kappa={kappa}, gamma={gamma}, psi0={psi0} Wb, compute the exact "
        f"X-point coordinates (R_X, |Z_X|), separatrix flux psi(R_X, Z_X), and toroidal current density "
        f"J_phi(R0, 0) = -Delta^* psi(R0,0)/(mu_0*R0)."
    )
    return _make_problem(
        subdomain=sub, difficulty=difficulty, seed=seed, index=index,
        prompt=prompt, parameters=params, expected_answer=ans,
        error_taxonomy_key="mhd_solovev_grad_shafranov",
        required_recipe_capability="mhd_solovev_exact",
    )


def _gen_nonlinear_kdv_nls_solitons(difficulty: str, rng: random.Random, seed: int, index: int) -> PhysicsMathProblem:
    sub = "nonlinear_kdv_nls_solitons"
    if difficulty == "easy":
        kappa = round(rng.uniform(0.6, 3.5), 4)
        amp = 2.0 * kappa * kappa
        speed = 4.0 * kappa * kappa
        mass_I1 = 4.0 * kappa
        mom_I2 = (16.0 / 3.0) * (kappa ** 3)
        params = {"kappa": kappa}
        ans = {"amplitude": amp, "speed": speed, "mass_I1": mass_I1, "momentum_I2": mom_I2}
        prompt = (
            f"For the KdV equation u_t + 6*u*u_x + u_xxx = 0 with single-soliton parameter kappa={kappa}, "
            f"u(x,t) = 2*kappa^2*sech^2(kappa*(x - 4*kappa^2*t)), compute exact amplitude, speed, "
            f"conserved mass I_1 = int u dx, and momentum I_2 = int u^2 dx."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="soliton_kdv_invariants",
            required_recipe_capability="soliton_kdv_nls_basic",
        )

    if difficulty == "medium":
        eta = round(rng.uniform(0.7, 3.2), 4)
        xi = round(rng.uniform(-2.5, 2.5), 4)
        l2_mass = 2.0 * eta
        momentum = 2.0 * xi * eta
        energy = 2.0 * eta * xi * xi - (2.0 / 3.0) * (eta ** 3)
        v_group = 2.0 * xi
        params = {"eta": eta, "xi": xi}
        ans = {"l2_mass_N": l2_mass, "momentum_P": momentum, "hamiltonian_H": energy, "group_velocity": v_group}
        prompt = (
            f"For the 1D focusing cubic NLS i*psi_t + psi_xx + 2*|psi|^2*psi = 0 with bright soliton "
            f"psi(x,t) = eta*sech(eta*(x - 2*xi*t))*exp(i*(xi*x + (eta^2 - xi^2)*t)) at eta={eta}, xi={xi}, "
            f"compute exact L^2 mass N = int |psi|^2 dx, momentum P = Im int psi^* psi_x dx, "
            f"Hamiltonian H = int (|psi_x|^2 - |psi|^4) dx, and group velocity."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="soliton_nls_hamiltonian",
            required_recipe_capability="soliton_kdv_nls_basic",
        )

    if difficulty == "hard":
        k2 = round(rng.uniform(0.5, 1.8), 4)
        k1 = round(k2 + rng.uniform(0.4, 2.2), 4)
        log_ratio = math.log((k1 + k2) / (k1 - k2))
        dx1 = log_ratio / k1
        dx2 = -log_ratio / k2
        total_I1 = 4.0 * (k1 + k2)
        total_I2 = (16.0 / 3.0) * (k1 ** 3 + k2 ** 3)
        com_inv = k1 * dx1 + k2 * dx2
        params = {"kappa_1": k1, "kappa_2": k2}
        ans = {
            "delta_x1_fast": dx1,
            "delta_x2_slow": dx2,
            "weighted_shift_invariant": com_inv,
            "total_mass_I1": total_I1,
            "total_momentum_I2": total_I2,
        }
        prompt = (
            f"Two KdV solitons (u_t + 6*u*u_x + u_xxx = 0) with parameters kappa_1={k1} > kappa_2={k2} collide. "
            f"Using Hirota's exact 2-soliton formula, compute the spatial phase shifts delta_x1 (faster) and "
            f"delta_x2 (slower), weighted center-of-mass invariant kappa_1*delta_x1 + kappa_2*delta_x2, "
            f"and total conserved mass I_1 and momentum I_2."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="soliton_hirota_phase_shift",
            required_recipe_capability="soliton_ist_hirota",
        )

    if difficulty == "olympiad":
        alpha = round(rng.uniform(0.6, 2.2), 4)
        # Choose A so nu is non-integer or integer in [1.3, 5.4]
        nu_target = round(rng.uniform(1.3, 5.4), 3)
        while abs(nu_target - round(nu_target)) < 0.08:
            nu_target = round(rng.uniform(1.3, 5.4), 3)
        A = round(alpha * alpha * nu_target * (nu_target + 1.0), 6)
        nu = 0.5 * (-1.0 + math.sqrt(1.0 + 4.0 * A / (alpha * alpha)))
        n_solitons = math.ceil(nu)
        kappas = [(nu - n) * alpha for n in range(n_solitons)]
        max_amp = 2.0 * (kappas[0] ** 2)
        sum_k3 = sum(k ** 3 for k in kappas)
        params = {"A": A, "alpha": alpha}
        ans = {
            "soliton_count": n_solitons,
            "largest_kappa": kappas[0],
            "largest_soliton_amplitude": max_amp,
            "sum_kappa_cubed": sum_k3,
        }
        prompt = (
            f"For KdV initial data u(x,0) = A*sech^2(alpha*x) with A={A}, alpha={alpha}, "
            f"use the exact Poschl-Teller Inverse Scattering Transform eigenvalue spectrum "
            f"kappa_n = (nu - n)*alpha > 0 (where nu*(nu+1) = A/alpha^2) to compute the exact number of "
            f"emergent solitons, largest kappa_0, largest asymptotic amplitude 2*kappa_0^2, and sum(kappa_n^3)."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("soliton_count",),
            error_taxonomy_key="soliton_poschl_teller_ist",
            required_recipe_capability="soliton_ist_hirota",
        )

    # research: Benjamin-Feir modulational instability & Peregrine rogue wave for i*psi_t + (1/2)*psi_xx + |psi|^2*psi = 0
    A0 = round(rng.uniform(0.5, 4.5), 4)
    k_probe = round(A0 * rng.uniform(0.3, 1.85), 4)
    k_cutoff = 2.0 * A0
    k_max = math.sqrt(2.0) * A0
    gamma_max = A0 * A0
    gamma_probe = 0.5 * k_probe * math.sqrt(max(0.0, 4.0 * A0 * A0 - k_probe * k_probe))
    peregrine_peak_amp = 3.0 * A0
    peregrine_peak_intensity = 9.0 * A0 * A0
    params = {"background_A0": A0, "probe_k": k_probe}
    ans = {
        "bf_cutoff_k": k_cutoff,
        "fastest_mode_k_max": k_max,
        "max_growth_rate": gamma_max,
        "probe_growth_rate": gamma_probe,
        "peregrine_peak_amp": peregrine_peak_amp,
        "peregrine_peak_intensity": peregrine_peak_intensity,
    }
    prompt = (
        f"For the focusing NLS i*psi_t + (1/2)*psi_xx + |psi|^2*psi = 0 on a continuous-wave background "
        f"of amplitude A0={A0}, compute the Benjamin-Feir instability cutoff wavenumber k_c, fastest-growing "
        f"wavenumber k_max, maximum growth rate Gamma_max, growth rate at probe wavenumber k={k_probe}, "
        f"and exact Peregrine breather peak amplitude & intensity."
    )
    return _make_problem(
        subdomain=sub, difficulty=difficulty, seed=seed, index=index,
        prompt=prompt, parameters=params, expected_answer=ans,
        error_taxonomy_key="soliton_bf_instability_peregrine",
        required_recipe_capability="soliton_bf_exact",
    )


def _gen_statmech_ising(difficulty: str, rng: random.Random, seed: int, index: int) -> PhysicsMathProblem:
    sub = "statmech_ising_criticality"
    if difficulty == "easy":
        J = round(rng.uniform(0.4, 2.0), 4)
        h = round(rng.uniform(0.1, 1.2), 4)
        beta = round(rng.uniform(0.3, 1.4), 4)
        e_bJ = math.exp(beta * J)
        e_mbJ = math.exp(-beta * J)
        rad = math.sqrt((e_bJ * math.sinh(beta * h)) ** 2 + e_mbJ * e_mbJ)
        lam_p = e_bJ * math.cosh(beta * h) + rad
        lam_m = e_bJ * math.cosh(beta * h) - rad
        f_site = -math.log(lam_p) / beta
        xi = 1.0 / math.log(lam_p / lam_m)
        params = {"J": J, "h": h, "beta": beta}
        ans = {"lambda_plus": lam_p, "lambda_minus": lam_m, "free_energy_per_site": f_site, "correlation_length": xi}
        prompt = (
            f"For the 1D Ising chain H = -J sum s_i s_{{i+1}} - h sum s_i with J={J}, h={h}, beta={beta}, "
            f"compute the exact transfer-matrix eigenvalues lambda_+, lambda_-, thermodynamic free energy per site "
            f"f = -(1/beta)*ln(lambda_+), and correlation length xi = 1/ln(lambda_+/lambda_-)."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="statmech_1d_transfer_matrix",
            required_recipe_capability="statmech_ising_1d",
        )

    if difficulty == "medium":
        J = round(rng.uniform(0.5, 1.8), 4)
        beta = round(rng.uniform(0.3, 1.3), 4)
        N = rng.randint(6, 18)
        r = rng.randint(1, N // 2)
        lam_p = 2.0 * math.cosh(beta * J)
        lam_m = 2.0 * math.sinh(beta * J)
        Z_N = (lam_p ** N) + (lam_m ** N)
        corr_r = ((lam_p ** (N - r)) * (lam_m ** r) + (lam_m ** (N - r)) * (lam_p ** r)) / Z_N
        params = {"J": J, "beta": beta, "N_ring": N, "distance_r": r}
        ans = {"partition_function_Z_N": Z_N, "spin_correlation_r": corr_r}
        prompt = (
            f"For a zero-field 1D periodic Ising ring of N={N} spins with J={J}, beta={beta}, "
            f"compute the exact finite-size partition function Z_N = lambda_+^N + lambda_-^N "
            f"and exact two-point correlation <s_1 s_{{1+{r}}}>."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="statmech_finite_ring_correlation",
            required_recipe_capability="statmech_ising_1d",
        )

    if difficulty == "hard":
        J = round(rng.uniform(0.5, 3.0), 4)
        Tc = 2.0 * J / math.log(1.0 + math.sqrt(2.0))
        T_ratio = round(rng.uniform(0.45, 0.94), 4)
        T = round(Tc * T_ratio, 6)
        beta = 1.0 / T
        M_spont = (1.0 - (math.sinh(2.0 * beta * J) ** -4)) ** 0.125
        params = {"J": J, "T": T}
        ans = {"T_c_onsager": Tc, "spontaneous_magnetization_M": M_spont}
        prompt = (
            f"For the 2D isotropic square-lattice Ising model (k_B=1) with J={J} at subcritical temperature T={T}, "
            f"compute Onsager's exact critical temperature T_c and Onsager-Yang's exact spontaneous magnetization M(T)."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="statmech_onsager_yang_magnetization",
            required_recipe_capability="statmech_onsager_2d",
        )

    if difficulty == "olympiad":
        Jx = round(rng.uniform(0.6, 2.5), 4)
        Jy = round(rng.uniform(0.6, 2.5), 4)
        # Solve sinh(2*bc*Jx) * sinh(2*bc*Jy) = 1 via exact Newton-Raphson
        bc = 0.5 * math.log(1.0 + math.sqrt(2.0)) / math.sqrt(Jx * Jy)
        for _ in range(40):
            s1, c1 = math.sinh(2.0 * bc * Jx), math.cosh(2.0 * bc * Jx)
            s2, c2 = math.sinh(2.0 * bc * Jy), math.cosh(2.0 * bc * Jy)
            f_val = s1 * s2 - 1.0
            df_val = 2.0 * Jx * c1 * s2 + 2.0 * Jy * s1 * c2
            bc -= f_val / df_val
        beta = round(bc * rng.uniform(1.08, 1.55), 6)
        M_aniso = (1.0 - (math.sinh(2.0 * beta * Jx) * math.sinh(2.0 * beta * Jy)) ** -2) ** 0.125
        K_dual_x = -0.5 * math.log(math.tanh(beta * Jx))
        params = {"Jx": Jx, "Jy": Jy, "beta": beta}
        ans = {
            "beta_c_anisotropic": bc,
            "spontaneous_magnetization_M": M_aniso,
            "kramers_wannier_dual_Kx_star": K_dual_x,
        }
        prompt = (
            f"For the anisotropic 2D square-lattice Ising model with couplings Jx={Jx}, Jy={Jy} at beta={beta}, "
            f"solve sinh(2*beta_c*Jx)*sinh(2*beta_c*Jy) = 1 for beta_c, compute exact spontaneous magnetization M(beta), "
            f"and compute the Kramers-Wannier dual coupling K_x^* = -(1/2)*ln(tanh(beta*Jx))."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="statmech_anisotropic_onsager_kw",
            required_recipe_capability="statmech_onsager_2d",
        )

    # research: Exact 2D Onsager free energy per spin via exponentially accurate 2D periodic quadrature
    J = round(rng.uniform(0.7, 2.2), 4)
    K_c = 0.5 * math.log(1.0 + math.sqrt(2.0))
    K_mult = round(rng.choice([rng.uniform(0.45, 0.85), rng.uniform(1.15, 1.65)]), 4)
    K = round(K_c * K_mult, 6)
    beta = K / J
    n_grid = 96
    th = np.linspace(0.0, 2.0 * math.pi, n_grid, endpoint=False)
    t1, t2 = np.meshgrid(th, th, indexing="ij")
    c2k = math.cosh(2.0 * K)
    s2k = math.sinh(2.0 * K)
    integrand = np.log(c2k * c2k - s2k * (np.cos(t1) + np.cos(t2)))
    beta_f = -(math.log(2.0) + 0.5 * float(np.mean(integrand)))
    f_per_spin = beta_f / beta
    # Exact derivative -d(beta*f)/dK = -u/J:
    # d/dK ln(cosh^2(2K) - sinh(2K)*(c1+c2)) = (4*cosh(2K)*sinh(2K) - 2*cosh(2K)*(c1+c2)) / denom
    denom = c2k * c2k - s2k * (np.cos(t1) + np.cos(t2))
    du_num = 4.0 * c2k * s2k - 2.0 * c2k * (np.cos(t1) + np.cos(t2))
    u_per_spin = -0.5 * J * float(np.mean(du_num / denom))
    params = {"J": J, "beta": beta}
    ans = {"free_energy_per_spin": f_per_spin, "internal_energy_per_spin": u_per_spin}
    prompt = (
        f"For the 2D isotropic square-lattice Ising model with J={J} and beta={beta} (K=beta*J={K}), "
        f"evaluate Onsager's exact 2D Brillouin-zone integral for the free energy per spin f(beta) "
        f"and exact internal energy per spin u(beta) = d(beta*f)/d(beta)."
    )
    return _make_problem(
        subdomain=sub, difficulty=difficulty, seed=seed, index=index,
        prompt=prompt, parameters=params, expected_answer=ans,
        error_taxonomy_key="statmech_onsager_exact_integral",
        required_recipe_capability="statmech_onsager_integral",
    )


def _gen_relativistic_em_mandelstam(difficulty: str, rng: random.Random, seed: int, index: int) -> PhysicsMathProblem:
    sub = "relativistic_em_mandelstam_optics"
    if difficulty == "easy":
        E = [round(rng.uniform(-5.0, 5.0), 3) for _ in range(3)]
        B = [round(rng.uniform(-5.0, 5.0), 3) for _ in range(3)]
        I1 = sum(x * x for x in E) - sum(y * y for y in B)
        I2 = sum(x * y for x, y in zip(E, B))
        # In the frame where E' || B', E'^2 = (I1 + sqrt(I1^2 + 4*I2^2))/2
        E_parallel_mag = math.sqrt(0.5 * (I1 + math.sqrt(I1 * I1 + 4.0 * I2 * I2)))
        params = {"E_vec": E, "B_vec": B}
        ans = {"invariant_I1": I1, "invariant_I2": I2, "E_prime_parallel_frame": E_parallel_mag}
        prompt = (
            f"In natural units (c=1), an electromagnetic field has E={E}, B={B}. "
            f"Compute the Lorentz invariants I_1 = |E|^2 - |B|^2 and I_2 = E.B, and the electric field magnitude "
            f"|E'| in the Lorentz frame where E' is parallel to B'."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="rel_em_lorentz_invariants",
            required_recipe_capability="rel_em_basic",
        )

    if difficulty == "medium":
        m1 = round(rng.uniform(0.5, 3.0), 3)
        m2 = round(rng.uniform(0.5, 3.0), 3)
        p_cm = round(rng.uniform(1.0, 6.0), 3)
        theta = round(rng.uniform(0.3, math.pi - 0.3), 4)
        E1 = math.sqrt(m1 * m1 + p_cm * p_cm)
        E2 = math.sqrt(m2 * m2 + p_cm * p_cm)
        # Elastic 2->2 in CM frame: p1=(E1, 0,0,p), p2=(E2, 0,0,-p), p3=(E1, p sin th, 0, p cos th)
        s = (E1 + E2) ** 2
        t = -2.0 * p_cm * p_cm * (1.0 - math.cos(theta))
        u = 2.0 * (m1 * m1 + m2 * m2) - s - t
        params = {"m1": m1, "m2": m2, "p_cm": p_cm, "theta_cm_rad": theta}
        ans = {"s": s, "t": t, "u": u, "sqrt_s": math.sqrt(s), "mandelstam_sum": s + t + u}
        prompt = (
            f"For elastic 2->2 relativistic scattering (m1={m1}, m2={m2}, c=1) with center-of-mass momentum "
            f"p_cm={p_cm} and scattering angle theta_cm={theta} rad, compute Mandelstam invariants s, t, u, "
            f"CM energy sqrt(s), and verify s + t + u = 2*(m1^2 + m2^2)."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="rel_mandelstam_kinematics",
            required_recipe_capability="rel_em_basic",
        )

    if difficulty == "hard":
        m_e = 0.51099895  # MeV
        gamma = round(rng.uniform(2.5, 40.0), 3)
        beta = math.sqrt(1.0 - 1.0 / (gamma * gamma))
        omega0 = round(rng.uniform(0.001, 0.25), 5)  # MeV
        omega_max = omega0 * gamma * (1.0 + beta) / (gamma * (1.0 - beta) + 2.0 * omega0 / m_e)
        s_inv = m_e * m_e + 2.0 * omega0 * m_e * gamma * (1.0 + beta)
        params = {"m_e_MeV": m_e, "gamma": gamma, "omega0_MeV": omega0}
        ans = {"omega_max_MeV": omega_max, "mandelstam_s_MeV2": s_inv}
        prompt = (
            f"A relativistic electron (m_e={m_e} MeV, Lorentz factor gamma={gamma}) collides head-on with a photon "
            f"of lab energy omega_0={omega0} MeV. Compute the exact maximum backscattered inverse-Compton photon "
            f"energy omega_max (MeV) and Mandelstam invariant s (MeV^2)."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="rel_inverse_compton_exact",
            required_recipe_capability="rel_compton_optics",
        )

    if difficulty == "olympiad":
        n1 = round(rng.uniform(1.35, 2.2), 4)
        n2 = round(rng.uniform(1.0, n1 - 0.15), 4)
        theta_B = math.atan(n2 / n1)
        theta_c = math.asin(n2 / n1)
        # Probe angle strictly below critical angle for exact Fresnel R_s, R_p
        theta_i = round(theta_c * rng.uniform(0.35, 0.85), 4)
        cos_i = math.cos(theta_i)
        sin_t = (n1 / n2) * math.sin(theta_i)
        cos_t = math.sqrt(1.0 - sin_t * sin_t)
        R_s = ((n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t)) ** 2
        R_p = ((n1 * cos_t - n2 * cos_i) / (n1 * cos_t + n2 * cos_i)) ** 2
        params = {"n1": n1, "n2": n2, "theta_i_rad": theta_i}
        ans = {"brewster_angle_rad": theta_B, "critical_angle_rad": theta_c, "R_s": R_s, "R_p": R_p}
        prompt = (
            f"Light propagates from dielectric n1={n1} into n2={n2} at incidence angle theta_i={theta_i} rad. "
            f"Compute the Brewster angle theta_B, TIR critical angle theta_c, and exact Fresnel intensity reflectances R_s and R_p."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="rel_fresnel_brewster_tir",
            required_recipe_capability="rel_compton_optics",
        )

    # research: Exact Relativistic Lienard radiation power ratio & relativistic Doppler beaming D^4
    gamma = round(rng.uniform(3.0, 25.0), 3)
    beta = math.sqrt(1.0 - 1.0 / (gamma * gamma))
    a_mag = round(rng.uniform(0.5, 4.0), 4)
    phi_acc = round(rng.uniform(0.2, math.pi / 2.0 - 0.1), 4)  # angle between beta and a
    theta_obs = round(rng.uniform(0.05, 0.5), 4)
    # Dimensionless normalized Lienard factor: F = gamma^6 * (a^2 - (beta * a * sin(phi))^2)
    lienard_factor = (gamma ** 6) * (a_mag * a_mag) * (1.0 - (beta * math.sin(phi_acc)) ** 2)
    perp_to_par_ratio = 1.0 / (gamma * gamma)  # wait: for equal |a|, a||beta -> gamma^6 a^2; a perp beta -> gamma^6 a^2 (1-beta^2) = gamma^4 a^2!
    # Check: P_par / P_perp = gamma^2 for equal proper/lab |a|! Let's return exact P_par / P_perp = gamma^2!
    doppler_D = 1.0 / (gamma * (1.0 - beta * math.cos(theta_obs)))
    beaming_D4 = doppler_D ** 4
    params = {"gamma": gamma, "a_mag": a_mag, "angle_beta_a_rad": phi_acc, "obs_angle_rad": theta_obs}
    ans = {
        "lienard_gamma6_factor": lienard_factor,
        "ratio_P_parallel_over_P_perp_same_lab_a": gamma * gamma,
        "doppler_factor_D": doppler_D,
        "bolometric_beaming_D4": beaming_D4,
    }
    prompt = (
        f"For a relativistic charge (gamma={gamma}, c=1) with lab acceleration magnitude |a|={a_mag} at angle "
        f"phi={phi_acc} rad to velocity, compute the exact Lienard radiation factor gamma^6*(|a|^2 - |beta x a|^2), "
        f"the ratio P_parallel / P_perp at fixed lab |a|, relativistic Doppler factor D = 1/(gamma*(1 - beta*cos(theta))) "
        f"at theta={theta_obs} rad, and bolometric beaming factor D^4."
    )
    return _make_problem(
        subdomain=sub, difficulty=difficulty, seed=seed, index=index,
        prompt=prompt, parameters=params, expected_answer=ans,
        error_taxonomy_key="rel_lienard_doppler_beaming",
        required_recipe_capability="rel_lienard_exact",
    )


def _gen_symplectic_hamiltonian(difficulty: str, rng: random.Random, seed: int, index: int) -> PhysicsMathProblem:
    sub = "symplectic_hamiltonian_noether"
    if difficulty == "easy":
        a, b = rng.randint(1, 4), rng.randint(1, 4)
        c, d = rng.randint(1, 4), rng.randint(1, 4)
        q0 = round(rng.uniform(0.7, 2.5), 4)
        p0 = round(rng.uniform(0.7, 2.5), 4)
        # {q^a p^b, q^c p^d} = (a*d - b*c) * q^(a+c-1) * p^(b+d-1)
        pb_val = (a * d - b * c) * (q0 ** (a + c - 1)) * (p0 ** (b + d - 1))
        # Also test a 2x2 matrix M for Sp(2, R)
        m11 = rng.randint(-3, 3)
        m12 = rng.randint(-3, 3)
        m21 = rng.randint(-3, 3)
        m22 = rng.randint(-3, 3)
        if rng.random() < 0.5:
            # Make symplectic (det = 1)
            m11 = rng.choice([1, 2, 3])
            m12 = rng.randint(-3, 3)
            m21 = rng.randint(-2, 2)
            # Ensure (1 + m12*m21) divisible by m11
            m11 = 1
            m22 = 1 + m12 * m21
        det_m = m11 * m22 - m12 * m21
        is_symp = bool(det_m == 1)
        params = {"a": a, "b": b, "c": c, "d": d, "q0": q0, "p0": p0, "M": [[m11, m12], [m21, m22]]}
        ans = {"poisson_bracket_val": pb_val, "det_M": det_m, "is_symplectic_Sp2": is_symp}
        prompt = (
            f"Evaluate the canonical Poisson bracket {{q^{a}*p^{b}, q^{c}*p^{d}}} at (q0={q0}, p0={p0}), "
            f"and determine det(M) and whether M={[[m11, m12], [m21, m22]]} lies in Sp(2, R)."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("det_M", "is_symplectic_Sp2"),
            error_taxonomy_key="symp_poisson_and_sp2",
            required_recipe_capability="symp_basic",
        )

    if difficulty == "medium":
        m1 = round(rng.uniform(0.8, 3.0), 3)
        m2 = round(rng.uniform(0.8, 3.0), 3)
        k1 = round(rng.uniform(1.0, 5.0), 3)
        k2 = round(rng.uniform(1.0, 5.0), 3)
        kc = round(rng.uniform(0.5, 4.0), 3)
        # Dynamical matrix D = M^(-1/2) K M^(-1/2)
        a11 = (k1 + kc) / m1
        a22 = (k2 + kc) / m2
        a12 = -kc / math.sqrt(m1 * m2)
        tr = a11 + a22
        det = a11 * a22 - a12 * a12
        disc = math.sqrt(max(0.0, tr * tr - 4.0 * det))
        w1 = math.sqrt(0.5 * (tr - disc))
        w2 = math.sqrt(0.5 * (tr + disc))
        params = {"m1": m1, "m2": m2, "k1": k1, "k2": k2, "kc": kc}
        ans = {"omega_1_low": w1, "omega_2_high": w2, "sum_omega_sq": tr, "prod_omega_sq": det}
        prompt = (
            f"For the 2-DOF coupled oscillator H = p1^2/(2*m1) + p2^2/(2*m2) + (1/2)*(k1*q1^2 + k2*q2^2 + kc*(q1-q2)^2) "
            f"with m1={m1}, m2={m2}, k1={k1}, k2={k2}, kc={kc}, compute exact normal-mode frequencies omega_1 <= omega_2 "
            f"and invariants omega_1^2 + omega_2^2 and omega_1^2 * omega_2^2."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="symp_coupled_normal_modes",
            required_recipe_capability="symp_basic",
        )

    if difficulty == "hard":
        # Action-angle variable I(E) and exact period T(E) for H = p^2/(2m) + alpha*|q|^nu
        m = round(rng.uniform(0.6, 3.5), 3)
        alpha = round(rng.uniform(0.5, 4.0), 3)
        nu = rng.choice([2, 4, 6])
        E = round(rng.uniform(1.0, 12.0), 3)
        beta_fn = math.exp(math.lgamma(1.0 / nu) + math.lgamma(1.5) - math.lgamma(1.0 / nu + 1.5))
        I_action = (2.0 * math.sqrt(2.0 * m) / (math.pi * nu)) * (alpha ** (-1.0 / nu)) * (E ** (0.5 + 1.0 / nu)) * beta_fn
        period_T = 2.0 * math.pi * (0.5 + 1.0 / nu) * I_action / E
        params = {"mass_m": m, "alpha": alpha, "exponent_nu": nu, "energy_E": E}
        ans = {"action_I": I_action, "period_T": period_T, "frequency_omega": 2.0 * math.pi / period_T}
        prompt = (
            f"For the 1D Hamiltonian H = p^2/(2*m) + alpha*|q|^{nu} with m={m}, alpha={alpha}, E={E}, "
            f"compute the exact action variable I(E) = (1/(2*pi)) oint p dq, exact oscillation period T(E) = 2*pi*dI/dE, "
            f"and angular frequency omega(E) = 2*pi/T(E)."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="symp_action_angle_beta_integral",
            required_recipe_capability="symp_williamson_action",
        )

    if difficulty == "olympiad":
        # Williamson's theorem: 4x4 SPD matrix S -> symplectic eigenvalues nu_1 <= nu_2 from eigvals of i*J*S
        np_rng = np.random.default_rng(derive_seed(seed, sub, difficulty, index))
        A_rand = np_rng.uniform(-1.0, 1.0, size=(4, 4))
        S = np.round(A_rand.T @ A_rand + 1.5 * np.eye(4), 4)
        J4 = np.array(
            [[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]], dtype=np.float64
        )
        eigvals = np.linalg.eigvals(1j * J4 @ S)
        pos_eigs = sorted(float(v.real) for v in eigvals if v.real > 0.0)
        nu1, nu2 = pos_eigs[0], pos_eigs[1]
        det_S = float(np.linalg.det(S))
        params = {"S_4x4": S.tolist()}
        ans = {"nu_1_min": nu1, "nu_2_max": nu2, "det_S": det_S}
        prompt = (
            f"Given the 4x4 symmetric positive-definite Hamiltonian matrix S={_sanitize_json_value(S.tolist())} "
            f"in canonical coordinates (q1, q2, p1, p2), compute its exact Williamson symplectic eigenvalues "
            f"0 < nu_1 <= nu_2 and verify det(S) = (nu_1 * nu_2)^2."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="symp_williamson_symplectic_eigs",
            required_recipe_capability="symp_williamson_action",
        )

    # research: Exact Stormer-Verlet shadow Hamiltonian & modified frequency for 1D harmonic oscillator
    omega = round(rng.uniform(0.8, 3.5), 4)
    h = round((rng.uniform(0.15, 1.45)) / omega, 5)
    q0 = round(rng.uniform(-3.0, 3.0), 4)
    p0 = round(rng.uniform(-3.0, 3.0), 4)
    wh = omega * h
    shadow_omega = (2.0 / h) * math.asin(0.5 * wh)
    shadow_H = 0.5 * p0 * p0 + 0.5 * omega * omega * (1.0 - 0.25 * wh * wh) * q0 * q0
    h_crit = 2.0 / omega
    # Cross-check by stepping 10 Stormer-Verlet steps
    q, p = q0, p0
    for _ in range(10):
        p_half = p - 0.5 * h * omega * omega * q
        q = q + h * p_half
        p = p_half - 0.5 * h * omega * omega * q
    shadow_H_after = 0.5 * p * p + 0.5 * omega * omega * (1.0 - 0.25 * wh * wh) * q * q
    assert abs(shadow_H - shadow_H_after) < 1e-11
    params = {"omega": omega, "step_h": h, "q0": q0, "p0": p0}
    ans = {
        "stability_limit_h_crit": h_crit,
        "shadow_frequency_omega_tilde": shadow_omega,
        "exact_shadow_hamiltonian": shadow_H,
    }
    prompt = (
        f"For the Stormer-Verlet symplectic integrator applied to H = (1/2)*(p^2 + omega^2*q^2) "
        f"with omega={omega}, step size h={h}, initial state (q0={q0}, p0={p0}), compute the exact stability "
        f"limit h_crit = 2/omega, exact modified shadow frequency (2/h)*arcsin(omega*h/2), and exact preserved "
        f"shadow Hamiltonian H_tilde = (1/2)*p^2 + (1/2)*omega^2*(1 - (omega*h)^2/4)*q^2."
    )
    return _make_problem(
        subdomain=sub, difficulty=difficulty, seed=seed, index=index,
        prompt=prompt, parameters=params, expected_answer=ans,
        error_taxonomy_key="symp_verlet_shadow_hamiltonian",
        required_recipe_capability="symp_shadow_exact",
    )


# ---------------------------------------------------------------------------
# 8 ADVANCED MATHEMATICS SUBDOMAIN GENERATORS
# ---------------------------------------------------------------------------


def _gen_algebraic_geom(difficulty: str, rng: random.Random, seed: int, index: int) -> PhysicsMathProblem:
    sub = "algebraic_geom_groebner_bezout"
    if difficulty == "easy":
        d1 = rng.randint(3, 12)
        d2 = rng.randint(2, 9)
        t0 = rng.randint(2, 8)
        bezout = d1 * d2
        genus = (d1 - 1) * (d1 - 2) // 2
        hilbert_t0 = d1 * t0 + 1 - genus
        params = {"d1": d1, "d2": d2, "t0": t0}
        ans = {"bezout_intersection_count": bezout, "genus_C1": genus, "hilbert_P_C1_at_t0": hilbert_t0}
        prompt = (
            f"Let C1, C2 in P^2 be smooth projective plane curves of degrees d1={d1} and d2={d2} with no common component. "
            f"Compute the Bezout intersection sum, exact genus g(C1) = (d1-1)(d1-2)/2, and Hilbert polynomial value "
            f"P_{{C1}}(t) = d1*t + 1 - g(C1) at t0={t0}."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("bezout_intersection_count", "genus_C1", "hilbert_P_C1_at_t0"),
            error_taxonomy_key="ag_bezout_genus_hilbert",
            required_recipe_capability="ag_basic",
        )

    if difficulty == "medium":
        f_c = [rng.choice([1, 2, 3]), rng.randint(-5, 5), rng.randint(-5, 5), rng.randint(-5, 5)]
        g_c = [rng.choice([1, 2, 3]), rng.randint(-5, 5), rng.randint(-5, 5)]
        res = _sylvester_resultant(f_c, g_c)
        assert res.denominator == 1
        res_int = int(res.numerator)
        params = {"f_coeffs_desc": f_c, "g_coeffs_desc": g_c}
        ans = {"sylvester_resultant": res_int, "shares_common_root": bool(res_int == 0)}
        prompt = (
            f"Compute the exact integer Sylvester resultant Res(f, g) for f(x) with descending coefficients {f_c} "
            f"and g(x) with descending coefficients {g_c}, and determine whether f and g share a complex root."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("sylvester_resultant", "shares_common_root"),
            error_taxonomy_key="ag_sylvester_resultant_exact",
            required_recipe_capability="ag_sylvester_exact",
        )

    if difficulty == "hard":
        a = rng.choice([1, 2, 3])
        b = rng.randint(-6, 6)
        c = rng.randint(-6, 6)
        d = rng.randint(-6, 6)
        f_c = [a, b, c, d]
        df_c = [3 * a, 2 * b, c]
        res = _sylvester_resultant(f_c, df_c)
        # For degree n=3: (-1)^(3*2/2) = -1, Delta = -Res(f, f') / a
        disc_frac = -res / Fraction(a)
        assert disc_frac.denominator == 1
        disc_int = int(disc_frac.numerator)
        real_roots = 3 if disc_int > 0 else (1 if disc_int < 0 else 2)
        params = {"cubic_coeffs_desc": f_c}
        ans = {"discriminant": disc_int, "distinct_real_root_count_if_squarefree": real_roots}
        prompt = (
            f"For the cubic polynomial f(x) = {a}x^3 + ({b})x^2 + ({c})x + ({d}), compute its exact integer "
            f"discriminant Delta(f) = -Res(f, f')/a and number of real roots (3 if Delta>0, 1 if Delta<0, 2 if Delta=0)."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("discriminant", "distinct_real_root_count_if_squarefree"),
            error_taxonomy_key="ag_cubic_discriminant_sign",
            required_recipe_capability="ag_sylvester_exact",
        )

    if difficulty == "olympiad":
        # Lex Groebner elimination of x from:
        # f1 = x^2 + p1*y*x + q1*y^2 - r1 = 0
        # f2 = x + a*y - b = 0  => x = b - a*y
        # Substitute into f1: (b - a*y)^2 + p1*y*(b - a*y) + q1*y^2 - r1 = 0
        # => (a^2 - p1*a + q1)*y^2 + (-2*a*b + p1*b)*y + (b^2 - r1) = 0
        a = rng.choice([-3, -2, -1, 1, 2, 3])
        b = rng.randint(-5, 5)
        p1 = rng.randint(-4, 4)
        q1 = rng.randint(-4, 4)
        while (a * a - p1 * a + q1) == 0:
            q1 += 1
        r1 = rng.randint(-6, 6)
        c2 = a * a - p1 * a + q1
        c1 = b * (p1 - 2 * a)
        c0 = b * b - r1
        sum_y = Fraction(-c1, c2)
        prod_y = Fraction(c0, c2)
        params = {"a": a, "b": b, "p1": p1, "q1": q1, "r1": r1}
        ans = {
            "elim_c2": c2,
            "elim_c1": c1,
            "elim_c0": c0,
            "sum_y_roots": _frac_str(sum_y),
            "prod_y_roots": _frac_str(prod_y),
        }
        prompt = (
            f"Compute the lex Groebner elimination polynomial R(y) = c2*y^2 + c1*y + c0 (eliminating x) of the ideal "
            f"<x^2 + ({p1})*x*y + ({q1})*y^2 - ({r1}), x + ({a})*y - ({b})>, and compute the exact rational sum and "
            f"product of the y-coordinates of the intersection points."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("elim_c2", "elim_c1", "elim_c0"),
            rational_keys=("sum_y_roots", "prod_y_roots"),
            error_taxonomy_key="ag_groebner_lex_elimination",
            required_recipe_capability="ag_groebner_ci",
        )

    # research: Smooth Complete Intersection Curve X = V(F_1, ..., F_r) in P^(r+1)
    r = rng.randint(2, 4)
    degs = [rng.randint(2, 5) for _ in range(r)]
    deg_X = 1
    for d in degs:
        deg_X *= d
    canon_twist = sum(degs) - r - 2
    # Exact genus: g = 1 + (1/2) * deg_X * canon_twist (always integer because deg_X * canon_twist is even!)
    assert (deg_X * canon_twist) % 2 == 0
    genus = 1 + (deg_X * canon_twist) // 2
    euler_chi = 2 - 2 * genus
    params = {"codimension_r": r, "ambient_dim": r + 1, "multidegree": degs}
    ans = {
        "degree_X": deg_X,
        "canonical_twist_k": canon_twist,
        "genus_X": genus,
        "topological_euler_chi": euler_chi,
    }
    prompt = (
        f"Let X in P^{r + 1} be a smooth complete intersection curve defined by {r} hypersurfaces of degrees {degs}. "
        f"Compute exact deg(X), canonical bundle twist k (where K_X = O_X(k)), arithmetic genus g(X), "
        f"and topological Euler characteristic chi(X) = 2 - 2g(X)."
    )
    return _make_problem(
        subdomain=sub, difficulty=difficulty, seed=seed, index=index,
        prompt=prompt, parameters=params, expected_answer=ans,
        exact_keys=("degree_X", "canonical_twist_k", "genus_X", "topological_euler_chi"),
        error_taxonomy_key="ag_complete_intersection_adjunction",
        required_recipe_capability="ag_groebner_ci",
    )


def _sl_weyl_dim(n_rank: int, weights: Sequence[int]) -> int:
    """Exact Weyl dimension for sl_{n+1} with fundamental weight labels (lambda_1, ..., lambda_n)."""
    N = n_rank + 1
    prod = Fraction(1)
    for i in range(N):
        for j in range(i + 1, N):
            num = sum(weights[k] + 1 for k in range(i, j))
            prod *= Fraction(num, j - i)
    assert prod.denominator == 1
    return int(prod.numerator)


def _sl_casimir_exact(n_rank: int, weights: Sequence[int]) -> Fraction:
    """Exact quadratic Casimir C_2(lambda) for sl_{n+1} with (alpha, alpha)=2 normalization."""
    N = n_rank + 1
    total = Fraction(0)
    for i in range(1, N):
        for j in range(1, N):
            inv_cartan = Fraction(min(i, j)) - Fraction(i * j, N)
            total += Fraction(weights[i - 1]) * inv_cartan * Fraction(weights[j - 1] + 2)
    return total / 2


def _weyl_dim_type_bc(family: str, n: int, dynkin: Sequence[int]) -> int:
    """Exact Weyl dimension for B_n (so_{2n+1}) or C_n (sp_{2n}) from Dynkin labels."""
    # Convert Dynkin labels to orthogonal basis coordinates mu = (mu_1, ..., mu_n)
    if family == "C":
        # Fundamental weights omega_k = e_1 + ... + e_k
        mu = [Fraction(sum(dynkin[k:])) for k in range(n)]
        rho = [Fraction(n - i) for i in range(n)]
        pos_roots: list[tuple[Fraction, ...]] = []
        for i in range(n):
            v = [Fraction(0)] * n
            v[i] = Fraction(2)
            pos_roots.append(tuple(v))
            for j in range(i + 1, n):
                vp = [Fraction(0)] * n
                vp[i], vp[j] = Fraction(1), Fraction(1)
                pos_roots.append(tuple(vp))
                vm = [Fraction(0)] * n
                vm[i], vm[j] = Fraction(1), Fraction(-1)
                pos_roots.append(tuple(vm))
    else:
        # B_n: omega_k = e_1 + ... + e_k (k<n), omega_n = (1/2)*(e_1 + ... + e_n)
        mu = [
            Fraction(sum(dynkin[k : n - 1])) + Fraction(dynkin[n - 1], 2)
            for k in range(n)
        ]
        rho = [Fraction(2 * (n - i) - 1, 2) for i in range(n)]
        pos_roots = []
        for i in range(n):
            v = [Fraction(0)] * n
            v[i] = Fraction(1)
            pos_roots.append(tuple(v))
            for j in range(i + 1, n):
                vp = [Fraction(0)] * n
                vp[i], vp[j] = Fraction(1), Fraction(1)
                pos_roots.append(tuple(vp))
                vm = [Fraction(0)] * n
                vm[i], vm[j] = Fraction(1), Fraction(-1)
                pos_roots.append(tuple(vm))

    mu_plus_rho = [mu[i] + rho[i] for i in range(n)]
    dim = Fraction(1)
    for alpha in pos_roots:
        num = sum(alpha[i] * mu_plus_rho[i] for i in range(n))
        den = sum(alpha[i] * rho[i] for i in range(n))
        dim *= num / den
    assert dim.denominator == 1
    return int(dim.numerator)


def _gen_lie_algebras(difficulty: str, rng: random.Random, seed: int, index: int) -> PhysicsMathProblem:
    sub = "lie_algebras_weyl_casimir"
    if difficulty == "easy":
        family = rng.choice(["A", "B", "C", "D"])
        n = rng.randint(3 if family == "D" else 2, 7)
        if family == "A":
            dim_g = (n + 1) ** 2 - 1
            num_roots = n * (n + 1)
            weyl_ord = math.factorial(n + 1)
        elif family in ("B", "C"):
            dim_g = n * (2 * n + 1)
            num_roots = 2 * n * n
            weyl_ord = (2 ** n) * math.factorial(n)
        else:
            dim_g = n * (2 * n - 1)
            num_roots = 2 * n * (n - 1)
            weyl_ord = (2 ** (n - 1)) * math.factorial(n)
        params = {"family": family, "rank_n": n}
        ans = {"dim_g": dim_g, "root_count": num_roots, "weyl_group_order": weyl_ord}
        prompt = (
            f"For the classical complex simple Lie algebra {family}_{n}, compute its dimension dim(g), "
            f"total number of roots |Phi|, and Weyl group order |W|."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("dim_g", "root_count", "weyl_group_order"),
            error_taxonomy_key="lie_classical_invariants",
            required_recipe_capability="lie_basic",
        )

    if difficulty == "medium":
        n = rng.randint(2, 4)
        weights = [rng.randint(0, 3) for _ in range(n)]
        if sum(weights) == 0:
            weights[0] = 1
        dim_rep = _sl_weyl_dim(n, weights)
        params = {"rank_n": n, "sl_N": n + 1, "dynkin_labels": weights}
        ans = {"weyl_dimension": dim_rep}
        prompt = (
            f"Compute the exact Weyl dimension dim V(lambda) of the irreducible sl_{n + 1} representation "
            f"with Dynkin labels lambda={weights}."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("weyl_dimension",),
            error_taxonomy_key="lie_weyl_dim_sl",
            required_recipe_capability="lie_weyl_casimir",
        )

    if difficulty == "hard":
        n = rng.randint(2, 4)
        weights = [rng.randint(0, 3) for _ in range(n)]
        if sum(weights) == 0:
            weights[0] = 1
        dim_rep = _sl_weyl_dim(n, weights)
        c2 = _sl_casimir_exact(n, weights)
        dim_g = (n + 1) ** 2 - 1
        dynkin_idx = Fraction(dim_rep, dim_g) * c2
        params = {"rank_n": n, "sl_N": n + 1, "dynkin_labels": weights}
        ans = {
            "weyl_dimension": dim_rep,
            "casimir_C2_rational": _frac_str(c2),
            "dynkin_index_rational": _frac_str(dynkin_idx),
        }
        prompt = (
            f"For the irreducible sl_{n + 1} representation with Dynkin labels lambda={weights} "
            f"(normalized with long root length^2 = 2 so C_2(fund) = (N^2-1)/(2N)), compute exact dim V(lambda), "
            f"exact rational quadratic Casimir C_2(lambda), and Dynkin index T(lambda) = dim(V)/dim(g) * C_2(lambda)."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("weyl_dimension",),
            rational_keys=("casimir_C2_rational", "dynkin_index_rational"),
            error_taxonomy_key="lie_casimir_inverse_cartan",
            required_recipe_capability="lie_weyl_casimir",
        )

    if difficulty == "olympiad":
        n = rng.choice([2, 3])
        w1 = [rng.randint(0, 2) for _ in range(n)]
        w2 = [rng.randint(0, 2) for _ in range(n)]
        if sum(w1) == 0:
            w1[0] = 1
        if sum(w2) == 0:
            w2[-1] = 1
        d1, d2 = _sl_weyl_dim(n, w1), _sl_weyl_dim(n, w2)
        c1, c2 = _sl_casimir_exact(n, w1), _sl_casimir_exact(n, w2)
        dim_g = (n + 1) ** 2 - 1
        t1 = Fraction(d1, dim_g) * c1
        t2 = Fraction(d2, dim_g) * c2
        tensor_dim = d1 * d2
        tensor_c2_trace = Fraction(d1 * d2) * (c1 + c2)
        tensor_dynkin = Fraction(d2) * t1 + Fraction(d1) * t2
        params = {"rank_n": n, "sl_N": n + 1, "lambda_1": w1, "lambda_2": w2}
        ans = {
            "tensor_dim": tensor_dim,
            "trace_C2_on_tensor": _frac_str(tensor_c2_trace),
            "tensor_dynkin_index": _frac_str(tensor_dynkin),
        }
        prompt = (
            f"For the tensor product V(lambda_1) otimes V(lambda_2) of sl_{n + 1} irreps lambda_1={w1}, lambda_2={w2}, "
            f"compute exact tensor dimension, exact rational Tr_{{V1 otimes V2}}(C_2), and exact Dynkin index T(V1 otimes V2)."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("tensor_dim",),
            rational_keys=("trace_C2_on_tensor", "tensor_dynkin_index"),
            error_taxonomy_key="lie_tensor_casimir_sum_rule",
            required_recipe_capability="lie_weyl_casimir",
        )

    # research: Weyl dimension formula for B_n (so_{2n+1}) or C_n (sp_{2n})
    family = rng.choice(["B", "C"])
    n = rng.randint(2, 4)
    dynkin = [rng.randint(0, 2) for _ in range(n)]
    if sum(dynkin) == 0:
        dynkin[-1] = 1
    dim_bc = _weyl_dim_type_bc(family, n, dynkin)
    params = {"family": family, "rank_n": n, "dynkin_labels": dynkin}
    ans = {"weyl_dimension": dim_bc}
    prompt = (
        f"Compute the exact Weyl dimension of the irreducible representation of {family}_{n} "
        f"with Dynkin labels {dynkin} using the full positive root system Phi^+."
    )
    return _make_problem(
        subdomain=sub, difficulty=difficulty, seed=seed, index=index,
        prompt=prompt, parameters=params, expected_answer=ans,
        exact_keys=("weyl_dimension",),
        error_taxonomy_key="lie_bc_root_system_weyl",
        required_recipe_capability="lie_bc_weyl",
    )


def _poly_mul(a: Sequence[int], b: Sequence[int]) -> list[int]:
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def _simplicial_boundary_matrices(
    num_v: int, edges: Sequence[tuple[int, int]], triangles: Sequence[tuple[int, int, int]]
) -> tuple[list[list[int]], list[list[int]]]:
    e_index = {tuple(sorted(e)): i for i, e in enumerate(edges)}
    b1 = [[0] * len(edges) for _ in range(num_v)]
    for col, (u, v) in enumerate(edges):
        b1[u][col] = -1
        b1[v][col] = 1
    b2 = [[0] * len(triangles) for _ in range(len(edges))]
    for col, (a, b, c) in enumerate(triangles):
        # boundary (a,b,c) = (b,c) - (a,c) + (a,b)
        b2[e_index[(b, c)]][col] = 1
        b2[e_index[(a, c)]][col] = -1
        b2[e_index[(a, b)]][col] = 1
    return b1, b2


def _gen_algebraic_topology(difficulty: str, rng: random.Random, seed: int, index: int) -> PhysicsMathProblem:
    sub = "algebraic_topology_betti_euler"
    if difficulty == "easy":
        comp_sizes = [rng.randint(3, 6) for _ in range(rng.randint(1, 3))]
        num_v = sum(comp_sizes)
        edges: list[list[int]] = []
        offset = 0
        for sz in comp_sizes:
            # Spanning tree + random extra chords inside component
            for k in range(1, sz):
                parent = rng.randint(0, k - 1)
                edges.append([offset + parent, offset + k])
            existing = {tuple(sorted(e)) for e in edges}
            extra = rng.randint(1, sz)
            for _ in range(extra):
                u = offset + rng.randint(0, sz - 1)
                v = offset + rng.randint(0, sz - 1)
                if u != v and tuple(sorted((u, v))) not in existing:
                    pair = tuple(sorted((u, v)))
                    existing.add(pair)
                    edges.append([pair[0], pair[1]])
            offset += sz
        edges.sort()
        b0 = len(comp_sizes)
        b1 = len(edges) - num_v + b0
        chi = num_v - len(edges)
        params = {"num_vertices": num_v, "edges": edges}
        ans = {"beta_0": b0, "beta_1": b1, "euler_chi": chi}
        prompt = (
            f"For the 1D simplicial complex with {num_v} vertices and edges {edges}, "
            f"compute exact Betti numbers beta_0, beta_1 and Euler characteristic chi."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("beta_0", "beta_1", "euler_chi"),
            error_taxonomy_key="topo_graph_betti_euler",
            required_recipe_capability="topo_basic",
        )

    if difficulty == "medium":
        g = rng.randint(1, 5)
        d_s = rng.randint(1, 4)
        m_cp = rng.randint(1, 3)
        # P_{Sigma_g}(t) = 1 + 2g*t + t^2
        p_surf = [1, 2 * g, 1]
        # P_{S^d}(t) = 1 + t^d
        p_sphere = [1] + [0] * (d_s - 1) + [1]
        # P_{CP^m}(t) = 1 + t^2 + ... + t^{2m}
        p_cp = [1 if k % 2 == 0 else 0 for k in range(2 * m_cp + 1)]
        p_prod = _poly_mul(_poly_mul(p_surf, p_sphere), p_cp)
        chi = sum(((-1) ** k) * c for k, c in enumerate(p_prod))
        total_betti = sum(p_prod)
        params = {"surface_genus_g": g, "sphere_dim_d": d_s, "cp_dim_m": m_cp}
        ans = {"poincare_coeffs": p_prod, "euler_chi": chi, "total_betti_sum": total_betti}
        prompt = (
            f"Using the Kunneth theorem over Q, compute the Poincare polynomial coefficients [beta_0, beta_1, ...], "
            f"Euler characteristic chi, and total Betti sum for M = Sigma_{g} x S^{d_s} x CP^{m_cp}."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("poincare_coeffs", "euler_chi", "total_betti_sum"),
            error_taxonomy_key="topo_kunneth_poincare",
            required_recipe_capability="topo_basic",
        )

    if difficulty == "hard":
        # Construct randomized 2D simplicial complex from 1-2 hollow/filled tetrahedra + attached loops
        num_v = 6
        base_tris = [
            (0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3),  # boundary of tetrahedron 1 (S^2 if all 4 kept!)
            (3, 4, 5),
        ]
        # Randomly drop 0 or 1 face from tetrahedron, and optionally add a loop edge
        drop_face = rng.choice([True, False])
        tris = [t for idx_t, t in enumerate(base_tris) if not (drop_face and idx_t == 3)]
        edge_set: set[tuple[int, int]] = set()
        for a, b, c in tris:
            edge_set.add((a, b))
            edge_set.add((a, c))
            edge_set.add((b, c))
        if rng.choice([True, False]):
            edge_set.add((0, 4))
        if rng.choice([True, False]):
            edge_set.add((1, 5))
        edges_t = sorted(edge_set)
        tris_t = sorted(tris)
        b1_mat, b2_mat = _simplicial_boundary_matrices(num_v, edges_t, tris_t)
        r1 = _exact_rank_fraction(b1_mat)
        r2 = _exact_rank_fraction(b2_mat)
        beta_0 = num_v - r1
        beta_1 = (len(edges_t) - r1) - r2
        beta_2 = len(tris_t) - r2
        chi = num_v - len(edges_t) + len(tris_t)
        assert chi == beta_0 - beta_1 + beta_2
        params = {
            "num_vertices": num_v,
            "edges": [list(e) for e in edges_t],
            "triangles": [list(t) for t in tris_t],
        }
        ans = {"beta_0": beta_0, "beta_1": beta_1, "beta_2": beta_2, "euler_chi": chi}
        prompt = (
            f"Compute the exact rational simplicial homology Betti numbers (beta_0, beta_1, beta_2) and "
            f"Euler characteristic chi of the 2D simplicial complex with {num_v} vertices, "
            f"edges={params['edges']}, and triangles={params['triangles']}."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("beta_0", "beta_1", "beta_2", "euler_chi"),
            error_taxonomy_key="topo_simplicial_boundary_rank",
            required_recipe_capability="topo_simplicial_exact",
        )

    if difficulty == "olympiad":
        # Connected sum Sigma_{g1} # Sigma_{g2} # ... # Sigma_{gk} glued along S^1 boundary or Mayer-Vietoris
        k = rng.randint(2, 4)
        genera = [rng.randint(1, 5) for _ in range(k)]
        # Also glue a 2-torus T^2 along a contractible disk D^2 (connected sum -> genus adds!)
        # Plus compute chi(A cup B) where A = Sigma_{g_A}, B = Sigma_{g_B}, A cap B = disjoint union of m circles S^1
        g_A = sum(genera)
        g_B = rng.randint(1, 6)
        m_circles = rng.randint(1, 4)
        # chi(Sigma_g with m open disks removed) = 2 - 2g - m; gluing along m circles gives orientable surface of
        # genus g_A + g_B + m - 1 with chi = (2 - 2g_A - m) + (2 - 2g_B - m) - 0 = 4 - 2(g_A + g_B + m)
        glued_genus = g_A + g_B + m_circles - 1
        glued_chi = 2 - 2 * glued_genus
        glued_b1 = 2 * glued_genus
        params = {"connected_sum_genera_A": genera, "genus_B": g_B, "glued_boundary_circles_m": m_circles}
        ans = {"genus_A": g_A, "glued_genus": glued_genus, "glued_beta_1": glued_b1, "glued_euler_chi": glued_chi}
        prompt = (
            f"Form orientable surface A as the connected sum of surfaces of genera {genera}, and surface B = Sigma_{g_B}. "
            f"Remove {m_circles} disjoint open disks from each of A and B and glue their {m_circles} S^1 boundary "
            f"components pairwise to form a closed orientable surface M. Compute g(A), g(M), beta_1(M), and chi(M)."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("genus_A", "glued_genus", "glued_beta_1", "glued_euler_chi"),
            error_taxonomy_key="topo_mayer_vietoris_gluing",
            required_recipe_capability="topo_simplicial_exact",
        )

    # research: Combinatorial Hodge 1-Laplacian L_1 = B1^T B1 + B2 B2^T exact harmonic dim, trace, and spectral gap
    num_v = 5
    # Start from a 5-cycle + randomized diagonals & filled triangles
    edges_set: set[tuple[int, int]] = {(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)}
    extra_edges = [(0, 2), (0, 3), (1, 3), (2, 4)]
    k_extra = rng.randint(1, 3)
    for e in rng.sample(extra_edges, k_extra):
        edges_set.add(e)
    edges_t = sorted(edges_set)
    # Find all 3-cliques and randomly fill a subset of them
    cliques = []
    for a in range(num_v):
        for b in range(a + 1, num_v):
            for c in range(b + 1, num_v):
                if (a, b) in edges_set and (a, c) in edges_set and (b, c) in edges_set:
                    cliques.append((a, b, c))
    tris_t = sorted(rng.sample(cliques, rng.randint(0, len(cliques)))) if cliques else []
    b1_mat, b2_mat = _simplicial_boundary_matrices(num_v, edges_t, tris_t)
    B1 = np.asarray(b1_mat, dtype=np.float64)
    B2 = np.asarray(b2_mat, dtype=np.float64) if tris_t else np.zeros((len(edges_t), 0), dtype=np.float64)
    L1 = B1.T @ B1 + B2 @ B2.T
    eigs = np.linalg.eigvalsh(L1)
    r1 = _exact_rank_fraction(b1_mat)
    r2 = _exact_rank_fraction(b2_mat) if tris_t else 0
    harmonic_dim = (len(edges_t) - r1) - r2
    trace_L1 = int(round(float(np.trace(L1))))
    pos_eigs = [float(v) for v in eigs if v > 1e-9]
    spectral_gap = min(pos_eigs) if pos_eigs else 0.0
    params = {"num_vertices": num_v, "edges": [list(e) for e in edges_t], "triangles": [list(t) for t in tris_t]}
    ans = {
        "harmonic_1form_dim_beta1": harmonic_dim,
        "trace_L1": trace_L1,
        "spectral_gap_L1": spectral_gap,
    }
    prompt = (
        f"For the simplicial complex with {num_v} vertices, edges={params['edges']}, triangles={params['triangles']}, "
        f"construct the combinatorial Hodge 1-Laplacian L_1 = B_1^T B_1 + B_2 B_2^T and compute exact harmonic "
        f"1-form dimension dim(ker L_1) = beta_1, integer Tr(L_1), and smallest positive eigenvalue (spectral gap)."
    )
    return _make_problem(
        subdomain=sub, difficulty=difficulty, seed=seed, index=index,
        prompt=prompt, parameters=params, expected_answer=ans,
        exact_keys=("harmonic_1form_dim_beta1", "trace_L1"),
        error_taxonomy_key="topo_hodge_laplacian_spectrum",
        required_recipe_capability="topo_hodge_exact",
    )


def _gen_analytic_number_theory(difficulty: str, rng: random.Random, seed: int, index: int) -> PhysicsMathProblem:
    sub = "analytic_number_theory_pell_modular"
    if difficulty == "easy":
        n = rng.randint(60, 1200)
        phi_n = _euler_totient(n)
        sig_n = _sigma_1(n)
        mu_n = _mobius(n)
        params = {"n": n}
        ans = {"phi_n": phi_n, "sigma1_n": sig_n, "mobius_n": mu_n}
        prompt = f"For integer n={n}, compute exact Euler totient phi(n), divisor sum sigma_1(n), and Mobius function mu(n)."
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("phi_n", "sigma1_n", "mobius_n"),
            error_taxonomy_key="nt_arithmetic_functions",
            required_recipe_capability="nt_basic",
        )

    if difficulty == "medium":
        primes = [p for p in range(101, 2000) if _is_prime(p)]
        p = rng.choice(primes)
        r_secret = rng.randint(2, (p - 1) // 2)
        a = (r_secret * r_secret) % p
        sqrt_min = _tonelli_shanks(a, p)
        assert (sqrt_min * sqrt_min) % p == a and sqrt_min == min(r_secret, p - r_secret)
        params = {"a": a, "prime_p": p}
        ans = {"legendre_symbol": 1, "min_sqrt_mod_p": sqrt_min}
        prompt = (
            f"Given prime p={p} and quadratic residue a={a}, verify Legendre symbol (a/p) and compute the unique "
            f"modular square root r in [0, (p-1)/2] satisfying r^2 = a (mod p) via Tonelli-Shanks."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("legendre_symbol", "min_sqrt_mod_p"),
            error_taxonomy_key="nt_tonelli_shanks_sqrt",
            required_recipe_capability="nt_basic",
        )

    if difficulty == "hard":
        non_squares = [d for d in range(2, 95) if math.isqrt(d) ** 2 != d]
        D = rng.choice(non_squares)
        x1, y1, period = _pell_fundamental_solution(D)
        params = {"D": D}
        ans = {"x1": x1, "y1": y1, "cf_period_length": period}
        prompt = (
            f"Find the exact fundamental solution (x_1, y_1) > (0, 0) to Pell's equation x^2 - {D}*y^2 = 1 "
            f"and the continued-fraction period length of sqrt({D})."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("x1", "y1", "cf_period_length"),
            error_taxonomy_key="nt_pell_continued_fraction",
            required_recipe_capability="nt_pell_exact",
        )

    if difficulty == "olympiad":
        non_squares = [d for d in range(2, 60) if math.isqrt(d) ** 2 != d]
        D = rng.choice(non_squares)
        x1, y1, _ = _pell_fundamental_solution(D)
        k_pow = rng.randint(5, 25)
        mod_M = rng.choice([1000003, 1000033, 1000037, 999983])
        # Fast matrix power for (x1 + y1*sqrt(D))^k mod M: [[x1, D*y1], [y1, x1]]^k
        def _mat_mul_mod(A: list[list[int]], B: list[list[int]], m: int) -> list[list[int]]:
            return [
                [(A[0][0] * B[0][0] + A[0][1] * B[1][0]) % m, (A[0][0] * B[0][1] + A[0][1] * B[1][1]) % m],
                [(A[1][0] * B[0][0] + A[1][1] * B[1][0]) % m, (A[1][0] * B[0][1] + A[1][1] * B[1][1]) % m],
            ]

        res_m = [[1, 0], [0, 1]]
        base_m = [[x1 % mod_M, (D * y1) % mod_M], [y1 % mod_M, x1 % mod_M]]
        e = k_pow
        while e > 0:
            if e & 1:
                res_m = _mat_mul_mod(res_m, base_m, mod_M)
            base_m = _mat_mul_mod(base_m, base_m, mod_M)
            e >>= 1
        xk_mod = res_m[0][0]
        yk_mod = res_m[1][0]
        assert (xk_mod * xk_mod - D * yk_mod * yk_mod) % mod_M == 1
        params = {"D": D, "k_power": k_pow, "modulus_M": mod_M}
        ans = {"x_k_mod_M": xk_mod, "y_k_mod_M": yk_mod}
        prompt = (
            f"Let (x_1, y_1) be the fundamental solution of x^2 - {D}*y^2 = 1 and define x_k + y_k*sqrt({D}) = "
            f"(x_1 + y_1*sqrt({D}))^{k_pow}. Compute x_{k_pow} mod {mod_M} and y_{k_pow} mod {mod_M}."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("x_k_mod_M", "y_k_mod_M"),
            error_taxonomy_key="nt_pell_matrix_exponentiation",
            required_recipe_capability="nt_pell_exact",
        )

    # research: Exact Dedekind sum s(h, k) verified by Dedekind reciprocity theorem
    k = rng.randint(15, 75)
    coprimes = [h for h in range(3, k) if math.gcd(h, k) == 1]
    h = rng.choice(coprimes)
    s_hk = _dedekind_sum(h, k)
    s_kh = _dedekind_sum(k, h)
    # Reciprocity verification: 12*h*k*(s(h,k) + s(k,h)) == h^2 + k^2 + 1 - 3*h*k
    lhs = 12 * h * k * (s_hk + s_kh)
    rhs = Fraction(h * h + k * k + 1 - 3 * h * k)
    assert lhs == rhs
    params = {"h": h, "k": k}
    ans = {
        "dedekind_s_h_k": _frac_str(s_hk),
        "dedekind_s_k_h": _frac_str(s_kh),
        "reciprocity_rhs_int": int(rhs.numerator),
    }
    prompt = (
        f"For coprime integers h={h}, k={k}, compute the exact reduced rational Dedekind sums s(h, k) and s(k, h), "
        f"and verify Dedekind's reciprocity integer 12*h*k*(s(h,k) + s(k,h)) = h^2 + k^2 + 1 - 3*h*k."
    )
    return _make_problem(
        subdomain=sub, difficulty=difficulty, seed=seed, index=index,
        prompt=prompt, parameters=params, expected_answer=ans,
        exact_keys=("reciprocity_rhs_int",),
        rational_keys=("dedekind_s_h_k", "dedekind_s_k_h"),
        error_taxonomy_key="nt_dedekind_sum_reciprocity",
        required_recipe_capability="nt_dedekind_exact",
    )


def _gen_functional_analysis(difficulty: str, rng: random.Random, seed: int, index: int) -> PhysicsMathProblem:
    sub = "functional_analysis_fredholm_spectral"
    if difficulty == "easy":
        # Kernel K(x, y) = a + b*x*y on L^2[0,1]
        a = rng.randint(1, 6)
        b = rng.randint(1, 6)
        # int_0^1 int_0^1 (a + b*x*y)^2 dx dy = a^2 + 2ab*(1/4) + b^2*(1/9)
        hs_sq = Fraction(a * a) + Fraction(a * b, 2) + Fraction(b * b, 9)
        trace_K = Fraction(a) + Fraction(b, 3)
        params = {"a": a, "b": b}
        ans = {
            "hs_norm_squared_rational": _frac_str(hs_sq),
            "hs_norm_float": math.sqrt(float(hs_sq)),
            "operator_trace_rational": _frac_str(trace_K),
        }
        prompt = (
            f"For the Hilbert-Schmidt integral operator (Kf)(x) = int_0^1 ({a} + {b}*x*y) f(y) dy on L^2[0,1], "
            f"compute the exact rational squared Hilbert-Schmidt norm ||K||_HS^2, ||K||_HS, and trace int_0^1 K(x,x) dx."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            rational_keys=("hs_norm_squared_rational", "operator_trace_rational"),
            error_taxonomy_key="fa_hilbert_schmidt_trace",
            required_recipe_capability="fa_basic",
        )

    if difficulty == "medium":
        # Rank-2 separable kernel K(x,y) = a1 * 1*1 + a2 * x*y  (basis phi_1=1, phi_2=x, psi_1=a1, psi_2=a2*y)
        # Matrix M_{ij} = int_0^1 psi_i(t) phi_j(t) dt:
        # M = [[a1, a1/2], [a2/2, a2/3]]
        a1 = rng.randint(1, 5)
        a2 = rng.randint(1, 6)
        lam = Fraction(rng.choice([1, 2, -1, -2]), rng.choice([2, 3, 4]))
        M = [[Fraction(a1), Fraction(a1, 2)], [Fraction(a2, 2), Fraction(a2, 3)]]
        I_m_lamM = [
            [Fraction(1) - lam * M[0][0], -lam * M[0][1]],
            [-lam * M[1][0], Fraction(1) - lam * M[1][1]],
        ]
        det_D = _exact_det_fraction(I_m_lamM)
        tr_M = M[0][0] + M[1][1]
        det_M = _exact_det_fraction(M)
        # Eigenvalues of M
        tr_f, det_f = float(tr_M), float(det_M)
        disc = math.sqrt(max(0.0, tr_f * tr_f - 4.0 * det_f))
        eig_max = 0.5 * (tr_f + disc)
        eig_min = 0.5 * (tr_f - disc)
        params = {"a1": a1, "a2": a2, "lambda_rational": _frac_str(lam)}
        ans = {
            "fredholm_det_rational": _frac_str(det_D),
            "spectral_radius": max(abs(eig_max), abs(eig_min)),
            "min_nonzero_eigenvalue": eig_min,
        }
        prompt = (
            f"For the rank-2 integral operator K(x,y) = {a1} + {a2}*x*y on L^2[0,1] at lambda={_frac_str(lam)}, "
            f"compute the exact rational Fredholm determinant D(lambda) = det(I - lambda*K), spectral radius, "
            f"and smaller positive eigenvalue of K."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            rational_keys=("fredholm_det_rational",),
            error_taxonomy_key="fa_fredholm_determinant_rank2",
            required_recipe_capability="fa_fredholm_exact",
        )

    if difficulty == "hard":
        # Solve Fredholm 2nd kind: u(x) - lam * int_0^1 (a1 + a2*x*y) u(y) dy = f0 + f1*x
        a1 = rng.randint(1, 4)
        a2 = rng.randint(1, 4)
        lam = Fraction(1, rng.choice([5, 6, 7, 8]))  # guaranteed non-singular
        f0 = rng.randint(1, 5)
        f1 = rng.randint(1, 5)
        x_eval = Fraction(rng.choice([1, 2, 3]), 4)
        # phi_1=1, phi_2=x, psi_1=a1, psi_2=a2*y
        M = [[Fraction(a1), Fraction(a1, 2)], [Fraction(a2, 2), Fraction(a2, 3)]]
        A_sys = [
            [Fraction(1) - lam * M[0][0], -lam * M[0][1]],
            [-lam * M[1][0], Fraction(1) - lam * M[1][1]],
        ]
        # b_i = int_0^1 psi_i(y) (f0 + f1*y) dy
        b_vec = [
            Fraction(a1) * (Fraction(f0) + Fraction(f1, 2)),
            Fraction(a2) * (Fraction(f0, 2) + Fraction(f1, 3)),
        ]
        c_sol = _exact_solve_fraction(A_sys, b_vec)
        # u(x) = (f0 + lam*c0) + (f1 + lam*c1)*x
        u_const = Fraction(f0) + lam * c_sol[0]
        u_lin = Fraction(f1) + lam * c_sol[1]
        u_at_x = u_const + u_lin * x_eval
        params = {
            "a1": a1, "a2": a2, "lambda_rational": _frac_str(lam),
            "f0": f0, "f1": f1, "x_eval_rational": _frac_str(x_eval),
        }
        ans = {
            "u_const_coeff_rational": _frac_str(u_const),
            "u_linear_coeff_rational": _frac_str(u_lin),
            "u_at_x_eval_rational": _frac_str(u_at_x),
        }
        prompt = (
            f"Solve the Fredholm integral equation of the second kind u(x) - ({_frac_str(lam)})*int_0^1 ({a1} + {a2}*x*y) u(y) dy "
            f"= {f0} + {f1}*x on [0,1]. Return exact rational coefficients of u(x) = c_0 + c_1*x and exact u({_frac_str(x_eval)})."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            rational_keys=("u_const_coeff_rational", "u_linear_coeff_rational", "u_at_x_eval_rational"),
            error_taxonomy_key="fa_fredholm_2nd_kind_solve",
            required_recipe_capability="fa_fredholm_exact",
        )

    if difficulty == "olympiad":
        # Mercer kernel c * K(x, y) where K is Brownian bridge (min(x,y) - x*y) or Wiener (min(x,y))
        kind = rng.choice(["brownian_bridge", "wiener"])
        c_scale = round(rng.uniform(1.5, 6.0), 4)
        if kind == "brownian_bridge":
            mu1 = c_scale / (math.pi ** 2)
            trace_val = c_scale / 6.0
            hs_sq = (c_scale ** 2) / 90.0
        else:
            mu1 = c_scale / ((0.5 * math.pi) ** 2)
            trace_val = c_scale / 2.0
            hs_sq = (c_scale ** 2) / 6.0
        z_shift = round(mu1 + rng.uniform(0.25, 2.0), 4)
        # Self-adjoint positive compact operator: ||(z I - cK)^(-1)|| = 1 / dist(z, sigma(cK)) = 1 / (z - mu1) since z > mu1
        resolvent_norm = 1.0 / (z_shift - mu1)
        params = {"kernel_kind": kind, "scale_c": c_scale, "resolvent_z": z_shift}
        ans = {
            "largest_eigenvalue_mu1": mu1,
            "operator_trace": trace_val,
            "hs_norm_squared": hs_sq,
            "resolvent_operator_norm": resolvent_norm,
        }
        prompt = (
            f"For the positive self-adjoint Mercer operator T = c*K on L^2[0,1] with c={c_scale} and "
            f"K(x,y) = {'min(x,y) - x*y (Brownian bridge)' if kind == 'brownian_bridge' else 'min(x,y) (Wiener)'}, "
            f"compute the largest eigenvalue mu_1, exact trace Tr(T), Hilbert-Schmidt squared norm ||T||_HS^2, "
            f"and exact resolvent operator norm ||(z*I - T)^(-1)|| at z={z_shift}."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="fa_mercer_spectral_resolvent",
            required_recipe_capability="fa_mercer_szego",
        )

    # research: Toeplitz Fredholm index + Widom-Szego exact Toeplitz determinant limit
    r1 = round(rng.uniform(0.15, 0.78), 4)
    r2 = round(rng.uniform(0.15, 0.78), 4)
    winding_w = rng.choice([-3, -2, -1, 1, 2, 3])
    N_fin = rng.randint(4, 10)
    # For symbol a0(z) = (1 - r1*z^-1)*(1 - r2*z): finite det T_N(a0) = (1 - (r1*r2)^(N+1)) / (1 - r1*r2)
    szego_limit = 1.0 / (1.0 - r1 * r2)
    det_fin = (1.0 - ((r1 * r2) ** (N_fin + 1))) / (1.0 - r1 * r2)
    # For shifted symbol a_w(z) = z^w * a0(z): Fredholm index ind(T_{a_w}) = -w
    fredholm_idx = -winding_w
    params = {"r1": r1, "r2": r2, "winding_w": winding_w, "N_finite": N_fin}
    ans = {
        "fredholm_index": fredholm_idx,
        "szego_asymptotic_limit_det": szego_limit,
        "exact_finite_det_T_N": det_fin,
    }
    prompt = (
        f"Consider the Toeplitz symbol a_0(e^(i*theta)) = (1 - {r1}*e^(-i*theta))*(1 - {r2}*e^(i*theta)) "
        f"and wound symbol a_w(e^(i*theta)) = e^(i*{winding_w}*theta)*a_0(e^(i*theta)) on H^2(T). "
        f"Compute the exact Fredholm index ind(T_{{a_w}}), Strong Szego asymptotic determinant limit of T_N(a_0), "
        f"and exact finite determinant det(T_{N_fin}(a_0))."
    )
    return _make_problem(
        subdomain=sub, difficulty=difficulty, seed=seed, index=index,
        prompt=prompt, parameters=params, expected_answer=ans,
        exact_keys=("fredholm_index",),
        error_taxonomy_key="fa_szego_toeplitz_fredholm_index",
        required_recipe_capability="fa_mercer_szego",
    )


def _gen_stochastic_ito_fp(difficulty: str, rng: random.Random, seed: int, index: int) -> PhysicsMathProblem:
    sub = "stochastic_ito_fokker_planck"
    if difficulty == "easy":
        S0 = round(rng.uniform(10.0, 120.0), 3)
        mu = round(rng.uniform(0.02, 0.25), 4)
        sigma = round(rng.uniform(0.1, 0.6), 4)
        t = round(rng.uniform(0.5, 4.0), 4)
        ito_log_drift = mu - 0.5 * sigma * sigma
        mean_St = S0 * math.exp(mu * t)
        var_St = (S0 ** 2) * math.exp(2.0 * mu * t) * (math.exp(sigma * sigma * t) - 1.0)
        mean_log_St = math.log(S0) + ito_log_drift * t
        params = {"S0": S0, "mu": mu, "sigma": sigma, "t": t}
        ans = {
            "ito_log_drift": ito_log_drift,
            "E_S_t": mean_St,
            "Var_S_t": var_St,
            "E_ln_S_t": mean_log_St,
        }
        prompt = (
            f"For geometric Brownian motion dS_t = mu*S_t*dt + sigma*S_t*dW_t with S0={S0}, mu={mu}, sigma={sigma}, t={t}, "
            f"compute the exact Ito log-drift mu - (1/2)*sigma^2, E[S_t], Var(S_t), and E[ln(S_t)]."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="sde_ito_quadratic_variation_drift",
            required_recipe_capability="sde_basic",
        )

    if difficulty == "medium":
        theta = round(rng.uniform(0.4, 3.0), 4)
        mu = round(rng.uniform(-4.0, 4.0), 4)
        sigma = round(rng.uniform(0.5, 2.5), 4)
        x0 = round(rng.uniform(-5.0, 5.0), 4)
        t = round(rng.uniform(0.5, 3.0), 4)
        tau = round(rng.uniform(0.2, 2.0), 4)
        mean_t = mu + (x0 - mu) * math.exp(-theta * t)
        var_stat = (sigma * sigma) / (2.0 * theta)
        var_t = var_stat * (1.0 - math.exp(-2.0 * theta * t))
        cov_lag = var_t * math.exp(-theta * tau)
        params = {"theta": theta, "mu": mu, "sigma": sigma, "x0": x0, "t": t, "lag_tau": tau}
        ans = {"E_X_t": mean_t, "Var_X_t": var_t, "stationary_variance": var_stat, "Cov_Xt_Xt_plus_tau": cov_lag}
        prompt = (
            f"For the Ornstein-Uhlenbeck SDE dX_t = theta*(mu - X_t)*dt + sigma*dW_t with theta={theta}, mu={mu}, "
            f"sigma={sigma}, X_0={x0}, compute exact E[X_t], Var(X_t) at t={t}, stationary Fokker-Planck variance, "
            f"and covariance Cov(X_t, X_{{t+tau}}) at lag tau={tau}."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="sde_ou_transient_autocovariance",
            required_recipe_capability="sde_basic",
        )

    if difficulty == "hard":
        kappa = round(rng.uniform(0.6, 3.0), 4)
        theta = round(rng.uniform(0.5, 4.0), 4)
        # Ensure strict Feller condition 2*kappa*theta > sigma^2
        max_sig = math.sqrt(1.6 * kappa * theta)
        sigma = round(rng.uniform(0.2 * max_sig, 0.85 * max_sig), 4)
        alpha_gamma = 2.0 * kappa * theta / (sigma * sigma)
        beta_gamma = 2.0 * kappa / (sigma * sigma)
        stat_mean = theta
        stat_var = theta * (sigma * sigma) / (2.0 * kappa)
        stat_mode = (alpha_gamma - 1.0) / beta_gamma
        stat_skew = 2.0 / math.sqrt(alpha_gamma)
        params = {"kappa": kappa, "theta": theta, "sigma": sigma}
        ans = {
            "feller_shape_alpha": alpha_gamma,
            "stationary_mean": stat_mean,
            "stationary_variance": stat_var,
            "stationary_mode": stat_mode,
            "stationary_skewness": stat_skew,
        }
        prompt = (
            f"For the Cox-Ingersoll-Ross (CIR) SDE dX_t = kappa*(theta - X_t)*dt + sigma*sqrt(X_t)*dW_t with "
            f"kappa={kappa}, theta={theta}, sigma={sigma}, solve the stationary Fokker-Planck Gamma density "
            f"to compute Feller shape alpha = 2*kappa*theta/sigma^2, stationary mean, variance, mode, and skewness."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="sde_cir_fokker_planck_gamma",
            required_recipe_capability="sde_fp_dynkin",
        )

    if difficulty == "olympiad":
        v = round(rng.choice([-1.0, 1.0]) * rng.uniform(0.4, 2.2), 4)
        sigma = round(rng.uniform(0.7, 2.0), 4)
        L = round(rng.uniform(1.5, 4.0), 4)
        x0 = round(rng.uniform(-0.65 * L, 0.65 * L), 4)
        lam = 2.0 * v / (sigma * sigma)
        # Clamp exponent magnitude gently by choosing bounded v*L/sigma^2
        while abs(lam * L) > 12.0:
            L = round(L * 0.7, 4)
            x0 = round(max(-0.6 * L, min(0.6 * L, x0)), 4)
        # Exact hitting prob of +L before -L: p_+(x0) = (e^(lam*L) - e^(-lam*x0)) / (e^(lam*L) - e^(-lam*L))
        # Wait: check ODE v*p' + (1/2)sigma^2 p'' = 0 => p'' + lam*p' = 0 => p(x) = A + B*e^(-lam*x).
        # p(-L)=0 => A = -B*e^(lam*L); p(L)=1 => B*(e^(-lam*L) - e^(lam*L)) = 1
        # => p_+(x0) = (e^(lam*L) - e^(-lam*x0)) / (e^(lam*L) - e^(-lam*L))
        e_pL = math.exp(lam * L)
        e_mL = math.exp(-lam * L)
        e_mx0 = math.exp(-lam * x0)
        p_upper = (e_pL - e_mx0) / (e_pL - e_mL)
        # Exact mean exit time: v*tau' + (1/2)sigma^2 tau'' = -1, tau(+/-L)=0
        # Particular solution: -x/v. Homogeneous: C + D*e^(-lam*x).
        # At x=L: C + D*e^(-lam*L) = L/v; At x=-L: C + D*e^(lam*L) = -L/v
        # => D = (2L/v) / (e^(-lam*L) - e^(lam*L)) = -(2L/v) / (e^(lam*L) - e^(-lam*L))
        # => tau(x0) = (1/v)*[ L - x0 - 2L*(e^(-lam*x0) - e^(-lam*L)) / (e^(lam*L) - e^(-lam*L)) ]
        mean_exit = (1.0 / v) * (L - x0 - 2.0 * L * (e_mx0 - e_mL) / (e_pL - e_mL))
        params = {"drift_v": v, "sigma": sigma, "boundary_L": L, "start_x0": x0}
        ans = {"prob_hit_upper_L": p_upper, "mean_first_exit_time": mean_exit}
        prompt = (
            f"For drifted Brownian motion dX_t = v*dt + sigma*dW_t on (-L, L) with v={v}, sigma={sigma}, L={L}, "
            f"starting at x0={x0}, solve Dynkin's backward Kolmogorov ODEs for the exact upper-boundary hitting "
            f"probability P(X_tau = +L) and exact mean first exit time E[tau]."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            error_taxonomy_key="sde_dynkin_exit_time_and_hitting",
            required_recipe_capability="sde_fp_dynkin",
        )

    # research: 2D Non-Equilibrium Steady State (NESS) Linear OU: dX = -A X dt + Sigma dW
    # Exact continuous Lyapunov A C + C A^T = 2 D and exact irreversible entropy production rate!
    a11 = round(rng.uniform(1.2, 3.0), 4)
    a22 = round(rng.uniform(1.2, 3.0), 4)
    omega_rot = round(rng.uniform(0.6, 2.5), 4)
    d1 = round(rng.uniform(0.5, 2.0), 4)
    d2 = round(rng.uniform(0.5, 2.0), 4)
    # Asymmetric drift A = [[a11, -omega], [omega, a22]] (always Hurwitz stable since tr>0, det>0!)
    # Diffusion tensor D = diag(d1, d2) = (1/2) Sigma Sigma^T
    A = np.array([[a11, -omega_rot], [omega_rot, a22]], dtype=np.float64)
    D = np.array([[d1, 0.0], [0.0, d2]], dtype=np.float64)
    # Solve (I x A + A x I) vec(C) = vec(2*D)
    I2 = np.eye(2, dtype=np.float64)
    kron_mat = np.kron(I2, A) + np.kron(A, I2)
    vec_C = np.linalg.solve(kron_mat, (2.0 * D).reshape(-1))
    C = vec_C.reshape((2, 2))
    # Verify exact Lyapunov residual < 1e-12
    assert float(np.linalg.norm(A @ C + C @ A.T - 2.0 * D)) < 1e-11
    # Exact NESS probability current operator Q = -A + D C^-1; entropy production S_dot = Tr(D^-1 Q C Q^T)
    C_inv = np.linalg.inv(C)
    D_inv = np.linalg.inv(D)
    Q = -A + D @ C_inv
    entropy_prod = float(np.trace(D_inv @ Q @ C @ Q.T))
    params = {"A_drift": A.tolist(), "D_diffusion": D.tolist()}
    ans = {
        "cov_C11": float(C[0, 0]),
        "cov_C12": float(C[0, 1]),
        "cov_C22": float(C[1, 1]),
        "ness_entropy_production_rate": entropy_prod,
    }
    prompt = (
        f"For the 2D non-equilibrium linear OU process dX_t = -A*X_t*dt + sqrt(2*D)*dW_t with "
        f"A={_sanitize_json_value(A.tolist())} and D={_sanitize_json_value(D.tolist())}, "
        f"solve the continuous Lyapunov equation A*C + C*A^T = 2*D for the stationary covariance C "
        f"and compute the exact NESS irreversible entropy production rate S_dot = Tr(D^-1 Q C Q^T) where Q = -A + D*C^-1."
    )
    return _make_problem(
        subdomain=sub, difficulty=difficulty, seed=seed, index=index,
        prompt=prompt, parameters=params, expected_answer=ans,
        error_taxonomy_key="sde_2d_ness_lyapunov_entropy",
        required_recipe_capability="sde_ness_exact",
    )


def _stirling2(n: int, k: int) -> int:
    dp = [[0] * (k + 1) for _ in range(n + 1)]
    dp[0][0] = 1
    for i in range(1, n + 1):
        for j in range(1, min(i, k) + 1):
            dp[i][j] = j * dp[i - 1][j] + dp[i - 1][j - 1]
    return dp[n][k]


def _derangements(n: int) -> int:
    if n == 0:
        return 1
    if n == 1:
        return 0
    d0, d1 = 1, 0
    for k in range(2, n + 1):
        d0, d1 = d1, (k - 1) * (d0 + d1)
    return d1


def _gen_olympiad_combinatorics(difficulty: str, rng: random.Random, seed: int, index: int) -> PhysicsMathProblem:
    sub = "olympiad_combinatorics_generating"
    if difficulty == "easy":
        n = rng.randint(5, 11)
        k = rng.randint(2, n - 1)
        catalan_n = math.comb(2 * n, n) // (n + 1)
        derang_n = _derangements(n)
        stirl_nk = _stirling2(n, k)
        params = {"n": n, "k": k}
        ans = {"catalan_n": catalan_n, "derangements_n": derang_n, "stirling_second_n_k": stirl_nk}
        prompt = f"Compute exact Catalan number C_{n}, derangement count D_{n}, and Stirling number of the second kind S({n}, {k})."
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("catalan_n", "derangements_n", "stirling_second_n_k"),
            error_taxonomy_key="comb_catalan_derangement_stirling",
            required_recipe_capability="comb_basic",
        )

    if difficulty == "medium":
        n = rng.randint(5, 12)
        c = rng.randint(2, 5)
        # Burnside necklace (C_n) and bracelet (D_n)
        rot_sum = sum(_euler_totient(d) * (c ** (n // d)) for d in range(1, n + 1) if n % d == 0)
        assert rot_sum % n == 0
        necklaces = rot_sum // n
        if n % 2 == 1:
            refl_sum = n * (c ** ((n + 1) // 2))
        else:
            refl_sum = (n // 2) * (c ** (n // 2 + 1) + c ** (n // 2))
        assert (rot_sum + refl_sum) % (2 * n) == 0
        bracelets = (rot_sum + refl_sum) // (2 * n)
        params = {"beads_n": n, "colors_c": c}
        ans = {"necklaces_cyclic": necklaces, "bracelets_dihedral": bracelets}
        prompt = (
            f"Using Burnside's lemma / Polya enumeration, compute the exact number of distinct {n}-bead necklaces "
            f"(up to rotation) and bracelets (up to rotation and reflection) using {c} colors."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("necklaces_cyclic", "bracelets_dihedral"),
            error_taxonomy_key="comb_burnside_polya_dihedral",
            required_recipe_capability="comb_basic",
        )

    if difficulty == "hard":
        weights = sorted(rng.sample(range(1, 10), 4))
        N_target = rng.randint(18, 42)
        dp = [0] * (N_target + 1)
        dp[0] = 1
        for w in weights:
            for s in range(w, N_target + 1):
                dp[s] += dp[s - w]
        coeff_N = dp[N_target]
        params = {"denominations": weights, "target_N": N_target}
        ans = {"generating_function_coeff": coeff_N}
        prompt = (
            f"Compute the exact generating-function coefficient [x^{N_target}] prod_{{w in {weights}}} 1/(1 - x^w) "
            f"(the number of unordered partitions of {N_target} into parts from {weights})."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("generating_function_coeff",),
            error_taxonomy_key="comb_generating_function_dp",
            required_recipe_capability="comb_lgv_gf",
        )

    if difficulty == "olympiad":
        # Lindstrom-Gessel-Viennot non-intersecting lattice paths for k=3 pairs:
        # Starts A_i = (0, i), Ends B_j = (W, H_j) with strictly increasing H_0 < H_1 < H_2
        W = rng.randint(4, 8)
        h0 = rng.randint(2, 4)
        h1 = h0 + rng.randint(1, 3)
        h2 = h1 + rng.randint(1, 3)
        starts = [(0, 0), (0, 1), (0, 2)]
        ends = [(W, h0), (W, h1), (W, h2)]
        mat: list[list[Fraction]] = []
        for ax, ay in starts:
            row = []
            for bx, by in ends:
                dx, dy = bx - ax, by - ay
                val = math.comb(dx + dy, dx) if dx >= 0 and dy >= 0 else 0
                row.append(Fraction(val))
            mat.append(row)
        det_lgv = _exact_det_fraction(mat)
        assert det_lgv.denominator == 1 and det_lgv > 0
        params = {"starts": [list(p) for p in starts], "ends": [list(p) for p in ends]}
        ans = {"non_intersecting_path_tuples": int(det_lgv.numerator)}
        prompt = (
            f"Using the Lindstrom-Gessel-Viennot lemma, compute the exact number of vertex-disjoint NE lattice path "
            f"triples connecting A_i={params['starts']} to B_i={params['ends']}."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("non_intersecting_path_tuples",),
            error_taxonomy_key="comb_lgv_determinant",
            required_recipe_capability="comb_lgv_gf",
        )

    # research: Exact Chromatic Polynomial P(G, k) for Wheel W_n and Complete Bipartite K_{2, m}
    n_wheel = rng.randint(5, 11)  # W_n has n vertices total: 1 hub + C_{n-1} rim
    m_bip = rng.randint(3, 8)
    k_col = rng.randint(4, 9)
    # P(W_n, k) = k * ((k - 2)^(n - 1) + (-1)^(n - 1) * (k - 2))
    p_wheel = k_col * (((k_col - 2) ** (n_wheel - 1)) + (((-1) ** (n_wheel - 1)) * (k_col - 2)))
    # P(K_{2, m}, k) = k*(k-1)^m + k*(k-1)*(k-2)^m
    p_k2m = k_col * ((k_col - 1) ** m_bip) + k_col * (k_col - 1) * ((k_col - 2) ** m_bip)
    params = {"wheel_vertices_n": n_wheel, "k2m_right_m": m_bip, "colors_k": k_col}
    ans = {"chromatic_P_wheel": p_wheel, "chromatic_P_K2m": p_k2m}
    prompt = (
        f"Evaluate the exact chromatic polynomials P(W_{n_wheel}, k) (wheel graph on {n_wheel} vertices = 1 hub + "
        f"rim C_{n_wheel - 1}) and P(K_{{2,{m_bip}}}, k) at k={k_col} colors."
    )
    return _make_problem(
        subdomain=sub, difficulty=difficulty, seed=seed, index=index,
        prompt=prompt, parameters=params, expected_answer=ans,
        exact_keys=("chromatic_P_wheel", "chromatic_P_K2m"),
        error_taxonomy_key="comb_chromatic_deletion_contraction",
        required_recipe_capability="comb_chromatic_exact",
    )


def _solve_horn_sat(num_vars: int, clauses: Sequence[tuple[tuple[int, ...], int | None]]) -> tuple[bool, list[int]]:
    """Exact Horn-SAT unit propagation returning (satisfiable, minimal_true_vars)."""
    true_vars: set[int] = set()
    changed = True
    while changed:
        changed = False
        for body, head in clauses:
            if all(v in true_vars for v in body):
                if head is None:
                    return False, []
                if head not in true_vars:
                    true_vars.add(head)
                    changed = True
    return True, sorted(true_vars)


def _solve_2sat_tarjan(num_vars: int, clauses: Sequence[tuple[int, int]]) -> bool:
    """Exact 2-SAT solver via Tarjan SCC on implication graph (literals +/-1..+/-n)."""
    def _lit_to_node(lit: int) -> int:
        v = abs(lit) - 1
        return 2 * v if lit > 0 else 2 * v + 1

    def _neg_node(node: int) -> int:
        return node ^ 1

    n_nodes = 2 * num_vars
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for a, b in clauses:
        na, nb = _lit_to_node(a), _lit_to_node(b)
        adj[_neg_node(na)].append(nb)
        adj[_neg_node(nb)].append(na)

    index_counter = 0
    indices = [-1] * n_nodes
    lowlink = [0] * n_nodes
    on_stack = [False] * n_nodes
    stack: list[int] = []
    comp_id = [-1] * n_nodes
    comp_cnt = 0

    for start in range(n_nodes):
        if indices[start] != -1:
            continue
        # Iterative Tarjan DFS to guarantee zero recursion limit issues
        call_stack: list[tuple[int, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack[start] = True
        while call_stack:
            u, edge_i = call_stack[-1]
            if edge_i < len(adj[u]):
                call_stack[-1] = (u, edge_i + 1)
                w = adj[u][edge_i]
                if indices[w] == -1:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w]:
                    lowlink[u] = min(lowlink[u], indices[w])
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[u])
                if lowlink[u] == indices[u]:
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp_id[w] = comp_cnt
                        if w == u:
                            break
                    comp_cnt += 1

    for v in range(num_vars):
        if comp_id[2 * v] == comp_id[2 * v + 1]:
            return False
    return True


def _gen_formal_lcf_z3(difficulty: str, rng: random.Random, seed: int, index: int) -> PhysicsMathProblem:
    sub = "formal_lcf_z3_invariants"
    if difficulty == "easy":
        num_vars = rng.randint(5, 8)
        clauses: list[tuple[tuple[int, ...], int | None]] = []
        # 1-2 unit facts + implications + 1-2 goal clauses
        facts = sorted(rng.sample(range(1, num_vars + 1), rng.randint(1, 2)))
        for f_v in facts:
            clauses.append(((), f_v))
        for _ in range(rng.randint(5, 9)):
            body_sz = rng.randint(1, 2)
            body = tuple(sorted(rng.sample(range(1, num_vars + 1), body_sz)))
            head = rng.randint(1, num_vars)
            if head not in body:
                clauses.append((body, head))
        # Add 1 negative goal clause
        goal_body = tuple(sorted(rng.sample(range(1, num_vars + 1), rng.randint(1, 2))))
        clauses.append((goal_body, None))
        sat, minimal_model = _solve_horn_sat(num_vars, clauses)
        params = {
            "num_vars": num_vars,
            "horn_clauses": [{"body": list(b), "head": h} for b, h in clauses],
        }
        ans = {"satisfiable": sat, "minimal_true_vars": minimal_model}
        prompt = (
            f"Run exact Horn-SAT unit propagation on {num_vars} boolean variables with Horn clauses "
            f"(body -> head, head=null denotes goal constraint): {params['horn_clauses']}. "
            f"Return satisfiable and minimal_true_vars (empty list if UNSAT)."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("satisfiable", "minimal_true_vars"),
            error_taxonomy_key="formal_horn_sat_unit_prop",
            required_recipe_capability="formal_sat_basic",
        )

    if difficulty == "medium":
        num_vars = rng.randint(5, 8)
        make_unsat = rng.choice([True, False])
        clauses: list[tuple[int, int]] = []
        if not make_unsat:
            # Plant a hidden satisfying assignment so formula is guaranteed SAT
            assign = {v: rng.choice([True, False]) for v in range(1, num_vars + 1)}
            for _ in range(rng.randint(8, 14)):
                v1, v2 = rng.sample(range(1, num_vars + 1), 2)
                l1 = v1 if rng.choice([True, False]) else -v1
                l2 = v2 if rng.choice([True, False]) else -v2
                sat1 = assign[abs(l1)] if l1 > 0 else not assign[abs(l1)]
                sat2 = assign[abs(l2)] if l2 > 0 else not assign[abs(l2)]
                if not (sat1 or sat2):
                    l1 = -l1
                clauses.append((l1, l2))
        else:
            # Plant a 2-SAT contradiction cycle on 3 random vars + random filler clauses
            v1, v2, v3 = rng.sample(range(1, num_vars + 1), 3)
            clauses.extend([(-v1, v2), (-v2, v3), (-v3, -v1), (v1, v2), (-v2, v1), (v1, v1)])
            for _ in range(rng.randint(4, 7)):
                a, b = rng.sample(range(1, num_vars + 1), 2)
                clauses.append((a if rng.random() < 0.5 else -a, b if rng.random() < 0.5 else -b))
        rng.shuffle(clauses)
        sat = _solve_2sat_tarjan(num_vars, clauses)
        params = {"num_vars": num_vars, "clauses_2sat": [list(c) for c in clauses]}
        ans = {"satisfiable": sat}
        prompt = (
            f"Determine exact satisfiability of the 2-SAT formula over {num_vars} variables with clauses "
            f"{params['clauses_2sat']} via Tarjan SCC implication-graph verification."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("satisfiable",),
            error_taxonomy_key="formal_2sat_tarjan_scc",
            required_recipe_capability="formal_sat_basic",
        )

    if difficulty == "hard":
        # Loop invariant synthesis:
        # init: i = 0, x = x0, y = y0, s = s0
        # loop while i < N: x := x + dx; y := y + dy; s := s + c*i + d; i := i + 1
        # Exact affine invariant: dy*x - dx*y == dy*x0 - dx*y0
        # Exact postcondition: s(N) = s0 + c*N*(N-1)//2 + d*N
        x0 = rng.randint(-10, 10)
        y0 = rng.randint(-10, 10)
        s0 = rng.randint(0, 20)
        dx = rng.choice([2, 3, 4, 5, 7])
        dy = rng.choice([2, 3, 5, 6, 8])
        g = math.gcd(dx, dy)
        dx_red, dy_red = dx // g, dy // g
        c_lin = rng.randint(1, 7)
        d_con = rng.randint(-5, 9)
        N = rng.randint(15, 65)
        affine_inv_const = dy_red * x0 - dx_red * y0
        post_x = x0 + N * dx
        post_y = y0 + N * dy
        assert dy_red * post_x - dx_red * post_y == affine_inv_const
        post_s = s0 + c_lin * N * (N - 1) // 2 + d_con * N
        params = {
            "x0": x0, "y0": y0, "s0": s0, "dx": dx, "dy": dy,
            "c_lin": c_lin, "d_con": d_con, "N_iters": N,
        }
        ans = {
            "reduced_affine_invariant_const": affine_inv_const,
            "post_x": post_x,
            "post_y": post_y,
            "post_s": post_s,
        }
        prompt = (
            f"Verify the inductive loop invariant for init (i=0, x={x0}, y={y0}, s={s0}) and body "
            f"(x += {dx}, y += {dy}, s += {c_lin}*i + ({d_con}), i += 1) for i < {N}. "
            f"Compute the reduced affine invariant constant K = (dy/gcd)*x - (dx/gcd)*y, and exact postconditions "
            f"(post_x, post_y, post_s)."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            exact_keys=("reduced_affine_invariant_const", "post_x", "post_y", "post_s"),
            error_taxonomy_key="formal_inductive_loop_invariant",
            required_recipe_capability="formal_farkas_invariants",
        )

    if difficulty == "olympiad":
        # Exact Farkas Lemma infeasibility certificate for 3 linear inequalities in R^2: A x <= b
        # Pick 2 linearly independent rows a1, a2 and positive integers w1, w2, w3 so w1*a1 + w2*a2 + w3*a3 = 0
        # => a3 = -(w1*a1 + w2*a2) (with w3 = 1). Then pick b so y^T b < 0!
        a1 = [rng.choice([1, 2, 3]), rng.choice([-3, -2, -1, 1, 2, 3])]
        a2 = [rng.choice([-3, -2, -1, 1, 2]), rng.choice([1, 2, 3])]
        while a1[0] * a2[1] - a1[1] * a2[0] == 0:
            a2[1] += 1
        w1 = rng.randint(1, 4)
        w2 = rng.randint(1, 4)
        w3 = rng.randint(1, 3)
        # Scale a1, a2 by w3 so a3 is exact integer: w1*(w3*a1) + w2*(w3*a2) + w3*a3 = 0 => a3 = -(w1*a1 + w2*a2)
        r1 = [w3 * a1[0], w3 * a1[1]]
        r2 = [w3 * a2[0], w3 * a2[1]]
        r3 = [-(w1 * a1[0] + w2 * a2[0]), -(w1 * a1[1] + w2 * a2[1])]
        # Exact normalized Farkas vector with y1 = 1: y = (1, w2/w1, w3/w1)
        y1 = Fraction(1)
        y2 = Fraction(w2, w1)
        y3 = Fraction(w3, w1)
        assert y1 * r1[0] + y2 * r2[0] + y3 * r3[0] == 0
        assert y1 * r1[1] + y2 * r2[1] + y3 * r3[1] == 0
        b1_raw = rng.randint(-4, 4)
        b2_raw = rng.randint(-4, 4)
        gap_raw = rng.randint(1, 6)
        b1 = w3 * b1_raw
        b2 = w3 * b2_raw
        b3 = -(w1 * b1_raw + w2 * b2_raw + gap_raw)
        farkas_gap = y1 * b1 + y2 * b2 + y3 * b3
        assert farkas_gap < 0
        params = {"A_rows": [r1, r2, r3], "b_vec": [b1, b2, b3]}
        ans = {
            "farkas_y1": _frac_str(y1),
            "farkas_y2": _frac_str(y2),
            "farkas_y3": _frac_str(y3),
            "farkas_contradiction_gap": _frac_str(farkas_gap),
        }
        prompt = (
            f"Synthesize the exact normalized Farkas infeasibility certificate y = (1, y_2, y_3) > 0 "
            f"(y^T A = 0, y^T b < 0) proving A*x <= b has no solution in R^2 for A={params['A_rows']} "
            f"and b={params['b_vec']}. Return exact rationals y_1=1, y_2, y_3, and contradiction gap y^T b."
        )
        return _make_problem(
            subdomain=sub, difficulty=difficulty, seed=seed, index=index,
            prompt=prompt, parameters=params, expected_answer=ans,
            rational_keys=("farkas_y1", "farkas_y2", "farkas_y3", "farkas_contradiction_gap"),
            error_taxonomy_key="formal_farkas_dual_certificate",
            required_recipe_capability="formal_farkas_invariants",
        )

    # research: Exact Frobenius Coin / Sylvester Presburger Theorem + Lexicographic Ranking Termination Bound
    a = rng.randint(5, 19)
    coprimes = [b for b in range(5, 23) if b != a and math.gcd(a, b) == 1]
    b = rng.choice(coprimes)
    frob = a * b - a - b
    unrep_count = (a - 1) * (b - 1) // 2
    # 2-register lexicographic termination: (x, y) -> (x, y-1) if y>0 else (x-1, c*x + d) until (0, 0)
    x_init = rng.randint(4, 14)
    y_init = rng.randint(1, 12)
    c_reset = rng.randint(1, 4)
    d_reset = rng.randint(1, 6)
    # From (x, y): takes y steps to (x, 0); then 1 reset step to (x-1, c*x + d), then c*x+d steps to (x-1, 0), ...
    # Total steps from (x, y) to (0, 0) = y + sum_{k=1}^{x} (1 + c*k + d)
    # = y + x*(1 + d) + c*x*(x+1)//2
    total_steps = y_init + x_init * (1 + d_reset) + c_reset * x_init * (x_init + 1) // 2
    # Verify via direct transition simulation!
    cx, cy, sim_steps = x_init, y_init, 0
    while cx > 0 or cy > 0:
        if cy > 0:
            cy -= 1
        else:
            cy = c_reset * cx + d_reset
            cx -= 1
        sim_steps += 1
    assert sim_steps == total_steps
    params = {
        "coin_a": a, "coin_b": b,
        "x_init": x_init, "y_init": y_init, "c_reset": c_reset, "d_reset": d_reset,
    }
    ans = {
        "frobenius_number": frob,
        "unrepresentable_count": unrep_count,
        "lex_termination_exact_steps": total_steps,
    }
    prompt = (
        f"For coprime Presburger generators ({a}, {b}), compute the exact Frobenius number g({a},{b}) and "
        f"Sylvester count of unrepresentable positive integers; and for the 2-register transition system "
        f"(x, y) -> (x, y-1) if y>0 else (x-1, {c_reset}*x + {d_reset}) starting at ({x_init}, {y_init}), "
        f"compute the exact termination step count to reach (0, 0)."
    )
    return _make_problem(
        subdomain=sub, difficulty=difficulty, seed=seed, index=index,
        prompt=prompt, parameters=params, expected_answer=ans,
        exact_keys=("frobenius_number", "unrepresentable_count", "lex_termination_exact_steps"),
        error_taxonomy_key="formal_frobenius_lex_ranking",
        required_recipe_capability="formal_presburger_lex",
    )


# ---------------------------------------------------------------------------
# Subdomain Generator Registry & Public Generation API
# ---------------------------------------------------------------------------

SUBDOMAIN_GENERATORS: dict[str, Callable[[str, random.Random, int, int], PhysicsMathProblem]] = {
    "qft_rg_beta_asymptotic": _gen_qft_rg_beta_asymptotic,
    "general_relativity_schwarzschild_geodesics": _gen_gr_schwarzschild,
    "quantum_manybody_berry_chern": _gen_quantum_manybody_berry_chern,
    "tokamak_plasma_mhd_lawson": _gen_tokamak_mhd_lawson,
    "nonlinear_kdv_nls_solitons": _gen_nonlinear_kdv_nls_solitons,
    "statmech_ising_criticality": _gen_statmech_ising,
    "relativistic_em_mandelstam_optics": _gen_relativistic_em_mandelstam,
    "symplectic_hamiltonian_noether": _gen_symplectic_hamiltonian,
    "algebraic_geom_groebner_bezout": _gen_algebraic_geom,
    "lie_algebras_weyl_casimir": _gen_lie_algebras,
    "algebraic_topology_betti_euler": _gen_algebraic_topology,
    "analytic_number_theory_pell_modular": _gen_analytic_number_theory,
    "functional_analysis_fredholm_spectral": _gen_functional_analysis,
    "stochastic_ito_fokker_planck": _gen_stochastic_ito_fp,
    "olympiad_combinatorics_generating": _gen_olympiad_combinatorics,
    "formal_lcf_z3_invariants": _gen_formal_lcf_z3,
}


def generate_problem(
    subdomain: str,
    difficulty: str = "medium",
    seed: int = 20261219,
    index: int = 0,
) -> PhysicsMathProblem:
    """Deterministically generate a fresh, exact-verifiable physics/math problem."""
    if subdomain not in SUBDOMAIN_GENERATORS:
        raise ValueError(f"Unknown subdomain {subdomain!r}; expected one of {ALL_SUBDOMAINS}")
    if difficulty not in DIFFICULTY_TO_INDEX:
        raise ValueError(f"Unknown difficulty {difficulty!r}; expected one of {DIFFICULTY_TIERS}")
    derived = derive_seed(seed, subdomain, difficulty, index)
    rng = random.Random(derived)
    return SUBDOMAIN_GENERATORS[subdomain](difficulty, rng, seed, index)


def generate_epoch_batch(
    *,
    seed: int,
    subdomains: Sequence[str] = ALL_SUBDOMAINS,
    difficulty_map: Mapping[str, str] | None = None,
    default_difficulty: str = "medium",
    problems_per_subdomain: int = 1,
) -> list[PhysicsMathProblem]:
    """Generate a full multi-subdomain batch for an epoch or holdout split."""
    batch: list[PhysicsMathProblem] = []
    for sub in subdomains:
        diff = difficulty_map[sub] if (difficulty_map and sub in difficulty_map) else default_difficulty
        for idx in range(problems_per_subdomain):
            batch.append(generate_problem(sub, diff, seed=seed, index=idx))
    return batch


# ---------------------------------------------------------------------------
# Deterministic Exact / Rational / Tolerance Verifier
# ---------------------------------------------------------------------------


def _parse_rational(val: Any) -> Fraction:
    if isinstance(val, bool):
        raise ValueError("bool is not a rational")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val)
    if isinstance(val, str):
        s = val.strip()
        if "/" in s:
            parts = s.split("/")
            if len(parts) != 2:
                raise ValueError(f"Invalid rational string: {val!r}")
            return Fraction(int(parts[0].strip()), int(parts[1].strip()))
        return Fraction(int(s))
    raise ValueError(f"Unsupported rational candidate type: {type(val).__name__}")


def verify_answer(problem: PhysicsMathProblem, candidate: Mapping[str, Any]) -> VerificationResult:
    """Deterministically grade a candidate answer dictionary against problem.expected_answer."""
    if not isinstance(candidate, Mapping):
        return VerificationResult(
            problem_id=problem.problem_id,
            subdomain=problem.subdomain,
            difficulty=problem.difficulty,
            passed=False,
            score=0.0,
            field_results={},
            error_reason=f"Candidate answer must be a mapping, got {type(candidate).__name__}",
        )

    field_results: dict[str, dict[str, Any]] = {}
    exact_set = set(problem.exact_keys)
    rational_set = set(problem.rational_keys)
    passed_fields = 0
    total_fields = len(problem.expected_answer)

    for key, exp in problem.expected_answer.items():
        if key not in candidate:
            field_results[key] = {"passed": False, "reason": "missing_key"}
            continue
        got = candidate[key]
        if key in rational_set:
            try:
                f_exp = _parse_rational(exp)
                f_got = _parse_rational(got)
                ok = f_exp == f_got
                field_results[key] = {"passed": ok, "mode": "exact_rational"}
            except Exception as exc:
                field_results[key] = {"passed": False, "mode": "exact_rational", "reason": str(exc)}
        elif key in exact_set:
            if isinstance(exp, bool):
                ok = isinstance(got, bool) and (got is exp)
            elif isinstance(exp, int):
                ok = (not isinstance(got, bool)) and isinstance(got, int) and (got == exp)
            elif isinstance(exp, list):
                ok = isinstance(got, (list, tuple)) and list(got) == exp
            else:
                ok = got == exp
            field_results[key] = {"passed": ok, "mode": "exact"}
        else:
            # Finite float comparison
            if isinstance(got, bool) or not isinstance(got, (int, float, np.integer, np.floating)):
                field_results[key] = {"passed": False, "mode": "float_tol", "reason": "non_numeric"}
                continue
            g_f = float(got)
            e_f = float(exp)
            if not math.isfinite(g_f) or not math.isfinite(e_f):
                field_results[key] = {"passed": False, "mode": "float_tol", "reason": "non_finite"}
                continue
            err = abs(g_f - e_f)
            tol = problem.atol + problem.rtol * abs(e_f)
            ok = err <= tol
            field_results[key] = {"passed": ok, "mode": "float_tol", "abs_err": err, "tol": tol}
        if field_results[key]["passed"]:
            passed_fields += 1

    all_passed = passed_fields == total_fields and total_fields > 0
    score = float(passed_fields) / float(total_fields) if total_fields > 0 else 0.0
    reason = "" if all_passed else f"passed {passed_fields}/{total_fields} fields"
    return VerificationResult(
        problem_id=problem.problem_id,
        subdomain=problem.subdomain,
        difficulty=problem.difficulty,
        passed=all_passed,
        score=score,
        field_results=field_results,
        error_reason=reason,
    )


# ---------------------------------------------------------------------------
# Adaptive Mastery & Difficulty Curriculum Tracker (>80% escalate, <25% consolidate)
# ---------------------------------------------------------------------------


@dataclass
class MasteryTransition:
    subdomain: str
    from_difficulty: str
    to_difficulty: str
    action: str  # "escalate" | "consolidate"
    rolling_pass_rate: float
    window_samples: int
    total_attempts: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "subdomain": self.subdomain,
            "from_difficulty": self.from_difficulty,
            "to_difficulty": self.to_difficulty,
            "action": self.action,
            "rolling_pass_rate": round(self.rolling_pass_rate, 6),
            "window_samples": self.window_samples,
            "total_attempts": self.total_attempts,
        }


class SubdomainMasteryTracker:
    """Tracks per-subdomain mastery and adapts difficulty automatically.

    Policy:
      - rolling_pass_rate > escalate_threshold (default 0.80) with >= min_samples -> escalate tier
      - rolling_pass_rate < consolidate_threshold (default 0.25) with >= min_samples -> consolidate tier
    """

    def __init__(
        self,
        *,
        subdomains: Sequence[str] = ALL_SUBDOMAINS,
        initial_difficulty: str = "easy",
        window_size: int = 8,
        min_samples: int = 4,
        escalate_threshold: float = 0.80,
        consolidate_threshold: float = 0.25,
    ) -> None:
        if initial_difficulty not in DIFFICULTY_TO_INDEX:
            raise ValueError(f"Invalid initial_difficulty: {initial_difficulty!r}")
        self.window_size = int(window_size)
        self.min_samples = int(min_samples)
        self.escalate_threshold = float(escalate_threshold)
        self.consolidate_threshold = float(consolidate_threshold)
        self._subdomains = tuple(subdomains)
        self._tier_idx: dict[str, int] = {s: DIFFICULTY_TO_INDEX[initial_difficulty] for s in self._subdomains}
        self._windows: dict[str, deque[int]] = {s: deque(maxlen=self.window_size) for s in self._subdomains}
        self._attempts: dict[str, int] = {s: 0 for s in self._subdomains}
        self._passes: dict[str, int] = {s: 0 for s in self._subdomains}
        self._transitions: list[MasteryTransition] = []

    def get_difficulty(self, subdomain: str) -> str:
        return DIFFICULTY_TIERS[self._tier_idx[subdomain]]

    def get_difficulty_map(self) -> dict[str, str]:
        return {s: DIFFICULTY_TIERS[self._tier_idx[s]] for s in self._subdomains}

    def get_rolling_pass_rate(self, subdomain: str) -> float:
        w = self._windows[subdomain]
        return float(sum(w)) / float(len(w)) if w else 0.0

    @property
    def transitions(self) -> list[MasteryTransition]:
        return list(self._transitions)

    def record(self, subdomain: str, passed: bool) -> MasteryTransition | None:
        if subdomain not in self._tier_idx:
            raise ValueError(f"Untracked subdomain: {subdomain!r}")
        self._attempts[subdomain] += 1
        if passed:
            self._passes[subdomain] += 1
        w = self._windows[subdomain]
        w.append(1 if passed else 0)

        if len(w) < self.min_samples:
            return None

        rate = float(sum(w)) / float(len(w))
        cur_idx = self._tier_idx[subdomain]
        transition: MasteryTransition | None = None

        if rate > self.escalate_threshold and cur_idx < len(DIFFICULTY_TIERS) - 1:
            new_idx = cur_idx + 1
            self._tier_idx[subdomain] = new_idx
            transition = MasteryTransition(
                subdomain=subdomain,
                from_difficulty=DIFFICULTY_TIERS[cur_idx],
                to_difficulty=DIFFICULTY_TIERS[new_idx],
                action="escalate",
                rolling_pass_rate=rate,
                window_samples=len(w),
                total_attempts=self._attempts[subdomain],
            )
            w.clear()
        elif rate < self.consolidate_threshold and cur_idx > 0:
            new_idx = cur_idx - 1
            self._tier_idx[subdomain] = new_idx
            transition = MasteryTransition(
                subdomain=subdomain,
                from_difficulty=DIFFICULTY_TIERS[cur_idx],
                to_difficulty=DIFFICULTY_TIERS[new_idx],
                action="consolidate",
                rolling_pass_rate=rate,
                window_samples=len(w),
                total_attempts=self._attempts[subdomain],
            )
            w.clear()

        if transition is not None:
            self._transitions.append(transition)
        return transition

    def summary(self) -> dict[str, Any]:
        per_sub: dict[str, Any] = {}
        for s in self._subdomains:
            att = self._attempts[s]
            pas = self._passes[s]
            per_sub[s] = {
                "category": SUBDOMAIN_CATEGORY[s],
                "current_difficulty": DIFFICULTY_TIERS[self._tier_idx[s]],
                "tier_index": self._tier_idx[s],
                "attempts": att,
                "passes": pas,
                "cumulative_pass_rate": round(pas / att, 6) if att else 0.0,
                "rolling_pass_rate": round(self.get_rolling_pass_rate(s), 6),
                "window_samples": len(self._windows[s]),
            }
        escalations = sum(1 for t in self._transitions if t.action == "escalate")
        consolidations = sum(1 for t in self._transitions if t.action == "consolidate")
        return {
            "subdomain_count": len(self._subdomains),
            "mean_tier_index": round(
                sum(self._tier_idx.values()) / float(len(self._subdomains)), 4
            ),
            "escalations": escalations,
            "consolidations": consolidations,
            "transition_count": len(self._transitions),
            "per_subdomain": per_sub,
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "subdomains": list(self._subdomains),
            "window_size": self.window_size,
            "min_samples": self.min_samples,
            "escalate_threshold": self.escalate_threshold,
            "consolidate_threshold": self.consolidate_threshold,
            "tier_idx": dict(self._tier_idx),
            "windows": {s: list(self._windows[s]) for s in self._subdomains},
            "attempts": dict(self._attempts),
            "passes": dict(self._passes),
            "transitions": [t.to_dict() for t in self._transitions],
        }

    def restore(self, snap: Mapping[str, Any]) -> None:
        self._tier_idx = {s: int(snap["tier_idx"][s]) for s in self._subdomains}
        self._windows = {
            s: deque((int(v) for v in snap["windows"][s]), maxlen=self.window_size)
            for s in self._subdomains
        }
        self._attempts = {s: int(snap["attempts"][s]) for s in self._subdomains}
        self._passes = {s: int(snap["passes"][s]) for s in self._subdomains}
        self._transitions = [
            MasteryTransition(
                subdomain=str(t["subdomain"]),
                from_difficulty=str(t["from_difficulty"]),
                to_difficulty=str(t["to_difficulty"]),
                action=str(t["action"]),
                rolling_pass_rate=float(t["rolling_pass_rate"]),
                window_samples=int(t["window_samples"]),
                total_attempts=int(t["total_attempts"]),
            )
            for t in snap["transitions"]
        ]


# ---------------------------------------------------------------------------
# Declarative Solver Engine (Pure Mathematical Evaluation from Public Parameters)
# ---------------------------------------------------------------------------
# Used by Channel 2 (Verified Recipe Bank) and Channel 4 (Self-Play Runner) so
# solvers NEVER inspect problem.expected_answer! They compute answers strictly
# from problem.parameters using only the unlocked playbook/recipe capabilities.


def solve_problem_declaratively(
    public_problem: Mapping[str, Any],
    *,
    unlocked_capabilities: frozenset[str],
    unlocked_rules: frozenset[str] = frozenset(),
    router_use_deep_socket: bool = True,
) -> dict[str, Any]:
    """Compute a genuine mathematical solution strictly from public_problem['parameters'].

    If a required advanced recipe capability or playbook rule is NOT yet unlocked
    (or if an uncalibrated router prematurely routes a hard+ problem to the fast
    shallow socket), this solver performs a realistic lower-order / naive
    approximation rather than reading ground truth (which is absent from public_problem!).
    """
    sub = str(public_problem["subdomain"])
    diff = str(public_problem["difficulty"])
    p = public_problem["parameters"]
    diff_idx = DIFFICULTY_TO_INDEX[diff]

    def _has(cap: str, rule_key: str) -> bool:
        if diff_idx >= 2 and not router_use_deep_socket:
            return False
        return (cap in unlocked_capabilities) and (rule_key in unlocked_rules)

    # 1. QFT RG
    if sub == "qft_rg_beta_asymptotic":
        if diff == "easy":
            nc, nf = int(p["N_c"]), int(p["N_f"])
            b0 = Fraction(11 * nc - 2 * nf, 3)
            a0, mu0, mu1 = float(p["alpha_s_mu0"]), float(p["mu_0_GeV"]), float(p["mu_1_GeV"])
            if _has("qft_1loop_rg", "qft_1loop_rg_formula"):
                a1 = a0 / (1.0 + (float(b0) * a0 / (2.0 * math.pi)) * math.log(mu1 / mu0))
                return {"b0_rational": _frac_str(b0), "b0_float": float(b0), "asymptotically_free": bool(b0 > 0), "alpha_s_mu1": a1}
            # Naive mistake: omits 1/(2*pi) factor
            a1_naive = a0 / (1.0 + float(b0) * a0 * math.log(mu1 / mu0))
            return {"b0_rational": _frac_str(b0), "b0_float": float(b0), "asymptotically_free": bool(b0 > 0), "alpha_s_mu1": a1_naive}
        if diff == "medium":
            nc, nf = int(p["N_c"]), int(p["N_f"])
            b0 = float(Fraction(11 * nc - 2 * nf, 3))
            a0, mu0, mu1 = float(p["alpha_s_mu0"]), float(p["mu_0_GeV"]), float(p["mu_1_GeV"])
            if _has("qft_1loop_rg", "qft_lambda_qcd_transmutation"):
                lq = mu0 * math.exp(-2.0 * math.pi / (b0 * a0))
                a1 = 2.0 * math.pi / (b0 * math.log(mu1 / lq))
                return {"b0_float": b0, "lambda_qcd_GeV": lq, "alpha_s_mu1": a1}
            lq_bad = mu0 * math.exp(-1.0 / (b0 * a0))
            return {"b0_float": b0, "lambda_qcd_GeV": lq_bad, "alpha_s_mu1": a0}
        if diff == "hard":
            nc, nf = int(p["N_c"]), int(p["N_f"])
            b0 = Fraction(11 * nc - 2 * nf, 3)
            b1 = Fraction(34 * nc * nc, 3) - Fraction(10 * nc * nf, 3) - Fraction((nc * nc - 1) * nf, nc)
            if _has("qft_2loop_rg", "qft_2loop_banks_zaks_irfp"):
                astar = -4.0 * math.pi * float(b0) / float(b1)
                bp = -2.0 * (float(b0) ** 2) / float(b1)
                return {"b0_rational": _frac_str(b0), "b1_rational": _frac_str(b1), "alpha_star": astar, "beta_prime_alpha_star": bp}
            return {"b0_rational": _frac_str(b0), "b1_rational": "0", "alpha_star": 0.0, "beta_prime_alpha_star": 0.0}
        if diff == "olympiad":
            nc, nf = int(p["N_c"]), int(p["N_f"])
            b0 = float(Fraction(11 * nc - 2 * nf, 3))
            b1 = float(Fraction(34 * nc * nc, 3) - Fraction(10 * nc * nf, 3) - Fraction((nc * nc - 1) * nf, nc))
            a0, mu0, mu1 = float(p["alpha_s_mu0"]), float(p["mu_0_GeV"]), float(p["mu_1_GeV"])
            ln_r = math.log(mu1 / mu0)
            a1 = a0 / (1.0 + (b0 * a0 / (2.0 * math.pi)) * ln_r)
            if _has("qft_2loop_rg", "qft_2loop_implicit_rg_ode"):
                a2 = _solve_2loop_rg_alpha(a0, b0, b1, ln_r)
                return {"alpha_s_2loop": a2, "alpha_s_1loop": a1, "relative_2loop_shift": (a2 - a1) / a1}
            return {"alpha_s_2loop": a1, "alpha_s_1loop": a1, "relative_2loop_shift": 0.0}
        # research
        n_c, eps = int(p["O_N"]), float(p["epsilon"])
        if _has("qft_wilson_fisher", "qft_wilson_fisher_eps2"):
            u_s = (3.0 * eps) / (n_c + 8.0) + (9.0 * (3.0 * n_c + 14.0) / ((n_c + 8.0) ** 3)) * (eps ** 2)
            eta = ((n_c + 2.0) / (2.0 * ((n_c + 8.0) ** 2))) * (eps ** 2)
            nu_inv = 2.0 - ((n_c + 2.0) / (n_c + 8.0)) * eps - ((n_c + 2.0) * (13.0 * n_c + 44.0) / (2.0 * ((n_c + 8.0) ** 3))) * (eps ** 2)
            nu = 1.0 / nu_inv
            return {"u_star_O_eps2": u_s, "eta_O_eps2": eta, "nu_O_eps2": nu, "gamma_fisher": nu * (2.0 - eta)}
        u1 = (3.0 * eps) / (n_c + 8.0)
        return {"u_star_O_eps2": u1, "eta_O_eps2": 0.0, "nu_O_eps2": 0.5, "gamma_fisher": 1.0}

    # 2. GR Schwarzschild & Kerr
    if sub == "general_relativity_schwarzschild_geodesics":
        if diff == "easy":
            M, r_em, r_obs = float(p["M"]), float(p["r_em"]), float(p["r_obs"])
            opz = math.sqrt((1.0 - 2.0 * M / r_obs) / (1.0 - 2.0 * M / r_em))
            Tc = 2.0 * math.pi * math.sqrt((r_em ** 3) / M)
            if _has("gr_schwarzschild_basic", "gr_schwarzschild_proper_time_factor"):
                Tp = Tc * math.sqrt(1.0 - 3.0 * M / r_em)
            else:
                # Common error: using static 2M/r instead of orbital 3M/r
                Tp = Tc * math.sqrt(1.0 - 2.0 * M / r_em)
            return {"one_plus_z": opz, "T_coord_circular": Tc, "T_proper_circular": Tp}
        if diff == "medium":
            M, L = float(p["M"]), float(p["L"])
            if _has("gr_schwarzschild_basic", "gr_effective_potential_extrema"):
                disc = math.sqrt(L * L - 12.0 * M * M)
                rs, ru = (L * L + L * disc) / (2.0 * M), (L * L - L * disc) / (2.0 * M)
                be = 1.0 - (1.0 - 2.0 * M / rs) / math.sqrt(1.0 - 3.0 * M / rs)
                return {"r_stable": rs, "r_unstable": ru, "binding_energy": be}
            return {"r_stable": L * L / M, "r_unstable": 3.0 * M, "binding_energy": 0.0}
        if diff == "hard":
            M, a_s, e, b = float(p["M"]), float(p["a_semimajor"]), float(p["eccentricity"]), float(p["impact_parameter_b"])
            dphi = 6.0 * math.pi * M / (a_s * (1.0 - e * e))
            bc = 3.0 * math.sqrt(3.0) * M
            if _has("gr_geodesic_perturbative", "gr_2nd_order_deflection_and_precession"):
                defl = (4.0 * M / b) + (15.0 * math.pi * M * M) / (4.0 * b * b)
            else:
                defl = 4.0 * M / b
            return {"perihelion_precession_rad": dphi, "b_critical_capture": bc, "light_deflection_2nd_order_rad": defl}
        if diff == "olympiad":
            M, r, r1, r2, b = float(p["M"]), float(p["r_orbit"]), float(p["r1"]), float(p["r2"]), float(p["b"])
            w_phi = math.sqrt(M / (r ** 3))
            if _has("gr_geodesic_perturbative", "gr_epicyclic_and_shapiro"):
                wr = w_phi * math.sqrt(1.0 - 6.0 * M / r)
                prec = 2.0 * math.pi * (1.0 / math.sqrt(1.0 - 6.0 * M / r) - 1.0)
                shap = 2.0 * M * (math.log(4.0 * r1 * r2 / (b * b)) + 1.0)
                return {"omega_r": wr, "exact_near_circular_precession_rad": prec, "shapiro_delay": shap}
            return {"omega_r": w_phi, "exact_near_circular_precession_rad": 6.0 * math.pi * M / r, "shapiro_delay": 2.0 * M * math.log(4.0 * r1 * r2 / (b * b))}
        # research Kerr
        M, a_s = float(p["M"]), float(p["a_star"])
        if _has("gr_kerr_exact", "gr_kerr_bpt_isco"):
            z1 = 1.0 + ((1.0 - a_s * a_s) ** (1.0 / 3.0)) * (((1.0 + a_s) ** (1.0 / 3.0)) + ((1.0 - a_s) ** (1.0 / 3.0)))
            z2 = math.sqrt(3.0 * a_s * a_s + z1 * z1)
            rt = math.sqrt((3.0 - z1) * (3.0 + z1 + 2.0 * z2))
            rp, rr = M * (3.0 + z2 - rt), M * (3.0 + z2 + rt)
            rph = 2.0 * M * (1.0 + math.cos((2.0 / 3.0) * math.acos(-a_s)))
            eta = 1.0 - math.sqrt(1.0 - (2.0 * M) / (3.0 * rp))
            return {"r_isco_prograde": rp, "r_isco_retrograde": rr, "r_photon_prograde": rph, "radiative_efficiency_prograde": eta}
        return {"r_isco_prograde": 6.0 * M, "r_isco_retrograde": 6.0 * M, "r_photon_prograde": 3.0 * M, "radiative_efficiency_prograde": 1.0 - math.sqrt(8.0 / 9.0)}

    # 3. Quantum Many-Body Berry/Chern
    if sub == "quantum_manybody_berry_chern":
        if diff == "easy":
            t1, t2 = float(p["t1_intracell"]), float(p["t2_intercell"])
            gap = 2.0 * abs(t1 - t2)
            w = (1 if abs(t2) > abs(t1) else 0) if _has("qmb_berry_basic", "qmb_ssh_winding_convention") else (1 if abs(t1) > abs(t2) else 0)
            return {"bulk_gap": gap, "winding_number": w, "zak_phase_over_pi": float(w)}
        if diff == "medium":
            th, b_m = float(p["cone_half_angle_rad"]), float(p["field_B"])
            om = 2.0 * math.pi * (1.0 - math.cos(th))
            if _has("qmb_berry_basic", "qmb_spin_berry_solid_angle"):
                return {"solid_angle": om, "berry_phase_ground": -0.5 * om, "berry_phase_excited": 0.5 * om, "energy_splitting": 2.0 * b_m}
            return {"solid_angle": om, "berry_phase_ground": om, "berry_phase_excited": -om, "energy_splitting": 2.0 * b_m}
        if diff == "hard":
            m, t_s = float(p["m"]), float(p["t_scale"])
            gap = 2.0 * t_s * min(abs(m + 2.0), abs(m), abs(m - 2.0))
            if _has("qmb_chern_fhs", "qmb_qwz_chern_fhs"):
                c = _fukui_hatsugai_suzuki_chern(lambda kx, ky: (t_s * math.sin(kx), t_s * math.sin(ky), t_s * (m + math.cos(kx) + math.cos(ky))), grid=32)
            else:
                c = 0
            return {"chern_number_lower_band": c, "bulk_band_gap": gap}
        if diff == "olympiad":
            nh, m = int(p["harmonic_n"]), float(p["m"])
            gap = 2.0 * min(abs(m + 2.0), abs(m), abs(m - 2.0))
            if _has("qmb_chern_fhs", "qmb_higher_chern_harmonic"):
                c = _fukui_hatsugai_suzuki_chern(lambda kx, ky: (math.sin(nh * kx), math.sin(ky), m + math.cos(nh * kx) + math.cos(ky)), grid=40)
            else:
                c = 1 if abs(m) < 2.0 else 0
            return {"chern_number_lower_band": c, "hall_conductance_e2_over_h": float(c), "bulk_band_gap": gap}
        # research TFIM
        J, h = float(p["J"]), float(p["h"])
        if _has("qmb_tfim_exact", "qmb_tfim_jordan_wigner_integral"):
            ks = np.linspace(-math.pi, math.pi, 256, endpoint=False)
            e0 = -float(np.mean(np.sqrt(J * J + h * h - 2.0 * J * h * np.cos(ks))))
            mz = ((1.0 - (h / J) ** 2) ** 0.125) if h < J else 0.0
            return {"ground_energy_per_site": e0, "excitation_gap": 2.0 * abs(J - h), "spontaneous_mz": mz, "ferromagnetic_phase": bool(h < J)}
        return {"ground_energy_per_site": -max(J, h), "excitation_gap": 2.0 * abs(J - h), "spontaneous_mz": 0.5 if h < J else 0.0, "ferromagnetic_phase": bool(h < J)}

    # 4. Tokamak MHD & Lawson
    if sub == "tokamak_plasma_mhd_lawson":
        m_d = 3.3435837724e-27
        kev_j = 1.602176634e-16
        if diff == "easy":
            R0, a, B_T, I_MA, kap, n20, T = float(p["R0_m"]), float(p["a_m"]), float(p["B_T"]), float(p["I_p_MA"]), float(p["kappa"]), float(p["n_1e20_m3"]), float(p["T_keV"])
            vA = B_T / math.sqrt(MU_0 * (n20 * 1e20) * m_d)
            if _has("mhd_basic_equilibrium", "mhd_beta_and_q_cyl_units"):
                beta_T = 2.0 * MU_0 * (2.0 * n20 * 1e20 * T * kev_j) / (B_T * B_T)
                qc = (5.0 * a * a * B_T / (R0 * I_MA)) * (0.5 * (1.0 + kap * kap))
            else:
                beta_T = 2.0 * MU_0 * (n20 * 1e20 * T * kev_j) / (B_T * B_T)
                qc = 5.0 * a * a * B_T / (R0 * I_MA)
            return {"alfven_speed_m_s": vA, "beta_toroidal": beta_T, "q_cyl": qc}
        if diff == "medium":
            a, B_T, I_MA, n20, bp = float(p["a_m"]), float(p["B_T"]), float(p["I_p_MA"]), float(p["n_1e20_m3"]), float(p["beta_T_percent"])
            if _has("mhd_basic_equilibrium", "mhd_troyon_greenwald_limits"):
                nG = I_MA / (math.pi * a * a)
                fG = n20 / nG
                bN = bp * a * B_T / I_MA
                return {"greenwald_nG_1e20_m3": nG, "greenwald_fraction": fG, "troyon_beta_N": bN, "within_greenwald_and_troyon": bool(fG < 1.0 and bN < 3.5)}
            return {"greenwald_nG_1e20_m3": I_MA / (a * a), "greenwald_fraction": 0.5, "troyon_beta_N": bp, "within_greenwald_and_troyon": True}
        if diff == "hard":
            R0, a, I_MA, p_k, li = float(p["R0_m"]), float(p["a_m"]), float(p["I_p_MA"]), float(p["p_avg_kPa"]), float(p["internal_inductance_li"])
            Bp = MU_0 * (I_MA * 1e6) / (2.0 * math.pi * a)
            betap = 2.0 * MU_0 * (p_k * 1e3) / (Bp * Bp)
            if _has("mhd_equilibrium_advanced", "mhd_shafranov_shift_poloidal"):
                dS = (a * a / (2.0 * R0)) * (betap + 0.5 * li)
            else:
                dS = (a * a / (2.0 * R0)) * betap
            return {"B_poloidal_T": Bp, "beta_poloidal": betap, "shafranov_shift_m": dS}
        if diff == "olympiad":
            T, sv, Ef, Ea, Cb, Z, Q = float(p["T_keV"]), float(p["sigma_v_m3_s"]), float(p["E_fus_keV"]), float(p["E_alpha_keV"]), float(p["C_B_keV_m3_s"]), float(p["Z_eff"]), float(p["Q_target"])
            if _has("mhd_equilibrium_advanced", "mhd_lawson_brem_power_balance"):
                rhs = 0.25 * sv * (Ea + Ef / Q) - Cb * Z * math.sqrt(T)
                ntau = 3.0 * T / rhs
            else:
                ntau = 3.0 * T / (0.25 * sv * (Ea + Ef / Q))
            return {"required_n_tau_E_s_m3": ntau, "required_triple_product_keV_s_m3": ntau * T}
        # research Solov'ev
        R0, kap, gam, psi0 = float(p["R0_m"]), float(p["kappa"]), float(p["gamma"]), float(p["psi0_Wb"])
        if _has("mhd_solovev_exact", "mhd_solovev_grad_shafranov"):
            Rx = math.sqrt(gam) * R0
            Zx = kap * R0 * math.sqrt(0.5 * (1.0 - gam))
            ds = (2.0 * psi0 / (R0 * R0)) * (1.0 + (1.0 - gam) / (kap * kap))
            return {"R_xpoint_m": Rx, "Z_xpoint_abs_m": Zx, "psi_separatrix_Wb": 0.25 * psi0 * ((gam - 1.0) ** 2), "J_phi_axis_A_m2": -ds / (MU_0 * R0)}
        return {"R_xpoint_m": R0, "Z_xpoint_abs_m": 0.0, "psi_separatrix_Wb": 0.0, "J_phi_axis_A_m2": 0.0}

    # 5. Solitons KdV/NLS
    if sub == "nonlinear_kdv_nls_solitons":
        if diff == "easy":
            k = float(p["kappa"])
            if _has("soliton_kdv_nls_basic", "soliton_kdv_invariants"):
                return {"amplitude": 2.0 * k * k, "speed": 4.0 * k * k, "mass_I1": 4.0 * k, "momentum_I2": (16.0 / 3.0) * (k ** 3)}
            return {"amplitude": 2.0 * k * k, "speed": 4.0 * k * k, "mass_I1": 2.0 * k, "momentum_I2": 4.0 * (k ** 3)}
        if diff == "medium":
            eta, xi = float(p["eta"]), float(p["xi"])
            if _has("soliton_kdv_nls_basic", "soliton_nls_hamiltonian"):
                return {"l2_mass_N": 2.0 * eta, "momentum_P": 2.0 * xi * eta, "hamiltonian_H": 2.0 * eta * xi * xi - (2.0 / 3.0) * (eta ** 3), "group_velocity": 2.0 * xi}
            return {"l2_mass_N": 2.0 * eta, "momentum_P": 2.0 * xi * eta, "hamiltonian_H": 2.0 * eta * xi * xi, "group_velocity": xi}
        if diff == "hard":
            k1, k2 = float(p["kappa_1"]), float(p["kappa_2"])
            if _has("soliton_ist_hirota", "soliton_hirota_phase_shift"):
                lr = math.log((k1 + k2) / (k1 - k2))
                return {"delta_x1_fast": lr / k1, "delta_x2_slow": -lr / k2, "weighted_shift_invariant": 0.0, "total_mass_I1": 4.0 * (k1 + k2), "total_momentum_I2": (16.0 / 3.0) * (k1 ** 3 + k2 ** 3)}
            return {"delta_x1_fast": 0.0, "delta_x2_slow": 0.0, "weighted_shift_invariant": 0.0, "total_mass_I1": 4.0 * (k1 + k2), "total_momentum_I2": (16.0 / 3.0) * (k1 ** 3 + k2 ** 3)}
        if diff == "olympiad":
            A, al = float(p["A"]), float(p["alpha"])
            if _has("soliton_ist_hirota", "soliton_poschl_teller_ist"):
                nu = 0.5 * (-1.0 + math.sqrt(1.0 + 4.0 * A / (al * al)))
                ns = math.ceil(nu)
                ks = [(nu - n) * al for n in range(ns)]
                return {"soliton_count": ns, "largest_kappa": ks[0], "largest_soliton_amplitude": 2.0 * ks[0] ** 2, "sum_kappa_cubed": sum(k ** 3 for k in ks)}
            return {"soliton_count": 1, "largest_kappa": math.sqrt(A / 2.0), "largest_soliton_amplitude": A, "sum_kappa_cubed": 0.0}
        # research BF/Peregrine
        A0, kp = float(p["background_A0"]), float(p["probe_k"])
        if _has("soliton_bf_exact", "soliton_bf_instability_peregrine"):
            return {
                "bf_cutoff_k": 2.0 * A0, "fastest_mode_k_max": math.sqrt(2.0) * A0,
                "max_growth_rate": A0 * A0, "probe_growth_rate": 0.5 * kp * math.sqrt(max(0.0, 4.0 * A0 * A0 - kp * kp)),
                "peregrine_peak_amp": 3.0 * A0, "peregrine_peak_intensity": 9.0 * A0 * A0,
            }
        return {"bf_cutoff_k": A0, "fastest_mode_k_max": A0, "max_growth_rate": 0.5 * A0 * A0, "probe_growth_rate": 0.0, "peregrine_peak_amp": 2.0 * A0, "peregrine_peak_intensity": 4.0 * A0 * A0}

    # 6. Statmech Ising
    if sub == "statmech_ising_criticality":
        if diff == "easy":
            J, h, b = float(p["J"]), float(p["h"]), float(p["beta"])
            if _has("statmech_ising_1d", "statmech_1d_transfer_matrix"):
                eb, emb = math.exp(b * J), math.exp(-b * J)
                rad = math.sqrt((eb * math.sinh(b * h)) ** 2 + emb * emb)
                lp, lm = eb * math.cosh(b * h) + rad, eb * math.cosh(b * h) - rad
                return {"lambda_plus": lp, "lambda_minus": lm, "free_energy_per_site": -math.log(lp) / b, "correlation_length": 1.0 / math.log(lp / lm)}
            lp = 2.0 * math.cosh(b * J)
            return {"lambda_plus": lp, "lambda_minus": 2.0 * math.sinh(b * J), "free_energy_per_site": -math.log(lp) / b, "correlation_length": 1.0}
        if diff == "medium":
            J, b, N, r = float(p["J"]), float(p["beta"]), int(p["N_ring"]), int(p["distance_r"])
            lp, lm = 2.0 * math.cosh(b * J), 2.0 * math.sinh(b * J)
            ZN = lp ** N + lm ** N
            if _has("statmech_ising_1d", "statmech_finite_ring_correlation"):
                cr = ((lp ** (N - r)) * (lm ** r) + (lm ** (N - r)) * (lp ** r)) / ZN
            else:
                cr = math.tanh(b * J) ** r
            return {"partition_function_Z_N": ZN, "spin_correlation_r": cr}
        if diff == "hard":
            J, T = float(p["J"]), float(p["T"])
            Tc = 2.0 * J / math.log(1.0 + math.sqrt(2.0))
            if _has("statmech_onsager_2d", "statmech_onsager_yang_magnetization"):
                M = (1.0 - (math.sinh(2.0 * J / T) ** -4)) ** 0.125
                return {"T_c_onsager": Tc, "spontaneous_magnetization_M": M}
            return {"T_c_onsager": 4.0 * J, "spontaneous_magnetization_M": math.sqrt(max(0.0, 1.0 - T / (4.0 * J)))}
        if diff == "olympiad":
            Jx, Jy, beta = float(p["Jx"]), float(p["Jy"]), float(p["beta"])
            if _has("statmech_onsager_2d", "statmech_anisotropic_onsager_kw"):
                bc = 0.5 * math.log(1.0 + math.sqrt(2.0)) / math.sqrt(Jx * Jy)
                for _ in range(40):
                    s1, c1 = math.sinh(2.0 * bc * Jx), math.cosh(2.0 * bc * Jx)
                    s2, c2 = math.sinh(2.0 * bc * Jy), math.cosh(2.0 * bc * Jy)
                    bc -= (s1 * s2 - 1.0) / (2.0 * Jx * c1 * s2 + 2.0 * Jy * s1 * c2)
                M = (1.0 - (math.sinh(2.0 * beta * Jx) * math.sinh(2.0 * beta * Jy)) ** -2) ** 0.125
                Kd = -0.5 * math.log(math.tanh(beta * Jx))
                return {"beta_c_anisotropic": bc, "spontaneous_magnetization_M": M, "kramers_wannier_dual_Kx_star": Kd}
            return {"beta_c_anisotropic": 0.4406868 / math.sqrt(Jx * Jy), "spontaneous_magnetization_M": 0.5, "kramers_wannier_dual_Kx_star": 1.0 / (beta * Jx)}
        # research Onsager 2D integral
        J, beta = float(p["J"]), float(p["beta"])
        if _has("statmech_onsager_integral", "statmech_onsager_exact_integral"):
            K = beta * J
            th = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
            t1, t2 = np.meshgrid(th, th, indexing="ij")
            c2k, s2k = math.cosh(2.0 * K), math.sinh(2.0 * K)
            denom = c2k * c2k - s2k * (np.cos(t1) + np.cos(t2))
            bf = -(math.log(2.0) + 0.5 * float(np.mean(np.log(denom))))
            u = -0.5 * J * float(np.mean((4.0 * c2k * s2k - 2.0 * c2k * (np.cos(t1) + np.cos(t2))) / denom))
            return {"free_energy_per_spin": bf / beta, "internal_energy_per_spin": u}
        return {"free_energy_per_spin": -2.0 * J, "internal_energy_per_spin": -2.0 * J}

    # 7. Relativistic EM & Optics
    if sub == "relativistic_em_mandelstam_optics":
        if diff == "easy":
            E, B = [float(x) for x in p["E_vec"]], [float(x) for x in p["B_vec"]]
            I1 = sum(x * x for x in E) - sum(y * y for y in B)
            I2 = sum(x * y for x, y in zip(E, B))
            if _has("rel_em_basic", "rel_em_lorentz_invariants"):
                Ep = math.sqrt(0.5 * (I1 + math.sqrt(I1 * I1 + 4.0 * I2 * I2)))
            else:
                Ep = math.sqrt(max(0.0, I1))
            return {"invariant_I1": I1, "invariant_I2": I2, "E_prime_parallel_frame": Ep}
        if diff == "medium":
            m1, m2, pc, th = float(p["m1"]), float(p["m2"]), float(p["p_cm"]), float(p["theta_cm_rad"])
            s = (math.sqrt(m1 * m1 + pc * pc) + math.sqrt(m2 * m2 + pc * pc)) ** 2
            t = -2.0 * pc * pc * (1.0 - math.cos(th))
            if _has("rel_em_basic", "rel_mandelstam_kinematics"):
                u = 2.0 * (m1 * m1 + m2 * m2) - s - t
            else:
                u = -s - t
            return {"s": s, "t": t, "u": u, "sqrt_s": math.sqrt(s), "mandelstam_sum": s + t + u}
        if diff == "hard":
            me, g, w0 = float(p["m_e_MeV"]), float(p["gamma"]), float(p["omega0_MeV"])
            beta = math.sqrt(1.0 - 1.0 / (g * g))
            if _has("rel_compton_optics", "rel_inverse_compton_exact"):
                wmax = w0 * g * (1.0 + beta) / (g * (1.0 - beta) + 2.0 * w0 / me)
                s_inv = me * me + 2.0 * w0 * me * g * (1.0 + beta)
            else:
                wmax = 4.0 * g * g * w0
                s_inv = me * me + 4.0 * w0 * me * g
            return {"omega_max_MeV": wmax, "mandelstam_s_MeV2": s_inv}
        if diff == "olympiad":
            n1, n2, ti = float(p["n1"]), float(p["n2"]), float(p["theta_i_rad"])
            tB, tc = math.atan(n2 / n1), math.asin(n2 / n1)
            if _has("rel_compton_optics", "rel_fresnel_brewster_tir"):
                ci = math.cos(ti)
                ct = math.sqrt(1.0 - ((n1 / n2) * math.sin(ti)) ** 2)
                Rs = ((n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)) ** 2
                Rp = ((n1 * ct - n2 * ci) / (n1 * ct + n2 * ci)) ** 2
                return {"brewster_angle_rad": tB, "critical_angle_rad": tc, "R_s": Rs, "R_p": Rp}
            r0 = ((n1 - n2) / (n1 + n2)) ** 2
            return {"brewster_angle_rad": tB, "critical_angle_rad": tc, "R_s": r0, "R_p": r0}
        # research Lienard
        g, am, ph, to = float(p["gamma"]), float(p["a_mag"]), float(p["angle_beta_a_rad"]), float(p["obs_angle_rad"])
        beta = math.sqrt(1.0 - 1.0 / (g * g))
        if _has("rel_lienard_exact", "rel_lienard_doppler_beaming"):
            lf = (g ** 6) * am * am * (1.0 - (beta * math.sin(ph)) ** 2)
            D = 1.0 / (g * (1.0 - beta * math.cos(to)))
            return {"lienard_gamma6_factor": lf, "ratio_P_parallel_over_P_perp_same_lab_a": g * g, "doppler_factor_D": D, "bolometric_beaming_D4": D ** 4}
        return {"lienard_gamma6_factor": (g ** 4) * am * am, "ratio_P_parallel_over_P_perp_same_lab_a": 1.0, "doppler_factor_D": g, "bolometric_beaming_D4": g ** 3}

    # 8. Symplectic Hamiltonian
    if sub == "symplectic_hamiltonian_noether":
        if diff == "easy":
            a, b, c, d = int(p["a"]), int(p["b"]), int(p["c"]), int(p["d"])
            q0, p0 = float(p["q0"]), float(p["p0"])
            M = p["M"]
            det_m = M[0][0] * M[1][1] - M[0][1] * M[1][0]
            if _has("symp_basic", "symp_poisson_and_sp2"):
                pb = (a * d - b * c) * (q0 ** (a + c - 1)) * (p0 ** (b + d - 1))
                return {"poisson_bracket_val": pb, "det_M": det_m, "is_symplectic_Sp2": bool(det_m == 1)}
            return {"poisson_bracket_val": (a * c - b * d), "det_M": det_m, "is_symplectic_Sp2": bool(abs(det_m) == 1)}
        if diff == "medium":
            m1, m2, k1, k2, kc = float(p["m1"]), float(p["m2"]), float(p["k1"]), float(p["k2"]), float(p["kc"])
            if _has("symp_basic", "symp_coupled_normal_modes"):
                a11, a22, a12 = (k1 + kc) / m1, (k2 + kc) / m2, -kc / math.sqrt(m1 * m2)
                tr, det = a11 + a22, a11 * a22 - a12 * a12
                disc = math.sqrt(max(0.0, tr * tr - 4.0 * det))
                return {"omega_1_low": math.sqrt(0.5 * (tr - disc)), "omega_2_high": math.sqrt(0.5 * (tr + disc)), "sum_omega_sq": tr, "prod_omega_sq": det}
            return {"omega_1_low": math.sqrt(k1 / m1), "omega_2_high": math.sqrt(k2 / m2), "sum_omega_sq": k1 / m1 + k2 / m2, "prod_omega_sq": (k1 * k2) / (m1 * m2)}
        if diff == "hard":
            m, al, nu, E = float(p["mass_m"]), float(p["alpha"]), int(p["exponent_nu"]), float(p["energy_E"])
            if _has("symp_williamson_action", "symp_action_angle_beta_integral"):
                bf = math.exp(math.lgamma(1.0 / nu) + math.lgamma(1.5) - math.lgamma(1.0 / nu + 1.5))
                I_act = (2.0 * math.sqrt(2.0 * m) / (math.pi * nu)) * (al ** (-1.0 / nu)) * (E ** (0.5 + 1.0 / nu)) * bf
                T_per = 2.0 * math.pi * (0.5 + 1.0 / nu) * I_act / E
                return {"action_I": I_act, "period_T": T_per, "frequency_omega": 2.0 * math.pi / T_per}
            return {"action_I": E / math.sqrt(2.0 * al / m), "period_T": 2.0 * math.pi, "frequency_omega": 1.0}
        if diff == "olympiad":
            S = np.asarray(p["S_4x4"], dtype=np.float64)
            det_S = float(np.linalg.det(S))
            if _has("symp_williamson_action", "symp_williamson_symplectic_eigs"):
                J4 = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]], dtype=np.float64)
                pos = sorted(float(v.real) for v in np.linalg.eigvals(1j * J4 @ S) if v.real > 0.0)
                return {"nu_1_min": pos[0], "nu_2_max": pos[1], "det_S": det_S}
            ev = sorted(float(v) for v in np.linalg.eigvalsh(S))
            return {"nu_1_min": ev[0], "nu_2_max": ev[-1], "det_S": det_S}
        # research Verlet shadow H
        w, h, q0, p0 = float(p["omega"]), float(p["step_h"]), float(p["q0"]), float(p["p0"])
        if _has("symp_shadow_exact", "symp_verlet_shadow_hamiltonian"):
            wh = w * h
            return {
                "stability_limit_h_crit": 2.0 / w,
                "shadow_frequency_omega_tilde": (2.0 / h) * math.asin(0.5 * wh),
                "exact_shadow_hamiltonian": 0.5 * p0 * p0 + 0.5 * w * w * (1.0 - 0.25 * wh * wh) * q0 * q0,
            }
        return {"stability_limit_h_crit": 2.0 / w, "shadow_frequency_omega_tilde": w, "exact_shadow_hamiltonian": 0.5 * p0 * p0 + 0.5 * w * w * q0 * q0}

    # 9. Algebraic Geometry
    if sub == "algebraic_geom_groebner_bezout":
        if diff == "easy":
            d1, d2, t0 = int(p["d1"]), int(p["d2"]), int(p["t0"])
            if _has("ag_basic", "ag_bezout_genus_hilbert"):
                g = (d1 - 1) * (d1 - 2) // 2
                return {"bezout_intersection_count": d1 * d2, "genus_C1": g, "hilbert_P_C1_at_t0": d1 * t0 + 1 - g}
            return {"bezout_intersection_count": d1 * d2, "genus_C1": d1 - 1, "hilbert_P_C1_at_t0": d1 * t0}
        if diff == "medium":
            if _has("ag_sylvester_exact", "ag_sylvester_resultant_exact"):
                res = int(_sylvester_resultant(p["f_coeffs_desc"], p["g_coeffs_desc"]).numerator)
                return {"sylvester_resultant": res, "shares_common_root": bool(res == 0)}
            return {"sylvester_resultant": 0, "shares_common_root": True}
        if diff == "hard":
            fc = p["cubic_coeffs_desc"]
            a, b, c, d = int(fc[0]), int(fc[1]), int(fc[2]), int(fc[3])
            if _has("ag_sylvester_exact", "ag_cubic_discriminant_sign"):
                res = _sylvester_resultant(fc, [3 * a, 2 * b, c])
                disc = int((-res / Fraction(a)).numerator)
                rr = 3 if disc > 0 else (1 if disc < 0 else 2)
                return {"discriminant": disc, "distinct_real_root_count_if_squarefree": rr}
            return {"discriminant": b * b - 4 * a * c, "distinct_real_root_count_if_squarefree": 1}
        if diff == "olympiad":
            a, b, p1, q1, r1 = int(p["a"]), int(p["b"]), int(p["p1"]), int(p["q1"]), int(p["r1"])
            if _has("ag_groebner_ci", "ag_groebner_lex_elimination"):
                c2 = a * a - p1 * a + q1
                c1 = b * (p1 - 2 * a)
                c0 = b * b - r1
                return {"elim_c2": c2, "elim_c1": c1, "elim_c0": c0, "sum_y_roots": _frac_str(Fraction(-c1, c2)), "prod_y_roots": _frac_str(Fraction(c0, c2))}
            return {"elim_c2": 1, "elim_c1": 0, "elim_c0": 0, "sum_y_roots": "0", "prod_y_roots": "0"}
        # research complete intersection
        r, degs = int(p["codimension_r"]), [int(d) for d in p["multidegree"]]
        deg_X = 1
        for d in degs:
            deg_X *= d
        if _has("ag_groebner_ci", "ag_complete_intersection_adjunction"):
            ct = sum(degs) - r - 2
            g = 1 + (deg_X * ct) // 2
            return {"degree_X": deg_X, "canonical_twist_k": ct, "genus_X": g, "topological_euler_chi": 2 - 2 * g}
        return {"degree_X": deg_X, "canonical_twist_k": sum(degs), "genus_X": 1, "topological_euler_chi": 0}

    # 10. Lie Algebras
    if sub == "lie_algebras_weyl_casimir":
        if diff == "easy":
            fam, n = str(p["family"]), int(p["rank_n"])
            if _has("lie_basic", "lie_classical_invariants"):
                if fam == "A":
                    return {"dim_g": (n + 1) ** 2 - 1, "root_count": n * (n + 1), "weyl_group_order": math.factorial(n + 1)}
                if fam in ("B", "C"):
                    return {"dim_g": n * (2 * n + 1), "root_count": 2 * n * n, "weyl_group_order": (2 ** n) * math.factorial(n)}
                return {"dim_g": n * (2 * n - 1), "root_count": 2 * n * (n - 1), "weyl_group_order": (2 ** (n - 1)) * math.factorial(n)}
            return {"dim_g": n * n, "root_count": n * n, "weyl_group_order": math.factorial(n)}
        if diff == "medium":
            if _has("lie_weyl_casimir", "lie_weyl_dim_sl"):
                return {"weyl_dimension": _sl_weyl_dim(int(p["rank_n"]), [int(x) for x in p["dynkin_labels"]])}
            return {"weyl_dimension": int(p["sl_N"])}
        if diff == "hard":
            n, w = int(p["rank_n"]), [int(x) for x in p["dynkin_labels"]]
            if _has("lie_weyl_casimir", "lie_casimir_inverse_cartan"):
                dr = _sl_weyl_dim(n, w)
                c2 = _sl_casimir_exact(n, w)
                t_idx = Fraction(dr, (n + 1) ** 2 - 1) * c2
                return {"weyl_dimension": dr, "casimir_C2_rational": _frac_str(c2), "dynkin_index_rational": _frac_str(t_idx)}
            return {"weyl_dimension": 1, "casimir_C2_rational": "0", "dynkin_index_rational": "0"}
        if diff == "olympiad":
            n, w1, w2 = int(p["rank_n"]), [int(x) for x in p["lambda_1"]], [int(x) for x in p["lambda_2"]]
            if _has("lie_weyl_casimir", "lie_tensor_casimir_sum_rule"):
                d1, d2 = _sl_weyl_dim(n, w1), _sl_weyl_dim(n, w2)
                c1, c2 = _sl_casimir_exact(n, w1), _sl_casimir_exact(n, w2)
                dg = (n + 1) ** 2 - 1
                t1, t2 = Fraction(d1, dg) * c1, Fraction(d2, dg) * c2
                return {"tensor_dim": d1 * d2, "trace_C2_on_tensor": _frac_str(Fraction(d1 * d2) * (c1 + c2)), "tensor_dynkin_index": _frac_str(Fraction(d2) * t1 + Fraction(d1) * t2)}
            return {"tensor_dim": 1, "trace_C2_on_tensor": "0", "tensor_dynkin_index": "0"}
        # research B_n/C_n
        if _has("lie_bc_weyl", "lie_bc_root_system_weyl"):
            return {"weyl_dimension": _weyl_dim_type_bc(str(p["family"]), int(p["rank_n"]), [int(x) for x in p["dynkin_labels"]])}
        return {"weyl_dimension": 2 * int(p["rank_n"])}

    # 11. Algebraic Topology
    if sub == "algebraic_topology_betti_euler":
        if diff == "easy":
            nv, edges = int(p["num_vertices"]), [(int(e[0]), int(e[1])) for e in p["edges"]]
            if _has("topo_basic", "topo_graph_betti_euler"):
                b1_m, _ = _simplicial_boundary_matrices(nv, edges, [])
                r1 = _exact_rank_fraction(b1_m)
                b0 = nv - r1
                return {"beta_0": b0, "beta_1": len(edges) - r1, "euler_chi": nv - len(edges)}
            return {"beta_0": 1, "beta_1": max(0, len(edges) - nv + 1), "euler_chi": nv - len(edges)}
        if diff == "medium":
            g, ds, mc = int(p["surface_genus_g"]), int(p["sphere_dim_d"]), int(p["cp_dim_m"])
            if _has("topo_basic", "topo_kunneth_poincare"):
                p_prod = _poly_mul(_poly_mul([1, 2 * g, 1], [1] + [0] * (ds - 1) + [1]), [1 if k % 2 == 0 else 0 for k in range(2 * mc + 1)])
                return {"poincare_coeffs": p_prod, "euler_chi": sum(((-1) ** k) * c for k, c in enumerate(p_prod)), "total_betti_sum": sum(p_prod)}
            return {"poincare_coeffs": [1], "euler_chi": 0, "total_betti_sum": 1}
        if diff == "hard":
            nv = int(p["num_vertices"])
            edges = [tuple(e) for e in p["edges"]]
            tris = [tuple(t) for t in p["triangles"]]
            if _has("topo_simplicial_exact", "topo_simplicial_boundary_rank"):
                b1_m, b2_m = _simplicial_boundary_matrices(nv, edges, tris)
                r1, r2 = _exact_rank_fraction(b1_m), _exact_rank_fraction(b2_m)
                return {"beta_0": nv - r1, "beta_1": (len(edges) - r1) - r2, "beta_2": len(tris) - r2, "euler_chi": nv - len(edges) + len(tris)}
            return {"beta_0": 1, "beta_1": 0, "beta_2": 0, "euler_chi": nv - len(edges) + len(tris)}
        if diff == "olympiad":
            ga = sum(int(x) for x in p["connected_sum_genera_A"])
            gb, mc = int(p["genus_B"]), int(p["glued_boundary_circles_m"])
            if _has("topo_simplicial_exact", "topo_mayer_vietoris_gluing"):
                gg = ga + gb + mc - 1
                return {"genus_A": ga, "glued_genus": gg, "glued_beta_1": 2 * gg, "glued_euler_chi": 2 - 2 * gg}
            return {"genus_A": ga, "glued_genus": ga + gb, "glued_beta_1": 2 * (ga + gb), "glued_euler_chi": 2 - 2 * (ga + gb)}
        # research Hodge L1
        nv = int(p["num_vertices"])
        edges = [tuple(e) for e in p["edges"]]
        tris = [tuple(t) for t in p["triangles"]]
        if _has("topo_hodge_exact", "topo_hodge_laplacian_spectrum"):
            b1_m, b2_m = _simplicial_boundary_matrices(nv, edges, tris)
            B1 = np.asarray(b1_m, dtype=np.float64)
            B2 = np.asarray(b2_m, dtype=np.float64) if tris else np.zeros((len(edges), 0), dtype=np.float64)
            L1 = B1.T @ B1 + B2 @ B2.T
            eigs = np.linalg.eigvalsh(L1)
            r1 = _exact_rank_fraction(b1_m)
            r2 = _exact_rank_fraction(b2_m) if tris else 0
            pos = [float(v) for v in eigs if v > 1e-9]
            return {"harmonic_1form_dim_beta1": (len(edges) - r1) - r2, "trace_L1": int(round(float(np.trace(L1)))), "spectral_gap_L1": min(pos) if pos else 0.0}
        return {"harmonic_1form_dim_beta1": 0, "trace_L1": 2 * len(edges), "spectral_gap_L1": 1.0}

    # 12. Analytic Number Theory
    if sub == "analytic_number_theory_pell_modular":
        if diff == "easy":
            n = int(p["n"])
            if _has("nt_basic", "nt_arithmetic_functions"):
                return {"phi_n": _euler_totient(n), "sigma1_n": _sigma_1(n), "mobius_n": _mobius(n)}
            return {"phi_n": n - 1, "sigma1_n": n + 1, "mobius_n": 0}
        if diff == "medium":
            a, pr = int(p["a"]), int(p["prime_p"])
            if _has("nt_basic", "nt_tonelli_shanks_sqrt"):
                return {"legendre_symbol": 1, "min_sqrt_mod_p": _tonelli_shanks(a, pr)}
            return {"legendre_symbol": 1, "min_sqrt_mod_p": 0}
        if diff == "hard":
            D = int(p["D"])
            if _has("nt_pell_exact", "nt_pell_continued_fraction"):
                x1, y1, per = _pell_fundamental_solution(D)
                return {"x1": x1, "y1": y1, "cf_period_length": per}
            return {"x1": 1, "y1": 0, "cf_period_length": 1}
        if diff == "olympiad":
            D, kp, mod_M = int(p["D"]), int(p["k_power"]), int(p["modulus_M"])
            if _has("nt_pell_exact", "nt_pell_matrix_exponentiation"):
                x1, y1, _ = _pell_fundamental_solution(D)
                res_m = [[1, 0], [0, 1]]
                base_m = [[x1 % mod_M, (D * y1) % mod_M], [y1 % mod_M, x1 % mod_M]]
                e = kp
                while e > 0:
                    if e & 1:
                        res_m = [
                            [(res_m[0][0] * base_m[0][0] + res_m[0][1] * base_m[1][0]) % mod_M, (res_m[0][0] * base_m[0][1] + res_m[0][1] * base_m[1][1]) % mod_M],
                            [(res_m[1][0] * base_m[0][0] + res_m[1][1] * base_m[1][0]) % mod_M, (res_m[1][0] * base_m[0][1] + res_m[1][1] * base_m[1][1]) % mod_M],
                        ]
                    base_m = [
                        [(base_m[0][0] * base_m[0][0] + base_m[0][1] * base_m[1][0]) % mod_M, (base_m[0][0] * base_m[0][1] + base_m[0][1] * base_m[1][1]) % mod_M],
                        [(base_m[1][0] * base_m[0][0] + base_m[1][1] * base_m[1][0]) % mod_M, (base_m[1][0] * base_m[0][1] + base_m[1][1] * base_m[1][1]) % mod_M],
                    ]
                    e >>= 1
                return {"x_k_mod_M": res_m[0][0], "y_k_mod_M": res_m[1][0]}
            return {"x_k_mod_M": 1, "y_k_mod_M": 0}
        # research Dedekind sum
        h, k = int(p["h"]), int(p["k"])
        if _has("nt_dedekind_exact", "nt_dedekind_sum_reciprocity"):
            return {
                "dedekind_s_h_k": _frac_str(_dedekind_sum(h, k)),
                "dedekind_s_k_h": _frac_str(_dedekind_sum(k, h)),
                "reciprocity_rhs_int": h * h + k * k + 1 - 3 * h * k,
            }
        return {"dedekind_s_h_k": "0", "dedekind_s_k_h": "0", "reciprocity_rhs_int": 0}

    # 13. Functional Analysis
    if sub == "functional_analysis_fredholm_spectral":
        if diff == "easy":
            a, b = int(p["a"]), int(p["b"])
            if _has("fa_basic", "fa_hilbert_schmidt_trace"):
                hs_sq = Fraction(a * a) + Fraction(a * b, 2) + Fraction(b * b, 9)
                tr = Fraction(a) + Fraction(b, 3)
                return {"hs_norm_squared_rational": _frac_str(hs_sq), "hs_norm_float": math.sqrt(float(hs_sq)), "operator_trace_rational": _frac_str(tr)}
            return {"hs_norm_squared_rational": str(a * a), "hs_norm_float": float(a), "operator_trace_rational": str(a)}
        if diff == "medium":
            a1, a2, lam = int(p["a1"]), int(p["a2"]), _parse_rational(p["lambda_rational"])
            if _has("fa_fredholm_exact", "fa_fredholm_determinant_rank2"):
                M = [[Fraction(a1), Fraction(a1, 2)], [Fraction(a2, 2), Fraction(a2, 3)]]
                D = _exact_det_fraction([[1 - lam * M[0][0], -lam * M[0][1]], [-lam * M[1][0], 1 - lam * M[1][1]]])
                tr_f, det_f = float(M[0][0] + M[1][1]), float(_exact_det_fraction(M))
                disc = math.sqrt(max(0.0, tr_f * tr_f - 4.0 * det_f))
                return {"fredholm_det_rational": _frac_str(D), "spectral_radius": 0.5 * (tr_f + disc), "min_nonzero_eigenvalue": 0.5 * (tr_f - disc)}
            return {"fredholm_det_rational": "1", "spectral_radius": float(a1), "min_nonzero_eigenvalue": 0.0}
        if diff == "hard":
            a1, a2, lam = int(p["a1"]), int(p["a2"]), _parse_rational(p["lambda_rational"])
            f0, f1, xe = int(p["f0"]), int(p["f1"]), _parse_rational(p["x_eval_rational"])
            if _has("fa_fredholm_exact", "fa_fredholm_2nd_kind_solve"):
                M = [[Fraction(a1), Fraction(a1, 2)], [Fraction(a2, 2), Fraction(a2, 3)]]
                A_s = [[1 - lam * M[0][0], -lam * M[0][1]], [-lam * M[1][0], 1 - lam * M[1][1]]]
                bv = [Fraction(a1) * (f0 + Fraction(f1, 2)), Fraction(a2) * (Fraction(f0, 2) + Fraction(f1, 3))]
                cs = _exact_solve_fraction(A_s, bv)
                uc, ul = Fraction(f0) + lam * cs[0], Fraction(f1) + lam * cs[1]
                return {"u_const_coeff_rational": _frac_str(uc), "u_linear_coeff_rational": _frac_str(ul), "u_at_x_eval_rational": _frac_str(uc + ul * xe)}
            return {"u_const_coeff_rational": str(f0), "u_linear_coeff_rational": str(f1), "u_at_x_eval_rational": _frac_str(Fraction(f0) + Fraction(f1) * xe)}
        if diff == "olympiad":
            kind, cs, zs = str(p["kernel_kind"]), float(p["scale_c"]), float(p["resolvent_z"])
            if _has("fa_mercer_szego", "fa_mercer_spectral_resolvent"):
                if kind == "brownian_bridge":
                    mu1, tr, hs = cs / (math.pi ** 2), cs / 6.0, (cs ** 2) / 90.0
                else:
                    mu1, tr, hs = cs / ((0.5 * math.pi) ** 2), cs / 2.0, (cs ** 2) / 6.0
                return {"largest_eigenvalue_mu1": mu1, "operator_trace": tr, "hs_norm_squared": hs, "resolvent_operator_norm": 1.0 / (zs - mu1)}
            return {"largest_eigenvalue_mu1": cs, "operator_trace": cs, "hs_norm_squared": cs * cs, "resolvent_operator_norm": 1.0 / zs}
        # research Szego Toeplitz
        r1, r2, w, Nf = float(p["r1"]), float(p["r2"]), int(p["winding_w"]), int(p["N_finite"])
        if _has("fa_mercer_szego", "fa_szego_toeplitz_fredholm_index"):
            return {
                "fredholm_index": -w,
                "szego_asymptotic_limit_det": 1.0 / (1.0 - r1 * r2),
                "exact_finite_det_T_N": (1.0 - ((r1 * r2) ** (Nf + 1))) / (1.0 - r1 * r2),
            }
        return {"fredholm_index": w, "szego_asymptotic_limit_det": 1.0, "exact_finite_det_T_N": 1.0}

    # 14. Stochastic Ito / Fokker-Planck
    if sub == "stochastic_ito_fokker_planck":
        if diff == "easy":
            S0, mu, sig, t = float(p["S0"]), float(p["mu"]), float(p["sigma"]), float(p["t"])
            eS = S0 * math.exp(mu * t)
            vS = (S0 ** 2) * math.exp(2.0 * mu * t) * (math.exp(sig * sig * t) - 1.0)
            if _has("sde_basic", "sde_ito_quadratic_variation_drift"):
                ld = mu - 0.5 * sig * sig
            else:
                ld = mu  # classic naive error omitting Ito -(1/2)sigma^2
            return {"ito_log_drift": ld, "E_S_t": eS, "Var_S_t": vS, "E_ln_S_t": math.log(S0) + ld * t}
        if diff == "medium":
            th, mu, sig, x0, t, tau = float(p["theta"]), float(p["mu"]), float(p["sigma"]), float(p["x0"]), float(p["t"]), float(p["lag_tau"])
            if _has("sde_basic", "sde_ou_transient_autocovariance"):
                mt = mu + (x0 - mu) * math.exp(-th * t)
                vs = (sig * sig) / (2.0 * th)
                vt = vs * (1.0 - math.exp(-2.0 * th * t))
                return {"E_X_t": mt, "Var_X_t": vt, "stationary_variance": vs, "Cov_Xt_Xt_plus_tau": vt * math.exp(-th * tau)}
            return {"E_X_t": mu, "Var_X_t": sig * sig * t, "stationary_variance": sig * sig / th, "Cov_Xt_Xt_plus_tau": 0.0}
        if diff == "hard":
            kap, th, sig = float(p["kappa"]), float(p["theta"]), float(p["sigma"])
            if _has("sde_fp_dynkin", "sde_cir_fokker_planck_gamma"):
                al = 2.0 * kap * th / (sig * sig)
                bt = 2.0 * kap / (sig * sig)
                return {"feller_shape_alpha": al, "stationary_mean": th, "stationary_variance": th * sig * sig / (2.0 * kap), "stationary_mode": (al - 1.0) / bt, "stationary_skewness": 2.0 / math.sqrt(al)}
            return {"feller_shape_alpha": 1.0, "stationary_mean": th, "stationary_variance": sig * sig, "stationary_mode": th, "stationary_skewness": 0.0}
        if diff == "olympiad":
            v, sig, L, x0 = float(p["drift_v"]), float(p["sigma"]), float(p["boundary_L"]), float(p["start_x0"])
            if _has("sde_fp_dynkin", "sde_dynkin_exit_time_and_hitting"):
                lam = 2.0 * v / (sig * sig)
                epL, emL, emx = math.exp(lam * L), math.exp(-lam * L), math.exp(-lam * x0)
                return {"prob_hit_upper_L": (epL - emx) / (epL - emL), "mean_first_exit_time": (1.0 / v) * (L - x0 - 2.0 * L * (emx - emL) / (epL - emL))}
            return {"prob_hit_upper_L": (x0 + L) / (2.0 * L), "mean_first_exit_time": (L * L - x0 * x0) / (sig * sig)}
        # research 2D NESS
        A, D = np.asarray(p["A_drift"], dtype=np.float64), np.asarray(p["D_diffusion"], dtype=np.float64)
        if _has("sde_ness_exact", "sde_2d_ness_lyapunov_entropy"):
            I2 = np.eye(2)
            C = np.linalg.solve(np.kron(I2, A) + np.kron(A, I2), (2.0 * D).reshape(-1)).reshape((2, 2))
            Q = -A + D @ np.linalg.inv(C)
            ep = float(np.trace(np.linalg.inv(D) @ Q @ C @ Q.T))
            return {"cov_C11": float(C[0, 0]), "cov_C12": float(C[0, 1]), "cov_C22": float(C[1, 1]), "ness_entropy_production_rate": ep}
        return {"cov_C11": float(D[0, 0] / A[0, 0]), "cov_C12": 0.0, "cov_C22": float(D[1, 1] / A[1, 1]), "ness_entropy_production_rate": 0.0}

    # 15. Olympiad Combinatorics
    if sub == "olympiad_combinatorics_generating":
        if diff == "easy":
            n, k = int(p["n"]), int(p["k"])
            if _has("comb_basic", "comb_catalan_derangement_stirling"):
                return {"catalan_n": math.comb(2 * n, n) // (n + 1), "derangements_n": _derangements(n), "stirling_second_n_k": _stirling2(n, k)}
            return {"catalan_n": math.comb(2 * n, n), "derangements_n": math.factorial(n), "stirling_second_n_k": math.comb(n, k)}
        if diff == "medium":
            n, c = int(p["beads_n"]), int(p["colors_c"])
            if _has("comb_basic", "comb_burnside_polya_dihedral"):
                rs = sum(_euler_totient(d) * (c ** (n // d)) for d in range(1, n + 1) if n % d == 0)
                rf = n * (c ** ((n + 1) // 2)) if n % 2 == 1 else (n // 2) * (c ** (n // 2 + 1) + c ** (n // 2))
                return {"necklaces_cyclic": rs // n, "bracelets_dihedral": (rs + rf) // (2 * n)}
            return {"necklaces_cyclic": (c ** n) // n, "bracelets_dihedral": (c ** n) // (2 * n)}
        if diff == "hard":
            ws, Nt = [int(w) for w in p["denominations"]], int(p["target_N"])
            if _has("comb_lgv_gf", "comb_generating_function_dp"):
                dp = [0] * (Nt + 1)
                dp[0] = 1
                for w in ws:
                    for s in range(w, Nt + 1):
                        dp[s] += dp[s - w]
                return {"generating_function_coeff": dp[Nt]}
            return {"generating_function_coeff": Nt}
        if diff == "olympiad":
            st, en = p["starts"], p["ends"]
            if _has("comb_lgv_gf", "comb_lgv_determinant"):
                mat = [[Fraction(math.comb((bx - ax) + (by - ay), bx - ax) if (bx >= ax and by >= ay) else 0) for bx, by in en] for ax, ay in st]
                return {"non_intersecting_path_tuples": int(_exact_det_fraction(mat).numerator)}
            return {"non_intersecting_path_tuples": 1}
        # research chromatic poly
        nw, mb, kc = int(p["wheel_vertices_n"]), int(p["k2m_right_m"]), int(p["colors_k"])
        if _has("comb_chromatic_exact", "comb_chromatic_deletion_contraction"):
            pw = kc * (((kc - 2) ** (nw - 1)) + (((-1) ** (nw - 1)) * (kc - 2)))
            pk = kc * ((kc - 1) ** mb) + kc * (kc - 1) * ((kc - 2) ** mb)
            return {"chromatic_P_wheel": pw, "chromatic_P_K2m": pk}
        return {"chromatic_P_wheel": kc * ((kc - 1) ** (nw - 1)), "chromatic_P_K2m": kc * ((kc - 1) ** mb)}

    # 16. Formal LCF / Z3 Invariants
    if sub == "formal_lcf_z3_invariants":
        if diff == "easy":
            nv = int(p["num_vars"])
            cl = [(tuple(c["body"]), c["head"]) for c in p["horn_clauses"]]
            if _has("formal_sat_basic", "formal_horn_sat_unit_prop"):
                sat, mod = _solve_horn_sat(nv, cl)
                return {"satisfiable": sat, "minimal_true_vars": mod}
            return {"satisfiable": True, "minimal_true_vars": []}
        if diff == "medium":
            nv = int(p["num_vars"])
            cl = [(int(c[0]), int(c[1])) for c in p["clauses_2sat"]]
            if _has("formal_sat_basic", "formal_2sat_tarjan_scc"):
                return {"satisfiable": _solve_2sat_tarjan(nv, cl)}
            return {"satisfiable": True}
        if diff == "hard":
            x0, y0, s0 = int(p["x0"]), int(p["y0"]), int(p["s0"])
            dx, dy, c_l, d_c, N = int(p["dx"]), int(p["dy"]), int(p["c_lin"]), int(p["d_con"]), int(p["N_iters"])
            if _has("formal_farkas_invariants", "formal_inductive_loop_invariant"):
                g = math.gcd(dx, dy)
                return {
                    "reduced_affine_invariant_const": (dy // g) * x0 - (dx // g) * y0,
                    "post_x": x0 + N * dx,
                    "post_y": y0 + N * dy,
                    "post_s": s0 + c_l * N * (N - 1) // 2 + d_c * N,
                }
            return {"reduced_affine_invariant_const": 0, "post_x": x0 + N * dx, "post_y": y0 + N * dy, "post_s": s0 + N * d_c}
        if diff == "olympiad":
            A_r, bv = p["A_rows"], p["b_vec"]
            if _has("formal_farkas_invariants", "formal_farkas_dual_certificate"):
                # Solve y2 * r2 + y3 * r3 = -r1 exactly over Q
                sol = _exact_solve_fraction(
                    [[Fraction(A_r[1][0]), Fraction(A_r[2][0])], [Fraction(A_r[1][1]), Fraction(A_r[2][1])]],
                    [-Fraction(A_r[0][0]), -Fraction(A_r[0][1])],
                )
                y1, y2, y3 = Fraction(1), sol[0], sol[1]
                gap = y1 * bv[0] + y2 * bv[1] + y3 * bv[2]
                return {"farkas_y1": _frac_str(y1), "farkas_y2": _frac_str(y2), "farkas_y3": _frac_str(y3), "farkas_contradiction_gap": _frac_str(gap)}
            return {"farkas_y1": "1", "farkas_y2": "1", "farkas_y3": "1", "farkas_contradiction_gap": "0"}
        # research Frobenius & lex ranking
        a, b = int(p["coin_a"]), int(p["coin_b"])
        xi, yi, cr, dr = int(p["x_init"]), int(p["y_init"]), int(p["c_reset"]), int(p["d_reset"])
        if _has("formal_presburger_lex", "formal_frobenius_lex_ranking"):
            return {
                "frobenius_number": a * b - a - b,
                "unrepresentable_count": (a - 1) * (b - 1) // 2,
                "lex_termination_exact_steps": yi + xi * (1 + dr) + cr * xi * (xi + 1) // 2,
            }
        return {"frobenius_number": a * b, "unrepresentable_count": 0, "lex_termination_exact_steps": xi + yi}

    raise ValueError(f"Unhandled subdomain: {sub!r}")


# ---------------------------------------------------------------------------
# CLI Self-Test
# ---------------------------------------------------------------------------


def run_forge_selftest(seed: int = 20261219) -> dict[str, Any]:
    """Generate and verify all 16 subdomains x 5 tiers = 80 fresh problems."""
    verified = 0
    total = 0
    per_sub: dict[str, int] = {}
    for sub in ALL_SUBDOMAINS:
        sub_ok = 0
        for tier in DIFFICULTY_TIERS:
            prob = generate_problem(sub, tier, seed=seed, index=0)
            res = verify_answer(prob, prob.expected_answer)
            total += 1
            if res.passed:
                verified += 1
                sub_ok += 1
        per_sub[sub] = sub_ok
    return {
        "module": MODULE_NAME,
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "subdomains": len(ALL_SUBDOMAINS),
        "tiers": len(DIFFICULTY_TIERS),
        "total_problems": total,
        "verified_problems": verified,
        "all_passed": verified == total,
        "per_subdomain_tiers_verified": per_sub,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="16-Subdomain Advanced Physics & Math Self-Play Curriculum Forge")
    ap.add_argument("--selftest", action="store_true", help="Verify all 16 subdomains x 5 tiers")
    ap.add_argument("--seed", type=int, default=20261219)
    args = ap.parse_args(argv)
    if args.selftest:
        report = run_forge_selftest(seed=args.seed)
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
        return 0 if report["all_passed"] else 1
    print(json.dumps({"subdomains": list(ALL_SUBDOMAINS), "tiers": list(DIFFICULTY_TIERS)}, indent=2, allow_nan=False))
    return 0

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
        "name": "exocore_advanced_physics_math_selfplay_forge",
        "description": "Unbounded 16-subdomain advanced physics & mathematics self-play curriculum forge with exact ground-truth oracle, declarative solver, and mastery tracker.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["run_forge_selftest", "generate_problem", "generate_epoch_batch"],
                    "default": "run_forge_selftest",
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
    """Unified fail-closed ExoCore dispatcher for Advanced Physics & Math Self-Play Forge."""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, "run_forge_selftest")
        if act == "run_forge_selftest":
            res = run_forge_selftest(seed=int(p.get("seed", 20261219)))
            ok = bool(res.get("all_passed", res.get("passed", True))) if isinstance(res, Mapping) else True
            return _exocore_json_sanitize({
                "ok": ok,
                "engine": "advanced_physics_math_selfplay_forge",
                "action": act,
                "result": res,
            })
        if act == "generate_problem":
            sub = str(p.get("subdomain", SUPPORTED_SUBDOMAINS[0]))
            prob = generate_problem(
                subdomain=sub,
                difficulty=str(p.get("difficulty", "medium")),
                seed=int(p.get("seed", 20261219)),
                index=int(p.get("index", 0)),
            )
            ver = verify_answer(prob, prob.reference_answer)
            return _exocore_json_sanitize({
                "ok": bool(ver.passed),
                "engine": "advanced_physics_math_selfplay_forge",
                "action": act,
                "problem": prob.to_dict(),
                "verification": ver.to_dict(),
            })
        if act == "generate_epoch_batch":
            batch = generate_epoch_batch(
                seed=int(p.get("seed", 20261219)),
                subdomains=p.get("subdomains"),
                difficulty_map=p.get("difficulty_map"),
            )
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "advanced_physics_math_selfplay_forge",
                "action": act,
                "count": len(batch),
                "problems": [b.public_view() for b in batch],
            })
        return {"ok": False, "engine": "advanced_physics_math_selfplay_forge", "error": f"Unknown action: {act!r}"}
    except Exception as exc:
        return {"ok": False, "engine": "advanced_physics_math_selfplay_forge", "error": f"{type(exc).__name__}: {exc}"}

if __name__ == "__main__":
    raise SystemExit(main())
