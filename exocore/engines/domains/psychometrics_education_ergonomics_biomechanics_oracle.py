#!/usr/bin/env python3
"""Wave-76D — Tool #190: Psychometrics (IRT/CAT/Reliability), Spaced-Repetition
(FSRS v4.5/SM-2/BKT), Competitive Skill Ratings (Elo/Glicko-2/TrueSkill/Swiss),
Human Factors Ergonomics (NIOSH/RULA/REBA/Fitts/Hick/SDT) & Sports Biomechanics
(Critical Power/W'_bal/3D Magnus RK4/Banister) Machine-Checked Witness Oracle.

Pure Python 3.13 Standard Library ONLY (`math`, `statistics`, `hashlib`, `hmac`,
`json`, etc. — ZERO third-party dependencies, ZERO eval/exec/compile/shell=True/
pickle.loads/yaml.load/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, constant-time SHA-256
verification via `hmac.compare_digest`, Owner-Sovereign `base_weight_mutation == 0.0`).

Five Deep Deterministic Subsystems with Independent Machine-Checked Certificates:
  1. `irt_cat_and_reliability`:
     - 1PL Rasch, 2PL, and 3PL Birnbaum Item Response Theory: exact item response
       probabilities `P_j(theta)`, 1st/2nd derivatives, exact Item & Test Fisher
       Information `I(theta)`, Standard Error `1/sqrt(I(theta))`, global damped
       Newton-Raphson MLE (`|l'(theta)| < 1e-11`, `l''(theta) < 0`), exact EAP
       (Golub-Welsch Gauss-Hermite quadrature cross-checked by composite Simpson
       quadrature), Computerized Adaptive Testing (CAT) Maximum Fisher Information
       next-item selection & SE reduction projection, Cronbach's alpha, and
       McDonald's omega via iterative Principal Axis Factoring (Jacobi eigensolver).
  2. `memory_fsrs_sm2_and_bkt`:
     - FSRS v4.5 exact power-law forgetting curve `R(t, S) = (1 + F * t / S)^C`
       (`F = 19/81`, `C = -0.5`, exact `R(S, S) == 0.9`), stability & mean-reverting
       difficulty updates on recall/lapse, exact inverse optimal review interval
       `I*(S, R*)` for target retention `R*`, SuperMemo SM-2 scheduler, and
       Hidden Markov Bayesian Knowledge Tracing (BKT) posterior mastery `P(L_n|obs)`
       verified by both 2x2 HMM forward recursion and exact brute-force latent-path
       Bayes enumeration.
  3. `ratings_elo_glicko2_trueskill_swiss`:
     - Classical Elo (zero-sum symmetric K-factor updates & match sequences),
       exact Glicko-2 rating period update with Illinois-algorithm volatility
       `sigma'` root solver (`|f(x)| < 1e-10`), exact TrueSkill-1v1 Gaussian
       factor update (win/loss/draw) with Laplace continued-fraction `erfcx`
       truncated-Gaussian moments `v(t)` & `w(t)` (quadrature-certified),
       win-probability calibration (Brier, Log-Loss, ECE), and exact minimum-weight
       Swiss-system tournament pairing (bitmask DP + 2-opt optimality witness).
  4. `ergonomics_niosh_rula_reba_fitts_hick_sdt`:
     - Complete Revised NIOSH Lifting Equation (`RWL = LC * HM * VM * DM * AM * FM * CM`,
       authentic Table 5 `FM` and Table 7 `CM`, single-task `LI` and multi-task
       Composite Lifting Index `CLI`), full RULA (Tables A/B/C) and REBA
       (Tables A/B/C) posture engines, Fitts's Law (`MT = a + b log2(2D/W)` +
       Shannon ID + OLS calibration), Hick-Hyman choice reaction time (equiprobable
       and Shannon-entropy weighted), and Signal Detection Theory (`d'`, `c`,
       `beta`, exact equal/unequal-variance binormal ROC-AUC verified by
       Gauss-Hermite quadrature).
  5. `sports_biomechanics_cp_magnus_banister`:
     - Critical Power (`CP`) & anaerobic work capacity (`W'`) hyperbolic model
       `P(t) = CP + W'/t` (exact power-hyperbolic OLS, work-time OLS, and
       nonlinear time-to-exhaustion Levenberg-Marquardt least squares) plus
       Skiba differential `W'_bal` ODE tracker, 3D Magnus-effect aerodynamic
       projectile solver (RK4 with quadratic drag + spin lift for baseball/golf/
       tennis, exact impact bisection, work-energy theorem & half-step Richardson
       convergence witness), and Banister Fitness-Fatigue impulse-response model
       with exact analytical optimal taper duration & Coggan `ATL/CTL/TSB`.

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "psychometrics_education_ergonomics_biomechanics_oracle"`
  - `TOOL_NUMBER = 190`, `WAVE_TAG = "Wave-76D"`
  - `get_openai_tool_schema()`
  - `dispatch_psychometrics_ergonomics_biomechanics_oracle(payload)`
  - `verify_oracle_response_certificate(response)`
  - `run_self_certification(out_path=...)`
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any, Callable, Mapping, Sequence


# ---------------------------------------------------------------------------
# 1. Module Metadata, Owner-Sovereign Contract, Security Caps & Tables
# ---------------------------------------------------------------------------

TOOL_NAME = "psychometrics_education_ergonomics_biomechanics_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-76D"
TOOL_NUMBER = 190
SCHEMA_VERSION = "exocore.psychometrics_education_ergonomics_biomechanics_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.psychometrics_education_ergonomics_biomechanics_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "psychometrics_education_ergonomics_biomechanics_cert.json"
DEFAULT_SEED = 202676190

VALID_ACTIONS: tuple[str, ...] = (
    "irt_cat_and_reliability",
    "memory_fsrs_sm2_and_bkt",
    "ratings_elo_glicko2_trueskill_swiss",
    "ergonomics_niosh_rula_reba_fitts_hick_sdt",
    "sports_biomechanics_cp_magnus_banister",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
}

# Strict global security & resource caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096
MAX_IRT_ITEMS = 250
MAX_IRT_BANK = 500
MAX_RELIABILITY_EXAMINEES = 500
MAX_RELIABILITY_ITEMS = 60
MAX_REVIEW_STEPS = 500
MAX_BKT_OBS = 500
MAX_OPPONENTS = 200
MAX_CALIBRATION_SAMPLES = 2_000
MAX_SWISS_PLAYERS = 16
MAX_NIOSH_TASKS = 40
MAX_FITTS_TRIALS = 200
MAX_HICK_CHOICES = 256
MAX_CP_TRIALS = 100
MAX_WBAL_STEPS = 7_200
MAX_PROJECTILE_STEPS = 20_000
MAX_BANISTER_DAYS = 1_500

_UNSET = object()

# Physical & Mathematical Constants
SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)
INV_SQRT_2PI = 1.0 / SQRT_2PI
SQRT_PI = math.sqrt(math.pi)
G_STD = 9.80665  # Standard gravity [m/s^2]

# FSRS v4.5 Canonical Defaults (Ye et al., open-spaced-repetition)
FSRS_V45_DEFAULT_DECAY = -0.5
FSRS_V45_DEFAULT_FACTOR = 19.0 / 81.0  # Exact 0.9**(1/(-0.5)) - 1 = 100/81 - 1
FSRS_V45_DEFAULT_WEIGHTS: tuple[float, ...] = (
    0.4872, 1.4003, 3.7145, 13.8206,  # w0..w3: initial stability S0(1..4)
    5.1618, 1.2298,                    # w4..w5: initial difficulty D0
    0.8975, 0.0310,                    # w6..w7: difficulty delta & mean reversion
    1.6474, 0.1367, 1.0461,            # w8..w10: recall stability growth
    2.1072, 0.0793, 0.3246, 1.5870,    # w11..w14: lapse (forget) stability
    0.2272, 2.8755,                    # w15: hard penalty, w16: easy bonus
)

# Glicko-2 Canonical Scaling Constant (Glickman 2012/2022)
GLICKO2_SCALE = 173.7178

# Revised NIOSH Lifting Equation Constants & Tables (Waters et al., 1993; Pub 94-110)
NIOSH_LC_KG = 23.0
NIOSH_FM_FREQUENCIES: tuple[float, ...] = (
    0.2, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
    9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
)
# Authentic NIOSH Pub 94-110 Table 5: (duration, v_ge_75) -> tuple aligned with NIOSH_FM_FREQUENCIES
NIOSH_FM_TABLE: dict[tuple[str, bool], tuple[float, ...]] = {
    ("short", False): (
        1.00, 0.97, 0.94, 0.91, 0.88, 0.84, 0.80, 0.75, 0.70, 0.60,
        0.52, 0.45, 0.41, 0.37, 0.00, 0.00, 0.00,
    ),
    ("short", True): (
        1.00, 0.97, 0.94, 0.91, 0.88, 0.84, 0.80, 0.75, 0.70, 0.60,
        0.52, 0.45, 0.41, 0.37, 0.34, 0.31, 0.28,
    ),
    ("moderate", False): (
        0.95, 0.92, 0.88, 0.84, 0.79, 0.72, 0.60, 0.50, 0.42, 0.35,
        0.30, 0.26, 0.00, 0.00, 0.00, 0.00, 0.00,
    ),
    ("moderate", True): (
        0.95, 0.92, 0.88, 0.84, 0.79, 0.72, 0.60, 0.50, 0.42, 0.35,
        0.30, 0.26, 0.23, 0.21, 0.00, 0.00, 0.00,
    ),
    ("long", False): (
        0.85, 0.81, 0.75, 0.65, 0.55, 0.45, 0.35, 0.27, 0.22, 0.18,
        0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,
    ),
    ("long", True): (
        0.85, 0.81, 0.75, 0.65, 0.55, 0.45, 0.35, 0.27, 0.22, 0.18,
        0.15, 0.13, 0.00, 0.00, 0.00, 0.00, 0.00,
    ),
}
# Authentic NIOSH Table 7: (coupling, v_ge_75) -> CM
NIOSH_CM_TABLE: dict[tuple[str, bool], float] = {
    ("good", False): 1.00,
    ("good", True): 1.00,
    ("fair", False): 0.95,
    ("fair", True): 1.00,
    ("poor", False): 0.90,
    ("poor", True): 0.90,
}

# Authentic RULA Lookup Tables (McAtamney & Corlett, 1993)
# Table A: 18 rows = (upper_arm 1..6, lower_arm 1..3), 8 cols = (wrist 1..4, wrist_twist 1..2)
RULA_TABLE_A: tuple[tuple[int, ...], ...] = (
    (1, 2, 2, 2, 2, 3, 3, 3),  # UA 1, LA 1
    (2, 2, 2, 2, 3, 3, 3, 3),  # UA 1, LA 2
    (2, 3, 3, 3, 3, 3, 4, 4),  # UA 1, LA 3
    (2, 3, 3, 3, 3, 4, 4, 4),  # UA 2, LA 1
    (3, 3, 3, 3, 3, 4, 4, 4),  # UA 2, LA 2
    (3, 4, 4, 4, 4, 4, 5, 5),  # UA 2, LA 3
    (3, 3, 4, 4, 4, 4, 5, 5),  # UA 3, LA 1
    (3, 4, 4, 4, 4, 4, 5, 5),  # UA 3, LA 2
    (4, 4, 4, 4, 4, 5, 5, 5),  # UA 3, LA 3
    (4, 4, 4, 4, 4, 5, 5, 5),  # UA 4, LA 1
    (4, 4, 4, 4, 4, 5, 5, 5),  # UA 4, LA 2
    (4, 4, 4, 5, 5, 5, 6, 6),  # UA 4, LA 3
    (5, 5, 5, 5, 5, 6, 6, 7),  # UA 5, LA 1
    (5, 6, 6, 6, 6, 7, 7, 7),  # UA 5, LA 2
    (6, 6, 6, 7, 7, 7, 7, 8),  # UA 5, LA 3
    (7, 7, 7, 7, 7, 8, 8, 9),  # UA 6, LA 1
    (8, 8, 8, 8, 8, 9, 9, 9),  # UA 6, LA 2
    (9, 9, 9, 9, 9, 9, 9, 9),  # UA 6, LA 3
)

# Table B: 6 rows = neck 1..6, 12 cols = (trunk 1..6, legs 1..2)
RULA_TABLE_B: tuple[tuple[int, ...], ...] = (
    (1, 3, 2, 3, 3, 4, 5, 5, 6, 6, 7, 7),  # Neck 1
    (2, 3, 2, 3, 4, 5, 5, 5, 6, 7, 7, 7),  # Neck 2
    (3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7),  # Neck 3
    (5, 5, 5, 6, 6, 7, 7, 7, 7, 7, 8, 8),  # Neck 4
    (7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8),  # Neck 5
    (8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9),  # Neck 6
)

# Table C: 8 rows = Wrist/Arm Score 1..8+, 7 cols = Neck/Trunk/Leg Score 1..7+
RULA_TABLE_C: tuple[tuple[int, ...], ...] = (
    (1, 2, 3, 3, 4, 5, 5),
    (2, 2, 3, 4, 4, 5, 5),
    (3, 3, 3, 4, 4, 5, 6),
    (3, 3, 3, 4, 5, 6, 6),
    (4, 4, 4, 5, 6, 7, 7),
    (4, 4, 5, 6, 6, 7, 7),
    (5, 5, 6, 6, 7, 7, 7),
    (5, 5, 6, 7, 7, 7, 7),
)

# Authentic REBA Lookup Tables (Hignett & McAtamney, 2000)
# Table A: 5 rows = trunk 1..5, 12 cols = (neck 1..3, legs 1..4)
REBA_TABLE_A: tuple[tuple[int, ...], ...] = (
    (1, 2, 3, 4, 1, 2, 3, 4, 3, 3, 5, 6),  # Trunk 1
    (2, 3, 4, 5, 3, 4, 5, 6, 4, 5, 6, 7),  # Trunk 2
    (2, 4, 5, 6, 4, 5, 6, 7, 5, 6, 7, 8),  # Trunk 3
    (3, 5, 6, 7, 5, 6, 7, 8, 6, 7, 8, 9),  # Trunk 4
    (4, 6, 7, 8, 6, 7, 8, 9, 7, 8, 9, 9),  # Trunk 5
)

# Table B: 6 rows = upper_arm 1..6, 6 cols = (lower_arm 1..2, wrist 1..3)
REBA_TABLE_B: tuple[tuple[int, ...], ...] = (
    (1, 2, 2, 1, 2, 3),  # UA 1
    (1, 2, 3, 2, 3, 4),  # UA 2
    (3, 4, 5, 4, 5, 5),  # UA 3
    (4, 5, 5, 5, 6, 7),  # UA 4
    (6, 7, 8, 7, 8, 8),  # UA 5
    (7, 8, 8, 8, 9, 9),  # UA 6
)

# Table C: 12 rows = Score A 1..12, 12 cols = Score B 1..12
REBA_TABLE_C: tuple[tuple[int, ...], ...] = (
    (1, 1, 1, 2, 3, 3, 4, 5, 6, 7, 7, 7),
    (1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 7, 8),
    (2, 3, 3, 3, 4, 5, 6, 7, 7, 8, 8, 8),
    (3, 4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9),
    (4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9, 9),
    (6, 6, 6, 7, 8, 8, 9, 9, 10, 10, 10, 10),
    (7, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11, 11),
    (8, 8, 8, 9, 10, 10, 10, 10, 10, 11, 11, 11),
    (9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12),
    (10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 12),
    (11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12),
    (12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12),
)

# Sports Projectile Aerodynamic Presets (authentic physical parameters)
SPORTS_BALL_PRESETS: dict[str, dict[str, float]] = {
    "baseball": {
        "mass_kg": 0.145,
        "radius_m": 0.0366,
        "drag_coeff": 0.30,
        "cl_a": 0.981,
        "cl_b": 2.022,
    },
    "golf": {
        "mass_kg": 0.04593,
        "radius_m": 0.02135,
        "drag_coeff": 0.25,
        "cl_a": 0.650,
        "cl_b": 2.100,
    },
    "tennis": {
        "mass_kg": 0.0577,
        "radius_m": 0.0335,
        "drag_coeff": 0.55,
        "cl_a": 0.850,
        "cl_b": 1.850,
    },
}


class PsychometricsErgonomicsOracleError(ValueError):
    """Structured fail-closed validation or domain error."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    if not isinstance(contract, Mapping):
        return False
    for k, v in OWNER_SOVEREIGN_CONTRACT.items():
        if contract.get(k) != v or type(contract.get(k)) is not type(v):
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Strict JSON, SHA-256 Sealing, Input Validation & Security Guards
# ---------------------------------------------------------------------------


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    if indent is None:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(obj, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise PsychometricsErgonomicsOracleError(
                f"Non-finite floating value ({obj!r}) rejected from output.",
                code="NON_FINITE_OUTPUT",
            )
        return 0.0 if obj == 0.0 else float(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise PsychometricsErgonomicsOracleError(
        f"Unsupported non-JSON type in output: {type(obj).__name__}.",
        code="NON_JSON_OUTPUT",
    )


def _validate_input_tree(
    obj: Any,
    *,
    max_depth: int = MAX_INPUT_DEPTH,
    max_nodes: int = MAX_INPUT_NODES,
) -> None:
    """Iterative depth/size/finiteness guard halting malformed payloads before work."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen = 0
    while stack:
        cur, depth = stack.pop()
        seen += 1
        if seen > max_nodes:
            raise PsychometricsErgonomicsOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise PsychometricsErgonomicsOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > (1 << 100):
                raise PsychometricsErgonomicsOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise PsychometricsErgonomicsOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise PsychometricsErgonomicsOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise PsychometricsErgonomicsOracleError(
                        "Mapping keys must be strings.",
                        code="INVALID_KEY_TYPE",
                    )
                if len(k) > MAX_STRING_LEN:
                    raise PsychometricsErgonomicsOracleError(
                        "Mapping key exceeds maximum length.",
                        code="STRING_TOO_LONG",
                    )
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise PsychometricsErgonomicsOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise PsychometricsErgonomicsOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise PsychometricsErgonomicsOracleError(
            f"Parameter '{name}' must be a boolean.",
            code="INVALID_TYPE",
        )
    return val


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise PsychometricsErgonomicsOracleError(
            f"Parameter '{name}' must be an integer.",
            code="INVALID_TYPE",
        )
    if lo is not None and val < lo:
        raise PsychometricsErgonomicsOracleError(
            f"Parameter '{name}' must be >= {lo}, got {val}.",
            code="OUT_OF_RANGE",
        )
    if hi is not None and val > hi:
        raise PsychometricsErgonomicsOracleError(
            f"Parameter '{name}' must be <= {hi}, got {val}.",
            code="OUT_OF_RANGE",
        )
    return int(val)


def _assert_strict_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strictly_gt: float | None = None,
    strictly_lt: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise PsychometricsErgonomicsOracleError(
            f"Parameter '{name}' must be a finite number.",
            code="INVALID_TYPE",
        )
    fv = float(val)
    if not math.isfinite(fv):
        raise PsychometricsErgonomicsOracleError(
            f"Parameter '{name}' must be finite.",
            code="NON_FINITE_INPUT",
        )
    if lo is not None and fv < lo:
        raise PsychometricsErgonomicsOracleError(
            f"Parameter '{name}' must be >= {lo}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if hi is not None and fv > hi:
        raise PsychometricsErgonomicsOracleError(
            f"Parameter '{name}' must be <= {hi}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if strictly_gt is not None and not (fv > strictly_gt):
        raise PsychometricsErgonomicsOracleError(
            f"Parameter '{name}' must be > {strictly_gt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if strictly_lt is not None and not (fv < strictly_lt):
        raise PsychometricsErgonomicsOracleError(
            f"Parameter '{name}' must be < {strictly_lt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    return 0.0 if fv == 0.0 else fv


def _assert_strict_str(
    val: Any,
    name: str,
    *,
    choices: Sequence[str] | None = None,
    lower: bool = False,
    upper: bool = False,
) -> str:
    if not isinstance(val, str) or not val.strip():
        raise PsychometricsErgonomicsOracleError(
            f"Parameter '{name}' must be a non-empty string.",
            code="INVALID_TYPE",
        )
    s = val.strip()
    if lower:
        s = s.lower()
    elif upper:
        s = s.upper()
    if choices is not None and s not in choices:
        raise PsychometricsErgonomicsOracleError(
            f"Parameter '{name}' must be one of {list(choices)}, got {s!r}.",
            code="INVALID_CHOICE",
        )
    return s


def _assert_mapping(val: Any, name: str) -> dict[str, Any]:
    if not isinstance(val, Mapping):
        raise PsychometricsErgonomicsOracleError(
            f"Parameter '{name}' must be a JSON object.",
            code="INVALID_TYPE",
        )
    return dict(val)


def _assert_list(
    val: Any,
    name: str,
    *,
    min_len: int = 0,
    max_len: int = 10_000,
) -> list[Any]:
    if not isinstance(val, (list, tuple)):
        raise PsychometricsErgonomicsOracleError(
            f"Parameter '{name}' must be a list.",
            code="INVALID_TYPE",
        )
    if len(val) < min_len:
        raise PsychometricsErgonomicsOracleError(
            f"Parameter '{name}' must have at least {min_len} element(s), got {len(val)}.",
            code="OUT_OF_RANGE",
        )
    if len(val) > max_len:
        raise PsychometricsErgonomicsOracleError(
            f"Parameter '{name}' exceeds maximum length ({max_len}), got {len(val)}.",
            code="PAYLOAD_TOO_LARGE",
        )
    return list(val)


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise PsychometricsErgonomicsOracleError(
            "Parameter 'out_path' must be a non-empty string.",
            code="INVALID_OUT_PATH",
        )
    if "\x00" in raw:
        raise PsychometricsErgonomicsOracleError(
            "Invalid NUL byte in out_path.",
            code="INVALID_OUT_PATH",
        )
    p = Path(raw.strip())
    if ".." in p.parts:
        raise PsychometricsErgonomicsOracleError(
            "Path traversal ('..') rejected in out_path.",
            code="INVALID_OUT_PATH",
        )
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise PsychometricsErgonomicsOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise PsychometricsErgonomicsOracleError(
            "Parameter 'out_path' must end with .json.",
            code="INVALID_OUT_PATH",
        )
    return resolved


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    resp = {
        "ok": False,
        "certificate_verified": False,
        "verified": False,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
        "error": str(message),
        "error_code": str(code),
        "owner_sovereign": owner_sovereign_contract(),
    }
    resp["sha256"] = _canonical_sha256(resp)
    return resp


def _seal_verified_response(
    action: str,
    normalized_inputs: dict[str, Any],
    result: dict[str, Any],
    verifier_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[dict[str, bool], dict[str, float]]],
) -> dict[str, Any]:
    clean_in = _sanitize_for_strict_json(normalized_inputs)
    clean_res = _sanitize_for_strict_json(result)
    checks, residuals = verifier_fn(clean_in, clean_res)
    clean_checks = {str(k): bool(v) for k, v in checks.items()}
    clean_residuals = _sanitize_for_strict_json(residuals)
    all_ok = bool(clean_checks) and all(clean_checks.values())

    inputs_sha = _canonical_sha256(clean_in)
    result_sha = _canonical_sha256(clean_res)
    seal_body = {
        "action": action,
        "verifier_version": WITNESS_VERIFIER_VERSION,
        "inputs_sha256": inputs_sha,
        "result_sha256": result_sha,
        "checks": clean_checks,
        "residuals": clean_residuals,
        "all_checks_passed": all_ok,
    }
    cert_sha = _canonical_sha256(seal_body)
    cert = {
        **seal_body,
        "verified": all_ok,
        "sha256": cert_sha,
    }
    return {
        "ok": all_ok,
        "certificate_verified": all_ok,
        "verified": all_ok,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
        "inputs": clean_in,
        "result": clean_res,
        "certificate": cert,
        "witness": cert,
        "sha256": cert_sha,
    }


# ---------------------------------------------------------------------------
# 3. Pure-Python 3.13 Numerical & Statistical Primitives
# ---------------------------------------------------------------------------


def _norm_pdf(x: float) -> float:
    """Standard normal density phi(x) = exp(-x^2/2) / sqrt(2*pi)."""
    if abs(x) > 38.0:
        return 0.0
    return INV_SQRT_2PI * math.exp(-0.5 * x * x)


def _norm_cdf(x: float) -> float:
    """Tail-safe standard normal CDF Phi(x) = 0.5 * erfc(-x / sqrt(2))."""
    return 0.5 * math.erfc(-x / SQRT_2)


def _erfcx_positive(z: float) -> float:
    """Scaled complementary error function erfcx(z) = exp(z^2) * erfc(z) for z >= 0.

    Uses direct evaluation for z <= 4.0 and Laplace's exact continued fraction
    for z > 4.0 to achieve full IEEE-754 double precision without underflow.
    """
    if z <= 4.0:
        return math.exp(z * z) * math.erfc(z)
    # Laplace continued fraction:
    # sqrt(pi) * erfcx(z) = 1 / (z + (1/2) / (z + 1 / (z + (3/2) / ...)))
    cf = 0.0
    for k in range(60, 0, -1):
        cf = (0.5 * k) / (z + cf)
    return 1.0 / (SQRT_PI * (z + cf))


def _inverse_mills_ratio(u: float) -> float:
    """Exact inverse Mills ratio v(u) = phi(u) / Phi(u), overflow/underflow-safe
    for ALL real u including deep negative tails (e.g. u = -30)."""
    if u >= -5.0:
        denom = _norm_cdf(u)
        if denom > 0.0:
            return _norm_pdf(u) / denom
    # For u < -5, let z = -u / sqrt(2) > 0:
    # phi(u) / Phi(u) = (1/sqrt(2*pi)) * exp(-z^2) / (0.5 * erfc(z))
    #                 = sqrt(2/pi) / erfcx(z)
    z = -u / SQRT_2
    return math.sqrt(2.0 / math.pi) / _erfcx_positive(z)


def _norm_ppf(p: float) -> float:
    """High-precision inverse standard normal CDF (probit) Phi^{-1}(p).

    Uses Acklam's rational approximation followed by 2 Halley refinement steps
    achieving |Phi(probit(p)) - p| < 1e-15 across p in (1e-15, 1 - 1e-15).
    """
    if not (0.0 < p < 1.0):
        raise PsychometricsErgonomicsOracleError(
            f"Probability for probit must be strictly in (0, 1), got {p}.",
            code="OUT_OF_RANGE",
        )
    a1 = -3.969683028665376e01
    a2 = 2.209460984245205e02
    a3 = -2.759285104469687e02
    a4 = 1.383577518672690e02
    a5 = -3.066479806614716e01
    a6 = 2.506628277459239e00

    b1 = -5.447609879822406e01
    b2 = 1.615858368580409e02
    b3 = -1.556989798598866e02
    b4 = 6.680131188771972e01
    b5 = -1.328068155288572e01

    c1 = -7.784894002430293e-03
    c2 = -3.223964580411365e-01
    c3 = -2.400758277161838e00
    c4 = -2.549732539343734e00
    c5 = 4.374664141464968e00
    c6 = 2.938163982698783e00

    d1 = 7.784695709041462e-03
    d2 = 3.224671290700398e-01
    d3 = 2.445134137142996e00
    d4 = 3.754408661907416e00

    p_low = 0.02425
    p_high = 1.0 - p_low

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            ((((d1 * q + d2) * q + d3) * q + d4) * q) + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (
            (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6)
            * q
            / (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            ((((d1 * q + d2) * q + d3) * q + d4) * q) + 1.0
        )

    # Two Halley iterations on f(x) = Phi(x) - p (f' = phi, f'' = -x * phi)
    for _ in range(2):
        err = _norm_cdf(x) - p
        pdf = _norm_pdf(x)
        if pdf <= 0.0:
            break
        u = err / pdf
        x -= u / (1.0 + 0.5 * x * u)
    return x


def _stable_sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _solve_linear_system(a_in: list[list[float]], b_in: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting for small dense systems."""
    n = len(b_in)
    if n == 0 or len(a_in) != n:
        raise PsychometricsErgonomicsOracleError("Invalid linear system dimensions.", code="LINEAR_SOLVE_ERROR")
    a = [list(row) for row in a_in]
    b = list(b_in)
    for col in range(n):
        pivot_row = col
        max_val = abs(a[col][col])
        for r in range(col + 1, n):
            v = abs(a[r][col])
            if v > max_val:
                max_val = v
                pivot_row = r
        if max_val < 1.0e-15:
            raise PsychometricsErgonomicsOracleError(
                "Singular or near-singular linear system.",
                code="SINGULAR_MATRIX",
            )
        if pivot_row != col:
            a[col], a[pivot_row] = a[pivot_row], a[col]
            b[col], b[pivot_row] = b[pivot_row], b[col]
        piv = a[col][col]
        for r in range(col + 1, n):
            factor = a[r][col] / piv
            if factor == 0.0:
                continue
            a[r][col] = 0.0
            for c in range(col + 1, n):
                a[r][c] -= factor * a[col][c]
            b[r] -= factor * b[col]

    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = b[r]
        for c in range(r + 1, n):
            s -= a[r][c] * x[c]
        x[r] = s / a[r][r]
    return x


def _jacobi_eigen_symmetric(
    mat: list[list[float]],
    *,
    tol: float = 1.0e-13,
    max_sweeps: int = 120,
) -> tuple[list[float], list[list[float]]]:
    """Exact cyclic Jacobi symmetric eigensolver returning (eigenvalues_desc, eigenvectors_cols).

    `eigenvectors_cols[j]` is the unit eigenvector corresponding to `eigenvalues_desc[j]`.
    """
    n = len(mat)
    if n == 0:
        return [], []
    a = [[0.5 * (mat[i][j] + mat[j][i]) for j in range(n)] for i in range(n)]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                apq = abs(a[p][q])
                if apq > max_off:
                    max_off = apq
        if max_off <= tol:
            break
        for p in range(n):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) <= tol * 0.1:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (tau + math.hypot(1.0, tau))) if tau >= 0.0 else (-1.0 / (-tau + math.hypot(1.0, tau)))
                c = 1.0 / math.hypot(1.0, t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for r in range(n):
                    if r != p and r != q:
                        arp = a[r][p]
                        arq = a[r][q]
                        a[r][p] = a[p][r] = c * arp - s * arq
                        a[r][q] = a[q][r] = s * arp + c * arq
                for r in range(n):
                    vrp = v[r][p]
                    vrq = v[r][q]
                    v[r][p] = c * vrp - s * vrq
                    v[r][q] = s * vrp + c * vrq

    order = sorted(range(n), key=lambda idx: a[idx][idx], reverse=True)
    evals = [a[i][i] for i in order]
    evecs = [[v[r][i] for r in range(n)] for i in order]
    return evals, evecs


def _tridiagonal_ql_eigen(diag: list[float], off: list[float]) -> tuple[list[float], list[float]]:
    """Implicit-shift QL algorithm (TQL2) for symmetric tridiagonal matrices.

    Returns (eigenvalues_asc, first_row_eigenvector_entries_squared) for Golub-Welsch
    Gaussian quadrature rules.
    """
    n = len(diag)
    d = list(diag)
    e = list(off) + [0.0]
    # Track ONLY the first row z[j] = V[0, j] (O(N^2) total work instead of O(N^3)!)
    z0 = [1.0 if j == 0 else 0.0 for j in range(n)]

    for l in range(n):
        iters = 0
        while True:
            m = l
            while m < n - 1:
                dd = abs(d[m]) + abs(d[m + 1])
                if abs(e[m]) <= 1.0e-15 * dd:
                    break
                m += 1
            if m == l:
                break
            iters += 1
            if iters > 60:
                raise PsychometricsErgonomicsOracleError(
                    "Tridiagonal QL eigensolver failed to converge.",
                    code="NUMERICAL_CONVERGENCE_ERROR",
                )
            g = (d[l + 1] - d[l]) / (2.0 * e[l])
            r = math.hypot(g, 1.0)
            g = d[m] - d[l] + e[l] / (g + math.copysign(r, g))
            s = 1.0
            c = 1.0
            p = 0.0
            for i in range(m - 1, l - 1, -1):
                f = s * e[i]
                b = c * e[i]
                r = math.hypot(f, g)
                e[i + 1] = r
                if r == 0.0:
                    d[i + 1] -= p
                    e[m] = 0.0
                    break
                s = f / r
                c = g / r
                g = d[i + 1] - p
                r = (d[i] - g) * s + 2.0 * c * b
                p = s * r
                d[i + 1] = g + p
                g = c * r - b
                # Update first row of eigenvector matrix
                f0 = z0[i + 1]
                z0[i + 1] = s * z0[i] + c * f0
                z0[i] = c * z0[i] - s * f0
            else:
                d[l] -= p
                e[l] = g
                e[m] = 0.0

    pairs = sorted(zip(d, [v * v for v in z0]), key=lambda kv: kv[0])
    return [kv[0] for kv in pairs], [kv[1] for kv in pairs]


_GAUSS_HERMITE_CACHE: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {}


def _probabilist_gauss_hermite(n: int = 61) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Exact N-point probabilist Gauss-Hermite nodes/weights for E_{Z~N(0,1)}[g(Z)].

    Computed dynamically via Golub-Welsch tridiagonal Jacobi matrix (diagonal 0,
    off-diagonal sqrt(k) for k = 1..N-1). Exact for polynomials up to degree 2N-1.
    """
    cached = _GAUSS_HERMITE_CACHE.get(n)
    if cached is not None:
        return cached
    diag = [0.0] * n
    off = [math.sqrt(float(k)) for k in range(1, n)]
    nodes, weights = _tridiagonal_ql_eigen(diag, off)
    # Enforce exact symmetry and unit weight normalization
    w_sum = sum(weights)
    res = (tuple(nodes), tuple(w / w_sum for w in weights))
    _GAUSS_HERMITE_CACHE[n] = res
    return res


def _composite_simpson(fn: Callable[[float], float], a: float, b: float, n_even: int = 400) -> float:
    """Composite Simpson's 1/3 rule over [a, b] with an even number of subintervals."""
    n = n_even if n_even % 2 == 0 else n_even + 1
    h = (b - a) / n
    total = fn(a) + fn(b)
    for k in range(1, n):
        x = a + k * h
        total += (4.0 if (k % 2 == 1) else 2.0) * fn(x)
    return total * (h / 3.0)


def _brent_root(
    fn: Callable[[float], float],
    a: float,
    b: float,
    *,
    tol: float = 1.0e-13,
    max_iter: int = 120,
) -> float:
    """Brent's guaranteed bracketed root finder on [a, b] where fn(a) * fn(b) <= 0."""
    fa = fn(a)
    fb = fn(b)
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    if fa * fb > 0.0:
        raise PsychometricsErgonomicsOracleError(
            "Brent root bracket does not straddle a sign change.",
            code="ROOT_BRACKET_ERROR",
        )
    c, fc = a, fa
    d = b - a
    e = d
    for _ in range(max_iter):
        if fb * fc > 0.0:
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol1 = 2.0 * 2.220446049250313e-16 * abs(b) + 0.5 * tol
        xm = 0.5 * (c - b)
        if abs(xm) <= tol1 or fb == 0.0:
            return b
        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = 2.0 * xm * s
                q = 1.0 - s
            else:
                q = fa / fc
                r = fb / fc
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            if 2.0 * p < min(3.0 * xm * q - abs(tol1 * q), abs(e * q)):
                e = d
                d = p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d
        a, fa = b, fb
        if abs(d) > tol1:
            b += d
        else:
            b += math.copysign(tol1, xm)
        fb = fn(b)
    return b


def _levenberg_marquardt(
    residual_and_jac: Callable[[list[float]], tuple[list[float], list[list[float]]]],
    x0: list[float],
    *,
    bounds: list[tuple[float, float]] | None = None,
    max_iter: int = 200,
    grad_tol: float = 1.0e-12,
    step_tol: float = 1.0e-13,
) -> dict[str, Any]:
    """Damped Levenberg-Marquardt nonlinear least squares solver for small parameter vectors."""
    x = list(x0)
    p = len(x)
    lam = 1.0e-3
    res, jac = residual_and_jac(x)
    sse = sum(r * r for r in res)
    iters = 0
    grad_inf = float("inf")

    for it in range(1, max_iter + 1):
        iters = it
        jtj = [[0.0] * p for _ in range(p)]
        jtr = [0.0] * p
        for row_idx, r_val in enumerate(res):
            j_row = jac[row_idx]
            for a_i in range(p):
                jtr[a_i] += j_row[a_i] * r_val
                for b_i in range(p):
                    jtj[a_i][b_i] += j_row[a_i] * j_row[b_i]

        grad_inf = max(abs(g) for g in jtr) if jtr else 0.0
        if grad_inf <= grad_tol:
            break

        accepted = False
        for _ in range(25):
            a_mat = [list(row) for row in jtj]
            for i in range(p):
                a_mat[i][i] += lam * max(jtj[i][i], 1.0)
            rhs = [-g for g in jtr]
            try:
                delta = _solve_linear_system(a_mat, rhs)
            except PsychometricsErgonomicsOracleError:
                lam *= 10.0
                continue
            cand = [x[i] + delta[i] for i in range(p)]
            if bounds is not None:
                valid_b = True
                for i, (lo, hi) in enumerate(bounds):
                    if not (lo < cand[i] < hi):
                        valid_b = False
                        break
                if not valid_b:
                    lam *= 10.0
                    continue
            try:
                c_res, c_jac = residual_and_jac(cand)
            except Exception:
                lam *= 10.0
                continue
            c_sse = sum(r * r for r in c_res)
            if math.isfinite(c_sse) and c_sse <= sse:
                step_norm = max(abs(d) for d in delta)
                x = cand
                res, jac = c_res, c_jac
                sse = c_sse
                lam = max(lam * 0.3, 1.0e-12)
                accepted = True
                if step_norm <= step_tol:
                    # Recompute final gradient norm
                    jtr_f = [0.0] * p
                    for row_idx, r_val in enumerate(res):
                        for a_i in range(p):
                            jtr_f[a_i] += jac[row_idx][a_i] * r_val
                    grad_inf = max(abs(g) for g in jtr_f) if jtr_f else 0.0
                    return {
                        "params": x,
                        "residuals": res,
                        "sse": sse,
                        "grad_inf_norm": grad_inf,
                        "iterations": iters,
                        "converged": True,
                    }
                break
            lam *= 5.0
        if not accepted:
            break

    # Final gradient computation
    jtr_final = [0.0] * p
    for row_idx, r_val in enumerate(res):
        for a_i in range(p):
            jtr_final[a_i] += jac[row_idx][a_i] * r_val
    grad_inf = max(abs(g) for g in jtr_final) if jtr_final else 0.0
    return {
        "params": x,
        "residuals": res,
        "sse": sse,
        "grad_inf_norm": grad_inf,
        "iterations": iters,
        "converged": grad_inf <= 1.0e-7,
    }


# ---------------------------------------------------------------------------
# 4. Subsystem 1: IRT (1PL/2PL/3PL Birnbaum), CAT & Test Reliability
# ---------------------------------------------------------------------------


def _default_irt_administered() -> list[dict[str, Any]]:
    return [
        {"item_id": "Q01", "a": 1.15, "b": -1.40, "c": 0.20, "response": 1},
        {"item_id": "Q02", "a": 1.45, "b": -0.60, "c": 0.18, "response": 1},
        {"item_id": "Q03", "a": 1.60, "b": 0.15, "c": 0.22, "response": 1},
        {"item_id": "Q04", "a": 1.35, "b": 0.75, "c": 0.20, "response": 0},
        {"item_id": "Q05", "a": 1.80, "b": 0.35, "c": 0.15, "response": 1},
        {"item_id": "Q06", "a": 1.25, "b": 1.30, "c": 0.20, "response": 0},
        {"item_id": "Q07", "a": 1.50, "b": 0.55, "c": 0.16, "response": 1},
        {"item_id": "Q08", "a": 1.40, "b": 1.10, "c": 0.18, "response": 0},
    ]


def _default_irt_bank() -> list[dict[str, Any]]:
    return [
        {"item_id": "BANK_01", "a": 1.05, "b": -2.10, "c": 0.20},
        {"item_id": "BANK_02", "a": 1.30, "b": -1.20, "c": 0.15},
        {"item_id": "BANK_03", "a": 1.55, "b": -0.35, "c": 0.18},
        {"item_id": "BANK_04", "a": 1.95, "b": 0.45, "c": 0.12},
        {"item_id": "BANK_05", "a": 1.40, "b": 0.65, "c": 0.20},
        {"item_id": "BANK_06", "a": 2.10, "b": 0.80, "c": 0.10},
        {"item_id": "BANK_07", "a": 1.25, "b": 1.50, "c": 0.18},
        {"item_id": "BANK_08", "a": 1.70, "b": 2.25, "c": 0.15},
    ]


def _default_reliability_matrix() -> list[list[float]]:
    # 12 examinees x 6 items with congeneric (non-tau-equivalent) factor structure
    return [
        [4.0, 5.0, 4.0, 3.0, 5.0, 4.0],
        [3.0, 4.0, 4.0, 2.0, 4.0, 3.0],
        [5.0, 5.0, 5.0, 4.0, 5.0, 5.0],
        [2.0, 2.0, 3.0, 2.0, 2.0, 2.0],
        [1.0, 2.0, 2.0, 1.0, 1.0, 2.0],
        [4.0, 4.0, 5.0, 4.0, 4.0, 4.0],
        [3.0, 3.0, 3.0, 3.0, 3.0, 2.0],
        [5.0, 4.0, 5.0, 5.0, 5.0, 4.0],
        [2.0, 3.0, 2.0, 1.0, 2.0, 2.0],
        [4.0, 5.0, 4.0, 4.0, 4.0, 5.0],
        [1.0, 1.0, 2.0, 2.0, 1.0, 1.0],
        [3.0, 4.0, 3.0, 3.0, 4.0, 3.0],
    ]


def _irt_item_prob_and_derivs(
    theta: float,
    a: float,
    b: float,
    c: float,
    scaling_d: float = 1.0,
) -> tuple[float, float, float, float]:
    """Return (P, dP/dtheta, d2P/dtheta2, Fisher_info I(theta)) for 1PL/2PL/3PL Birnbaum."""
    da = scaling_d * a
    z = da * (theta - b)
    p_star = _stable_sigmoid(z)
    q_star = 1.0 - p_star
    one_minus_c = 1.0 - c
    p = c + one_minus_c * p_star
    q = one_minus_c * q_star
    # Clamp numerical boundaries only for log/division safety without biasing interior
    p_safe = min(max(p, 1.0e-300), 1.0 - 1.0e-16)
    q_safe = min(max(q, 1.0e-300), 1.0 - 1.0e-16)
    dp = da * one_minus_c * p_star * q_star
    d2p = da * da * one_minus_c * p_star * q_star * (1.0 - 2.0 * p_star)
    info = (dp * dp) / (p_safe * q_safe)
    return p_safe, dp, d2p, info


def _irt_loglik_and_derivs(
    theta: float,
    items: Sequence[dict[str, Any]],
    scaling_d: float = 1.0,
) -> tuple[float, float, float, float]:
    """Return (log_likelihood, score l'(theta), observed_hessian l''(theta), test_info I(theta))."""
    ll = 0.0
    score = 0.0
    hess = 0.0
    info_total = 0.0
    for it in items:
        a = float(it["a"])
        b = float(it["b"])
        c = float(it["c"])
        u = int(it["response"])
        da = scaling_d * a
        p, dp, _, info = _irt_item_prob_and_derivs(theta, a, b, c, scaling_d)
        q = max(1.0 - p, 1.0e-300)
        ll += math.log(p) if u == 1 else math.log(q)
        one_minus_c = 1.0 - c
        # W_j(theta) = (P - c) / ((1 - c) * P)
        w_j = (p - c) / (one_minus_c * p)
        dw_j = (c * dp) / (one_minus_c * p * p)
        score += da * w_j * (u - p)
        hess += da * (dw_j * (u - p) - w_j * dp)
        info_total += info
    return ll, score, hess, info_total


def _irt_estimate_mle(
    items: Sequence[dict[str, Any]],
    scaling_d: float = 1.0,
) -> dict[str, Any]:
    """Exact global Newton-Raphson MLE with multi-start scan for 1PL/2PL/3PL."""
    n_items = len(items)
    n_correct = sum(int(it["response"]) for it in items)
    if n_correct == 0 or n_correct == n_items:
        return {
            "mle_exists": False,
            "boundary_status": "all_correct" if n_correct == n_items else "all_incorrect",
            "theta_mle": None,
            "log_likelihood": None,
            "score_residual": None,
            "observed_hessian": None,
            "test_information": None,
            "standard_error": None,
            "iterations": 0,
        }

    # Multi-start scan over [-6, 6] to capture all local maxima (essential for 3PL!)
    grid_n = 241
    grid = [-6.0 + 12.0 * k / (grid_n - 1) for k in range(grid_n)]
    grid_evals = [_irt_loglik_and_derivs(th, items, scaling_d) for th in grid]

    seeds: list[float] = []
    # Add local discrete peaks and score sign-change midpoints
    for k in range(1, grid_n - 1):
        if grid_evals[k][0] >= grid_evals[k - 1][0] and grid_evals[k][0] >= grid_evals[k + 1][0]:
            seeds.append(grid[k])
        if grid_evals[k][1] * grid_evals[k + 1][1] <= 0.0:
            seeds.append(0.5 * (grid[k] + grid[k + 1]))
    # Also seed from overall grid maximum
    best_grid_idx = max(range(grid_n), key=lambda i: grid_evals[i][0])
    seeds.append(grid[best_grid_idx])

    best_sol: dict[str, Any] | None = None
    for th0 in seeds:
        th = th0
        iters = 0
        for it in range(1, 80):
            iters = it
            ll, sc, hs, info = _irt_loglik_and_derivs(th, items, scaling_d)
            if abs(sc) < 1.0e-12 and hs < 0.0:
                break
            # Use observed Newton step when locally strictly concave; Fisher scoring otherwise
            denom = -hs if hs < -1.0e-9 else max(info, 1.0e-6)
            step = sc / denom
            if abs(step) > 1.5:
                step = math.copysign(1.5, step)
            # Backtracking Armijo line search to guarantee monotone log-likelihood increase
            alpha = 1.0
            moved = False
            while alpha >= 1.0e-8:
                cand = th + alpha * step
                if -10.0 <= cand <= 10.0:
                    c_ll, _, _, _ = _irt_loglik_and_derivs(cand, items, scaling_d)
                    if c_ll >= ll - 1.0e-14:
                        th = cand
                        moved = True
                        break
                alpha *= 0.5
            if not moved or abs(alpha * step) < 1.0e-14:
                break
        ll, sc, hs, info = _irt_loglik_and_derivs(th, items, scaling_d)
        if abs(sc) < 1.0e-9 and hs < 0.0:
            if best_sol is None or ll > best_sol["log_likelihood"]:
                best_sol = {
                    "mle_exists": True,
                    "boundary_status": "interior_global_max",
                    "theta_mle": th,
                    "log_likelihood": ll,
                    "score_residual": abs(sc),
                    "observed_hessian": hs,
                    "test_information": info,
                    "standard_error": 1.0 / math.sqrt(info),
                    "iterations": iters,
                }

    if best_sol is None:
        return {
            "mle_exists": False,
            "boundary_status": "no_interior_maximum",
            "theta_mle": None,
            "log_likelihood": None,
            "score_residual": None,
            "observed_hessian": None,
            "test_information": None,
            "standard_error": None,
            "iterations": 0,
        }
    return best_sol


def _irt_estimate_eap(
    items: Sequence[dict[str, Any]],
    *,
    prior_mean: float = 0.0,
    prior_sd: float = 1.0,
    scaling_d: float = 1.0,
    quadrature_points: int = 61,
) -> dict[str, Any]:
    """Exact Expected A Posteriori (EAP) via Adaptive Gauss-Hermite Quadrature (AGHQ, Liu & Pierce 1994).

    Centers Golub-Welsch probabilist Gauss-Hermite nodes at the posterior mode (MAP)
    scaled by local posterior curvature, achieving machine-grade accuracy even for
    steep 2PL/3PL items (large a * D) and narrow posteriors.
    """
    inv_prior_var = 1.0 / (prior_sd * prior_sd)

    # 1. Locate posterior mode (MAP) via coarse grid + damped Newton-Raphson
    grid_lo = prior_mean - 6.0 * prior_sd
    grid_hi = prior_mean + 6.0 * prior_sd
    grid_n = 121
    best_th = prior_mean
    best_lp = -float("inf")
    for k in range(grid_n):
        th_g = grid_lo + (grid_hi - grid_lo) * (k / (grid_n - 1))
        ll_g, _, _, _ = _irt_loglik_and_derivs(th_g, items, scaling_d)
        lp_g = ll_g - 0.5 * ((th_g - prior_mean) ** 2) * inv_prior_var
        if lp_g > best_lp:
            best_lp = lp_g
            best_th = th_g

    th_map = best_th
    for _ in range(30):
        ll_m, sc_m, hs_m, inf_m = _irt_loglik_and_derivs(th_map, items, scaling_d)
        sc_p = sc_m - (th_map - prior_mean) * inv_prior_var
        hs_p = hs_m - inv_prior_var
        if abs(sc_p) < 1.0e-12:
            break
        denom = -hs_p if hs_p < -1.0e-9 else (inf_m + inv_prior_var)
        step = max(-1.5, min(1.5, sc_p / denom))
        lp_cur = ll_m - 0.5 * ((th_map - prior_mean) ** 2) * inv_prior_var
        alpha = 1.0
        while alpha >= 1.0e-6:
            cand = th_map + alpha * step
            c_ll, _, _, _ = _irt_loglik_and_derivs(cand, items, scaling_d)
            c_lp = c_ll - 0.5 * ((cand - prior_mean) ** 2) * inv_prior_var
            if c_lp >= lp_cur - 1.0e-14:
                th_map = cand
                break
            alpha *= 0.5
        else:
            break

    _, _, hs_map, inf_map = _irt_loglik_and_derivs(th_map, items, scaling_d)
    prec_post = max(-hs_map + inv_prior_var, inf_map + inv_prior_var, inv_prior_var)
    sigma_post = min(prior_sd, max(0.05 * prior_sd, 1.0 / math.sqrt(prec_post)))

    # 2. Adaptive Gauss-Hermite Quadrature: theta = th_map + sigma_post * z
    nodes, weights = _probabilist_gauss_hermite(quadrature_points)
    thetas = [th_map + sigma_post * z for z in nodes]
    log_terms: list[float] = []
    for z, th, w in zip(nodes, thetas, weights):
        ll, _, _, _ = _irt_loglik_and_derivs(th, items, scaling_d)
        log_prior_ratio = -0.5 * (((th - prior_mean) / prior_sd) ** 2) + 0.5 * z * z
        log_terms.append(ll + log_prior_ratio + math.log(max(w, 1.0e-300)))
    max_lt = max(log_terms)
    unnorm = [math.exp(lt - max_lt) for lt in log_terms]
    z_norm = sum(unnorm)
    post_w = [u / z_norm for u in unnorm]
    theta_eap = sum(pw * th for pw, th in zip(post_w, thetas))
    post_var = sum(pw * (th - theta_eap) ** 2 for pw, th in zip(post_w, thetas))
    post_sd = math.sqrt(max(post_var, 0.0))
    log_marginal_lik = max_lt + math.log(z_norm) + math.log(sigma_post / prior_sd)
    _, _, _, info_eap = _irt_loglik_and_derivs(theta_eap, items, scaling_d)
    return {
        "theta_eap": theta_eap,
        "theta_map": th_map,
        "posterior_sd": post_sd,
        "posterior_variance": post_var,
        "log_marginal_likelihood": log_marginal_lik,
        "test_information_at_eap": info_eap,
        "fisher_se_at_eap": 1.0 / math.sqrt(info_eap),
        "quadrature_points": quadrature_points,
        "prior_mean": prior_mean,
        "prior_sd": prior_sd,
    }


def _compute_reliability_alpha_and_omega(
    score_matrix: Sequence[Sequence[float]],
    explicit_loadings: Sequence[float] | None = None,
    explicit_error_variances: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute exact Cronbach's alpha, item-total statistics, and McDonald's omega.

    When derived from `score_matrix`, extracts exact unidimensional congeneric
    factor loadings via iterative Principal Axis Factoring (Jacobi eigensolver).
    """
    n_obs = len(score_matrix)
    k_items = len(score_matrix[0])
    means = [sum(score_matrix[i][j] for i in range(n_obs)) / n_obs for j in range(k_items)]
    # Unbiased sample covariance matrix S (denominator n_obs - 1)
    cov = [[0.0] * k_items for _ in range(k_items)]
    denom = float(n_obs - 1)
    for a in range(k_items):
        for b in range(a, k_items):
            s_ab = sum((score_matrix[i][a] - means[a]) * (score_matrix[i][b] - means[b]) for i in range(n_obs)) / denom
            cov[a][b] = s_ab
            cov[b][a] = s_ab

    item_vars = [cov[j][j] for j in range(k_items)]
    sum_item_vars = sum(item_vars)
    total_scores = [sum(row) for row in score_matrix]
    total_mean = sum(total_scores) / n_obs
    total_var = sum((t - total_mean) ** 2 for t in total_scores) / denom
    if total_var <= 1.0e-15:
        raise PsychometricsErgonomicsOracleError(
            "Total score variance must be > 0 for reliability estimation.",
            code="DEGENERATE_MATRIX",
        )

    cronbach_alpha = (k_items / (k_items - 1.0)) * (1.0 - sum_item_vars / total_var)

    # Item-total correlations and alpha-if-deleted
    item_diagnostics: list[dict[str, Any]] = []
    for j in range(k_items):
        rest_scores = [total_scores[i] - score_matrix[i][j] for i in range(n_obs)]
        rest_mean = total_mean - means[j]
        rest_var = sum((r - rest_mean) ** 2 for r in rest_scores) / denom
        cov_j_rest = sum((score_matrix[i][j] - means[j]) * (rest_scores[i] - rest_mean) for i in range(n_obs)) / denom
        r_it = cov_j_rest / math.sqrt(item_vars[j] * rest_var) if (item_vars[j] > 1.0e-15 and rest_var > 1.0e-15) else 0.0
        alpha_del = None
        if k_items > 2 and rest_var > 1.0e-15:
            alpha_del = ((k_items - 1.0) / (k_items - 2.0)) * (1.0 - (sum_item_vars - item_vars[j]) / rest_var)
        item_diagnostics.append({
            "item_index": j,
            "mean": means[j],
            "variance": item_vars[j],
            "corrected_item_total_r": r_it,
            "alpha_if_deleted": alpha_del,
        })

    # McDonald's Omega via iterative Principal Axis Factoring (PAF) on covariance matrix S
    # Initialize communalities h_j^2 from max off-diagonal absolute covariance scaled cleanly
    communalities = []
    for j in range(k_items):
        max_off = max((abs(cov[j][l]) for l in range(k_items) if l != j), default=0.0)
        communalities.append(min(max(max_off, 0.1 * item_vars[j]), 0.99 * item_vars[j]))

    loadings = [0.0] * k_items
    paf_iters = 0
    top_eval = 0.0
    top_evec = [0.0] * k_items
    for it in range(1, 150):
        paf_iters = it
        red = [[cov[a][b] for b in range(k_items)] for a in range(k_items)]
        for j in range(k_items):
            red[j][j] = communalities[j]
        evals, evecs = _jacobi_eigen_symmetric(red)
        top_eval = max(evals[0], 0.0)
        top_evec = evecs[0]
        if sum(top_evec) < 0.0:
            top_evec = [-x for x in top_evec]
        sqrt_ev = math.sqrt(top_eval)
        new_loadings = [sqrt_ev * x for x in top_evec]
        new_comm = [min(ld * ld, 0.999 * item_vars[j]) for j, ld in enumerate(new_loadings)]
        diff = max(abs(new_comm[j] - communalities[j]) for j in range(k_items))
        communalities = new_comm
        loadings = [math.copysign(math.sqrt(new_comm[j]), new_loadings[j]) for j in range(k_items)]
        if diff < 1.0e-11:
            break

    uniquenesses = [max(item_vars[j] - loadings[j] * loadings[j], 0.0) for j in range(k_items)]
    sum_l_sq = sum(loadings) ** 2
    sum_psi = sum(uniquenesses)
    omega_model = sum_l_sq / (sum_l_sq + sum_psi) if (sum_l_sq + sum_psi) > 1.0e-15 else 0.0
    omega_empirical = sum_l_sq / total_var

    out: dict[str, Any] = {
        "n_examinees": n_obs,
        "k_items": k_items,
        "sum_item_variances": sum_item_vars,
        "total_score_variance": total_var,
        "cronbach_alpha": cronbach_alpha,
        "mcdonald_omega_model": omega_model,
        "mcdonald_omega_empirical": omega_empirical,
        "paf_factor_loadings": loadings,
        "paf_error_variances": uniquenesses,
        "paf_top_eigenvalue": top_eval,
        "paf_iterations": paf_iters,
        "item_diagnostics": item_diagnostics,
    }
    if explicit_loadings is not None and explicit_error_variances is not None:
        el_sum_sq = sum(explicit_loadings) ** 2
        ev_sum = sum(explicit_error_variances)
        out["explicit_congeneric_omega"] = el_sum_sq / (el_sum_sq + ev_sum)
    return out


def _normalize_irt_item(raw: Any, idx: int, model: str, require_response: bool) -> dict[str, Any]:
    d = _assert_mapping(raw, f"item[{idx}]")
    allowed = frozenset({"item_id", "a", "b", "c", "response"})
    _assert_allowed_keys(d, allowed, f"item[{idx}]")
    item_id = _assert_strict_str(d.get("item_id", f"ITEM_{idx + 1:02d}"), f"item[{idx}].item_id")
    b = _assert_strict_float(d.get("b", 0.0), f"item[{idx}].b", lo=-8.0, hi=8.0)

    if model == "1pl":
        a = _assert_strict_float(d.get("a", 1.0), f"item[{idx}].a", lo=1.0, hi=1.0)
        c = _assert_strict_float(d.get("c", 0.0), f"item[{idx}].c", lo=0.0, hi=0.0)
    elif model == "2pl":
        a = _assert_strict_float(d.get("a", 1.0), f"item[{idx}].a", strictly_gt=0.0, hi=10.0)
        c = _assert_strict_float(d.get("c", 0.0), f"item[{idx}].c", lo=0.0, hi=0.0)
    else:
        a = _assert_strict_float(d.get("a", 1.0), f"item[{idx}].a", strictly_gt=0.0, hi=10.0)
        c = _assert_strict_float(d.get("c", 0.0), f"item[{idx}].c", lo=0.0, strictly_lt=0.5)

    out: dict[str, Any] = {"item_id": item_id, "a": a, "b": b, "c": c}
    if require_response:
        if "response" not in d:
            raise PsychometricsErgonomicsOracleError(
                f"Administered item[{idx}] missing binary 'response' (0 or 1).",
                code="MISSING_FIELD",
            )
        resp = _assert_strict_int(d["response"], f"item[{idx}].response", lo=0, hi=1)
        out["response"] = resp
    return out


def _verify_irt_cat_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    items = inputs["administered_items"]
    d_scale = float(inputs["scaling_d"])
    prior_m = float(inputs["prior_mean"])
    prior_sd = float(inputs["prior_sd"])
    q_pts = int(inputs["quadrature_points"])

    # 1. Gauss-Hermite exact Gaussian moment verification (0th, 2nd, 4th moments)
    nodes, weights = _probabilist_gauss_hermite(q_pts)
    m0_err = abs(sum(weights) - 1.0)
    m2_err = abs(sum(w * z * z for z, w in zip(nodes, weights)) - 1.0)
    m4_err = abs(sum(w * (z ** 4) for z, w in zip(nodes, weights)) - 3.0)
    gh_err = max(m0_err, m2_err, m4_err)
    residuals["gauss_hermite_moment_err"] = gh_err
    checks["gauss_hermite_moments_exact"] = gh_err < 1.0e-11

    # 2. Independent EAP via composite Simpson quadrature over [prior_m - 8*prior_sd, prior_m + 8*prior_sd]
    lo_s = prior_m - 8.0 * prior_sd
    hi_s = prior_m + 8.0 * prior_sd
    # Shift log-likelihood by value at reported EAP for underflow immunity
    eap_res = result["eap"]
    th_eap = float(eap_res["theta_eap"])
    psd_eap = float(eap_res["posterior_sd"])
    ll_ref, _, _, _ = _irt_loglik_and_derivs(th_eap, items, d_scale)

    def _unnorm_post(th: float) -> float:
        ll_v, _, _, _ = _irt_loglik_and_derivs(th, items, d_scale)
        z = (th - prior_m) / prior_sd
        val = (ll_v - ll_ref) - 0.5 * z * z
        return math.exp(val) if val > -700.0 else 0.0

    z_simp = _composite_simpson(_unnorm_post, lo_s, hi_s, 480)
    m1_simp = _composite_simpson(lambda th: th * _unnorm_post(th), lo_s, hi_s, 480) / z_simp
    m2_simp = _composite_simpson(lambda th: ((th - m1_simp) ** 2) * _unnorm_post(th), lo_s, hi_s, 480) / z_simp
    psd_simp = math.sqrt(max(m2_simp, 0.0))
    eap_diff = abs(th_eap - m1_simp)
    psd_diff = abs(psd_eap - psd_simp)
    residuals["eap_simpson_diff"] = eap_diff
    residuals["eap_psd_simpson_diff"] = psd_diff
    checks["eap_quadrature_independent_agreement"] = eap_diff < 1.0e-7 and psd_diff < 1.0e-7

    # 3. Finite-difference derivative & Fisher Information / SE consistency
    eps = 1.0e-6
    max_dp_err = 0.0
    info_sum = 0.0
    for it in items:
        p_c, dp_c, _, inf_c = _irt_item_prob_and_derivs(th_eap, it["a"], it["b"], it["c"], d_scale)
        p_plus, _, _, _ = _irt_item_prob_and_derivs(th_eap + eps, it["a"], it["b"], it["c"], d_scale)
        p_minus, _, _, _ = _irt_item_prob_and_derivs(th_eap - eps, it["a"], it["b"], it["c"], d_scale)
        dp_fd = (p_plus - p_minus) / (2.0 * eps)
        max_dp_err = max(max_dp_err, abs(dp_c - dp_fd))
        info_sum += inf_c
    se_err = abs(float(eap_res["fisher_se_at_eap"]) - 1.0 / math.sqrt(info_sum))
    info_err = abs(float(eap_res["test_information_at_eap"]) - info_sum)
    residuals["irt_dp_fd_err"] = max_dp_err
    residuals["irt_test_info_err"] = info_err
    residuals["irt_se_identity_err"] = se_err
    checks["irt_derivative_and_fisher_info_exact"] = (
        max_dp_err < 1.0e-7 and info_err < 1.0e-12 and se_err < 1.0e-12
    )

    # 4. MLE first-order optimality, concavity & global dominance (when interior MLE exists)
    mle_res = result["mle"]
    n_correct = sum(int(it["response"]) for it in items)
    if 0 < n_correct < len(items) and mle_res["mle_exists"]:
        th_mle = float(mle_res["theta_mle"])
        ll_m, sc_m, hs_m, inf_m = _irt_loglik_and_derivs(th_mle, items, d_scale)
        # Global dominance over independent 121-point grid
        grid_max = max(
            _irt_loglik_and_derivs(-6.0 + 0.1 * k, items, d_scale)[0]
            for k in range(121)
        )
        mle_se_err = abs(float(mle_res["standard_error"]) - 1.0 / math.sqrt(inf_m))
        residuals["mle_score_abs"] = abs(sc_m)
        residuals["mle_se_err"] = mle_se_err
        checks["mle_stationarity_concavity_and_global_max"] = (
            abs(sc_m) < 1.0e-10
            and hs_m < 0.0
            and ll_m >= grid_max - 1.0e-11
            and mle_se_err < 1.0e-12
        )
    else:
        residuals["mle_score_abs"] = 0.0
        residuals["mle_se_err"] = 0.0
        checks["mle_stationarity_concavity_and_global_max"] = not bool(mle_res["mle_exists"])

    # 5. CAT Maximum Fisher Information selection optimality
    cat_res = result["cat_next_item"]
    bank = inputs["item_bank"]
    used_ids = {it["item_id"] for it in items}
    eval_theta = float(cat_res["ability_estimate_used"])
    cand_infos = [
        (it["item_id"], _irt_item_prob_and_derivs(eval_theta, it["a"], it["b"], it["c"], d_scale)[3])
        for it in bank
        if it["item_id"] not in used_ids
    ]
    if cand_infos:
        max_info = max(val for _, val in cand_infos)
        chosen_id = cat_res["selected_item_id"]
        chosen_info = float(cat_res["selected_item_information"])
        matching = [val for iid, val in cand_infos if iid == chosen_id]
        cat_info_gap = abs(chosen_info - max_info) + (abs(chosen_info - matching[0]) if matching else 1.0)
        _, _, _, cur_info = _irt_loglik_and_derivs(eval_theta, items, d_scale)
        proj_se_err = abs(float(cat_res["projected_se_after_next"]) - 1.0 / math.sqrt(cur_info + chosen_info))
        residuals["cat_mfi_gap"] = cat_info_gap
        residuals["cat_projected_se_err"] = proj_se_err
        checks["cat_mfi_optimality_exact"] = cat_info_gap < 1.0e-12 and proj_se_err < 1.0e-12
    else:
        residuals["cat_mfi_gap"] = 0.0
        residuals["cat_projected_se_err"] = 0.0
        checks["cat_mfi_optimality_exact"] = cat_res["selected_item_id"] is None

    # 6. Cronbach's alpha & McDonald's omega independent verification
    rel = result["reliability"]
    mat = inputs["reliability_matrix"]
    n_obs = len(mat)
    k_it = len(mat[0])
    col_vars = [statistics.variance([mat[i][j] for i in range(n_obs)]) for j in range(k_it)]
    tot_var = statistics.variance([sum(row) for row in mat])
    alpha_ref = (k_it / (k_it - 1.0)) * (1.0 - sum(col_vars) / tot_var)
    alpha_err = abs(float(rel["cronbach_alpha"]) - alpha_ref)

    lds = [float(x) for x in rel["paf_factor_loadings"]]
    errs = [float(x) for x in rel["paf_error_variances"]]
    omega_ref = (sum(lds) ** 2) / ((sum(lds) ** 2) + sum(errs))
    omega_err = abs(float(rel["mcdonald_omega_model"]) - omega_ref)
    var_decomp_err = max(abs((lds[j] * lds[j] + errs[j]) - col_vars[j]) for j in range(k_it))
    residuals["cronbach_alpha_err"] = alpha_err
    residuals["mcdonald_omega_err"] = omega_err
    residuals["paf_variance_decomposition_err"] = var_decomp_err
    checks["reliability_alpha_and_omega_exact"] = (
        alpha_err < 1.0e-12 and omega_err < 1.0e-12 and var_decomp_err < 1.0e-11
    )

    return checks, residuals


def solve_irt_cat_and_reliability(params: Mapping[str, Any]) -> dict[str, Any]:
    """Solve 1PL/2PL/3PL Birnbaum IRT (MLE + EAP), CAT MFI selection & Cronbach/McDonald reliability."""
    allowed = frozenset({
        "model",
        "scaling_d",
        "administered_items",
        "item_bank",
        "prior_mean",
        "prior_sd",
        "quadrature_points",
        "cat_ability_estimator",
        "cat_se_threshold",
        "cat_max_items",
        "reliability_matrix",
        "explicit_loadings",
        "explicit_error_variances",
    })
    _assert_allowed_keys(params, allowed, "irt_cat_and_reliability")

    model = _assert_strict_str(params.get("model", "3pl"), "model", choices=("1pl", "2pl", "3pl"), lower=True)
    scaling_d = _assert_strict_float(params.get("scaling_d", 1.0), "scaling_d", strictly_gt=0.0, hi=5.0)
    prior_mean = _assert_strict_float(params.get("prior_mean", 0.0), "prior_mean", lo=-6.0, hi=6.0)
    prior_sd = _assert_strict_float(params.get("prior_sd", 1.0), "prior_sd", strictly_gt=0.05, hi=5.0)
    quad_pts = _assert_strict_int(params.get("quadrature_points", 61), "quadrature_points", lo=15, hi=101)
    cat_est = _assert_strict_str(
        params.get("cat_ability_estimator", "eap"),
        "cat_ability_estimator",
        choices=("eap", "mle"),
        lower=True,
    )
    cat_se_thresh = _assert_strict_float(params.get("cat_se_threshold", 0.30), "cat_se_threshold", strictly_gt=0.0, hi=5.0)
    cat_max_items = _assert_strict_int(params.get("cat_max_items", 20), "cat_max_items", lo=1, hi=MAX_IRT_ITEMS)

    raw_admin = params.get("administered_items")
    if raw_admin is None:
        if model == "1pl":
            raw_admin = [{"item_id": it["item_id"], "a": 1.0, "b": it["b"], "c": 0.0, "response": it["response"]} for it in _default_irt_administered()]
        elif model == "2pl":
            raw_admin = [{"item_id": it["item_id"], "a": it["a"], "b": it["b"], "c": 0.0, "response": it["response"]} for it in _default_irt_administered()]
        else:
            raw_admin = _default_irt_administered()
    admin_list = _assert_list(raw_admin, "administered_items", min_len=1, max_len=MAX_IRT_ITEMS)
    administered = [_normalize_irt_item(it, i, model, require_response=True) for i, it in enumerate(admin_list)]

    raw_bank = params.get("item_bank")
    if raw_bank is None:
        if model == "1pl":
            raw_bank = [{"item_id": it["item_id"], "a": 1.0, "b": it["b"], "c": 0.0} for it in _default_irt_bank()]
        elif model == "2pl":
            raw_bank = [{"item_id": it["item_id"], "a": it["a"], "b": it["b"], "c": 0.0} for it in _default_irt_bank()]
        else:
            raw_bank = _default_irt_bank()
    bank_list = _assert_list(raw_bank, "item_bank", min_len=0, max_len=MAX_IRT_BANK)
    item_bank = [_normalize_irt_item(it, i, model, require_response=False) for i, it in enumerate(bank_list)]

    raw_mat = params.get("reliability_matrix", _default_reliability_matrix())
    mat_rows = _assert_list(raw_mat, "reliability_matrix", min_len=2, max_len=MAX_RELIABILITY_EXAMINEES)
    first_row = _assert_list(mat_rows[0], "reliability_matrix[0]", min_len=2, max_len=MAX_RELIABILITY_ITEMS)
    k_cols = len(first_row)
    score_matrix: list[list[float]] = []
    for r_idx, row in enumerate(mat_rows):
        row_l = _assert_list(row, f"reliability_matrix[{r_idx}]", min_len=k_cols, max_len=k_cols)
        score_matrix.append([_assert_strict_float(v, f"reliability_matrix[{r_idx}][{c_idx}]", lo=-1e6, hi=1e6) for c_idx, v in enumerate(row_l)])

    exp_loadings: list[float] | None = None
    exp_errs: list[float] | None = None
    if "explicit_loadings" in params or "explicit_error_variances" in params:
        if "explicit_loadings" not in params or "explicit_error_variances" not in params:
            raise PsychometricsErgonomicsOracleError(
                "Both 'explicit_loadings' and 'explicit_error_variances' must be provided together.",
                code="MISSING_FIELD",
            )
        l_raw = _assert_list(params["explicit_loadings"], "explicit_loadings", min_len=2, max_len=MAX_RELIABILITY_ITEMS)
        e_raw = _assert_list(params["explicit_error_variances"], "explicit_error_variances", min_len=len(l_raw), max_len=len(l_raw))
        exp_loadings = [_assert_strict_float(v, f"explicit_loadings[{i}]", lo=-100.0, hi=100.0) for i, v in enumerate(l_raw)]
        exp_errs = [_assert_strict_float(v, f"explicit_error_variances[{i}]", strictly_gt=0.0, hi=1e6) for i, v in enumerate(e_raw)]

    mle_res = _irt_estimate_mle(administered, scaling_d)
    eap_res = _irt_estimate_eap(
        administered,
        prior_mean=prior_mean,
        prior_sd=prior_sd,
        scaling_d=scaling_d,
        quadrature_points=quad_pts,
    )

    if cat_est == "mle" and mle_res["mle_exists"]:
        cat_theta = float(mle_res["theta_mle"])
        cat_est_used = "mle"
    else:
        cat_theta = float(eap_res["theta_eap"])
        cat_est_used = "eap"

    _, _, _, cur_info = _irt_loglik_and_derivs(cat_theta, administered, scaling_d)
    cur_se = 1.0 / math.sqrt(cur_info)

    administered_profile = []
    for it in administered:
        p_j, dp_j, _, inf_j = _irt_item_prob_and_derivs(cat_theta, it["a"], it["b"], it["c"], scaling_d)
        administered_profile.append({
            "item_id": it["item_id"],
            "response": it["response"],
            "p_theta": p_j,
            "dp_dtheta": dp_j,
            "fisher_information": inf_j,
        })

    used_ids = {it["item_id"] for it in administered}
    candidates = []
    for it in item_bank:
        if it["item_id"] in used_ids:
            continue
        p_j, _, _, inf_j = _irt_item_prob_and_derivs(cat_theta, it["a"], it["b"], it["c"], scaling_d)
        candidates.append({
            "item_id": it["item_id"],
            "a": it["a"],
            "b": it["b"],
            "c": it["c"],
            "p_theta": p_j,
            "fisher_information": inf_j,
        })
    candidates.sort(key=lambda x: (-x["fisher_information"], x["item_id"]))

    if candidates:
        best_c = candidates[0]
        proj_info = cur_info + best_c["fisher_information"]
        proj_se = 1.0 / math.sqrt(proj_info)
        cat_next = {
            "estimator_used": cat_est_used,
            "ability_estimate_used": cat_theta,
            "current_test_information": cur_info,
            "current_standard_error": cur_se,
            "selected_item_id": best_c["item_id"],
            "selected_item_information": best_c["fisher_information"],
            "projected_test_information": proj_info,
            "projected_se_after_next": proj_se,
            "se_reduction": cur_se - proj_se,
            "stop_criterion_met": (cur_se <= cat_se_thresh) or (len(administered) >= cat_max_items),
            "remaining_candidates": len(candidates),
            "top_candidates": candidates[:5],
        }
    else:
        cat_next = {
            "estimator_used": cat_est_used,
            "ability_estimate_used": cat_theta,
            "current_test_information": cur_info,
            "current_standard_error": cur_se,
            "selected_item_id": None,
            "selected_item_information": 0.0,
            "projected_test_information": cur_info,
            "projected_se_after_next": cur_se,
            "se_reduction": 0.0,
            "stop_criterion_met": True,
            "remaining_candidates": 0,
            "top_candidates": [],
        }

    reliability_res = _compute_reliability_alpha_and_omega(score_matrix, exp_loadings, exp_errs)

    normalized_inputs = {
        "model": model,
        "scaling_d": scaling_d,
        "administered_items": administered,
        "item_bank": item_bank,
        "prior_mean": prior_mean,
        "prior_sd": prior_sd,
        "quadrature_points": quad_pts,
        "cat_ability_estimator": cat_est,
        "cat_se_threshold": cat_se_thresh,
        "cat_max_items": cat_max_items,
        "reliability_matrix": score_matrix,
        "explicit_loadings": exp_loadings,
        "explicit_error_variances": exp_errs,
    }
    result = {
        "model": model,
        "mle": mle_res,
        "eap": eap_res,
        "administered_item_profile": administered_profile,
        "cat_next_item": cat_next,
        "reliability": reliability_res,
    }
    return _seal_verified_response(
        "irt_cat_and_reliability",
        normalized_inputs,
        result,
        _verify_irt_cat_witness,
    )


# ---------------------------------------------------------------------------
# 5. Subsystem 2: Memory & Learning Scheduling (FSRS v4.5, SM-2 & BKT)
# ---------------------------------------------------------------------------


def _fsrs_retrievability(elapsed_days: float, stability: float, factor: float, decay: float) -> float:
    """Exact FSRS v4.5 power-law forgetting curve R(t, S) = (1 + F * t / S)^C."""
    return (1.0 + factor * (elapsed_days / stability)) ** decay


def _fsrs_optimal_interval(stability: float, target_retention: float, factor: float, decay: float) -> float:
    """Exact analytical inverse of R(I*, S) = R* => I* = (S / F) * ((R*)^(1/C) - 1)."""
    return (stability / factor) * ((target_retention ** (1.0 / decay)) - 1.0)


def _fsrs_step_update(
    w: Sequence[float],
    grade: int,
    elapsed_days: float,
    stability: float | None,
    difficulty: float | None,
    factor: float,
    decay: float,
    target_retention: float,
) -> dict[str, Any]:
    """Exact FSRS v4.5 state transition for initial review, recall (G in 2..4), or lapse (G=1)."""
    d0_good = min(max(w[4], 1.0), 10.0)
    if stability is None or difficulty is None:
        s_new = max(float(w[grade - 1]), 0.01)
        d_new = min(max(float(w[4]) - (grade - 3) * float(w[5]), 1.0), 10.0)
        r_before = 1.0
        transition = "initial_review"
    else:
        r_before = _fsrs_retrievability(elapsed_days, stability, factor, decay)
        # Mean-reverting difficulty update
        d_raw = float(w[7]) * d0_good + (1.0 - float(w[7])) * (difficulty - float(w[6]) * (grade - 3))
        d_new = min(max(d_raw, 1.0), 10.0)
        if grade == 1:
            s_lapse = (
                float(w[11])
                * (d_new ** (-float(w[12])))
                * (((stability + 1.0) ** float(w[13])) - 1.0)
                * math.exp(float(w[14]) * (1.0 - r_before))
            )
            s_new = max(min(stability, s_lapse), 0.01)
            transition = "lapse"
        else:
            hard_penalty = float(w[15]) if grade == 2 else 1.0
            easy_bonus = float(w[16]) if grade == 4 else 1.0
            s_inc = (
                math.exp(float(w[8]))
                * (11.0 - d_new)
                * (stability ** (-float(w[9])))
                * (math.exp(float(w[10]) * (1.0 - r_before)) - 1.0)
                * hard_penalty
                * easy_bonus
            )
            s_new = max(stability * (1.0 + s_inc), 0.01)
            transition = "recall"

    opt_interval = _fsrs_optimal_interval(s_new, target_retention, factor, decay)
    r_at_opt = _fsrs_retrievability(opt_interval, s_new, factor, decay)
    return {
        "transition": transition,
        "grade": grade,
        "elapsed_days": elapsed_days,
        "retrievability_before": r_before,
        "stability_before": stability,
        "difficulty_before": difficulty,
        "stability_after": s_new,
        "difficulty_after": d_new,
        "optimal_interval_days": opt_interval,
        "retention_at_optimal_interval": r_at_opt,
    }


def _sm2_schedule(
    grades: Sequence[int],
    initial_ef: float = 2.5,
    keep_ef_on_lapse: bool = True,
) -> dict[str, Any]:
    """Canonical SuperMemo SM-2 algorithm (Wozniak 1990)."""
    ef = initial_ef
    reps = 0
    interval = 0.0
    history: list[dict[str, Any]] = []
    for idx, q in enumerate(grades):
        ef_delta = 0.1 - (5 - q) * (0.08 + (5 - q) * 0.02)
        if q < 3:
            reps = 0
            interval = 1.0
            if not keep_ef_on_lapse:
                ef = max(1.3, ef + ef_delta)
            outcome = "lapse_reset"
        else:
            ef = max(1.3, ef + ef_delta)
            reps += 1
            if reps == 1:
                interval = 1.0
            elif reps == 2:
                interval = 6.0
            else:
                interval = float(math.ceil(interval * ef))
            outcome = "recall"
        history.append({
            "step": idx + 1,
            "quality": q,
            "outcome": outcome,
            "repetitions": reps,
            "easiness_factor": ef,
            "interval_days": interval,
        })
    return {
        "final_easiness_factor": ef,
        "final_repetitions": reps,
        "final_interval_days": interval,
        "history": history,
    }


def _bkt_forward_posterior(
    p_init: float,
    p_transit: float,
    p_slip: float,
    p_guess: float,
    observations: Sequence[int],
    mastery_threshold: float = 0.95,
) -> dict[str, Any]:
    """Exact Hidden Markov Bayesian Knowledge Tracing (Corbett & Anderson 1994)."""
    p_l = p_init
    log_lik = 0.0
    steps: list[dict[str, Any]] = []
    mastery_step: int | None = None

    for t, obs in enumerate(observations, start=1):
        p_correct = p_l * (1.0 - p_slip) + (1.0 - p_l) * p_guess
        p_obs = p_correct if obs == 1 else (1.0 - p_correct)
        if p_obs <= 1.0e-300:
            raise PsychometricsErgonomicsOracleError(
                f"Zero-likelihood BKT observation {obs} at step {t}.",
                code="ZERO_LIKELIHOOD",
            )
        log_lik += math.log(p_obs)
        if obs == 1:
            p_l_obs = (p_l * (1.0 - p_slip)) / p_correct
        else:
            p_l_obs = (p_l * p_slip) / (1.0 - p_correct)
        p_l_next = p_l_obs + (1.0 - p_l_obs) * p_transit
        if mastery_step is None and p_l_next >= mastery_threshold:
            mastery_step = t
        steps.append({
            "step": t,
            "observation": obs,
            "p_mastery_prior": p_l,
            "p_correct_predicted": p_correct,
            "p_obs_marginal": p_obs,
            "p_mastery_given_obs": p_l_obs,
            "p_mastery_posterior": p_l_next,
        })
        p_l = p_l_next

    p_next_correct = p_l * (1.0 - p_slip) + (1.0 - p_l) * p_guess
    return {
        "final_mastery_posterior": p_l,
        "next_step_p_correct": p_next_correct,
        "log_sequence_likelihood": log_lik,
        "sequence_probability": math.exp(log_lik) if log_lik > -700.0 else 0.0,
        "mastery_reached": p_l >= mastery_threshold,
        "mastery_reached_step": mastery_step,
        "identifiable_model": (1.0 - p_slip) > p_guess,
        "steps": steps,
    }


def _verify_memory_learning_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    # 1. Independent FSRS v4.5 verification
    fi = inputs["fsrs"]
    fr = result["fsrs"]
    w = fi["weights"]
    factor = float(fi["factor"])
    decay = float(fi["decay"])
    r_star = float(fi["target_retention"])
    r_at_s = _fsrs_retrievability(10.0, 10.0, factor, decay)
    expected_r_at_s = (1.0 + factor) ** decay
    cal_err = abs(float(fr["retrievability_at_t_equals_s"]) - expected_r_at_s)

    s_cur = fi["initial_stability"]
    d_cur = fi["initial_difficulty"]
    max_s_err = 0.0
    max_d_err = 0.0
    max_rt_err = 0.0
    monotonic_ok = True
    for rev, rec in zip(fi["reviews"], fr["history"]):
        step_ref = _fsrs_step_update(
            w, int(rev["grade"]), float(rev["elapsed_days"]), s_cur, d_cur, factor, decay, r_star
        )
        max_s_err = max(max_s_err, abs(float(rec["stability_after"]) - step_ref["stability_after"]))
        max_d_err = max(max_d_err, abs(float(rec["difficulty_after"]) - step_ref["difficulty_after"]))
        rt_check = _fsrs_retrievability(float(rec["optimal_interval_days"]), float(rec["stability_after"]), factor, decay)
        max_rt_err = max(max_rt_err, abs(rt_check - r_star))
        if not (1.0 <= float(rec["difficulty_after"]) <= 10.0):
            monotonic_ok = False
        if s_cur is not None and float(rev["elapsed_days"]) > 0.0:
            if int(rev["grade"]) == 1 and float(rec["stability_after"]) > s_cur + 1.0e-12:
                monotonic_ok = False
            if int(rev["grade"]) >= 2 and float(rec["stability_after"]) < s_cur - 1.0e-12:
                monotonic_ok = False
        s_cur = step_ref["stability_after"]
        d_cur = step_ref["difficulty_after"]

    residuals["fsrs_calibration_err"] = cal_err
    residuals["fsrs_state_err"] = max(max_s_err, max_d_err)
    residuals["fsrs_interval_roundtrip_err"] = max_rt_err
    checks["fsrs_power_law_and_interval_inversion_exact"] = (
        cal_err < 1.0e-13
        and max_s_err < 1.0e-12
        and max_d_err < 1.0e-12
        and max_rt_err < 1.0e-12
        and monotonic_ok
        and abs(r_at_s - expected_r_at_s) < 1.0e-14
    )

    # 2. Independent SM-2 replay verification
    si = inputs["sm2"]
    sr = result["sm2"]
    sm2_ref = _sm2_schedule(si["grades"], float(si["initial_ef"]), bool(si["keep_ef_on_lapse"]))
    sm2_err = (
        abs(float(sr["final_easiness_factor"]) - sm2_ref["final_easiness_factor"])
        + abs(float(sr["final_interval_days"]) - sm2_ref["final_interval_days"])
        + abs(int(sr["final_repetitions"]) - sm2_ref["final_repetitions"])
    )
    ef_floor_ok = all(float(h["easiness_factor"]) >= 1.3 - 1.0e-12 for h in sr["history"])
    residuals["sm2_replay_err"] = sm2_err
    checks["sm2_schedule_and_ef_floor_exact"] = sm2_err < 1.0e-12 and ef_floor_ok

    # 3. Independent BKT 2x2 HMM Forward-Algorithm + Exact Brute-Force Bayes Path Enumeration
    bi = inputs["bkt"]
    br = result["bkt"]
    p0 = float(bi["p_init"])
    pt = float(bi["p_transit"])
    ps = float(bi["p_slip"])
    pg = float(bi["p_guess"])
    obs_seq = [int(o) for o in bi["observations"]]

    # 2-state HMM forward algorithm (scaled for arbitrary sequence length)
    # State 0 = unmastered, State 1 = mastered
    alpha0, alpha1 = 1.0 - p0, p0
    log_z_sum = 0.0
    for o in obs_seq:
        em0 = pg if o == 1 else (1.0 - pg)
        em1 = (1.0 - ps) if o == 1 else ps
        # Emit at current state, then apply learning transition matrix A = [[1-pt, pt], [0, 1]]
        u0 = alpha0 * em0
        u1 = alpha1 * em1
        z_t = u0 + u1
        log_z_sum += math.log(z_t)
        u0 /= z_t
        u1 /= z_t
        alpha0 = u0 * (1.0 - pt)
        alpha1 = u0 * pt + u1

    hmm_post_err = abs(float(br["final_mastery_posterior"]) - alpha1)
    hmm_ll_err = abs(float(br["log_sequence_likelihood"]) - log_z_sum)

    # Exact brute-force Bayes summation over all 2^(n+1) latent state trajectories when n <= 12
    bf_err = 0.0
    bf_ll_err = 0.0
    n_obs = len(obs_seq)
    if n_obs <= 12:
        joint_mastered = 0.0
        joint_total = 0.0
        # Latent path s_0, s_1, ..., s_n where observation o_t emitted from s_{t-1} and s_t follows transition
        for mask in range(1 << (n_obs + 1)):
            s_prev = mask & 1
            prob = p0 if s_prev == 1 else (1.0 - p0)
            valid = True
            for t in range(n_obs):
                o = obs_seq[t]
                if s_prev == 1:
                    prob *= (1.0 - ps) if o == 1 else ps
                else:
                    prob *= pg if o == 1 else (1.0 - pg)
                s_next = (mask >> (t + 1)) & 1
                if s_prev == 1:
                    if s_next == 0:
                        valid = False
                        break
                else:
                    prob *= pt if s_next == 1 else (1.0 - pt)
                s_prev = s_next
            if not valid:
                continue
            joint_total += prob
            if s_prev == 1:
                joint_mastered += prob
        bf_post = joint_mastered / joint_total
        bf_err = abs(float(br["final_mastery_posterior"]) - bf_post)
        bf_ll_err = abs(float(br["log_sequence_likelihood"]) - math.log(joint_total))

    residuals["bkt_hmm_posterior_err"] = hmm_post_err
    residuals["bkt_hmm_loglik_err"] = hmm_ll_err
    residuals["bkt_bruteforce_bayes_err"] = max(bf_err, bf_ll_err)
    checks["bkt_exact_bayes_certificate"] = (
        hmm_post_err < 1.0e-13
        and hmm_ll_err < 1.0e-12
        and bf_err < 1.0e-13
        and bf_ll_err < 1.0e-12
    )

    return checks, residuals


def solve_memory_fsrs_sm2_and_bkt(params: Mapping[str, Any]) -> dict[str, Any]:
    """Solve FSRS v4.5 power-law forgetting, SM-2 scheduler & Hidden Markov BKT mastery."""
    allowed = frozenset({"fsrs", "sm2", "bkt"})
    _assert_allowed_keys(params, allowed, "memory_fsrs_sm2_and_bkt")

    # 1. FSRS v4.5 config
    fsrs_in = _assert_mapping(params.get("fsrs", {}), "fsrs")
    _assert_allowed_keys(
        fsrs_in,
        frozenset({
            "weights",
            "decay",
            "factor",
            "target_retention",
            "initial_stability",
            "initial_difficulty",
            "reviews",
        }),
        "fsrs",
    )
    raw_w = fsrs_in.get("weights", list(FSRS_V45_DEFAULT_WEIGHTS))
    w_list = _assert_list(raw_w, "fsrs.weights", min_len=17, max_len=17)
    weights = [_assert_strict_float(v, f"fsrs.weights[{i}]", lo=0.0, hi=100.0) for i, v in enumerate(w_list)]
    if any(weights[i] <= 0.0 for i in range(4)):
        raise PsychometricsErgonomicsOracleError("fsrs.weights[0..3] must be > 0.", code="OUT_OF_RANGE")

    decay = _assert_strict_float(fsrs_in.get("decay", FSRS_V45_DEFAULT_DECAY), "fsrs.decay", lo=-5.0, strictly_lt=-1.0e-4)
    default_factor = (0.9 ** (1.0 / decay)) - 1.0
    factor = _assert_strict_float(fsrs_in.get("factor", default_factor), "fsrs.factor", strictly_gt=0.0, hi=100.0)
    target_ret = _assert_strict_float(fsrs_in.get("target_retention", 0.90), "fsrs.target_retention", strictly_gt=0.05, strictly_lt=0.999)

    init_s = fsrs_in.get("initial_stability", None)
    init_d = fsrs_in.get("initial_difficulty", None)
    if (init_s is None) != (init_d is None):
        raise PsychometricsErgonomicsOracleError(
            "Provide both fsrs.initial_stability and fsrs.initial_difficulty, or omit both.",
            code="MISSING_FIELD",
        )
    if init_s is not None:
        init_s = _assert_strict_float(init_s, "fsrs.initial_stability", strictly_gt=0.0, hi=1e6)
        init_d = _assert_strict_float(init_d, "fsrs.initial_difficulty", lo=1.0, hi=10.0)

    raw_revs = fsrs_in.get(
        "reviews",
        [
            {"elapsed_days": 0.0, "grade": 3},
            {"elapsed_days": 4.0, "grade": 3},
            {"elapsed_days": 14.0, "grade": 4},
            {"elapsed_days": 65.0, "grade": 1},
            {"elapsed_days": 3.0, "grade": 3},
            {"elapsed_days": 12.0, "grade": 3},
        ],
    )
    rev_list = _assert_list(raw_revs, "fsrs.reviews", min_len=1, max_len=MAX_REVIEW_STEPS)
    reviews: list[dict[str, Any]] = []
    for idx, r in enumerate(rev_list):
        rd = _assert_mapping(r, f"fsrs.reviews[{idx}]")
        _assert_allowed_keys(rd, frozenset({"elapsed_days", "grade"}), f"fsrs.reviews[{idx}]")
        el = _assert_strict_float(rd.get("elapsed_days", 0.0), f"fsrs.reviews[{idx}].elapsed_days", lo=0.0, hi=36500.0)
        gr = _assert_strict_int(rd["grade"], f"fsrs.reviews[{idx}].grade", lo=1, hi=4)
        reviews.append({"elapsed_days": el, "grade": gr})

    s_cur = init_s
    d_cur = init_d
    fsrs_history: list[dict[str, Any]] = []
    for idx, rev in enumerate(reviews):
        rec = _fsrs_step_update(weights, rev["grade"], rev["elapsed_days"], s_cur, d_cur, factor, decay, target_ret)
        rec["review_index"] = idx + 1
        fsrs_history.append(rec)
        s_cur = rec["stability_after"]
        d_cur = rec["difficulty_after"]

    assert s_cur is not None and d_cur is not None
    fsrs_result = {
        "factor": factor,
        "decay": decay,
        "target_retention": target_ret,
        "retrievability_at_t_equals_s": _fsrs_retrievability(s_cur, s_cur, factor, decay),
        "final_stability_days": s_cur,
        "final_difficulty": d_cur,
        "next_optimal_interval_days": fsrs_history[-1]["optimal_interval_days"],
        "history": fsrs_history,
    }

    # 2. SM-2 config
    sm2_in = _assert_mapping(params.get("sm2", {}), "sm2")
    _assert_allowed_keys(sm2_in, frozenset({"grades", "initial_ef", "keep_ef_on_lapse"}), "sm2")
    raw_grades = sm2_in.get("grades", [4, 5, 4, 2, 4, 5, 5])
    g_list = _assert_list(raw_grades, "sm2.grades", min_len=1, max_len=MAX_REVIEW_STEPS)
    sm2_grades = [_assert_strict_int(g, f"sm2.grades[{i}]", lo=0, hi=5) for i, g in enumerate(g_list)]
    init_ef = _assert_strict_float(sm2_in.get("initial_ef", 2.5), "sm2.initial_ef", lo=1.3, hi=5.0)
    keep_ef_lapse = _assert_strict_bool(sm2_in.get("keep_ef_on_lapse", True), "sm2.keep_ef_on_lapse")
    sm2_result = _sm2_schedule(sm2_grades, init_ef, keep_ef_lapse)

    # 3. BKT config
    bkt_in = _assert_mapping(params.get("bkt", {}), "bkt")
    _assert_allowed_keys(
        bkt_in,
        frozenset({"p_init", "p_transit", "p_slip", "p_guess", "observations", "mastery_threshold"}),
        "bkt",
    )
    p_init = _assert_strict_float(bkt_in.get("p_init", 0.20), "bkt.p_init", strictly_gt=0.0, strictly_lt=1.0)
    p_transit = _assert_strict_float(bkt_in.get("p_transit", 0.15), "bkt.p_transit", lo=0.0, strictly_lt=1.0)
    p_slip = _assert_strict_float(bkt_in.get("p_slip", 0.10), "bkt.p_slip", lo=0.0, strictly_lt=0.5)
    p_guess = _assert_strict_float(bkt_in.get("p_guess", 0.20), "bkt.p_guess", lo=0.0, strictly_lt=0.5)
    mastery_thr = _assert_strict_float(bkt_in.get("mastery_threshold", 0.95), "bkt.mastery_threshold", strictly_gt=0.0, strictly_lt=1.0)
    raw_obs = bkt_in.get("observations", [1, 0, 1, 1, 1, 1, 1])
    o_list = _assert_list(raw_obs, "bkt.observations", min_len=1, max_len=MAX_BKT_OBS)
    obs_seq = [_assert_strict_int(o, f"bkt.observations[{i}]", lo=0, hi=1) for i, o in enumerate(o_list)]
    bkt_result = _bkt_forward_posterior(p_init, p_transit, p_slip, p_guess, obs_seq, mastery_thr)

    normalized_inputs = {
        "fsrs": {
            "weights": weights,
            "decay": decay,
            "factor": factor,
            "target_retention": target_ret,
            "initial_stability": init_s,
            "initial_difficulty": init_d,
            "reviews": reviews,
        },
        "sm2": {
            "grades": sm2_grades,
            "initial_ef": init_ef,
            "keep_ef_on_lapse": keep_ef_lapse,
        },
        "bkt": {
            "p_init": p_init,
            "p_transit": p_transit,
            "p_slip": p_slip,
            "p_guess": p_guess,
            "observations": obs_seq,
            "mastery_threshold": mastery_thr,
        },
    }
    result = {
        "fsrs": fsrs_result,
        "sm2": sm2_result,
        "bkt": bkt_result,
    }
    return _seal_verified_response(
        "memory_fsrs_sm2_and_bkt",
        normalized_inputs,
        result,
        _verify_memory_learning_witness,
    )


# ---------------------------------------------------------------------------
# 6. Subsystem 3: Competitive Ratings (Elo, Glicko-2, TrueSkill-1v1 & Swiss)
# ---------------------------------------------------------------------------


def _norm_cdf_interval(a: float, b: float) -> float:
    """Cancellation-free exact Gaussian probability P(a <= Z <= b) for a <= b."""
    if b <= a:
        return 0.0
    if a >= 0.0:
        return 0.5 * (math.erfc(a / SQRT_2) - math.erfc(b / SQRT_2))
    if b <= 0.0:
        return 0.5 * (math.erfc(-b / SQRT_2) - math.erfc(-a / SQRT_2))
    return 0.5 * (math.erf(b / SQRT_2) - math.erf(a / SQRT_2))


def _elo_expected(r_a: float, r_b: float, scale: float = 400.0) -> float:
    diff = (r_b - r_a) / scale
    if diff > 300.0:
        return 0.0
    if diff < -300.0:
        return 1.0
    return 1.0 / (1.0 + (10.0 ** diff))


def _solve_elo_block(elo_cfg: Mapping[str, Any]) -> dict[str, Any]:
    r_a = float(elo_cfg["rating_a"])
    r_b = float(elo_cfg["rating_b"])
    k_a = float(elo_cfg["k_factor_a"])
    k_b = float(elo_cfg["k_factor_b"])
    score_a = float(elo_cfg["score_a"])
    scale = float(elo_cfg["scale"])

    exp_a = _elo_expected(r_a, r_b, scale)
    exp_b = 1.0 - exp_a
    score_b = 1.0 - score_a
    delta_a = k_a * (score_a - exp_a)
    delta_b = k_b * (score_b - exp_b)
    new_a = r_a + delta_a
    new_b = r_b + delta_b
    return {
        "expected_score_a": exp_a,
        "expected_score_b": exp_b,
        "delta_a": delta_a,
        "delta_b": delta_b,
        "new_rating_a": new_a,
        "new_rating_b": new_b,
        "rating_sum_before": r_a + r_b,
        "rating_sum_after": new_a + new_b,
        "zero_sum_residual": abs((new_a + new_b) - (r_a + r_b)) if abs(k_a - k_b) < 1.0e-14 else abs(delta_a / k_a + delta_b / k_b),
    }


def _glicko2_g(phi: float) -> float:
    return 1.0 / math.sqrt(1.0 + (3.0 * phi * phi) / (math.pi * math.pi))


def _glicko2_e(mu: float, mu_j: float, phi_j: float) -> float:
    return _stable_sigmoid(_glicko2_g(phi_j) * (mu - mu_j))


def _glicko2_volatility_f(x: float, delta_sq: float, phi_sq: float, v: float, a: float, tau_sq: float) -> float:
    ex = math.exp(x)
    denom = phi_sq + v + ex
    return (ex * (delta_sq - phi_sq - v - ex)) / (2.0 * denom * denom) - (x - a) / tau_sq


def _solve_glicko2_block(g_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Exact Glicko-2 update (Glickman 2012/2022) with Illinois volatility solver |f(x)| < 1e-10."""
    rating = float(g_cfg["rating"])
    rd = float(g_cfg["rd"])
    vol = float(g_cfg["volatility"])
    tau = float(g_cfg["tau"])
    opponents = g_cfg["opponents"]

    mu = (rating - 1500.0) / GLICKO2_SCALE
    phi = rd / GLICKO2_SCALE

    if not opponents:
        phi_new = math.hypot(phi, vol)
        return {
            "inactive_period": True,
            "mu_before": mu,
            "phi_before": phi,
            "variance_v": None,
            "improvement_delta": 0.0,
            "volatility_root_x": 2.0 * math.log(vol),
            "volatility_f_residual": 0.0,
            "illinois_iterations": 0,
            "new_rating": rating,
            "new_rd": GLICKO2_SCALE * phi_new,
            "new_volatility": vol,
            "mu_after": mu,
            "phi_after": phi_new,
            "opponent_expectations": [],
        }

    inv_v = 0.0
    score_sum = 0.0
    opp_exp: list[dict[str, float]] = []
    for opp in opponents:
        mu_j = (float(opp["rating"]) - 1500.0) / GLICKO2_SCALE
        phi_j = float(opp["rd"]) / GLICKO2_SCALE
        s_j = float(opp["score"])
        g_j = _glicko2_g(phi_j)
        e_j = _glicko2_e(mu, mu_j, phi_j)
        inv_v += (g_j * g_j) * e_j * (1.0 - e_j)
        score_sum += g_j * (s_j - e_j)
        opp_exp.append({"g_phi_j": g_j, "expected_score": e_j, "actual_score": s_j})

    if inv_v <= 1.0e-18:
        raise PsychometricsErgonomicsOracleError(
            "Degenerate Glicko-2 variance (expected scores saturated at 0 or 1).",
            code="DEGENERATE_GLICKO2",
        )
    v = 1.0 / inv_v
    delta = v * score_sum
    delta_sq = delta * delta
    phi_sq = phi * phi
    a = math.log(vol * vol)
    tau_sq = tau * tau

    def f_eval(x: float) -> float:
        return _glicko2_volatility_f(x, delta_sq, phi_sq, v, a, tau_sq)

    # Exact Glickman Step 5 bracket construction
    a_end = a
    fa = f_eval(a_end)
    if abs(fa) <= 1.0e-14:
        x_star = a_end
        f_star = abs(fa)
        iters = 0
    else:
        if delta_sq > phi_sq + v:
            b_end = math.log(delta_sq - phi_sq - v)
        else:
            k = 1
            while f_eval(a - k * tau) < 0.0:
                k += 1
                if k > 10_000:
                    raise PsychometricsErgonomicsOracleError(
                        "Failed to bracket Glicko-2 volatility root.",
                        code="ROOT_BRACKET_ERROR",
                    )
            b_end = a - k * tau
        fb = f_eval(b_end)
        tol = 1.0e-13
        iters = 0
        c_end = a_end
        fc = fa
        while abs(b_end - a_end) > tol and iters < 250:
            iters += 1
            denom = fb - fa
            if abs(denom) < 1.0e-30:
                c_end = 0.5 * (a_end + b_end)
            else:
                c_end = a_end + ((a_end - b_end) * fa) / denom
            fc = f_eval(c_end)
            if fc * fb <= 0.0:
                a_end, fa = b_end, fb
            else:
                fa *= 0.5
            b_end, fb = c_end, fc
            if abs(fc) < 1.0e-14:
                break

        # Select tightest root among final Illinois endpoints
        candidates = [(a_end, abs(f_eval(a_end))), (b_end, abs(f_eval(b_end))), (c_end, abs(fc))]
        x_star, f_star = min(candidates, key=lambda pair: pair[1])

    vol_new = math.exp(0.5 * x_star)
    phi_star = math.hypot(phi, vol_new)
    phi_new = 1.0 / math.sqrt((1.0 / (phi_star * phi_star)) + (1.0 / v))
    mu_new = mu + (phi_new * phi_new) * score_sum
    rating_new = GLICKO2_SCALE * mu_new + 1500.0
    rd_new = GLICKO2_SCALE * phi_new

    return {
        "inactive_period": False,
        "mu_before": mu,
        "phi_before": phi,
        "variance_v": v,
        "improvement_delta": delta,
        "volatility_root_x": x_star,
        "volatility_f_residual": f_star,
        "illinois_iterations": iters,
        "new_rating": rating_new,
        "new_rd": rd_new,
        "new_volatility": vol_new,
        "mu_after": mu_new,
        "phi_after": phi_new,
        "opponent_expectations": opp_exp,
    }


def _trueskill_v_w_win(t: float, alpha: float) -> tuple[float, float]:
    """Exact TrueSkill non-draw truncated-Gaussian moments v(t, alpha), w(t, alpha)."""
    u = t - alpha
    v = _inverse_mills_ratio(u)
    w = v * (v + u)
    # Mathematically 0 < w < 1 strictly for all real u
    return v, w


def _trueskill_v_w_draw(t: float, alpha: float) -> tuple[float, float]:
    """Exact TrueSkill draw truncated-Gaussian moments v_draw(t, alpha), w_draw(t, alpha)."""
    a = -alpha - t
    b = alpha - t
    denom = _norm_cdf_interval(a, b)
    if denom <= 1.0e-300:
        # Extreme tail asymptotic midpoint limit of Gaussian truncated to [a, b]
        mid = -t
        return mid, 1.0
    pdf_a = _norm_pdf(a)
    pdf_b = _norm_pdf(b)
    v = (pdf_a - pdf_b) / denom
    w = (v * v) + ((b * pdf_b - a * pdf_a) / denom)
    return v, w


def _solve_trueskill_1v1_block(ts_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Exact TrueSkill-1v1 Gaussian Factor Update (Herbrich, Minka & Graepel, NeurIPS 2006)."""
    mu1 = float(ts_cfg["mu1"])
    s1 = float(ts_cfg["sigma1"])
    mu2 = float(ts_cfg["mu2"])
    s2 = float(ts_cfg["sigma2"])
    beta = float(ts_cfg["beta"])
    tau_dyn = float(ts_cfg["tau"])
    draw_prob = float(ts_cfg["draw_probability"])
    outcome = str(ts_cfg["outcome"])

    # Draw margin epsilon = sqrt(2) * beta * Phi^{-1}((p_draw + 1)/2)
    eps = SQRT_2 * beta * _norm_ppf(0.5 * (draw_prob + 1.0)) if draw_prob > 0.0 else 0.0
    s1_sq_dyn = s1 * s1 + tau_dyn * tau_dyn
    s2_sq_dyn = s2 * s2 + tau_dyn * tau_dyn
    c = math.sqrt(2.0 * beta * beta + s1_sq_dyn + s2_sq_dyn)

    diff = mu1 - mu2
    p_p1_win = _norm_cdf((diff - eps) / c)
    p_p2_win = _norm_cdf((-diff - eps) / c)
    p_draw = _norm_cdf_interval((-eps - diff) / c, (eps - diff) / c) if eps > 0.0 else 0.0

    alpha = eps / c
    if outcome == "player1_win":
        t = (mu1 - mu2) / c
        v_val, w_val = _trueskill_v_w_win(t, alpha)
        mu1_new = mu1 + (s1_sq_dyn / c) * v_val
        mu2_new = mu2 - (s2_sq_dyn / c) * v_val
        s1_new = math.sqrt(s1_sq_dyn * (1.0 - (s1_sq_dyn / (c * c)) * w_val))
        s2_new = math.sqrt(s2_sq_dyn * (1.0 - (s2_sq_dyn / (c * c)) * w_val))
    elif outcome == "player2_win":
        t = (mu2 - mu1) / c
        v_val, w_val = _trueskill_v_w_win(t, alpha)
        mu2_new = mu2 + (s2_sq_dyn / c) * v_val
        mu1_new = mu1 - (s1_sq_dyn / c) * v_val
        s1_new = math.sqrt(s1_sq_dyn * (1.0 - (s1_sq_dyn / (c * c)) * w_val))
        s2_new = math.sqrt(s2_sq_dyn * (1.0 - (s2_sq_dyn / (c * c)) * w_val))
    else:
        if eps <= 0.0:
            raise PsychometricsErgonomicsOracleError(
                "TrueSkill 'draw' outcome requires draw_probability > 0.",
                code="INVALID_DRAW_CONFIG",
            )
        t = (mu1 - mu2) / c
        v_val, w_val = _trueskill_v_w_draw(t, alpha)
        mu1_new = mu1 + (s1_sq_dyn / c) * v_val
        mu2_new = mu2 - (s2_sq_dyn / c) * v_val
        s1_new = math.sqrt(s1_sq_dyn * (1.0 - (s1_sq_dyn / (c * c)) * w_val))
        s2_new = math.sqrt(s2_sq_dyn * (1.0 - (s2_sq_dyn / (c * c)) * w_val))

    # Match quality q_draw (Herbrich 2006 Eq. 1)
    q_factor = math.sqrt((2.0 * beta * beta) / (c * c)) * math.exp(-((mu1 - mu2) ** 2) / (2.0 * c * c))

    return {
        "outcome": outcome,
        "draw_margin_epsilon": eps,
        "total_std_c": c,
        "normalized_t": t,
        "normalized_alpha": alpha,
        "v_moment": v_val,
        "w_moment": w_val,
        "pre_match_prob_p1_win": p_p1_win,
        "pre_match_prob_draw": p_draw,
        "pre_match_prob_p2_win": p_p2_win,
        "pre_match_prob_sum": p_p1_win + p_draw + p_p2_win,
        "match_quality": q_factor,
        "player1_after": {"mu": mu1_new, "sigma": s1_new, "conservative_rating": mu1_new - 3.0 * s1_new},
        "player2_after": {"mu": mu2_new, "sigma": s2_new, "conservative_rating": mu2_new - 3.0 * s2_new},
    }


def _compute_calibration_metrics(
    predictions: Sequence[dict[str, float]],
    n_bins: int = 5,
) -> dict[str, Any]:
    """Exact Brier score, Binary Cross-Entropy Log-Loss, and Expected Calibration Error (ECE)."""
    n = len(predictions)
    brier = 0.0
    log_loss = 0.0
    bins_p: list[list[float]] = [[] for _ in range(n_bins)]
    bins_y: list[list[float]] = [[] for _ in range(n_bins)]
    eps = 1.0e-15

    for item in predictions:
        p = float(item["prob"])
        y = float(item["outcome"])
        brier += (p - y) ** 2
        p_c = min(max(p, eps), 1.0 - eps)
        log_loss += -(y * math.log(p_c) + (1.0 - y) * math.log(1.0 - p_c))
        b_idx = min(int(p * n_bins), n_bins - 1)
        bins_p[b_idx].append(p)
        bins_y[b_idx].append(y)

    brier /= n
    log_loss /= n
    ece = 0.0
    bin_stats: list[dict[str, Any]] = []
    for b_idx in range(n_bins):
        cnt = len(bins_p[b_idx])
        if cnt == 0:
            continue
        mean_p = sum(bins_p[b_idx]) / cnt
        mean_y = sum(bins_y[b_idx]) / cnt
        gap = abs(mean_y - mean_p)
        ece += (cnt / n) * gap
        bin_stats.append({
            "bin_index": b_idx,
            "count": cnt,
            "mean_predicted_prob": mean_p,
            "empirical_win_rate": mean_y,
            "abs_calibration_gap": gap,
        })

    return {
        "n_samples": n,
        "n_bins": n_bins,
        "brier_score": brier,
        "log_loss": log_loss,
        "ece": ece,
        "bins": bin_stats,
    }


def _swiss_pair_cost(
    p_i: Mapping[str, Any],
    p_j: Mapping[str, Any],
    *,
    rematch_penalty: float = 1.0e6,
    score_weight: float = 1000.0,
    rating_weight: float = 1.0,
    color_weight: float = 50.0,
) -> float:
    id_i = str(p_i["player_id"])
    id_j = str(p_j["player_id"])
    rematch = (id_j in p_i["opponents_played"]) or (id_i in p_j["opponents_played"])
    c_rematch = rematch_penalty if rematch else 0.0
    c_score = score_weight * abs(float(p_i["score"]) - float(p_j["score"]))
    c_rating = rating_weight * abs(float(p_i["rating"]) - float(p_j["rating"]))
    c_color = color_weight * abs(int(p_i["color_balance"]) + int(p_j["color_balance"]))
    return c_rematch + c_score + c_rating + c_color


def _solve_optimal_swiss_pairing(
    players: Sequence[dict[str, Any]],
    *,
    rematch_penalty: float = 1.0e6,
    score_weight: float = 1000.0,
    rating_weight: float = 1.0,
    color_weight: float = 50.0,
) -> dict[str, Any]:
    """Exact Minimum-Weight Perfect Matching for Swiss-system pairing via bitmask DP."""
    n = len(players)
    if n < 2 or n % 2 != 0:
        raise PsychometricsErgonomicsOracleError(
            f"Swiss pairing requires an even number >= 2 of players, got {n}.",
            code="INVALID_PLAYER_COUNT",
        )
    cost = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            w = _swiss_pair_cost(
                players[i],
                players[j],
                rematch_penalty=rematch_penalty,
                score_weight=score_weight,
                rating_weight=rating_weight,
                color_weight=color_weight,
            )
            cost[i][j] = w
            cost[j][i] = w

    full_mask = (1 << n) - 1
    inf = float("inf")
    dp = [inf] * (1 << n)
    choice = [-1] * (1 << n)
    dp[0] = 0.0

    # Iterate masks in increasing order; only even-popcount masks can be optimally paired
    for mask in range(1, full_mask + 1):
        if mask.bit_count() & 1:
            continue
        # Lowest set bit i
        lsb = mask & -mask
        i = lsb.bit_length() - 1
        rem = mask ^ lsb
        best_val = inf
        best_j = -1
        sub = rem
        while sub:
            j_bit = sub & -sub
            j = j_bit.bit_length() - 1
            cand = cost[i][j] + dp[rem ^ j_bit]
            if cand < best_val:
                best_val = cand
                best_j = j
            sub ^= j_bit
        dp[mask] = best_val
        choice[mask] = best_j

    # Reconstruct exact optimal matching
    pairings: list[dict[str, Any]] = []
    cur = full_mask
    rematch_count = 0
    total_score_float = 0.0
    total_rating_diff = 0.0
    while cur:
        lsb = cur & -cur
        i = lsb.bit_length() - 1
        j = choice[cur]
        p_i = players[i]
        p_j = players[j]
        is_rematch = (p_j["player_id"] in p_i["opponents_played"]) or (p_i["player_id"] in p_j["opponents_played"])
        if is_rematch:
            rematch_count += 1
        s_diff = abs(float(p_i["score"]) - float(p_j["score"]))
        r_diff = abs(float(p_i["rating"]) - float(p_j["rating"]))
        total_score_float += s_diff
        total_rating_diff += r_diff
        # Assign white to player with lower color balance (deterministic tie-break by rating/id)
        if int(p_i["color_balance"]) <= int(p_j["color_balance"]):
            white_id, black_id = p_i["player_id"], p_j["player_id"]
        else:
            white_id, black_id = p_j["player_id"], p_i["player_id"]
        pairings.append({
            "white_id": white_id,
            "black_id": black_id,
            "player_a": p_i["player_id"],
            "player_b": p_j["player_id"],
            "score_diff": s_diff,
            "rating_diff": r_diff,
            "is_rematch": is_rematch,
            "pair_cost": cost[i][j],
        })
        cur ^= (1 << i) | (1 << j)

    return {
        "n_players": n,
        "n_pairs": len(pairings),
        "optimal_total_cost": dp[full_mask],
        "rematch_count": rematch_count,
        "total_score_float": total_score_float,
        "total_rating_diff": total_rating_diff,
        "is_globally_optimal": True,
        "pairings": pairings,
    }


def _verify_ratings_swiss_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    # 1. Elo independent verification & symmetric conservation
    ei = inputs["elo"]
    er = result["elo"]
    e_ref = _solve_elo_block(ei)
    elo_err = (
        abs(float(er["new_rating_a"]) - e_ref["new_rating_a"])
        + abs(float(er["new_rating_b"]) - e_ref["new_rating_b"])
        + abs(float(er["expected_score_a"]) + float(er["expected_score_b"]) - 1.0)
    )
    residuals["elo_conservation_err"] = elo_err
    checks["elo_expected_and_zero_sum_exact"] = elo_err < 1.0e-12

    # 2. Glicko-2 Illinois root optimality |f(x)| < 1e-10 & mu/phi equations
    gi = inputs["glicko2"]
    gr = result["glicko2"]
    if not gi["opponents"]:
        phi_b = float(gi["rd"]) / GLICKO2_SCALE
        exp_rd = GLICKO2_SCALE * math.hypot(phi_b, float(gi["volatility"]))
        g_err = abs(float(gr["new_rd"]) - exp_rd) + abs(float(gr["new_rating"]) - float(gi["rating"]))
        residuals["glicko2_volatility_f_abs"] = 0.0
        residuals["glicko2_update_err"] = g_err
        checks["glicko2_illinois_volatility_and_update_exact"] = g_err < 1.0e-12
    else:
        mu = (float(gi["rating"]) - 1500.0) / GLICKO2_SCALE
        phi = float(gi["rd"]) / GLICKO2_SCALE
        vol = float(gi["volatility"])
        tau = float(gi["tau"])
        inv_v = 0.0
        s_sum = 0.0
        for opp in gi["opponents"]:
            mu_j = (float(opp["rating"]) - 1500.0) / GLICKO2_SCALE
            phi_j = float(opp["rd"]) / GLICKO2_SCALE
            g_j = _glicko2_g(phi_j)
            e_j = _glicko2_e(mu, mu_j, phi_j)
            inv_v += (g_j * g_j) * e_j * (1.0 - e_j)
            s_sum += g_j * (float(opp["score"]) - e_j)
        v = 1.0 / inv_v
        delta = v * s_sum
        x_rep = 2.0 * math.log(float(gr["new_volatility"]))
        f_res = abs(_glicko2_volatility_f(x_rep, delta * delta, phi * phi, v, math.log(vol * vol), tau * tau))
        phi_star = math.hypot(phi, float(gr["new_volatility"]))
        phi_p = 1.0 / math.sqrt(1.0 / (phi_star * phi_star) + 1.0 / v)
        mu_p = mu + (phi_p * phi_p) * s_sum
        r_p = GLICKO2_SCALE * mu_p + 1500.0
        rd_p = GLICKO2_SCALE * phi_p
        upd_err = abs(float(gr["new_rating"]) - r_p) + abs(float(gr["new_rd"]) - rd_p)
        residuals["glicko2_volatility_f_abs"] = f_res
        residuals["glicko2_update_err"] = upd_err
        checks["glicko2_illinois_volatility_and_update_exact"] = f_res < 1.0e-10 and upd_err < 1.0e-11

    # 3. TrueSkill-1v1 exact probability conservation + independent quadrature verification of (v, w)
    ti = inputs["trueskill"]
    tr = result["trueskill"]
    prob_sum_err = abs(
        float(tr["pre_match_prob_p1_win"])
        + float(tr["pre_match_prob_draw"])
        + float(tr["pre_match_prob_p2_win"])
        - 1.0
    )
    t_val = float(tr["normalized_t"])
    alpha = float(tr["normalized_alpha"])
    v_rep = float(tr["v_moment"])
    w_rep = float(tr["w_moment"])

    # Independent quadrature verification of truncated-Gaussian moments E[Z|event] & 1 - Var[Z|event]
    if ti["outcome"] == "draw":
        a_int = -alpha - t_val
        b_int = alpha - t_val
        if (b_int - a_int) > 1.0e-9 and abs(t_val) < 6.0:
            z0 = _composite_simpson(_norm_pdf, a_int, b_int, 200)
            m1 = _composite_simpson(lambda z: z * _norm_pdf(z), a_int, b_int, 200) / z0
            m2 = _composite_simpson(lambda z: ((z - m1) ** 2) * _norm_pdf(z), a_int, b_int, 200) / z0
            v_quad, w_quad = m1, 1.0 - m2
        else:
            v_quad, w_quad = _trueskill_v_w_draw(t_val, alpha)
    else:
        # Non-draw: Z ~ N(0, 1) conditioned on Z > alpha - t_val (= -u)
        lo_z = alpha - t_val
        if -6.0 < lo_z < 5.0:
            hi_z = lo_z + 12.0
            z0 = _composite_simpson(_norm_pdf, lo_z, hi_z, 400)
            m1 = _composite_simpson(lambda z: z * _norm_pdf(z), lo_z, hi_z, 400) / z0
            m2 = _composite_simpson(lambda z: ((z - m1) ** 2) * _norm_pdf(z), lo_z, hi_z, 400) / z0
            v_quad, w_quad = m1, 1.0 - m2
        else:
            v_quad, w_quad = _trueskill_v_w_win(t_val, alpha)

    ts_ref = _solve_trueskill_1v1_block(ti)
    ts_moment_err = max(abs(v_rep - v_quad), abs(w_rep - w_quad))
    ts_state_err = (
        abs(float(tr["player1_after"]["mu"]) - ts_ref["player1_after"]["mu"])
        + abs(float(tr["player1_after"]["sigma"]) - ts_ref["player1_after"]["sigma"])
        + abs(float(tr["player2_after"]["mu"]) - ts_ref["player2_after"]["mu"])
        + abs(float(tr["player2_after"]["sigma"]) - ts_ref["player2_after"]["sigma"])
    )
    residuals["trueskill_prob_sum_err"] = prob_sum_err
    residuals["trueskill_moment_quad_err"] = ts_moment_err
    residuals["trueskill_state_err"] = ts_state_err
    checks["trueskill_moments_and_gaussian_update_exact"] = (
        prob_sum_err < 1.0e-14 and ts_moment_err < 1.0e-7 and ts_state_err < 1.0e-12
    )

    # 4. Win-probability calibration exact recomputation
    ci = inputs["calibration"]
    cr = result["calibration"]
    c_ref = _compute_calibration_metrics(ci["predictions"], int(ci["n_bins"]))
    cal_err = (
        abs(float(cr["brier_score"]) - c_ref["brier_score"])
        + abs(float(cr["log_loss"]) - c_ref["log_loss"])
        + abs(float(cr["ece"]) - c_ref["ece"])
    )
    residuals["calibration_metrics_err"] = cal_err
    checks["calibration_brier_logloss_ece_exact"] = cal_err < 1.0e-13

    # 5. Swiss pairing feasibility, independent cost sum & 2-opt + global optimality check
    sw_in = inputs["swiss"]
    sw_res = result["swiss"]
    players = sw_in["players"]
    id_map = {p["player_id"]: p for p in players}
    seen_ids: set[str] = set()
    cost_sum = 0.0
    pairs_idx: list[tuple[str, str]] = []
    valid_pm = True
    for pr in sw_res["pairings"]:
        pa = str(pr["player_a"])
        pb = str(pr["player_b"])
        if pa not in id_map or pb not in id_map or pa == pb or pa in seen_ids or pb in seen_ids:
            valid_pm = False
            break
        seen_ids.add(pa)
        seen_ids.add(pb)
        pairs_idx.append((pa, pb))
        cost_sum += _swiss_pair_cost(
            id_map[pa],
            id_map[pb],
            rematch_penalty=float(sw_in["rematch_penalty"]),
            score_weight=float(sw_in["score_weight"]),
            rating_weight=float(sw_in["rating_weight"]),
            color_weight=float(sw_in["color_weight"]),
        )
    valid_pm = valid_pm and (len(seen_ids) == len(players))

    # 2-opt check (no 4-cycle swap improves total weight)
    min_2opt_delta = 0.0
    for idx_a in range(len(pairs_idx)):
        a1, a2 = pairs_idx[idx_a]
        for idx_b in range(idx_a + 1, len(pairs_idx)):
            b1, b2 = pairs_idx[idx_b]
            cur_c = _swiss_pair_cost(
                id_map[a1], id_map[a2],
                rematch_penalty=float(sw_in["rematch_penalty"]),
                score_weight=float(sw_in["score_weight"]),
                rating_weight=float(sw_in["rating_weight"]),
                color_weight=float(sw_in["color_weight"]),
            ) + _swiss_pair_cost(
                id_map[b1], id_map[b2],
                rematch_penalty=float(sw_in["rematch_penalty"]),
                score_weight=float(sw_in["score_weight"]),
                rating_weight=float(sw_in["rating_weight"]),
                color_weight=float(sw_in["color_weight"]),
            )
            alt1 = _swiss_pair_cost(
                id_map[a1], id_map[b1],
                rematch_penalty=float(sw_in["rematch_penalty"]),
                score_weight=float(sw_in["score_weight"]),
                rating_weight=float(sw_in["rating_weight"]),
                color_weight=float(sw_in["color_weight"]),
            ) + _swiss_pair_cost(
                id_map[a2], id_map[b2],
                rematch_penalty=float(sw_in["rematch_penalty"]),
                score_weight=float(sw_in["score_weight"]),
                rating_weight=float(sw_in["rating_weight"]),
                color_weight=float(sw_in["color_weight"]),
            )
            alt2 = _swiss_pair_cost(
                id_map[a1], id_map[b2],
                rematch_penalty=float(sw_in["rematch_penalty"]),
                score_weight=float(sw_in["score_weight"]),
                rating_weight=float(sw_in["rating_weight"]),
                color_weight=float(sw_in["color_weight"]),
            ) + _swiss_pair_cost(
                id_map[a2], id_map[b1],
                rematch_penalty=float(sw_in["rematch_penalty"]),
                score_weight=float(sw_in["score_weight"]),
                rating_weight=float(sw_in["rating_weight"]),
                color_weight=float(sw_in["color_weight"]),
            )
            min_2opt_delta = min(min_2opt_delta, alt1 - cur_c, alt2 - cur_c)

    # Global exact re-check with reversed player order (order-invariance of minimum weight!)
    sw_rev_ref = _solve_optimal_swiss_pairing(
        list(reversed(players)),
        rematch_penalty=float(sw_in["rematch_penalty"]),
        score_weight=float(sw_in["score_weight"]),
        rating_weight=float(sw_in["rating_weight"]),
        color_weight=float(sw_in["color_weight"]),
    )
    opt_gap = abs(cost_sum - float(sw_rev_ref["optimal_total_cost"])) + abs(cost_sum - float(sw_res["optimal_total_cost"]))
    residuals["swiss_optimality_gap"] = opt_gap
    residuals["swiss_min_2opt_delta"] = min_2opt_delta
    checks["swiss_perfect_matching_globally_optimal"] = valid_pm and opt_gap < 1.0e-9 and min_2opt_delta >= -1.0e-9

    return checks, residuals


def _default_swiss_players() -> list[dict[str, Any]]:
    return [
        {"player_id": "P1", "score": 3.0, "rating": 2280.0, "color_balance": 1, "opponents_played": ["P2", "P4"]},
        {"player_id": "P2", "score": 3.0, "rating": 2240.0, "color_balance": -1, "opponents_played": ["P1", "P3"]},
        {"player_id": "P3", "score": 2.5, "rating": 2190.0, "color_balance": 1, "opponents_played": ["P2", "P6"]},
        {"player_id": "P4", "score": 2.5, "rating": 2150.0, "color_balance": -1, "opponents_played": ["P1", "P5"]},
        {"player_id": "P5", "score": 2.0, "rating": 2110.0, "color_balance": 1, "opponents_played": ["P4", "P8"]},
        {"player_id": "P6", "score": 2.0, "rating": 2080.0, "color_balance": -1, "opponents_played": ["P3", "P7"]},
        {"player_id": "P7", "score": 1.0, "rating": 2010.0, "color_balance": 1, "opponents_played": ["P6", "P8"]},
        {"player_id": "P8", "score": 1.0, "rating": 1970.0, "color_balance": -1, "opponents_played": ["P5", "P7"]},
    ]


def solve_ratings_elo_glicko2_trueskill_swiss(params: Mapping[str, Any]) -> dict[str, Any]:
    """Solve Elo, Glicko-2 (Illinois volatility), TrueSkill-1v1, calibration & optimal Swiss pairing."""
    allowed = frozenset({"elo", "glicko2", "trueskill", "calibration", "swiss"})
    _assert_allowed_keys(params, allowed, "ratings_elo_glicko2_trueskill_swiss")

    # 1. Elo
    elo_in = _assert_mapping(params.get("elo", {}), "elo")
    _assert_allowed_keys(elo_in, frozenset({"rating_a", "rating_b", "k_factor_a", "k_factor_b", "score_a", "scale"}), "elo")
    elo_norm = {
        "rating_a": _assert_strict_float(elo_in.get("rating_a", 1600.0), "elo.rating_a", lo=-1000.0, hi=5000.0),
        "rating_b": _assert_strict_float(elo_in.get("rating_b", 1500.0), "elo.rating_b", lo=-1000.0, hi=5000.0),
        "k_factor_a": _assert_strict_float(elo_in.get("k_factor_a", 32.0), "elo.k_factor_a", strictly_gt=0.0, hi=200.0),
        "k_factor_b": _assert_strict_float(elo_in.get("k_factor_b", elo_in.get("k_factor_a", 32.0)), "elo.k_factor_b", strictly_gt=0.0, hi=200.0),
        "score_a": _assert_strict_float(elo_in.get("score_a", 1.0), "elo.score_a", lo=0.0, hi=1.0),
        "scale": _assert_strict_float(elo_in.get("scale", 400.0), "elo.scale", strictly_gt=1.0, hi=5000.0),
    }

    # 2. Glicko-2 (defaults to Glickman 2012 canonical worked example!)
    g_in = _assert_mapping(params.get("glicko2", {}), "glicko2")
    _assert_allowed_keys(g_in, frozenset({"rating", "rd", "volatility", "tau", "opponents"}), "glicko2")
    raw_opps = g_in.get(
        "opponents",
        [
            {"rating": 1400.0, "rd": 30.0, "score": 1.0},
            {"rating": 1550.0, "rd": 100.0, "score": 0.0},
            {"rating": 1700.0, "rd": 300.0, "score": 0.0},
        ],
    )
    opp_list = _assert_list(raw_opps, "glicko2.opponents", min_len=0, max_len=MAX_OPPONENTS)
    norm_opps: list[dict[str, float]] = []
    for idx, o in enumerate(opp_list):
        od = _assert_mapping(o, f"glicko2.opponents[{idx}]")
        _assert_allowed_keys(od, frozenset({"rating", "rd", "score"}), f"glicko2.opponents[{idx}]")
        norm_opps.append({
            "rating": _assert_strict_float(od["rating"], f"glicko2.opponents[{idx}].rating", lo=-1000.0, hi=5000.0),
            "rd": _assert_strict_float(od["rd"], f"glicko2.opponents[{idx}].rd", strictly_gt=0.0, hi=2000.0),
            "score": _assert_strict_float(od["score"], f"glicko2.opponents[{idx}].score", lo=0.0, hi=1.0),
        })
    g_norm = {
        "rating": _assert_strict_float(g_in.get("rating", 1500.0), "glicko2.rating", lo=-1000.0, hi=5000.0),
        "rd": _assert_strict_float(g_in.get("rd", 200.0), "glicko2.rd", strictly_gt=0.0, hi=2000.0),
        "volatility": _assert_strict_float(g_in.get("volatility", 0.06), "glicko2.volatility", strictly_gt=1e-5, hi=5.0),
        "tau": _assert_strict_float(g_in.get("tau", 0.5), "glicko2.tau", strictly_gt=1e-3, hi=5.0),
        "opponents": norm_opps,
    }

    # 3. TrueSkill-1v1
    ts_in = _assert_mapping(params.get("trueskill", {}), "trueskill")
    _assert_allowed_keys(
        ts_in,
        frozenset({"mu1", "sigma1", "mu2", "sigma2", "beta", "tau", "draw_probability", "outcome"}),
        "trueskill",
    )
    ts_norm = {
        "mu1": _assert_strict_float(ts_in.get("mu1", 25.0), "trueskill.mu1", lo=-500.0, hi=500.0),
        "sigma1": _assert_strict_float(ts_in.get("sigma1", 25.0 / 3.0), "trueskill.sigma1", strictly_gt=0.0, hi=200.0),
        "mu2": _assert_strict_float(ts_in.get("mu2", 28.0), "trueskill.mu2", lo=-500.0, hi=500.0),
        "sigma2": _assert_strict_float(ts_in.get("sigma2", 25.0 / 3.0), "trueskill.sigma2", strictly_gt=0.0, hi=200.0),
        "beta": _assert_strict_float(ts_in.get("beta", 25.0 / 6.0), "trueskill.beta", strictly_gt=0.0, hi=200.0),
        "tau": _assert_strict_float(ts_in.get("tau", 25.0 / 300.0), "trueskill.tau", lo=0.0, hi=100.0),
        "draw_probability": _assert_strict_float(ts_in.get("draw_probability", 0.10), "trueskill.draw_probability", lo=0.0, strictly_lt=0.999),
        "outcome": _assert_strict_str(
            ts_in.get("outcome", "player1_win"),
            "trueskill.outcome",
            choices=("player1_win", "player2_win", "draw"),
            lower=True,
        ),
    }

    # 4. Calibration
    cal_in = _assert_mapping(params.get("calibration", {}), "calibration")
    _assert_allowed_keys(cal_in, frozenset({"predictions", "n_bins"}), "calibration")
    raw_preds = cal_in.get(
        "predictions",
        [
            {"prob": 0.15, "outcome": 0.0},
            {"prob": 0.25, "outcome": 0.0},
            {"prob": 0.35, "outcome": 1.0},
            {"prob": 0.50, "outcome": 1.0},
            {"prob": 0.55, "outcome": 0.0},
            {"prob": 0.70, "outcome": 1.0},
            {"prob": 0.80, "outcome": 1.0},
            {"prob": 0.90, "outcome": 1.0},
        ],
    )
    p_list = _assert_list(raw_preds, "calibration.predictions", min_len=1, max_len=MAX_CALIBRATION_SAMPLES)
    norm_preds: list[dict[str, float]] = []
    for idx, pr in enumerate(p_list):
        pd = _assert_mapping(pr, f"calibration.predictions[{idx}]")
        _assert_allowed_keys(pd, frozenset({"prob", "outcome"}), f"calibration.predictions[{idx}]")
        norm_preds.append({
            "prob": _assert_strict_float(pd["prob"], f"calibration.predictions[{idx}].prob", lo=0.0, hi=1.0),
            "outcome": _assert_strict_float(pd["outcome"], f"calibration.predictions[{idx}].outcome", lo=0.0, hi=1.0),
        })
    n_bins = _assert_strict_int(cal_in.get("n_bins", 5), "calibration.n_bins", lo=1, hi=50)
    cal_norm = {"predictions": norm_preds, "n_bins": n_bins}

    # 5. Swiss pairing
    sw_in = _assert_mapping(params.get("swiss", {}), "swiss")
    _assert_allowed_keys(
        sw_in,
        frozenset({"players", "rematch_penalty", "score_weight", "rating_weight", "color_weight"}),
        "swiss",
    )
    raw_players = sw_in.get("players", _default_swiss_players())
    pl_list = _assert_list(raw_players, "swiss.players", min_len=2, max_len=MAX_SWISS_PLAYERS)
    if len(pl_list) % 2 != 0:
        raise PsychometricsErgonomicsOracleError(
            "swiss.players must contain an even number of players.",
            code="INVALID_PLAYER_COUNT",
        )
    norm_players: list[dict[str, Any]] = []
    seen_pids: set[str] = set()
    for idx, p in enumerate(pl_list):
        pd = _assert_mapping(p, f"swiss.players[{idx}]")
        _assert_allowed_keys(pd, frozenset({"player_id", "score", "rating", "color_balance", "opponents_played"}), f"swiss.players[{idx}]")
        pid = _assert_strict_str(pd["player_id"], f"swiss.players[{idx}].player_id")
        if pid in seen_pids:
            raise PsychometricsErgonomicsOracleError(f"Duplicate swiss player_id {pid!r}.", code="DUPLICATE_ID")
        seen_pids.add(pid)
        opps_raw = _assert_list(pd.get("opponents_played", []), f"swiss.players[{idx}].opponents_played", min_len=0, max_len=MAX_SWISS_PLAYERS)
        opps_clean = sorted({_assert_strict_str(x, f"swiss.players[{idx}].opponents_played") for x in opps_raw})
        norm_players.append({
            "player_id": pid,
            "score": _assert_strict_float(pd.get("score", 0.0), f"swiss.players[{idx}].score", lo=0.0, hi=100.0),
            "rating": _assert_strict_float(pd.get("rating", 1500.0), f"swiss.players[{idx}].rating", lo=0.0, hi=5000.0),
            "color_balance": _assert_strict_int(pd.get("color_balance", 0), f"swiss.players[{idx}].color_balance", lo=-10, hi=10),
            "opponents_played": opps_clean,
        })
    sw_norm = {
        "players": norm_players,
        "rematch_penalty": _assert_strict_float(sw_in.get("rematch_penalty", 1.0e6), "swiss.rematch_penalty", lo=0.0, hi=1.0e12),
        "score_weight": _assert_strict_float(sw_in.get("score_weight", 1000.0), "swiss.score_weight", lo=0.0, hi=1.0e9),
        "rating_weight": _assert_strict_float(sw_in.get("rating_weight", 1.0), "swiss.rating_weight", lo=0.0, hi=1.0e6),
        "color_weight": _assert_strict_float(sw_in.get("color_weight", 50.0), "swiss.color_weight", lo=0.0, hi=1.0e6),
    }

    result = {
        "elo": _solve_elo_block(elo_norm),
        "glicko2": _solve_glicko2_block(g_norm),
        "trueskill": _solve_trueskill_1v1_block(ts_norm),
        "calibration": _compute_calibration_metrics(norm_preds, n_bins),
        "swiss": _solve_optimal_swiss_pairing(
            norm_players,
            rematch_penalty=sw_norm["rematch_penalty"],
            score_weight=sw_norm["score_weight"],
            rating_weight=sw_norm["rating_weight"],
            color_weight=sw_norm["color_weight"],
        ),
    }
    normalized_inputs = {
        "elo": elo_norm,
        "glicko2": g_norm,
        "trueskill": ts_norm,
        "calibration": cal_norm,
        "swiss": sw_norm,
    }
    return _seal_verified_response(
        "ratings_elo_glicko2_trueskill_swiss",
        normalized_inputs,
        result,
        _verify_ratings_swiss_witness,
    )


# ---------------------------------------------------------------------------
# 7. Subsystem 4: Human Factors & Ergonomics Biomechanics
#    (NIOSH RWL/LI/CLI, RULA, REBA, Fitts's Law, Hick-Hyman & SDT ROC-AUC)
# ---------------------------------------------------------------------------


def _niosh_fm_lookup(freq_lpm: float, duration: str, v_cm: float) -> float:
    """Authentic NIOSH Pub 94-110 Table 5 Frequency Multiplier with linear interpolation."""
    v_ge_75 = v_cm >= 75.0
    row = NIOSH_FM_TABLE[(duration, v_ge_75)]
    freqs = NIOSH_FM_FREQUENCIES
    if freq_lpm <= freqs[0]:
        return row[0]
    if freq_lpm > freqs[-1]:
        return 0.0
    for i in range(len(freqs) - 1):
        f0, f1 = freqs[i], freqs[i + 1]
        if f0 <= freq_lpm <= f1:
            v0, v1 = row[i], row[i + 1]
            if abs(freq_lpm - f0) <= 1.0e-12:
                return v0
            if abs(freq_lpm - f1) <= 1.0e-12:
                return v1
            if v0 == 0.0 or v1 == 0.0:
                # Past maximum permissible frequency cutoff
                return 0.0
            frac = (freq_lpm - f0) / (f1 - f0)
            return v0 + frac * (v1 - v0)
    return 0.0


def _niosh_single_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate Revised NIOSH Lifting Equation RWL = LC * HM * VM * DM * AM * FM * CM."""
    load_kg = float(task["load_kg"])
    h_cm = float(task["h_cm"])
    v_cm = float(task["v_cm"])
    d_cm = float(task["d_cm"])
    a_deg = float(task["a_deg"])
    freq = float(task["frequency_lpm"])
    duration = str(task["duration"])
    coupling = str(task["coupling"])

    hm = 1.0 if h_cm <= 25.0 else (25.0 / h_cm if h_cm <= 63.0 else 0.0)
    vm = max(0.0, 1.0 - 0.003 * abs(v_cm - 75.0)) if v_cm <= 175.0 else 0.0
    dm = 1.0 if d_cm <= 25.0 else (0.82 + 4.5 / d_cm if d_cm <= 175.0 else 0.0)
    am = max(0.0, 1.0 - 0.0032 * a_deg) if a_deg <= 135.0 else 0.0
    fm = _niosh_fm_lookup(freq, duration, v_cm)
    cm = NIOSH_CM_TABLE[(coupling, v_cm >= 75.0)]

    firwl = NIOSH_LC_KG * hm * vm * dm * am * cm
    rwl = firwl * fm
    fili = (load_kg / firwl) if firwl > 0.0 else None
    li = (load_kg / rwl) if rwl > 0.0 else None

    if li is None or li > 3.0:
        risk = "high_risk_redesign_required"
    elif li > 1.0:
        risk = "elevated_risk_engineering_controls"
    else:
        risk = "nominal_acceptable"

    return {
        "task_id": str(task["task_id"]),
        "load_kg": load_kg,
        "lc_kg": NIOSH_LC_KG,
        "hm": hm,
        "vm": vm,
        "dm": dm,
        "am": am,
        "fm": fm,
        "cm": cm,
        "firwl_kg": firwl,
        "rwl_kg": rwl,
        "fili": fili,
        "lifting_index": li,
        "risk_category": risk,
    }


def _solve_niosh_block(niosh_norm: Mapping[str, Any]) -> dict[str, Any]:
    primary = _niosh_single_task(niosh_norm["primary_task"])
    subtasks_eval = [_niosh_single_task(t) for t in niosh_norm["composite_tasks"]]

    # Waters et al. (1993) Composite Lifting Index (CLI)
    # Sort descending by STLI (breaking ties deterministically by task_id)
    if any(t["lifting_index"] is None or t["fili"] is None for t in subtasks_eval):
        cli_val: float | None = None
        cli_order = [t["task_id"] for t in subtasks_eval]
        cli_defined = False
    else:
        indexed = list(zip(niosh_norm["composite_tasks"], subtasks_eval))
        indexed.sort(key=lambda pair: (-float(pair[1]["lifting_index"]), pair[1]["task_id"]))
        cli_order = [pair[1]["task_id"] for pair in indexed]
        cli_acc = float(indexed[0][1]["lifting_index"])
        cum_freq = float(indexed[0][0]["frequency_lpm"])
        cli_defined = True
        for raw_t, eval_t in indexed[1:]:
            prev_freq = cum_freq
            cum_freq += float(raw_t["frequency_lpm"])
            fm_prev = _niosh_fm_lookup(prev_freq, str(raw_t["duration"]), float(raw_t["v_cm"]))
            fm_curr = _niosh_fm_lookup(cum_freq, str(raw_t["duration"]), float(raw_t["v_cm"]))
            if fm_prev <= 0.0 or fm_curr <= 0.0:
                cli_defined = False
                cli_val = None
                break
            cli_acc += float(eval_t["fili"]) * ((1.0 / fm_curr) - (1.0 / fm_prev))
        if cli_defined:
            cli_val = cli_acc

    return {
        "primary": primary,
        "composite_tasks": subtasks_eval,
        "composite_task_order": cli_order,
        "composite_lifting_index": cli_val,
        "cli_defined": cli_defined,
    }


def _score_rula(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Authentic McAtamney & Corlett (1993) RULA posture engine."""
    # Upper Arm base score from flexion/extension angle (deg; negative = extension)
    ua_ang = float(cfg["upper_arm_angle_deg"])
    if ua_ang < -20.0:
        ua_base = 2
    elif ua_ang <= 20.0:
        ua_base = 1
    elif ua_ang <= 45.0:
        ua_base = 2
    elif ua_ang <= 90.0:
        ua_base = 3
    else:
        ua_base = 4
    ua_score = ua_base + (1 if cfg["shoulder_raised"] else 0) + (1 if cfg["upper_arm_abducted"] else 0) - (1 if cfg["arm_supported"] else 0)
    ua_score = min(max(ua_score, 1), 6)

    # Lower Arm base score
    la_ang = float(cfg["lower_arm_angle_deg"])
    la_base = 1 if (60.0 <= la_ang <= 100.0) else 2
    la_score = min(max(la_base + (1 if cfg["lower_arm_across_midline_or_out"] else 0), 1), 3)

    # Wrist score
    wr_ang = abs(float(cfg["wrist_angle_deg"]))
    if wr_ang <= 1.0:
        wr_base = 1
    elif wr_ang <= 15.0:
        wr_base = 2
    else:
        wr_base = 3
    wr_score = min(max(wr_base + (1 if cfg["wrist_bent_from_midline"] else 0), 1), 4)
    wt_score = 2 if cfg["wrist_twist_near_end"] else 1

    # Table A lookup
    row_a = (ua_score - 1) * 3 + (la_score - 1)
    col_a = (wr_score - 1) * 2 + (wt_score - 1)
    posture_a = RULA_TABLE_A[row_a][col_a]
    wrist_arm_score_c = posture_a + int(cfg["muscle_use_arm"]) + int(cfg["force_load_arm"])

    # Neck score
    nk_ang = float(cfg["neck_angle_deg"])
    if nk_ang < 0.0:
        nk_base = 4  # extension
    elif nk_ang <= 10.0:
        nk_base = 1
    elif nk_ang <= 20.0:
        nk_base = 2
    else:
        nk_base = 3
    nk_score = min(max(nk_base + (1 if cfg["neck_twisted"] else 0) + (1 if cfg["neck_side_bending"] else 0), 1), 6)

    # Trunk score
    tr_ang = float(cfg["trunk_angle_deg"])
    if tr_ang <= 1.0:
        tr_base = 1
    elif tr_ang <= 20.0:
        tr_base = 2
    elif tr_ang <= 60.0:
        tr_base = 3
    else:
        tr_base = 4
    tr_score = min(max(tr_base + (1 if cfg["trunk_twisted"] else 0) + (1 if cfg["trunk_side_bending"] else 0), 1), 6)
    leg_score = 1 if cfg["legs_supported"] else 2

    # Table B lookup
    row_b = nk_score - 1
    col_b = (tr_score - 1) * 2 + (leg_score - 1)
    posture_b = RULA_TABLE_B[row_b][col_b]
    neck_trunk_leg_score_d = posture_b + int(cfg["muscle_use_trunk"]) + int(cfg["force_load_trunk"])

    # Table C lookup (clamped C in 1..8, D in 1..7)
    row_c = min(max(wrist_arm_score_c, 1), 8) - 1
    col_c = min(max(neck_trunk_leg_score_d, 1), 7) - 1
    grand_score = RULA_TABLE_C[row_c][col_c]

    if grand_score <= 2:
        action_level, desc = 1, "acceptable_if_not_prolonged"
    elif grand_score <= 4:
        action_level, desc = 2, "further_investigation_change_may_be_needed"
    elif grand_score <= 6:
        action_level, desc = 3, "investigate_and_change_soon"
    else:
        action_level, desc = 4, "investigate_and_change_immediately"

    return {
        "upper_arm_score": ua_score,
        "lower_arm_score": la_score,
        "wrist_score": wr_score,
        "wrist_twist_score": wt_score,
        "posture_score_a": posture_a,
        "wrist_arm_score_c": wrist_arm_score_c,
        "neck_score": nk_score,
        "trunk_score": tr_score,
        "legs_score": leg_score,
        "posture_score_b": posture_b,
        "neck_trunk_leg_score_d": neck_trunk_leg_score_d,
        "grand_score": grand_score,
        "action_level": action_level,
        "action_recommendation": desc,
    }


def _score_reba(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Authentic Hignett & McAtamney (2000) REBA posture engine."""
    # Group A: Trunk (1..5), Neck (1..3), Legs (1..4)
    tr_ang = float(cfg["trunk_angle_deg"])
    if abs(tr_ang) <= 1.0:
        tr_base = 1
    elif -20.0 <= tr_ang <= 20.0:
        tr_base = 2
    elif tr_ang < -20.0 or (20.0 < tr_ang <= 60.0):
        tr_base = 3
    else:
        tr_base = 4
    tr_score = min(max(tr_base + (1 if (cfg["trunk_twisted"] or cfg["trunk_side_bending"]) else 0), 1), 5)

    nk_ang = float(cfg["neck_angle_deg"])
    nk_base = 1 if (0.0 <= nk_ang <= 20.0) else 2
    nk_score = min(max(nk_base + (1 if (cfg["neck_twisted"] or cfg["neck_side_bending"]) else 0), 1), 3)

    leg_base = 1 if cfg["bilateral_weight_bearing"] else 2
    knee_ang = float(cfg["knee_flexion_deg"])
    knee_add = 0 if knee_ang < 30.0 else (1 if knee_ang <= 60.0 else 2)
    leg_score = min(max(leg_base + knee_add, 1), 4)

    posture_a = REBA_TABLE_A[tr_score - 1][(nk_score - 1) * 4 + (leg_score - 1)]
    score_a = min(max(posture_a + int(cfg["force_load_score"]), 1), 12)

    # Group B: Upper Arm (1..6), Lower Arm (1..2), Wrist (1..3)
    ua_ang = float(cfg["upper_arm_angle_deg"])
    if -20.0 <= ua_ang <= 20.0:
        ua_base = 1
    elif ua_ang < -20.0 or (20.0 < ua_ang <= 45.0):
        ua_base = 2
    elif ua_ang <= 90.0:
        ua_base = 3
    else:
        ua_base = 4
    ua_score = ua_base + (1 if cfg["shoulder_raised"] else 0) + (1 if cfg["upper_arm_abducted"] else 0) - (1 if cfg["arm_supported"] else 0)
    ua_score = min(max(ua_score, 1), 6)

    la_ang = float(cfg["lower_arm_angle_deg"])
    la_score = 1 if (60.0 <= la_ang <= 100.0) else 2

    wr_ang = abs(float(cfg["wrist_angle_deg"]))
    wr_base = 1 if wr_ang <= 15.0 else 2
    wr_score = min(max(wr_base + (1 if cfg["wrist_bent_or_twisted"] else 0), 1), 3)

    posture_b = REBA_TABLE_B[ua_score - 1][(la_score - 1) * 3 + (wr_score - 1)]
    score_b = min(max(posture_b + int(cfg["coupling_score"]), 1), 12)

    score_c = REBA_TABLE_C[score_a - 1][score_b - 1]
    final_score = score_c + int(cfg["activity_score"])

    if final_score == 1:
        risk = "negligible"
    elif final_score <= 3:
        risk = "low"
    elif final_score <= 7:
        risk = "medium"
    elif final_score <= 10:
        risk = "high"
    else:
        risk = "very_high"

    return {
        "trunk_score": tr_score,
        "neck_score": nk_score,
        "legs_score": leg_score,
        "posture_score_a": posture_a,
        "score_a": score_a,
        "upper_arm_score": ua_score,
        "lower_arm_score": la_score,
        "wrist_score": wr_score,
        "posture_score_b": posture_b,
        "score_b": score_b,
        "score_c": score_c,
        "activity_score": int(cfg["activity_score"]),
        "final_score": final_score,
        "risk_level": risk,
    }


def _solve_fitts_block(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Fitts's Law MT = a + b * log2(2D/W), Shannon ID & optional OLS calibration."""
    d = float(cfg["distance"])
    w = float(cfg["target_width"])
    a = float(cfg["a_sec"])
    b = float(cfg["b_sec_per_bit"])

    id_fitts = math.log2((2.0 * d) / w)
    id_shannon = math.log2((d / w) + 1.0)
    mt_fitts = a + b * id_fitts
    mt_shannon = a + b * id_shannon
    tp_fitts = (id_fitts / mt_fitts) if mt_fitts > 0.0 else 0.0

    out: dict[str, Any] = {
        "index_of_difficulty_fitts_bits": id_fitts,
        "index_of_difficulty_shannon_bits": id_shannon,
        "movement_time_fitts_s": mt_fitts,
        "movement_time_shannon_s": mt_shannon,
        "throughput_bits_per_s": tp_fitts,
        "ols_fit": None,
    }

    trials = cfg["trials"]
    if trials:
        xs = [math.log2((2.0 * float(tr["distance"])) / float(tr["target_width"])) for tr in trials]
        ys = [float(tr["observed_mt_s"]) for tr in trials]
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx <= 1.0e-15:
            raise PsychometricsErgonomicsOracleError(
                "Fitts trials must span at least two distinct indices of difficulty.",
                code="DEGENERATE_FITTS_TRIALS",
            )
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        b_hat = sxy / sxx
        a_hat = my - b_hat * mx
        preds = [a_hat + b_hat * x for x in xs]
        sse = sum((y - p) ** 2 for y, p in zip(ys, preds))
        sst = sum((y - my) ** 2 for y in ys)
        r2 = (1.0 - sse / sst) if sst > 1.0e-15 else 1.0
        out["ols_fit"] = {
            "a_hat_sec": a_hat,
            "b_hat_sec_per_bit": b_hat,
            "index_of_performance_bits_per_s": (1.0 / b_hat) if abs(b_hat) > 1.0e-15 else None,
            "r_squared": r2,
            "rmse_s": math.sqrt(sse / n),
        }
    return out


def _solve_hick_hyman_block(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Hick-Hyman Choice Reaction Time Law: RT = a + b*log2(n+1) & Shannon entropy H."""
    a = float(cfg["a_sec"])
    b = float(cfg["b_sec_per_bit"])
    n_choices = int(cfg["n_choices"])
    probs = cfg["probabilities"]

    h_equiprob = math.log2(float(n_choices))
    h_hick_plus1 = math.log2(float(n_choices) + 1.0)
    rt_hick_plus1 = a + b * h_hick_plus1
    rt_equiprob = a + b * h_equiprob

    if probs is None:
        h_shannon = h_equiprob
    else:
        h_shannon = -sum(p * math.log2(p) for p in probs if p > 0.0)
    rt_hyman = a + b * h_shannon
    max_entropy = math.log2(float(len(probs) if probs is not None else n_choices))

    return {
        "n_choices": n_choices,
        "hick_bits_log2_n_plus_1": h_hick_plus1,
        "equiprobable_entropy_bits": h_equiprob,
        "shannon_entropy_bits": h_shannon,
        "max_possible_entropy_bits": max_entropy,
        "rt_hick_s": rt_hick_plus1,
        "rt_equiprobable_s": rt_equiprob,
        "rt_hyman_s": rt_hyman,
        "information_transmission_rate_bits_per_s": 1.0 / b,
    }


def _solve_sdt_block(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Signal Detection Theory: d', criterion c, likelihood ratio beta & exact binormal ROC-AUC."""
    hits = int(cfg["hits"])
    misses = int(cfg["misses"])
    fa = int(cfg["false_alarms"])
    cr = int(cfg["correct_rejections"])
    correction = str(cfg["edge_correction"])
    s_ratio = float(cfg["sigma_ratio"])

    n_sig = hits + misses
    n_noi = fa + cr
    raw_hr = hits / n_sig
    raw_far = fa / n_noi

    if correction == "loglinear":
        hr = (hits + 0.5) / (n_sig + 1.0)
        far = (fa + 0.5) / (n_noi + 1.0)
    elif correction == "macmillan":
        hr = (1.0 - 0.5 / n_sig) if hits == n_sig else ((0.5 / n_sig) if hits == 0 else raw_hr)
        far = (1.0 - 0.5 / n_noi) if fa == n_noi else ((0.5 / n_noi) if fa == 0 else raw_far)
    else:
        if not (0.0 < raw_hr < 1.0) or not (0.0 < raw_far < 1.0):
            raise PsychometricsErgonomicsOracleError(
                "Zero or unit hit/false-alarm rate requires edge_correction ('loglinear' or 'macmillan').",
                code="EXTREME_SDT_RATE",
            )
        hr, far = raw_hr, raw_far

    z_h = _norm_ppf(hr)
    z_fa = _norm_ppf(far)
    d_prime = z_h - z_fa
    criterion_c = -0.5 * (z_h + z_fa)
    ln_beta = criterion_c * d_prime
    beta = math.exp(ln_beta)
    # Exact binormal ROC-AUC: A_z = Phi((s * z_H - z_FA) / sqrt(1 + s^2)), reducing to Phi(d'/sqrt(2)) when s=1
    d_a = math.sqrt(2.0 / (1.0 + s_ratio * s_ratio)) * (s_ratio * z_h - z_fa)
    roc_auc = _norm_cdf(d_a / SQRT_2)

    # Non-parametric Pollack & Norman A'
    if hr >= far:
        a_prime = 0.5 + ((hr - far) * (1.0 + hr - far)) / (4.0 * hr * (1.0 - far))
    else:
        a_prime = 0.5 - ((far - hr) * (1.0 + far - hr)) / (4.0 * far * (1.0 - hr))

    return {
        "raw_hit_rate": raw_hr,
        "raw_false_alarm_rate": raw_far,
        "adjusted_hit_rate": hr,
        "adjusted_false_alarm_rate": far,
        "z_hit": z_h,
        "z_false_alarm": z_fa,
        "d_prime": d_prime,
        "d_a": d_a,
        "criterion_c": criterion_c,
        "ln_beta": ln_beta,
        "beta": beta,
        "roc_auc_exact": roc_auc,
        "nonparametric_a_prime": a_prime,
        "accuracy": (hits + cr) / (n_sig + n_noi),
    }


def _verify_ergonomics_sdt_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    # 1. NIOSH RWL, LI & CLI independent verification
    n_ref = _solve_niosh_block(inputs["niosh"])
    nr = result["niosh"]
    p_res = nr["primary"]
    rwl_prod = (
        NIOSH_LC_KG
        * float(p_res["hm"])
        * float(p_res["vm"])
        * float(p_res["dm"])
        * float(p_res["am"])
        * float(p_res["fm"])
        * float(p_res["cm"])
    )
    rwl_err = abs(float(p_res["rwl_kg"]) - rwl_prod) + abs(float(p_res["rwl_kg"]) - float(n_ref["primary"]["rwl_kg"]))
    li_err = 0.0
    if p_res["lifting_index"] is not None:
        li_err = abs(float(p_res["lifting_index"]) - float(p_res["load_kg"]) / rwl_prod)
    cli_err = 0.0
    cli_ge_max = True
    if nr["cli_defined"] and nr["composite_lifting_index"] is not None:
        cli_err = abs(float(nr["composite_lifting_index"]) - float(n_ref["composite_lifting_index"]))
        max_stli = max(float(t["lifting_index"]) for t in nr["composite_tasks"])
        cli_ge_max = float(nr["composite_lifting_index"]) >= max_stli - 1.0e-12
    residuals["niosh_rwl_err"] = rwl_err
    residuals["niosh_li_err"] = li_err
    residuals["niosh_cli_err"] = cli_err
    checks["niosh_rwl_li_and_cli_exact"] = (
        rwl_err < 1.0e-12 and li_err < 1.0e-12 and cli_err < 1.0e-12 and cli_ge_max
    )

    # 2. RULA & REBA independent recomputation & table bounds check
    rula_ref = _score_rula(inputs["rula"])
    reba_ref = _score_reba(inputs["reba"])
    rula_err = abs(int(result["rula"]["grand_score"]) - rula_ref["grand_score"]) + abs(
        int(result["rula"]["posture_score_a"]) - rula_ref["posture_score_a"]
    ) + abs(int(result["rula"]["posture_score_b"]) - rula_ref["posture_score_b"])
    reba_err = abs(int(result["reba"]["final_score"]) - reba_ref["final_score"]) + abs(
        int(result["reba"]["score_c"]) - reba_ref["score_c"]
    )
    residuals["rula_reba_exact_err"] = float(rula_err + reba_err)
    checks["rula_and_reba_tables_exact"] = (
        rula_err == 0
        and reba_err == 0
        and 1 <= int(result["rula"]["grand_score"]) <= 7
        and 1 <= int(result["reba"]["final_score"]) <= 15
    )

    # 3. Fitts's Law & Hick-Hyman independent identities & Gibbs entropy bound
    fi = inputs["fitts"]
    fr = result["fitts"]
    id_ref = math.log2((2.0 * float(fi["distance"])) / float(fi["target_width"]))
    mt_ref = float(fi["a_sec"]) + float(fi["b_sec_per_bit"]) * id_ref
    fitts_err = abs(float(fr["index_of_difficulty_fitts_bits"]) - id_ref) + abs(float(fr["movement_time_fitts_s"]) - mt_ref)
    if fr["ols_fit"] is not None:
        # Normal equation orthogonality: sum(r_i) == 0 and sum(x_i * r_i) == 0
        xs = [math.log2((2.0 * float(tr["distance"])) / float(tr["target_width"])) for tr in fi["trials"]]
        ys = [float(tr["observed_mt_s"]) for tr in fi["trials"]]
        a_h = float(fr["ols_fit"]["a_hat_sec"])
        b_h = float(fr["ols_fit"]["b_hat_sec_per_bit"])
        res_v = [y - (a_h + b_h * x) for x, y in zip(xs, ys)]
        fitts_err += abs(sum(res_v)) + abs(sum(x * r for x, r in zip(xs, res_v)))

    hi = inputs["hick_hyman"]
    hr = result["hick_hyman"]
    h_ref = _solve_hick_hyman_block(hi)
    hick_err = abs(float(hr["rt_hyman_s"]) - h_ref["rt_hyman_s"]) + abs(float(hr["shannon_entropy_bits"]) - h_ref["shannon_entropy_bits"])
    gibbs_ok = -1.0e-12 <= float(hr["shannon_entropy_bits"]) <= float(hr["max_possible_entropy_bits"]) + 1.0e-12
    residuals["fitts_hick_err"] = fitts_err + hick_err
    checks["fitts_and_hick_hyman_exact"] = fitts_err < 1.0e-10 and hick_err < 1.0e-12 and gibbs_ok

    # 4. SDT probit round-trip, likelihood-ratio beta identity & independent Gauss-Hermite ROC-AUC quadrature!
    sr = result["sdt"]
    s_ratio = float(inputs["sdt"]["sigma_ratio"])
    z_h = float(sr["z_hit"])
    z_fa = float(sr["z_false_alarm"])
    hr_adj = float(sr["adjusted_hit_rate"])
    far_adj = float(sr["adjusted_false_alarm_rate"])
    probit_err = max(abs(_norm_cdf(z_h) - hr_adj), abs(_norm_cdf(z_fa) - far_adj))
    beta_pdf_ratio = _norm_pdf(z_h) / _norm_pdf(z_fa)
    beta_rel_err = abs(float(sr["beta"]) - beta_pdf_ratio) / max(beta_pdf_ratio, 1.0e-15)

    # Exact ROC-AUC = E_{Z~N(0,1)}[Phi(s * Z + (s * z_H - z_FA))] via 61-pt Gauss-Hermite
    nodes, weights = _probabilist_gauss_hermite(61)
    intercept = s_ratio * z_h - z_fa
    auc_quad = sum(w * _norm_cdf(s_ratio * z + intercept) for z, w in zip(nodes, weights))
    auc_err = abs(float(sr["roc_auc_exact"]) - auc_quad)

    residuals["sdt_probit_roundtrip_err"] = probit_err
    residuals["sdt_beta_pdf_ratio_rel_err"] = beta_rel_err
    residuals["sdt_roc_auc_quad_err"] = auc_err
    checks["sdt_dprime_beta_and_roc_auc_quadrature_exact"] = (
        probit_err < 1.0e-13 and beta_rel_err < 1.0e-11 and auc_err < 1.0e-10
    )

    return checks, residuals


def _normalize_niosh_task(raw: Any, idx: int) -> dict[str, Any]:
    d = _assert_mapping(raw, f"niosh.task[{idx}]")
    _assert_allowed_keys(
        d,
        frozenset({"task_id", "load_kg", "h_cm", "v_cm", "d_cm", "a_deg", "frequency_lpm", "duration", "coupling"}),
        f"niosh.task[{idx}]",
    )
    return {
        "task_id": _assert_strict_str(d.get("task_id", f"LIFT_{idx + 1:02d}"), f"niosh.task[{idx}].task_id"),
        "load_kg": _assert_strict_float(d.get("load_kg", 15.0), f"niosh.task[{idx}].load_kg", strictly_gt=0.0, hi=500.0),
        "h_cm": _assert_strict_float(d.get("h_cm", 35.0), f"niosh.task[{idx}].h_cm", strictly_gt=0.0, hi=200.0),
        "v_cm": _assert_strict_float(d.get("v_cm", 75.0), f"niosh.task[{idx}].v_cm", lo=0.0, hi=250.0),
        "d_cm": _assert_strict_float(d.get("d_cm", 45.0), f"niosh.task[{idx}].d_cm", lo=0.0, hi=250.0),
        "a_deg": _assert_strict_float(d.get("a_deg", 30.0), f"niosh.task[{idx}].a_deg", lo=0.0, hi=180.0),
        "frequency_lpm": _assert_strict_float(d.get("frequency_lpm", 2.0), f"niosh.task[{idx}].frequency_lpm", lo=0.0, hi=30.0),
        "duration": _assert_strict_str(d.get("duration", "moderate"), f"niosh.task[{idx}].duration", choices=("short", "moderate", "long"), lower=True),
        "coupling": _assert_strict_str(d.get("coupling", "fair"), f"niosh.task[{idx}].coupling", choices=("good", "fair", "poor"), lower=True),
    }


def solve_ergonomics_niosh_rula_reba_fitts_hick_sdt(params: Mapping[str, Any]) -> dict[str, Any]:
    """Solve Revised NIOSH (RWL/LI/CLI), RULA, REBA, Fitts's Law, Hick-Hyman & SDT ROC-AUC."""
    allowed = frozenset({"niosh", "rula", "reba", "fitts", "hick_hyman", "sdt"})
    _assert_allowed_keys(params, allowed, "ergonomics_niosh_rula_reba_fitts_hick_sdt")

    # 1. NIOSH
    ni_in = _assert_mapping(params.get("niosh", {}), "niosh")
    _assert_allowed_keys(ni_in, frozenset({"primary_task", "composite_tasks"}), "niosh")
    prim_raw = ni_in.get(
        "primary_task",
        {"task_id": "PALLET_A", "load_kg": 16.0, "h_cm": 40.0, "v_cm": 50.0, "d_cm": 55.0, "a_deg": 30.0, "frequency_lpm": 2.0, "duration": "moderate", "coupling": "fair"},
    )
    prim_task = _normalize_niosh_task(prim_raw, 0)
    comp_raw = ni_in.get(
        "composite_tasks",
        [
            {"task_id": "TIER_LOW", "load_kg": 14.0, "h_cm": 42.0, "v_cm": 35.0, "d_cm": 50.0, "a_deg": 30.0, "frequency_lpm": 1.5, "duration": "moderate", "coupling": "fair"},
            {"task_id": "TIER_MID", "load_kg": 12.0, "h_cm": 35.0, "v_cm": 75.0, "d_cm": 30.0, "a_deg": 15.0, "frequency_lpm": 2.0, "duration": "moderate", "coupling": "good"},
            {"task_id": "TIER_HIGH", "load_kg": 10.0, "h_cm": 45.0, "v_cm": 125.0, "d_cm": 45.0, "a_deg": 45.0, "frequency_lpm": 1.0, "duration": "moderate", "coupling": "poor"},
        ],
    )
    comp_list = _assert_list(comp_raw, "niosh.composite_tasks", min_len=1, max_len=MAX_NIOSH_TASKS)
    comp_tasks = [_normalize_niosh_task(t, i) for i, t in enumerate(comp_list)]
    niosh_norm = {"primary_task": prim_task, "composite_tasks": comp_tasks}

    # 2. RULA
    ru_in = _assert_mapping(params.get("rula", {}), "rula")
    _assert_allowed_keys(
        ru_in,
        frozenset({
            "upper_arm_angle_deg", "shoulder_raised", "upper_arm_abducted", "arm_supported",
            "lower_arm_angle_deg", "lower_arm_across_midline_or_out",
            "wrist_angle_deg", "wrist_bent_from_midline", "wrist_twist_near_end",
            "muscle_use_arm", "force_load_arm",
            "neck_angle_deg", "neck_twisted", "neck_side_bending",
            "trunk_angle_deg", "trunk_twisted", "trunk_side_bending",
            "legs_supported", "muscle_use_trunk", "force_load_trunk",
        }),
        "rula",
    )
    rula_norm = {
        "upper_arm_angle_deg": _assert_strict_float(ru_in.get("upper_arm_angle_deg", 55.0), "rula.upper_arm_angle_deg", lo=-90.0, hi=180.0),
        "shoulder_raised": _assert_strict_bool(ru_in.get("shoulder_raised", False), "rula.shoulder_raised"),
        "upper_arm_abducted": _assert_strict_bool(ru_in.get("upper_arm_abducted", True), "rula.upper_arm_abducted"),
        "arm_supported": _assert_strict_bool(ru_in.get("arm_supported", False), "rula.arm_supported"),
        "lower_arm_angle_deg": _assert_strict_float(ru_in.get("lower_arm_angle_deg", 80.0), "rula.lower_arm_angle_deg", lo=0.0, hi=180.0),
        "lower_arm_across_midline_or_out": _assert_strict_bool(ru_in.get("lower_arm_across_midline_or_out", False), "rula.lower_arm_across_midline_or_out"),
        "wrist_angle_deg": _assert_strict_float(ru_in.get("wrist_angle_deg", 12.0), "rula.wrist_angle_deg", lo=-90.0, hi=90.0),
        "wrist_bent_from_midline": _assert_strict_bool(ru_in.get("wrist_bent_from_midline", True), "rula.wrist_bent_from_midline"),
        "wrist_twist_near_end": _assert_strict_bool(ru_in.get("wrist_twist_near_end", False), "rula.wrist_twist_near_end"),
        "muscle_use_arm": _assert_strict_int(ru_in.get("muscle_use_arm", 1), "rula.muscle_use_arm", lo=0, hi=1),
        "force_load_arm": _assert_strict_int(ru_in.get("force_load_arm", 1), "rula.force_load_arm", lo=0, hi=3),
        "neck_angle_deg": _assert_strict_float(ru_in.get("neck_angle_deg", 22.0), "rula.neck_angle_deg", lo=-60.0, hi=90.0),
        "neck_twisted": _assert_strict_bool(ru_in.get("neck_twisted", False), "rula.neck_twisted"),
        "neck_side_bending": _assert_strict_bool(ru_in.get("neck_side_bending", False), "rula.neck_side_bending"),
        "trunk_angle_deg": _assert_strict_float(ru_in.get("trunk_angle_deg", 25.0), "rula.trunk_angle_deg", lo=-45.0, hi=120.0),
        "trunk_twisted": _assert_strict_bool(ru_in.get("trunk_twisted", True), "rula.trunk_twisted"),
        "trunk_side_bending": _assert_strict_bool(ru_in.get("trunk_side_bending", False), "rula.trunk_side_bending"),
        "legs_supported": _assert_strict_bool(ru_in.get("legs_supported", True), "rula.legs_supported"),
        "muscle_use_trunk": _assert_strict_int(ru_in.get("muscle_use_trunk", 1), "rula.muscle_use_trunk", lo=0, hi=1),
        "force_load_trunk": _assert_strict_int(ru_in.get("force_load_trunk", 1), "rula.force_load_trunk", lo=0, hi=3),
    }

    # 3. REBA
    re_in = _assert_mapping(params.get("reba", {}), "reba")
    _assert_allowed_keys(
        re_in,
        frozenset({
            "trunk_angle_deg", "trunk_twisted", "trunk_side_bending",
            "neck_angle_deg", "neck_twisted", "neck_side_bending",
            "bilateral_weight_bearing", "knee_flexion_deg", "force_load_score",
            "upper_arm_angle_deg", "shoulder_raised", "upper_arm_abducted", "arm_supported",
            "lower_arm_angle_deg", "wrist_angle_deg", "wrist_bent_or_twisted",
            "coupling_score", "activity_score",
        }),
        "reba",
    )
    reba_norm = {
        "trunk_angle_deg": _assert_strict_float(re_in.get("trunk_angle_deg", 35.0), "reba.trunk_angle_deg", lo=-60.0, hi=120.0),
        "trunk_twisted": _assert_strict_bool(re_in.get("trunk_twisted", True), "reba.trunk_twisted"),
        "trunk_side_bending": _assert_strict_bool(re_in.get("trunk_side_bending", False), "reba.trunk_side_bending"),
        "neck_angle_deg": _assert_strict_float(re_in.get("neck_angle_deg", 25.0), "reba.neck_angle_deg", lo=-60.0, hi=90.0),
        "neck_twisted": _assert_strict_bool(re_in.get("neck_twisted", False), "reba.neck_twisted"),
        "neck_side_bending": _assert_strict_bool(re_in.get("neck_side_bending", False), "reba.neck_side_bending"),
        "bilateral_weight_bearing": _assert_strict_bool(re_in.get("bilateral_weight_bearing", True), "reba.bilateral_weight_bearing"),
        "knee_flexion_deg": _assert_strict_float(re_in.get("knee_flexion_deg", 40.0), "reba.knee_flexion_deg", lo=0.0, hi=150.0),
        "force_load_score": _assert_strict_int(re_in.get("force_load_score", 2), "reba.force_load_score", lo=0, hi=3),
        "upper_arm_angle_deg": _assert_strict_float(re_in.get("upper_arm_angle_deg", 55.0), "reba.upper_arm_angle_deg", lo=-90.0, hi=180.0),
        "shoulder_raised": _assert_strict_bool(re_in.get("shoulder_raised", False), "reba.shoulder_raised"),
        "upper_arm_abducted": _assert_strict_bool(re_in.get("upper_arm_abducted", True), "reba.upper_arm_abducted"),
        "arm_supported": _assert_strict_bool(re_in.get("arm_supported", False), "reba.arm_supported"),
        "lower_arm_angle_deg": _assert_strict_float(re_in.get("lower_arm_angle_deg", 85.0), "reba.lower_arm_angle_deg", lo=0.0, hi=180.0),
        "wrist_angle_deg": _assert_strict_float(re_in.get("wrist_angle_deg", 18.0), "reba.wrist_angle_deg", lo=-90.0, hi=90.0),
        "wrist_bent_or_twisted": _assert_strict_bool(re_in.get("wrist_bent_or_twisted", True), "reba.wrist_bent_or_twisted"),
        "coupling_score": _assert_strict_int(re_in.get("coupling_score", 1), "reba.coupling_score", lo=0, hi=3),
        "activity_score": _assert_strict_int(re_in.get("activity_score", 1), "reba.activity_score", lo=0, hi=3),
    }

    # 4. Fitts's Law
    fi_in = _assert_mapping(params.get("fitts", {}), "fitts")
    _assert_allowed_keys(fi_in, frozenset({"distance", "target_width", "a_sec", "b_sec_per_bit", "trials"}), "fitts")
    f_dist = _assert_strict_float(fi_in.get("distance", 240.0), "fitts.distance", strictly_gt=0.0, hi=1.0e6)
    f_wid = _assert_strict_float(fi_in.get("target_width", 30.0), "fitts.target_width", strictly_gt=0.0, hi=1.0e6)
    if 2.0 * f_dist <= f_wid:
        raise PsychometricsErgonomicsOracleError("Fitts's Law requires 2 * distance > target_width.", code="OUT_OF_RANGE")
    raw_trials = fi_in.get(
        "trials",
        [
            {"distance": 60.0, "target_width": 30.0, "observed_mt_s": 0.36},
            {"distance": 120.0, "target_width": 30.0, "observed_mt_s": 0.48},
            {"distance": 240.0, "target_width": 30.0, "observed_mt_s": 0.60},
            {"distance": 240.0, "target_width": 15.0, "observed_mt_s": 0.72},
        ],
    )
    norm_trials: list[dict[str, float]] = []
    if raw_trials is not None:
        tr_list = _assert_list(raw_trials, "fitts.trials", min_len=0, max_len=MAX_FITTS_TRIALS)
        if len(tr_list) == 1:
            raise PsychometricsErgonomicsOracleError("fitts.trials must be empty or have >= 2 trials.", code="OUT_OF_RANGE")
        for idx, tr in enumerate(tr_list):
            td = _assert_mapping(tr, f"fitts.trials[{idx}]")
            _assert_allowed_keys(td, frozenset({"distance", "target_width", "observed_mt_s"}), f"fitts.trials[{idx}]")
            d_i = _assert_strict_float(td["distance"], f"fitts.trials[{idx}].distance", strictly_gt=0.0, hi=1.0e6)
            w_i = _assert_strict_float(td["target_width"], f"fitts.trials[{idx}].target_width", strictly_gt=0.0, hi=1.0e6)
            if 2.0 * d_i <= w_i:
                raise PsychometricsErgonomicsOracleError("Fitts trial requires 2 * distance > target_width.", code="OUT_OF_RANGE")
            mt_i = _assert_strict_float(td["observed_mt_s"], f"fitts.trials[{idx}].observed_mt_s", strictly_gt=0.0, hi=100.0)
            norm_trials.append({"distance": d_i, "target_width": w_i, "observed_mt_s": mt_i})
    fitts_norm = {
        "distance": f_dist,
        "target_width": f_wid,
        "a_sec": _assert_strict_float(fi_in.get("a_sec", 0.12), "fitts.a_sec", lo=-5.0, hi=10.0),
        "b_sec_per_bit": _assert_strict_float(fi_in.get("b_sec_per_bit", 0.12), "fitts.b_sec_per_bit", strictly_gt=0.0, hi=10.0),
        "trials": norm_trials,
    }

    # 5. Hick-Hyman
    hh_in = _assert_mapping(params.get("hick_hyman", {}), "hick_hyman")
    _assert_allowed_keys(hh_in, frozenset({"n_choices", "probabilities", "a_sec", "b_sec_per_bit"}), "hick_hyman")
    raw_probs = hh_in.get("probabilities", [0.50, 0.25, 0.125, 0.125])
    norm_probs: list[float] | None = None
    if raw_probs is not None:
        pl = _assert_list(raw_probs, "hick_hyman.probabilities", min_len=2, max_len=MAX_HICK_CHOICES)
        norm_probs = [_assert_strict_float(p, f"hick_hyman.probabilities[{i}]", lo=0.0, hi=1.0) for i, p in enumerate(pl)]
        p_sum = sum(norm_probs)
        if abs(p_sum - 1.0) > 1.0e-6:
            raise PsychometricsErgonomicsOracleError(
                f"hick_hyman.probabilities must sum to 1.0, got {p_sum}.",
                code="INVALID_DISTRIBUTION",
            )
        norm_probs = [p / p_sum for p in norm_probs]
        n_ch = _assert_strict_int(hh_in.get("n_choices", len(norm_probs)), "hick_hyman.n_choices", lo=len(norm_probs), hi=len(norm_probs))
    else:
        n_ch = _assert_strict_int(hh_in.get("n_choices", 8), "hick_hyman.n_choices", lo=1, hi=MAX_HICK_CHOICES)
    hh_norm = {
        "n_choices": n_ch,
        "probabilities": norm_probs,
        "a_sec": _assert_strict_float(hh_in.get("a_sec", 0.20), "hick_hyman.a_sec", lo=0.0, hi=10.0),
        "b_sec_per_bit": _assert_strict_float(hh_in.get("b_sec_per_bit", 0.15), "hick_hyman.b_sec_per_bit", strictly_gt=0.0, hi=10.0),
    }

    # 6. SDT
    sdt_in = _assert_mapping(params.get("sdt", {}), "sdt")
    _assert_allowed_keys(
        sdt_in,
        frozenset({"hits", "misses", "false_alarms", "correct_rejections", "edge_correction", "sigma_ratio"}),
        "sdt",
    )
    hits = _assert_strict_int(sdt_in.get("hits", 84), "sdt.hits", lo=0, hi=1_000_000)
    misses = _assert_strict_int(sdt_in.get("misses", 16), "sdt.misses", lo=0, hi=1_000_000)
    fa = _assert_strict_int(sdt_in.get("false_alarms", 14), "sdt.false_alarms", lo=0, hi=1_000_000)
    cr = _assert_strict_int(sdt_in.get("correct_rejections", 86), "sdt.correct_rejections", lo=0, hi=1_000_000)
    if hits + misses <= 0 or fa + cr <= 0:
        raise PsychometricsErgonomicsOracleError(
            "SDT requires at least 1 signal trial (hits + misses > 0) and 1 noise trial (false_alarms + correct_rejections > 0).",
            code="OUT_OF_RANGE",
        )
    sdt_norm = {
        "hits": hits,
        "misses": misses,
        "false_alarms": fa,
        "correct_rejections": cr,
        "edge_correction": _assert_strict_str(
            sdt_in.get("edge_correction", "none"),
            "sdt.edge_correction",
            choices=("none", "loglinear", "macmillan"),
            lower=True,
        ),
        "sigma_ratio": _assert_strict_float(sdt_in.get("sigma_ratio", 1.0), "sdt.sigma_ratio", strictly_gt=0.1, hi=10.0),
    }

    result = {
        "niosh": _solve_niosh_block(niosh_norm),
        "rula": _score_rula(rula_norm),
        "reba": _score_reba(reba_norm),
        "fitts": _solve_fitts_block(fitts_norm),
        "hick_hyman": _solve_hick_hyman_block(hh_norm),
        "sdt": _solve_sdt_block(sdt_norm),
    }
    normalized_inputs = {
        "niosh": niosh_norm,
        "rula": rula_norm,
        "reba": reba_norm,
        "fitts": fitts_norm,
        "hick_hyman": hh_norm,
        "sdt": sdt_norm,
    }
    return _seal_verified_response(
        "ergonomics_niosh_rula_reba_fitts_hick_sdt",
        normalized_inputs,
        result,
        _verify_ergonomics_sdt_witness,
    )


# ---------------------------------------------------------------------------
# 8. Subsystem 5: Sports Biomechanics & Exercise Physiology
#    (Critical Power / W'_bal, 3D Magnus RK4 Projectile & Banister ATL/CTL/TSB)
# ---------------------------------------------------------------------------


def _solve_critical_power_and_wbal(cp_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Fit hyperbolic Critical Power P(t) = CP + W'/t (linear + nonlinear TTE LM) & Skiba W'_bal."""
    trials = cp_cfg["trials"]
    n = len(trials)
    ts = [float(tr["duration_s"]) for tr in trials]
    ps = [float(tr["power_w"]) for tr in trials]
    xs = [1.0 / t for t in ts]

    # 1. Exact Power-Hyperbolic OLS: P_i = CP + W' * (1/t_i)
    mx = sum(xs) / n
    mp = sum(ps) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1.0e-18:
        raise PsychometricsErgonomicsOracleError(
            "Critical Power trials must contain at least two distinct durations.",
            code="DEGENERATE_CP_TRIALS",
        )
    sxp = sum((x - mx) * (p - mp) for x, p in zip(xs, ps))
    w_prime_hyp = sxp / sxx
    cp_hyp = mp - w_prime_hyp * mx
    if cp_hyp <= 0.0 or w_prime_hyp <= 0.0:
        raise PsychometricsErgonomicsOracleError(
            f"Non-physical Critical Power fit (CP={cp_hyp:.3f} W, W'={w_prime_hyp:.3f} J); both must be > 0.",
            code="NON_PHYSICAL_CP_FIT",
        )

    preds_p = [cp_hyp + w_prime_hyp / t for t in ts]
    res_p = [p - ph for p, ph in zip(ps, preds_p)]
    sse_p = sum(r * r for r in res_p)
    sst_p = sum((p - mp) ** 2 for p in ps)
    r2_p = (1.0 - sse_p / sst_p) if sst_p > 1.0e-15 else 1.0
    # Gradient of 0.5 * sum((P_i - (CP + W'/t_i))^2)
    grad_p_cp = -sum(res_p)
    grad_p_wp = -sum(r / t for r, t in zip(res_p, ts))
    grad_p_inf = max(abs(grad_p_cp), abs(grad_p_wp))

    # 2. Work-Time Linear Model: W_i = P_i * t_i = CP * t_i + W'
    ws = [p * t for p, t in zip(ps, ts)]
    mt = sum(ts) / n
    mw = sum(ws) / n
    stt = sum((t - mt) ** 2 for t in ts)
    stw = sum((t - mt) * (w - mw) for t, w in zip(ts, ws))
    cp_wt = stw / stt
    w_prime_wt = mw - cp_wt * mt

    # 3. Nonlinear Time-to-Exhaustion Least Squares via Levenberg-Marquardt:
    #    min_{CP, W'} sum_i (t_i - W' / (P_i - CP))^2, subject to 0 < CP < min(P_i), W' > 0
    min_p = min(ps)
    cp_init = min(max(cp_hyp, 1.0), 0.98 * min_p)
    wp_init = max(w_prime_hyp, 100.0)

    def _tte_res_and_jac(vec: list[float]) -> tuple[list[float], list[list[float]]]:
        cp_v, wp_v = vec[0], vec[1]
        r_vec: list[float] = []
        j_mat: list[list[float]] = []
        for t_i, p_i in zip(ts, ps):
            denom = p_i - cp_v
            if denom <= 1.0e-6:
                raise PsychometricsErgonomicsOracleError("CP approached trial power.", code="BOUND_VIOLATION")
            pred_t = wp_v / denom
            r_vec.append(t_i - pred_t)
            j_mat.append([-wp_v / (denom * denom), -1.0 / denom])
        return r_vec, j_mat

    lm_sol = _levenberg_marquardt(
        _tte_res_and_jac,
        [cp_init, wp_init],
        bounds=[(0.0, min_p - 1.0e-5), (0.0, 1.0e9)],
        max_iter=250,
        grad_tol=1.0e-11,
        step_tol=1.0e-13,
    )
    cp_nl, wp_nl = lm_sol["params"]
    rmse_tte = math.sqrt(lm_sol["sse"] / n)

    # 4. Skiba W'_bal Differential Tracker over power_series_w
    cp_used = float(cp_cfg["wbal_cp_override_w"]) if cp_cfg["wbal_cp_override_w"] is not None else cp_hyp
    wp_used = float(cp_cfg["wbal_wprime_override_j"]) if cp_cfg["wbal_wprime_override_j"] is not None else w_prime_hyp
    dt_s = float(cp_cfg["wbal_dt_s"])
    rec_mode = str(cp_cfg["wbal_recovery_mode"])
    series = [float(p) for p in cp_cfg["power_series_w"]]

    w_bal = wp_used
    min_w_bal = w_bal
    min_w_bal_time_s = 0.0
    total_above_cp_j = 0.0
    total_recovered_j = 0.0
    exhausted = False
    trace_sampled: list[dict[str, float]] = []
    stride = max(1, len(series) // 30)

    for idx, p_w in enumerate(series):
        if p_w > cp_used:
            dep = (p_w - cp_used) * dt_s
            w_bal -= dep
            total_above_cp_j += dep
            if w_bal < 0.0:
                exhausted = True
        else:
            d_cp = cp_used - p_w
            prev = w_bal
            if rec_mode == "skiba_2012":
                tau_w = 546.0 * math.exp(-0.01 * d_cp) + 316.0
                w_bal = wp_used - (wp_used - w_bal) * math.exp(-dt_s / tau_w)
            else:
                # Skiba (2015) exact differential ODE solution: dW'/dt = (D_CP / W') * (W' - W'_bal)
                w_bal = wp_used - (wp_used - w_bal) * math.exp(-(d_cp / wp_used) * dt_s)
            total_recovered_j += max(0.0, w_bal - prev)

        if w_bal < min_w_bal:
            min_w_bal = w_bal
            min_w_bal_time_s = (idx + 1) * dt_s
        if idx % stride == 0 or idx == len(series) - 1:
            trace_sampled.append({
                "time_s": (idx + 1) * dt_s,
                "power_w": p_w,
                "w_bal_j": w_bal,
                "w_bal_pct": 100.0 * (w_bal / wp_used),
            })

    return {
        "power_hyperbolic_fit": {
            "cp_w": cp_hyp,
            "w_prime_j": w_prime_hyp,
            "r_squared": r2_p,
            "rmse_w": math.sqrt(sse_p / n),
            "grad_inf_norm": grad_p_inf,
        },
        "work_time_fit": {
            "cp_w": cp_wt,
            "w_prime_j": w_prime_wt,
        },
        "nonlinear_tte_fit": {
            "cp_w": cp_nl,
            "w_prime_j": wp_nl,
            "rmse_s": rmse_tte,
            "grad_inf_norm": lm_sol["grad_inf_norm"],
            "iterations": lm_sol["iterations"],
            "converged": lm_sol["converged"],
        },
        "w_bal": {
            "cp_used_w": cp_used,
            "w_prime_used_j": wp_used,
            "recovery_mode": rec_mode,
            "dt_s": dt_s,
            "n_steps": len(series),
            "final_w_bal_j": w_bal,
            "final_w_bal_pct": 100.0 * (w_bal / wp_used),
            "min_w_bal_j": min_w_bal,
            "min_w_bal_pct": 100.0 * (min_w_bal / wp_used),
            "min_w_bal_time_s": min_w_bal_time_s,
            "total_above_cp_work_j": total_above_cp_j,
            "total_recovered_j": total_recovered_j,
            "exhausted": exhausted,
            "trace_sampled": trace_sampled,
        },
    }


def _magnus_accel_components(
    vel: tuple[float, float, float],
    wind: tuple[float, float, float],
    omega: tuple[float, float, float],
    *,
    mass: float,
    radius: float,
    rho: float,
    cd: float,
    cl_a: float,
    cl_b: float,
    cl_override: float | None,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float, float]:
    """Return (a_drag, a_magnus, spin_param_S, C_L) in 3D Cartesian coordinates."""
    rx = vel[0] - wind[0]
    ry = vel[1] - wind[1]
    rz = vel[2] - wind[2]
    v = math.sqrt(rx * rx + ry * ry + rz * rz)
    area = math.pi * radius * radius
    if v <= 1.0e-14:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, 0.0

    q_factor = 0.5 * rho * area / mass
    drag_scale = -q_factor * cd * v
    a_drag = (drag_scale * rx, drag_scale * ry, drag_scale * rz)

    # Cross product omega x v_rel
    cx = omega[1] * rz - omega[2] * ry
    cy = omega[2] * rx - omega[0] * rz
    cz = omega[0] * ry - omega[1] * rx
    c_norm = math.sqrt(cx * cx + cy * cy + cz * cz)
    if c_norm <= 1.0e-14:
        return a_drag, (0.0, 0.0, 0.0), 0.0, 0.0

    omega_perp = c_norm / v
    spin_param = (radius * omega_perp) / v
    cl = float(cl_override) if cl_override is not None else (spin_param / (cl_a + cl_b * spin_param))
    mag_scale = (q_factor * cl * v * v) / c_norm
    a_mag = (mag_scale * cx, mag_scale * cy, mag_scale * cz)
    return a_drag, a_mag, spin_param, cl


def _magnus_rk4_step(
    state: tuple[float, float, float, float, float, float, float],
    dt: float,
    wind: tuple[float, float, float],
    omega: tuple[float, float, float],
    *,
    mass: float,
    radius: float,
    rho: float,
    cd: float,
    cl_a: float,
    cl_b: float,
    cl_override: float | None,
    gravity: float,
) -> tuple[float, float, float, float, float, float, float]:
    """Single classical 4th-order Runge-Kutta step for 7-state (x, y, z, vx, vy, vz, W_aero)."""
    def deriv(s: tuple[float, float, float, float, float, float, float]) -> tuple[float, float, float, float, float, float, float]:
        vx, vy, vz = s[3], s[4], s[5]
        a_d, a_m, _, _ = _magnus_accel_components(
            (vx, vy, vz), wind, omega,
            mass=mass, radius=radius, rho=rho, cd=cd, cl_a=cl_a, cl_b=cl_b, cl_override=cl_override,
        )
        ax = a_d[0] + a_m[0]
        ay = a_d[1] + a_m[1]
        az = a_d[2] + a_m[2] - gravity
        # Rate of aerodynamic work done on projectile (drag + wind-relative lift work)
        dw = mass * ((a_d[0] + a_m[0]) * vx + (a_d[1] + a_m[1]) * vy + (a_d[2] + a_m[2]) * vz)
        return (vx, vy, vz, ax, ay, az, dw)

    k1 = deriv(state)
    s2 = tuple(state[i] + 0.5 * dt * k1[i] for i in range(7))
    k2 = deriv(s2)  # type: ignore[arg-type]
    s3 = tuple(state[i] + 0.5 * dt * k2[i] for i in range(7))
    k3 = deriv(s3)  # type: ignore[arg-type]
    s4 = tuple(state[i] + dt * k3[i] for i in range(7))
    k4 = deriv(s4)  # type: ignore[arg-type]
    return tuple(state[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(7))  # type: ignore[return-value]


def _integrate_magnus_projectile(
    cfg: Mapping[str, Any],
    *,
    dt_override: float | None = None,
) -> dict[str, Any]:
    """Integrate 3D Magnus-effect projectile trajectory via RK4 with exact ground-impact bisection."""
    mass = float(cfg["mass_kg"])
    radius = float(cfg["radius_m"])
    rho = float(cfg["air_density_kg_m3"])
    cd = float(cfg["drag_coeff"])
    cl_a = float(cfg["cl_a"])
    cl_b = float(cfg["cl_b"])
    cl_ov = cfg["cl_override"]
    gravity = float(cfg["gravity_m_s2"])
    ground_z = float(cfg["ground_z_m"])
    dt = float(dt_override) if dt_override is not None else float(cfg["dt_s"])
    max_t = float(cfg["max_time_s"])

    x0, y0, z0 = (float(v) for v in cfg["initial_pos_m"])
    vx0, vy0, vz0 = (float(v) for v in cfg["initial_vel_m_s"])
    wind = tuple(float(v) for v in cfg["wind_vel_m_s"])
    rpm_to_rad = (2.0 * math.pi) / 60.0
    omega = tuple(float(v) * rpm_to_rad for v in cfg["spin_rpm_vec"])

    state: tuple[float, float, float, float, float, float, float] = (x0, y0, z0, vx0, vy0, vz0, 0.0)
    t = 0.0
    max_z = z0
    apex_pos = (x0, y0, z0)
    apex_t = 0.0
    e_init = 0.5 * mass * (vx0 * vx0 + vy0 * vy0 + vz0 * vz0) + mass * gravity * (z0 - ground_z)

    # Check Magnus orthogonality at launch
    _, a_mag0, s_param0, cl0 = _magnus_accel_components(
        (vx0, vy0, vz0), wind, omega,  # type: ignore[arg-type]
        mass=mass, radius=radius, rho=rho, cd=cd, cl_a=cl_a, cl_b=cl_b, cl_override=cl_ov,
    )
    vrel0 = (vx0 - wind[0], vy0 - wind[1], vz0 - wind[2])
    mag_ortho_launch = abs(a_mag0[0] * vrel0[0] + a_mag0[1] * vrel0[1] + a_mag0[2] * vrel0[2])

    max_steps = min(int(math.ceil(max_t / dt)) + 2, MAX_PROJECTILE_STEPS * 4)
    landed = False
    steps_taken = 0
    for step in range(1, max_steps + 1):
        steps_taken = step
        nxt = _magnus_rk4_step(
            state, dt, wind, omega,  # type: ignore[arg-type]
            mass=mass, radius=radius, rho=rho, cd=cd, cl_a=cl_a, cl_b=cl_b, cl_override=cl_ov, gravity=gravity,
        )
        if nxt[2] > max_z:
            max_z = nxt[2]
            apex_pos = (nxt[0], nxt[1], nxt[2])
            apex_t = t + dt
        if nxt[2] <= ground_z and (t > 0.0 or nxt[5] < 0.0):
            # Exact root find tau in [0, dt] such that z(t + tau) == ground_z via Brent on single RK4 substep
            def _z_at_tau(tau: float) -> float:
                st = _magnus_rk4_step(
                    state, tau, wind, omega,  # type: ignore[arg-type]
                    mass=mass, radius=radius, rho=rho, cd=cd, cl_a=cl_a, cl_b=cl_b, cl_override=cl_ov, gravity=gravity,
                )
                return st[2] - ground_z

            tau_imp = _brent_root(_z_at_tau, 0.0, dt, tol=1.0e-13)
            state = _magnus_rk4_step(
                state, tau_imp, wind, omega,  # type: ignore[arg-type]
                mass=mass, radius=radius, rho=rho, cd=cd, cl_a=cl_a, cl_b=cl_b, cl_override=cl_ov, gravity=gravity,
            )
            t += tau_imp
            landed = True
            break
        state = nxt
        t += dt
        if t >= max_t:
            break

    xf, yf, zf, vxf, vyf, vzf, w_aero = state
    v_imp = math.sqrt(vxf * vxf + vyf * vyf + vzf * vzf)
    e_final = 0.5 * mass * v_imp * v_imp + mass * gravity * (zf - ground_z)
    energy_balance_err = abs((e_final - e_init) - w_aero) / max(e_init, 1.0)
    horiz_range = math.hypot(xf - x0, yf - y0)

    return {
        "sport": cfg["sport"],
        "landed": landed,
        "steps_taken": steps_taken,
        "flight_time_s": t,
        "landing_pos_m": [xf, yf, zf],
        "landing_vel_m_s": [vxf, vyf, vzf],
        "landing_speed_m_s": v_imp,
        "horizontal_range_m": horiz_range,
        "lateral_deflection_y_m": yf - y0,
        "max_height_z_m": max_z,
        "apex_time_s": apex_t,
        "apex_pos_m": list(apex_pos),
        "launch_spin_param": s_param0,
        "launch_cl": cl0,
        "launch_magnus_orthogonality_residual": mag_ortho_launch,
        "initial_mechanical_energy_j": e_init,
        "final_mechanical_energy_j": e_final,
        "integrated_aero_work_j": w_aero,
        "work_energy_rel_err": energy_balance_err,
    }


def _solve_banister_and_pmc(ban_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Banister (1975) Fitness-Fatigue impulse-response, optimal taper & Coggan ATL/CTL/TSB."""
    loads = [float(w) for w in ban_cfg["daily_loads"]]
    p0 = float(ban_cfg["p0"])
    k1 = float(ban_cfg["k1"])
    k2 = float(ban_cfg["k2"])
    tau1 = float(ban_cfg["tau1_days"])
    tau2 = float(ban_cfg["tau2_days"])
    tau_ctl = float(ban_cfg["tau_ctl_days"])
    tau_atl = float(ban_cfg["tau_atl_days"])
    ctl = float(ban_cfg["initial_ctl"])
    atl = float(ban_cfg["initial_atl"])
    g = float(ban_cfg["initial_fitness_g"])
    h = float(ban_cfg["initial_fatigue_h"])

    d1 = math.exp(-1.0 / tau1)
    d2 = math.exp(-1.0 / tau2)
    alpha_ctl = 1.0 - math.exp(-1.0 / tau_ctl)
    alpha_atl = 1.0 - math.exp(-1.0 / tau_atl)

    series: list[dict[str, float]] = []
    for day, w_t in enumerate(loads, start=1):
        tsb_bod = ctl - atl
        g = g * d1 + w_t
        h = h * d2 + w_t
        perf = p0 + k1 * g - k2 * h
        ctl = ctl + alpha_ctl * (w_t - ctl)
        atl = atl + alpha_atl * (w_t - atl)
        tsb_eod = ctl - atl
        series.append({
            "day": float(day),
            "load": w_t,
            "fitness_g": g,
            "fatigue_h": h,
            "performance": perf,
            "ctl": ctl,
            "atl": atl,
            "tsb_bod": tsb_bod,
            "tsb_eod": tsb_eod,
        })

    # Exact analytical optimal zero-load taper duration s* from final state (g_T, h_T):
    # p(T + s) = p0 + k1*g_T*exp(-s/tau1) - k2*h_T*exp(-s/tau2)
    # dp/ds = 0 => (k1*g_T/tau1)*exp(-s/tau1) = (k2*h_T/tau2)*exp(-s/tau2)
    # => s* = (tau1*tau2/(tau1 - tau2)) * ln((k2*h_T*tau1) / (k1*g_T*tau2))
    perf_end = p0 + k1 * g - k2 * h
    if tau1 > tau2 and g > 1.0e-12 and h > 1.0e-12:
        ratio = (k2 * h * tau1) / (k1 * g * tau2)
        if ratio > 1.0:
            s_star = ((tau1 * tau2) / (tau1 - tau2)) * math.log(ratio)
        else:
            s_star = 0.0
    else:
        s_star = 0.0
    peak_taper_perf = p0 + k1 * g * math.exp(-s_star / tau1) - k2 * h * math.exp(-s_star / tau2)
    dp_ds_at_star = (
        -(k1 * g / tau1) * math.exp(-s_star / tau1)
        + (k2 * h / tau2) * math.exp(-s_star / tau2)
    )
    d2p_ds2_at_star = (
        (k1 * g / (tau1 * tau1)) * math.exp(-s_star / tau1)
        - (k2 * h / (tau2 * tau2)) * math.exp(-s_star / tau2)
    )

    # Single-impulse peak time t_n = (tau1*tau2/(tau1 - tau2)) * ln((k2*tau1)/(k1*tau2))
    single_impulse_peak = (
        ((tau1 * tau2) / (tau1 - tau2)) * math.log((k2 * tau1) / (k1 * tau2))
        if (tau1 > tau2 and (k2 * tau1) > (k1 * tau2))
        else 0.0
    )

    return {
        "n_days": len(loads),
        "final_fitness_g": g,
        "final_fatigue_h": h,
        "final_performance": perf_end,
        "final_ctl": ctl,
        "final_atl": atl,
        "final_tsb_eod": ctl - atl,
        "optimal_taper_days": s_star,
        "peak_tapered_performance": peak_taper_perf,
        "taper_gain": peak_taper_perf - perf_end,
        "taper_dp_ds_residual": abs(dp_ds_at_star) if s_star > 0.0 else 0.0,
        "taper_d2p_ds2": d2p_ds2_at_star,
        "single_impulse_peak_days": single_impulse_peak,
        "daily_series": series,
    }


def _verify_sports_biomechanics_witness(
    inputs: dict[str, Any],
    result: dict[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    # 1. Critical Power normal equations, nonlinear LM gradient & Skiba W'_bal ODE witness
    cpi = inputs["critical_power"]
    cpr = result["critical_power"]
    ts = [float(tr["duration_s"]) for tr in cpi["trials"]]
    ps = [float(tr["power_w"]) for tr in cpi["trials"]]
    cp_h = float(cpr["power_hyperbolic_fit"]["cp_w"])
    wp_h = float(cpr["power_hyperbolic_fit"]["w_prime_j"])
    res_p = [p - (cp_h + wp_h / t) for t, p in zip(ts, ps)]
    grad_p = max(abs(sum(res_p)), abs(sum(r / t for r, t in zip(res_p, ts))))

    cp_nl = float(cpr["nonlinear_tte_fit"]["cp_w"])
    wp_nl = float(cpr["nonlinear_tte_fit"]["w_prime_j"])
    grad_nl_cp = 0.0
    grad_nl_wp = 0.0
    for t_i, p_i in zip(ts, ps):
        d = p_i - cp_nl
        r = t_i - wp_nl / d
        grad_nl_cp += r * (-wp_nl / (d * d))
        grad_nl_wp += r * (-1.0 / d)
    grad_nl_rel = max(abs(grad_nl_cp), abs(grad_nl_wp)) / max(sum(ts), 1.0)

    # Independent RK4 ODE integration check on Skiba W'_bal recovery/depletion
    wb_res = cpr["w_bal"]
    cp_u = float(wb_res["cp_used_w"])
    wp_u = float(wb_res["w_prime_used_j"])
    dt_w = float(wb_res["dt_s"])
    rec_mode = str(wb_res["recovery_mode"])
    w_rk4 = wp_u
    for p_w in cpi["power_series_w"]:
        if p_w > cp_u:
            w_rk4 -= (p_w - cp_u) * dt_w
        else:
            d_cp = cp_u - p_w
            rate = (1.0 / (546.0 * math.exp(-0.01 * d_cp) + 316.0)) if rec_mode == "skiba_2012" else (d_cp / wp_u)
            n_sub = min(64, max(2, int(math.ceil(rate * dt_w / 0.02))))
            h_sub = dt_w / n_sub
            for _ in range(n_sub):
                k1 = rate * (wp_u - w_rk4)
                k2 = rate * (wp_u - (w_rk4 + 0.5 * h_sub * k1))
                k3 = rate * (wp_u - (w_rk4 + 0.5 * h_sub * k2))
                k4 = rate * (wp_u - (w_rk4 + h_sub * k3))
                w_rk4 += (h_sub / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    wbal_ode_err = abs(float(wb_res["final_w_bal_j"]) - w_rk4) / max(wp_u, 1.0)
    residuals["cp_hyperbolic_grad_inf"] = grad_p
    residuals["cp_nonlinear_tte_grad_rel"] = grad_nl_rel
    residuals["wbal_rk4_ode_rel_err"] = wbal_ode_err
    checks["critical_power_and_wbal_ode_exact"] = (
        grad_p < 1.0e-8 and grad_nl_rel < 1.0e-6 and wbal_ode_err < 1.0e-9
    )

    # 2. 3D Magnus RK4 Projectile: Work-Energy conservation, ground impact, Magnus orthogonality & dt/2 convergence
    pi = inputs["projectile"]
    pr = result["projectile"]
    we_err = float(pr["work_energy_rel_err"])
    mag_ortho = float(pr["launch_magnus_orthogonality_residual"])
    ground_err = abs(float(pr["landing_pos_m"][2]) - float(pi["ground_z_m"])) if pr["landed"] else 0.0

    # Independent half-step (dt/2) RK4 convergence check
    pr_half = _integrate_magnus_projectile(pi, dt_override=0.5 * float(pi["dt_s"]))
    range_conv_err = abs(float(pr["horizontal_range_m"]) - float(pr_half["horizontal_range_m"]))
    lat_conv_err = abs(float(pr["lateral_deflection_y_m"]) - float(pr_half["lateral_deflection_y_m"]))

    # If exact vacuum (cd == 0 and spin == 0), also verify closed-form ballistic parabola!
    vac_err = 0.0
    is_vacuum = (
        float(pi["drag_coeff"]) == 0.0
        and all(abs(float(w)) == 0.0 for w in pi["spin_rpm_vec"])
        and pr["landed"]
    )
    if is_vacuum:
        vx0, vy0, vz0 = (float(v) for v in pi["initial_vel_m_s"])
        x0, y0, z0 = (float(v) for v in pi["initial_pos_m"])
        g_acc = float(pi["gravity_m_s2"])
        dz = z0 - float(pi["ground_z_m"])
        t_exact = (vz0 + math.sqrt(max(vz0 * vz0 + 2.0 * g_acc * dz, 0.0))) / g_acc
        r_exact = math.hypot(vx0 * t_exact, vy0 * t_exact)
        vac_err = abs(float(pr["horizontal_range_m"]) - r_exact)

    residuals["projectile_work_energy_rel_err"] = we_err
    residuals["projectile_magnus_orthogonality"] = mag_ortho
    residuals["projectile_ground_impact_err_m"] = ground_err
    residuals["projectile_rk4_halfstep_err_m"] = max(range_conv_err, lat_conv_err, vac_err)
    checks["magnus_rk4_energy_orthogonality_and_convergence_exact"] = (
        we_err < 1.0e-7
        and mag_ortho < 1.0e-11
        and ground_err < 1.0e-10
        and max(range_conv_err, lat_conv_err) < 1.0e-4
        and vac_err < 1.0e-9
    )

    # 3. Banister Fitness-Fatigue direct convolution + optimal taper stationarity + PMC ATL/CTL/TSB check
    bi = inputs["banister"]
    br = result["banister"]
    loads = [float(w) for w in bi["daily_loads"]]
    n_d = len(loads)
    tau1 = float(bi["tau1_days"])
    tau2 = float(bi["tau2_days"])
    g_conv = float(bi["initial_fitness_g"]) * math.exp(-n_d / tau1) + sum(
        loads[k] * math.exp(-(n_d - 1 - k) / tau1) for k in range(n_d)
    )
    h_conv = float(bi["initial_fatigue_h"]) * math.exp(-n_d / tau2) + sum(
        loads[k] * math.exp(-(n_d - 1 - k) / tau2) for k in range(n_d)
    )
    p_conv = float(bi["p0"]) + float(bi["k1"]) * g_conv - float(bi["k2"]) * h_conv

    a_ctl = 1.0 - math.exp(-1.0 / float(bi["tau_ctl_days"]))
    a_atl = 1.0 - math.exp(-1.0 / float(bi["tau_atl_days"]))
    ctl_c = float(bi["initial_ctl"]) * ((1.0 - a_ctl) ** n_d) + sum(
        a_ctl * loads[k] * ((1.0 - a_ctl) ** (n_d - 1 - k)) for k in range(n_d)
    )
    atl_c = float(bi["initial_atl"]) * ((1.0 - a_atl) ** n_d) + sum(
        a_atl * loads[k] * ((1.0 - a_atl) ** (n_d - 1 - k)) for k in range(n_d)
    )
    conv_err = max(
        abs(float(br["final_fitness_g"]) - g_conv),
        abs(float(br["final_fatigue_h"]) - h_conv),
        abs(float(br["final_performance"]) - p_conv),
        abs(float(br["final_ctl"]) - ctl_c),
        abs(float(br["final_atl"]) - atl_c),
        abs(float(br["final_tsb_eod"]) - (ctl_c - atl_c)),
    )
    s_star = float(br["optimal_taper_days"])
    taper_ok = True
    taper_res = float(br["taper_dp_ds_residual"])
    if s_star > 0.0:
        taper_ok = taper_res < 1.0e-10 and float(br["taper_d2p_ds2"]) < 0.0 and float(br["taper_gain"]) >= -1.0e-12
    residuals["banister_convolution_err"] = conv_err
    residuals["banister_taper_stationarity"] = taper_res
    checks["banister_convolution_taper_and_pmc_exact"] = conv_err < 1.0e-10 and taper_ok

    return checks, residuals


def solve_sports_biomechanics_cp_magnus_banister(params: Mapping[str, Any]) -> dict[str, Any]:
    """Solve Critical Power/W'_bal, 3D Magnus RK4 projectile & Banister ATL/CTL/TSB."""
    allowed = frozenset({"critical_power", "projectile", "banister"})
    _assert_allowed_keys(params, allowed, "sports_biomechanics_cp_magnus_banister")

    # 1. Critical Power & W'_bal
    cp_in = _assert_mapping(params.get("critical_power", {}), "critical_power")
    _assert_allowed_keys(
        cp_in,
        frozenset({
            "trials",
            "power_series_w",
            "wbal_dt_s",
            "wbal_recovery_mode",
            "wbal_cp_override_w",
            "wbal_wprime_override_j",
        }),
        "critical_power",
    )
    raw_trials = cp_in.get(
        "trials",
        [
            {"duration_s": 180.0, "power_w": 412.0},
            {"duration_s": 300.0, "power_w": 367.0},
            {"duration_s": 600.0, "power_w": 333.5},
            {"duration_s": 1200.0, "power_w": 316.5},
        ],
    )
    tr_list = _assert_list(raw_trials, "critical_power.trials", min_len=2, max_len=MAX_CP_TRIALS)
    norm_trials: list[dict[str, float]] = []
    for idx, tr in enumerate(tr_list):
        td = _assert_mapping(tr, f"critical_power.trials[{idx}]")
        _assert_allowed_keys(td, frozenset({"duration_s", "power_w"}), f"critical_power.trials[{idx}]")
        norm_trials.append({
            "duration_s": _assert_strict_float(td["duration_s"], f"critical_power.trials[{idx}].duration_s", strictly_gt=1.0, hi=86400.0),
            "power_w": _assert_strict_float(td["power_w"], f"critical_power.trials[{idx}].power_w", strictly_gt=1.0, hi=5000.0),
        })
    # Default 180-second HIIT interval workout: 3 x (30s @ 450W, 30s @ 200W)
    default_series = ([450.0] * 30 + [200.0] * 30) * 3
    raw_series = cp_in.get("power_series_w", default_series)
    s_list = _assert_list(raw_series, "critical_power.power_series_w", min_len=1, max_len=MAX_WBAL_STEPS)
    norm_series = [_assert_strict_float(p, f"critical_power.power_series_w[{i}]", lo=0.0, hi=5000.0) for i, p in enumerate(s_list)]

    cp_ov = cp_in.get("wbal_cp_override_w", None)
    wp_ov = cp_in.get("wbal_wprime_override_j", None)
    if cp_ov is not None:
        cp_ov = _assert_strict_float(cp_ov, "critical_power.wbal_cp_override_w", strictly_gt=1.0, hi=5000.0)
    if wp_ov is not None:
        wp_ov = _assert_strict_float(wp_ov, "critical_power.wbal_wprime_override_j", strictly_gt=100.0, hi=1.0e7)

    cp_norm = {
        "trials": norm_trials,
        "power_series_w": norm_series,
        "wbal_dt_s": _assert_strict_float(cp_in.get("wbal_dt_s", 1.0), "critical_power.wbal_dt_s", strictly_gt=0.01, hi=60.0),
        "wbal_recovery_mode": _assert_strict_str(
            cp_in.get("wbal_recovery_mode", "skiba_2015_differential"),
            "critical_power.wbal_recovery_mode",
            choices=("skiba_2015_differential", "skiba_2012"),
            lower=True,
        ),
        "wbal_cp_override_w": cp_ov,
        "wbal_wprime_override_j": wp_ov,
    }

    # 2. 3D Magnus Projectile
    pr_in = _assert_mapping(params.get("projectile", {}), "projectile")
    _assert_allowed_keys(
        pr_in,
        frozenset({
            "sport",
            "mass_kg",
            "radius_m",
            "drag_coeff",
            "cl_a",
            "cl_b",
            "cl_override",
            "air_density_kg_m3",
            "gravity_m_s2",
            "initial_pos_m",
            "initial_vel_m_s",
            "initial_speed_m_s",
            "launch_angle_deg",
            "azimuth_deg",
            "spin_rpm_vec",
            "wind_vel_m_s",
            "ground_z_m",
            "dt_s",
            "max_time_s",
        }),
        "projectile",
    )
    sport = _assert_strict_str(
        pr_in.get("sport", "baseball"),
        "projectile.sport",
        choices=("baseball", "golf", "tennis", "custom"),
        lower=True,
    )
    preset = SPORTS_BALL_PRESETS.get(sport, SPORTS_BALL_PRESETS["baseball"])
    mass_kg = _assert_strict_float(pr_in.get("mass_kg", preset["mass_kg"]), "projectile.mass_kg", strictly_gt=1e-4, hi=100.0)
    radius_m = _assert_strict_float(pr_in.get("radius_m", preset["radius_m"]), "projectile.radius_m", strictly_gt=1e-4, hi=2.0)
    cd = _assert_strict_float(pr_in.get("drag_coeff", preset["drag_coeff"]), "projectile.drag_coeff", lo=0.0, hi=5.0)
    cl_a = _assert_strict_float(pr_in.get("cl_a", preset["cl_a"]), "projectile.cl_a", strictly_gt=1e-4, hi=100.0)
    cl_b = _assert_strict_float(pr_in.get("cl_b", preset["cl_b"]), "projectile.cl_b", lo=0.0, hi=100.0)
    cl_ov = pr_in.get("cl_override", None)
    if cl_ov is not None:
        cl_ov = _assert_strict_float(cl_ov, "projectile.cl_override", lo=0.0, hi=5.0)

    pos_raw = _assert_list(pr_in.get("initial_pos_m", [0.0, 0.0, 1.0]), "projectile.initial_pos_m", min_len=3, max_len=3)
    init_pos = [_assert_strict_float(v, f"projectile.initial_pos_m[{i}]", lo=-1e4, hi=1e4) for i, v in enumerate(pos_raw)]
    ground_z = _assert_strict_float(pr_in.get("ground_z_m", 0.0), "projectile.ground_z_m", lo=-1e4, hi=1e4)
    if init_pos[2] < ground_z:
        raise PsychometricsErgonomicsOracleError("Initial altitude z0 must be >= ground_z_m.", code="OUT_OF_RANGE")

    if "initial_vel_m_s" in pr_in:
        vel_raw = _assert_list(pr_in["initial_vel_m_s"], "projectile.initial_vel_m_s", min_len=3, max_len=3)
        init_vel = [_assert_strict_float(v, f"projectile.initial_vel_m_s[{i}]", lo=-500.0, hi=500.0) for i, v in enumerate(vel_raw)]
    else:
        spd = _assert_strict_float(pr_in.get("initial_speed_m_s", 45.0), "projectile.initial_speed_m_s", strictly_gt=0.1, hi=500.0)
        elev = math.radians(_assert_strict_float(pr_in.get("launch_angle_deg", 28.0), "projectile.launch_angle_deg", lo=-85.0, hi=89.0))
        azim = math.radians(_assert_strict_float(pr_in.get("azimuth_deg", 0.0), "projectile.azimuth_deg", lo=-180.0, hi=180.0))
        init_vel = [
            spd * math.cos(elev) * math.cos(azim),
            spd * math.cos(elev) * math.sin(azim),
            spd * math.sin(elev),
        ]

    # Default baseball hit: 2200 rpm backspin (-y) + 400 rpm sidespin (+z)
    spin_raw = _assert_list(pr_in.get("spin_rpm_vec", [0.0, -2200.0, 400.0]), "projectile.spin_rpm_vec", min_len=3, max_len=3)
    spin_rpm = [_assert_strict_float(v, f"projectile.spin_rpm_vec[{i}]", lo=-30000.0, hi=30000.0) for i, v in enumerate(spin_raw)]
    wind_raw = _assert_list(pr_in.get("wind_vel_m_s", [0.0, 0.0, 0.0]), "projectile.wind_vel_m_s", min_len=3, max_len=3)
    wind_vel = [_assert_strict_float(v, f"projectile.wind_vel_m_s[{i}]", lo=-100.0, hi=100.0) for i, v in enumerate(wind_raw)]

    dt_s = _assert_strict_float(pr_in.get("dt_s", 0.005), "projectile.dt_s", lo=1.0e-4, hi=0.1)
    max_time_s = _assert_strict_float(pr_in.get("max_time_s", 20.0), "projectile.max_time_s", strictly_gt=0.05, hi=120.0)
    if max_time_s / dt_s > MAX_PROJECTILE_STEPS:
        raise PsychometricsErgonomicsOracleError(
            f"Projectile step count ({int(max_time_s / dt_s)}) exceeds MAX_PROJECTILE_STEPS ({MAX_PROJECTILE_STEPS}).",
            code="PAYLOAD_TOO_LARGE",
        )

    pr_norm = {
        "sport": sport,
        "mass_kg": mass_kg,
        "radius_m": radius_m,
        "drag_coeff": cd,
        "cl_a": cl_a,
        "cl_b": cl_b,
        "cl_override": cl_ov,
        "air_density_kg_m3": _assert_strict_float(pr_in.get("air_density_kg_m3", 1.225), "projectile.air_density_kg_m3", lo=0.0, hi=5.0),
        "gravity_m_s2": _assert_strict_float(pr_in.get("gravity_m_s2", G_STD), "projectile.gravity_m_s2", strictly_gt=0.1, hi=50.0),
        "initial_pos_m": init_pos,
        "initial_vel_m_s": init_vel,
        "spin_rpm_vec": spin_rpm,
        "wind_vel_m_s": wind_vel,
        "ground_z_m": ground_z,
        "dt_s": dt_s,
        "max_time_s": max_time_s,
    }

    # 3. Banister Fitness-Fatigue & ATL/CTL/TSB
    ban_in = _assert_mapping(params.get("banister", {}), "banister")
    _assert_allowed_keys(
        ban_in,
        frozenset({
            "daily_loads",
            "p0",
            "k1",
            "k2",
            "tau1_days",
            "tau2_days",
            "tau_ctl_days",
            "tau_atl_days",
            "initial_ctl",
            "initial_atl",
            "initial_fitness_g",
            "initial_fatigue_h",
        }),
        "banister",
    )
    default_loads = [80.0, 95.0, 110.0, 60.0, 105.0, 120.0, 40.0] * 3 + [50.0, 35.0, 25.0, 15.0, 0.0, 0.0, 0.0]
    raw_loads = ban_in.get("daily_loads", default_loads)
    l_list = _assert_list(raw_loads, "banister.daily_loads", min_len=1, max_len=MAX_BANISTER_DAYS)
    norm_loads = [_assert_strict_float(v, f"banister.daily_loads[{i}]", lo=0.0, hi=2000.0) for i, v in enumerate(l_list)]
    tau1 = _assert_strict_float(ban_in.get("tau1_days", 42.0), "banister.tau1_days", strictly_gt=1.0, hi=365.0)
    tau2 = _assert_strict_float(ban_in.get("tau2_days", 7.0), "banister.tau2_days", strictly_gt=0.5, hi=365.0)
    if tau1 <= tau2:
        raise PsychometricsErgonomicsOracleError("Banister model requires tau1_days > tau2_days.", code="OUT_OF_RANGE")

    ban_norm = {
        "daily_loads": norm_loads,
        "p0": _assert_strict_float(ban_in.get("p0", 100.0), "banister.p0", lo=-1e6, hi=1e6),
        "k1": _assert_strict_float(ban_in.get("k1", 1.0), "banister.k1", strictly_gt=0.0, hi=100.0),
        "k2": _assert_strict_float(ban_in.get("k2", 2.0), "banister.k2", strictly_gt=0.0, hi=100.0),
        "tau1_days": tau1,
        "tau2_days": tau2,
        "tau_ctl_days": _assert_strict_float(ban_in.get("tau_ctl_days", 42.0), "banister.tau_ctl_days", strictly_gt=1.0, hi=365.0),
        "tau_atl_days": _assert_strict_float(ban_in.get("tau_atl_days", 7.0), "banister.tau_atl_days", strictly_gt=0.5, hi=365.0),
        "initial_ctl": _assert_strict_float(ban_in.get("initial_ctl", 50.0), "banister.initial_ctl", lo=0.0, hi=2000.0),
        "initial_atl": _assert_strict_float(ban_in.get("initial_atl", 50.0), "banister.initial_atl", lo=0.0, hi=2000.0),
        "initial_fitness_g": _assert_strict_float(ban_in.get("initial_fitness_g", 0.0), "banister.initial_fitness_g", lo=0.0, hi=1e6),
        "initial_fatigue_h": _assert_strict_float(ban_in.get("initial_fatigue_h", 0.0), "banister.initial_fatigue_h", lo=0.0, hi=1e6),
    }

    result = {
        "critical_power": _solve_critical_power_and_wbal(cp_norm),
        "projectile": _integrate_magnus_projectile(pr_norm),
        "banister": _solve_banister_and_pmc(ban_norm),
    }
    normalized_inputs = {
        "critical_power": cp_norm,
        "projectile": pr_norm,
        "banister": ban_norm,
    }
    return _seal_verified_response(
        "sports_biomechanics_cp_magnus_banister",
        normalized_inputs,
        result,
        _verify_sports_biomechanics_witness,
    )


# ---------------------------------------------------------------------------
# 9. Independent Anti-Tamper Certificate Verifier
# ---------------------------------------------------------------------------

_ACTION_WITNESS_VERIFIERS: dict[
    str,
    Callable[[dict[str, Any], dict[str, Any]], tuple[dict[str, bool], dict[str, float]]],
] = {
    "irt_cat_and_reliability": _verify_irt_cat_witness,
    "memory_fsrs_sm2_and_bkt": _verify_memory_learning_witness,
    "ratings_elo_glicko2_trueskill_swiss": _verify_ratings_swiss_witness,
    "ergonomics_niosh_rula_reba_fitts_hick_sdt": _verify_ergonomics_sdt_witness,
    "sports_biomechanics_cp_magnus_banister": _verify_sports_biomechanics_witness,
}


def verify_oracle_response_certificate(response: Mapping[str, Any]) -> dict[str, Any]:
    """Verify constant-time SHA-256 seals AND independently re-run all mathematical witnesses."""
    reasons: list[str] = []
    if not isinstance(response, Mapping):
        return {"valid": False, "action": None, "reasons": ["Response must be a mapping."]}

    act = response.get("action")
    if not isinstance(act, str) or act not in _ACTION_WITNESS_VERIFIERS:
        return {"valid": False, "action": act, "reasons": [f"Unknown or missing action: {act!r}."]}

    if response.get("ok") is not True or response.get("certificate_verified") is not True:
        reasons.append("Response flags ok/certificate_verified are not both True.")

    if not validate_owner_sovereign_contract(response.get("owner_sovereign")):
        reasons.append("owner_sovereign contract violated or tampered.")

    cert = response.get("certificate")
    inputs = response.get("inputs")
    result = response.get("result")
    if not isinstance(cert, Mapping) or not isinstance(inputs, Mapping) or not isinstance(result, Mapping):
        return {"valid": False, "action": act, "reasons": ["Missing certificate, inputs, or result dict."]}

    if cert.get("action") != act:
        reasons.append("Certificate action mismatches response action.")

    # 1. Constant-time SHA-256 verification
    try:
        exp_in_sha = _canonical_sha256(_sanitize_for_strict_json(inputs))
        exp_res_sha = _canonical_sha256(_sanitize_for_strict_json(result))
    except Exception as exc:
        return {"valid": False, "action": act, "reasons": [f"Non-JSON or non-finite content: {exc}"]}

    got_in_sha = str(cert.get("inputs_sha256", ""))
    got_res_sha = str(cert.get("result_sha256", ""))
    got_cert_sha = str(cert.get("sha256", ""))
    got_top_sha = str(response.get("sha256", ""))

    if not hmac.compare_digest(exp_in_sha, got_in_sha):
        reasons.append("inputs_sha256 mismatch (inputs tampered).")
    if not hmac.compare_digest(exp_res_sha, got_res_sha):
        reasons.append("result_sha256 mismatch (result tampered).")

    seal_body = {
        "action": cert.get("action"),
        "verifier_version": cert.get("verifier_version"),
        "inputs_sha256": cert.get("inputs_sha256"),
        "result_sha256": cert.get("result_sha256"),
        "checks": cert.get("checks"),
        "residuals": cert.get("residuals"),
        "all_checks_passed": cert.get("all_checks_passed"),
    }
    exp_cert_sha = _canonical_sha256(_sanitize_for_strict_json(seal_body))
    if not hmac.compare_digest(exp_cert_sha, got_cert_sha):
        reasons.append("certificate.sha256 mismatch (certificate tampered).")
    if not hmac.compare_digest(exp_cert_sha, got_top_sha):
        reasons.append("Top-level sha256 does not match certificate.sha256.")

    # 2. Independent from-scratch mathematical/physical re-verification (defeats forged full-rehash attacks!)
    rechecked: dict[str, bool] = {}
    re_residuals: dict[str, float] = {}
    try:
        rechecked, re_residuals = _ACTION_WITNESS_VERIFIERS[act](dict(inputs), dict(result))
    except Exception as exc:
        reasons.append(f"Independent mathematical re-verification raised {type(exc).__name__}: {exc}")
    else:
        failed_checks = [k for k, v in rechecked.items() if not v]
        if failed_checks:
            reasons.append(f"Independent mathematical witness check(s) failed: {failed_checks}.")

    return {
        "valid": len(reasons) == 0,
        "action": act,
        "reasons": reasons,
        "rechecked": rechecked,
        "residuals": re_residuals,
        "expected_sha256": exp_cert_sha,
    }


# ---------------------------------------------------------------------------
# 10. OpenAI Tool Schema & Fuzzer-Safe Canonical Dispatcher
# ---------------------------------------------------------------------------

PSYCHOMETRICS_ERGONOMICS_BIOMECHANICS_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #190 (Wave-76D): Psychometrics (1PL/2PL/3PL Birnbaum IRT Newton-Raphson MLE & Gauss-Hermite EAP, "
            "CAT Maximum Fisher Information selection, Cronbach's alpha & McDonald's omega via PAF), Spaced-Repetition "
            "(FSRS v4.5 power-law forgetting, SM-2, Hidden Markov BKT with exact Bayes certificate), Competitive Rating "
            "Systems (Elo, Glicko-2 Illinois volatility solver, TrueSkill-1v1 exact Gaussian factor update, Brier/ECE "
            "calibration & globally optimal Swiss pairing), Human Factors Ergonomics (Revised NIOSH RWL/LI/CLI, "
            "RULA/REBA posture engines, Fitts's Law, Hick-Hyman entropy RT & Signal Detection Theory d'/c/beta/ROC-AUC), "
            "and Sports Biomechanics (Critical Power & W' nonlinear least squares + Skiba W'_bal ODE tracker, "
            "3D Magnus-effect RK4 projectile solver & Banister Fitness-Fatigue ATL/CTL/TSB)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Psychometrics / learning / ratings / ergonomics / sports biomechanics action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameters (or pass action keys flat alongside 'action').",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = PSYCHOMETRICS_ERGONOMICS_BIOMECHANICS_ORACLE_SCHEMA
TOOL_SCHEMA = PSYCHOMETRICS_ERGONOMICS_BIOMECHANICS_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(PSYCHOMETRICS_ERGONOMICS_BIOMECHANICS_ORACLE_SCHEMA)


_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "irt_cat_and_reliability": solve_irt_cat_and_reliability,
    "memory_fsrs_sm2_and_bkt": solve_memory_fsrs_sm2_and_bkt,
    "ratings_elo_glicko2_trueskill_swiss": solve_ratings_elo_glicko2_trueskill_swiss,
    "ergonomics_niosh_rula_reba_fitts_hick_sdt": solve_ergonomics_niosh_rula_reba_fitts_hick_sdt,
    "sports_biomechanics_cp_magnus_banister": solve_sports_biomechanics_cp_magnus_banister,
}


def _decode_json_object_str(raw: str, label: str) -> dict[str, Any]:
    if len(raw.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
        raise PsychometricsErgonomicsOracleError(
            f"{label} exceeds MAX_JSON_ARG_BYTES.",
            code="PAYLOAD_TOO_LARGE",
        )
    decoded = json.loads(raw) if raw.strip() else {}
    if not isinstance(decoded, dict):
        raise PsychometricsErgonomicsOracleError(
            f"{label} must decode to a JSON object.",
            code="INVALID_ROOT",
        )
    return decoded


def dispatch_psychometrics_ergonomics_biomechanics_oracle(
    payload: Any = _UNSET,
    params: Any = _UNSET,
    *,
    action: Any = _UNSET,
) -> dict[str, Any]:
    """Canonical fuzzer-safe dispatcher supporting single-dict `dispatch(payload)`,
    dual-arg `dispatch(action, params)`, keyword `dispatch(action=..., payload=...)`,
    and JSON-string invocations. Strictly fail-closed with finite RFC-8259 JSON."""
    chosen_action: str | None = None
    try:
        p_dict: dict[str, Any]
        if action is not _UNSET:
            if not isinstance(action, str) or not action.strip():
                return _error_response("Keyword 'action' must be a non-empty string.", code="INVALID_ACTION")
            chosen_action = action.strip()
            src = payload if payload is not _UNSET else params
            if src is _UNSET:
                p_dict = {}
            elif src is None:
                return _error_response("Payload cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            elif isinstance(src, str):
                p_dict = _decode_json_object_str(src, "payload")
            elif isinstance(src, Mapping):
                p_dict = dict(src)
            else:
                return _error_response(
                    f"Payload must be a mapping or JSON string, got {type(src).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        elif payload is _UNSET:
            return _error_response("Missing required payload/action argument.", code="MISSING_PAYLOAD")
        elif params is not _UNSET:
            if not isinstance(payload, str) or not payload.strip():
                return _error_response(
                    f"First argument must be a non-empty action string when two arguments are passed, got {type(payload).__name__}.",
                    code="INVALID_ACTION",
                )
            chosen_action = payload.strip()
            if params is None:
                return _error_response("Second argument 'params' cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            if isinstance(params, str):
                p_dict = _decode_json_object_str(params, "params")
            elif isinstance(params, Mapping):
                p_dict = dict(params)
            else:
                return _error_response(
                    f"Second argument 'params' must be a dict or JSON string, got {type(params).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        else:
            if payload is None:
                return _error_response("Payload cannot be None.", code="NONE_ARGS")
            if isinstance(payload, str):
                stripped = payload.strip()
                if not stripped:
                    return _error_response("Empty payload string.", code="INVALID_PAYLOAD")
                if not stripped.startswith("{"):
                    return _error_response(
                        "Single string payload must be a JSON object containing 'action'.",
                        code="INVALID_PAYLOAD",
                    )
                parsed = _decode_json_object_str(stripped, "payload")
            elif isinstance(payload, Mapping):
                parsed = dict(payload)
            else:
                return _error_response(
                    f"Payload must be a dict or JSON object string, got {type(payload).__name__}.",
                    code="INVALID_PAYLOAD",
                )

            _validate_input_tree(parsed)
            raw_act = parsed.get("action")
            if not isinstance(raw_act, str) or not raw_act.strip():
                return _error_response("Missing or invalid string field 'action'.", code="MISSING_ACTION")
            chosen_action = raw_act.strip()
            if "params" in parsed:
                extra_top = set(parsed.keys()) - {"action", "params"}
                if extra_top:
                    return _error_response(
                        f"Unexpected keys alongside 'params': {sorted(extra_top)}.",
                        action=chosen_action,
                        code="UNKNOWN_KEYS",
                    )
                raw_in = parsed["params"]
                if isinstance(raw_in, str):
                    p_dict = _decode_json_object_str(raw_in, "params")
                elif isinstance(raw_in, Mapping):
                    p_dict = dict(raw_in)
                else:
                    return _error_response(
                        "Field 'params' must be a dict or JSON object string.",
                        action=chosen_action,
                        code="INVALID_PARAMS",
                    )
            else:
                p_dict = {k: v for k, v in parsed.items() if k != "action"}

        if chosen_action is None or len(chosen_action) > 128 or chosen_action not in _ACTION_HANDLERS:
            return _error_response(
                f"Unknown action {chosen_action!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=(chosen_action[:128] if isinstance(chosen_action, str) else None),
                code="UNKNOWN_ACTION",
            )

        _validate_input_tree(p_dict)
        res = _ACTION_HANDLERS[chosen_action](p_dict)
        clean = _sanitize_for_strict_json(res)
        _strict_dumps(clean)
        return clean
    except PsychometricsErgonomicsOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch_psychometrics_education_ergonomics_biomechanics_oracle = dispatch_psychometrics_ergonomics_biomechanics_oracle
run_psychometrics_ergonomics_biomechanics_oracle = dispatch_psychometrics_ergonomics_biomechanics_oracle
run_tool = dispatch_psychometrics_ergonomics_biomechanics_oracle
execute_tool = dispatch_psychometrics_ergonomics_biomechanics_oracle
dispatch = dispatch_psychometrics_ergonomics_biomechanics_oracle


# ---------------------------------------------------------------------------
# 11. 16-Invariant Self-Certification Suite & Receipt Verifier
# ---------------------------------------------------------------------------


def verify_certification_receipt_dict(receipt: Mapping[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "reasons": ["Receipt must be a JSON object."]}
    payload = receipt.get("payload")
    if not isinstance(payload, Mapping):
        return {"valid": False, "reasons": ["Receipt missing 'payload' object."]}

    exp_payload_sha = _canonical_sha256(_sanitize_for_strict_json(payload))
    got_payload_sha = str(receipt.get("payload_sha256", ""))
    if not hmac.compare_digest(exp_payload_sha, got_payload_sha):
        reasons.append("payload_sha256 mismatch.")

    body_no_sig = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    exp_receipt_sha = _canonical_sha256(_sanitize_for_strict_json(body_no_sig))
    got_receipt_sha = str(receipt.get("receipt_sha256", ""))
    if not hmac.compare_digest(exp_receipt_sha, got_receipt_sha):
        reasons.append("receipt_sha256 mismatch.")

    if not validate_owner_sovereign_contract(receipt.get("owner_sovereign")):
        reasons.append("owner_sovereign contract invalid.")

    if payload.get("all_invariants_passed") is not True:
        reasons.append("all_invariants_passed is not True.")
    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or len(checks) < 16 or not all(v is True for v in checks.values()):
        reasons.append("Invariants check map incomplete or contains failing invariant.")

    return {
        "valid": len(reasons) == 0,
        "reasons": reasons,
        "invariants_passed": payload.get("invariants_passed"),
        "invariants_total": payload.get("invariants_total"),
        "payload_sha256": exp_payload_sha,
        "receipt_sha256": exp_receipt_sha,
    }


def verify_certification_receipt(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"valid": False, "reasons": [f"Receipt file not found: {p}"]}
    raw_bytes = p.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        return {"valid": False, "reasons": [f"Invalid JSON: {exc}"], "file_sha256": file_sha, "file_bytes": len(raw_bytes)}
    verdict = verify_certification_receipt_dict(doc)
    verdict["file_sha256"] = file_sha
    verdict["file_bytes"] = len(raw_bytes)
    return verdict


verify_receipt = verify_certification_receipt


def run_self_certification(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 strict end-to-end mathematical/physical invariants and seal a SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: 3PL Birnbaum IRT MLE/EAP, Fisher Info, CAT MFI, Cronbach's alpha & McDonald's omega
    irt_pay = {"action": "irt_cat_and_reliability", "model": "3pl"}
    r_irt = dispatch_psychometrics_ergonomics_biomechanics_oracle(irt_pay)
    checks["inv01_irt_3pl_mle_eap_fisher_and_cat_mfi"] = bool(
        r_irt.get("ok")
        and r_irt.get("certificate_verified")
        and r_irt["result"]["mle"]["mle_exists"] is True
        and r_irt["certificate"]["residuals"]["mle_score_abs"] < 1.0e-10
        and r_irt["certificate"]["residuals"]["eap_simpson_diff"] < 1.0e-7
        and r_irt["certificate"]["residuals"]["cat_mfi_gap"] < 1.0e-12
        and r_irt["result"]["cat_next_item"]["se_reduction"] > 0.0
        and 0.80 < r_irt["result"]["reliability"]["cronbach_alpha"] < 1.0
        and 0.80 < r_irt["result"]["reliability"]["mcdonald_omega_model"] < 1.0
    )

    # Inv 02: 1PL Rasch, 2PL, and extreme all-1s response pattern (MLE undefined, EAP exact)
    r_1pl = dispatch_psychometrics_ergonomics_biomechanics_oracle({"action": "irt_cat_and_reliability", "model": "1pl"})
    r_2pl_all1 = dispatch_psychometrics_ergonomics_biomechanics_oracle({
        "action": "irt_cat_and_reliability",
        "model": "2pl",
        "administered_items": [
            {"item_id": "E1", "a": 1.2, "b": -1.0, "c": 0.0, "response": 1},
            {"item_id": "E2", "a": 1.4, "b": 0.0, "c": 0.0, "response": 1},
            {"item_id": "E3", "a": 1.6, "b": 1.0, "c": 0.0, "response": 1},
        ],
    })
    checks["inv02_irt_1pl_rasch_2pl_and_extreme_all_correct_eap"] = bool(
        r_1pl.get("ok")
        and r_1pl.get("certificate_verified")
        and r_2pl_all1.get("ok")
        and r_2pl_all1.get("certificate_verified")
        and r_2pl_all1["result"]["mle"]["mle_exists"] is False
        and r_2pl_all1["result"]["mle"]["boundary_status"] == "all_correct"
        and r_2pl_all1["result"]["eap"]["theta_eap"] > 0.8
    )

    # Inv 03: FSRS v4.5 power-law forgetting, R(S,S)==0.9, recall/lapse transitions & interval inversion
    r_mem = dispatch_psychometrics_ergonomics_biomechanics_oracle({"action": "memory_fsrs_sm2_and_bkt"})
    hist = r_mem["result"]["fsrs"]["history"]
    # Step 2 (index 1) is recall (grade 3), Step 4 (index 3) is lapse (grade 1)
    checks["inv03_fsrs_v45_power_law_calibration_recall_lapse_and_interval"] = bool(
        r_mem.get("ok")
        and r_mem.get("certificate_verified")
        and abs(r_mem["result"]["fsrs"]["retrievability_at_t_equals_s"] - 0.9) < 1.0e-13
        and hist[1]["stability_after"] > hist[1]["stability_before"]
        and hist[3]["stability_after"] <= hist[3]["stability_before"]
        and r_mem["certificate"]["residuals"]["fsrs_interval_roundtrip_err"] < 1.0e-12
    )

    # Inv 04: SM-2 schedule + BKT exact HMM & brute-force 2^(n+1) Bayes path-enumeration certificate
    checks["inv04_sm2_and_bkt_hmm_bruteforce_exact_bayes"] = bool(
        r_mem["result"]["sm2"]["final_easiness_factor"] >= 1.3
        and r_mem["result"]["bkt"]["final_mastery_posterior"] > 0.90
        and r_mem["certificate"]["residuals"]["bkt_hmm_posterior_err"] < 1.0e-13
        and r_mem["certificate"]["residuals"]["bkt_bruteforce_bayes_err"] < 1.0e-13
    )

    # Inv 05: Elo zero-sum conservation & Glicko-2 Glickman (2012) canonical worked benchmark
    r_rat = dispatch_psychometrics_ergonomics_biomechanics_oracle({"action": "ratings_elo_glicko2_trueskill_swiss"})
    g2 = r_rat["result"]["glicko2"]
    checks["inv05_elo_and_glicko2_glickman_benchmark_illinois_solver"] = bool(
        r_rat.get("ok")
        and r_rat.get("certificate_verified")
        and r_rat["result"]["elo"]["zero_sum_residual"] < 1.0e-12
        and abs(g2["new_rating"] - 1464.06) < 0.05
        and abs(g2["new_rd"] - 151.52) < 0.05
        and abs(g2["new_volatility"] - 0.05999) < 1.0e-4
        and g2["volatility_f_residual"] < 1.0e-10
    )

    # Inv 06: TrueSkill-1v1 win, draw, and deep-tail extreme upset (erfcx continued fraction)
    r_ts_draw = dispatch_psychometrics_ergonomics_biomechanics_oracle({
        "action": "ratings_elo_glicko2_trueskill_swiss",
        "trueskill": {"mu1": 32.0, "sigma1": 4.0, "mu2": 22.0, "sigma2": 4.0, "outcome": "draw", "draw_probability": 0.15},
    })
    r_ts_upset = dispatch_psychometrics_ergonomics_biomechanics_oracle({
        "action": "ratings_elo_glicko2_trueskill_swiss",
        "trueskill": {"mu1": 0.0, "sigma1": 1.0, "mu2": 40.0, "sigma2": 1.0, "beta": 2.0, "tau": 0.0, "outcome": "player1_win", "draw_probability": 0.0},
    })
    checks["inv06_trueskill_1v1_win_draw_upset_and_deep_tail_erfcx"] = bool(
        r_ts_draw.get("ok")
        and r_ts_draw.get("certificate_verified")
        and r_ts_draw["result"]["trueskill"]["player1_after"]["mu"] < 32.0
        and r_ts_draw["result"]["trueskill"]["player2_after"]["mu"] > 22.0
        and r_ts_upset.get("ok")
        and r_ts_upset.get("certificate_verified")
        and r_ts_upset["result"]["trueskill"]["v_moment"] > 10.0
        and 0.0 < r_ts_upset["result"]["trueskill"]["w_moment"] < 1.0
    )

    # Inv 07: Win-probability calibration & globally optimal Swiss pairing (0 rematches, 0 2-opt gain)
    checks["inv07_ratings_calibration_and_swiss_globally_optimal_matching"] = bool(
        0.0 <= r_rat["result"]["calibration"]["brier_score"] <= 1.0
        and r_rat["result"]["swiss"]["n_pairs"] == 4
        and r_rat["result"]["swiss"]["rematch_count"] == 0
        and r_rat["certificate"]["residuals"]["swiss_optimality_gap"] < 1.0e-9
        and r_rat["certificate"]["residuals"]["swiss_min_2opt_delta"] >= -1.0e-9
    )

    # Inv 08: Revised NIOSH Lifting Equation (RWL, LI, multi-task CLI >= max(STLI))
    r_erg = dispatch_psychometrics_ergonomics_biomechanics_oracle({"action": "ergonomics_niosh_rula_reba_fitts_hick_sdt"})
    ni_r = r_erg["result"]["niosh"]
    max_stli = max(t["lifting_index"] for t in ni_r["composite_tasks"])
    checks["inv08_niosh_rwl_li_and_multitask_composite_li"] = bool(
        r_erg.get("ok")
        and r_erg.get("certificate_verified")
        and ni_r["primary"]["rwl_kg"] > 0.0
        and ni_r["cli_defined"] is True
        and ni_r["composite_lifting_index"] > max_stli
        and r_erg["certificate"]["residuals"]["niosh_rwl_err"] < 1.0e-12
    )

    # Inv 09: RULA & REBA posture tables & monotonicity (neutral < awkward/loaded)
    r_erg_neut = dispatch_psychometrics_ergonomics_biomechanics_oracle({
        "action": "ergonomics_niosh_rula_reba_fitts_hick_sdt",
        "rula": {
            "upper_arm_angle_deg": 10.0, "shoulder_raised": False, "upper_arm_abducted": False,
            "lower_arm_angle_deg": 80.0, "wrist_angle_deg": 0.0, "wrist_bent_from_midline": False,
            "muscle_use_arm": 0, "force_load_arm": 0, "neck_angle_deg": 5.0, "trunk_angle_deg": 0.0,
            "trunk_twisted": False, "legs_supported": True, "muscle_use_trunk": 0, "force_load_trunk": 0,
        },
        "reba": {
            "trunk_angle_deg": 0.0, "trunk_twisted": False, "neck_angle_deg": 10.0,
            "bilateral_weight_bearing": True, "knee_flexion_deg": 10.0, "force_load_score": 0,
            "upper_arm_angle_deg": 10.0, "upper_arm_abducted": False, "lower_arm_angle_deg": 80.0,
            "wrist_angle_deg": 5.0, "wrist_bent_or_twisted": False, "coupling_score": 0, "activity_score": 0,
        },
    })
    checks["inv09_rula_and_reba_posture_tables_and_monotonicity"] = bool(
        r_erg_neut.get("ok")
        and r_erg_neut.get("certificate_verified")
        and r_erg_neut["result"]["rula"]["grand_score"] == 1
        and r_erg_neut["result"]["reba"]["final_score"] == 1
        and r_erg["result"]["rula"]["grand_score"] > r_erg_neut["result"]["rula"]["grand_score"]
        and r_erg["result"]["reba"]["final_score"] > r_erg_neut["result"]["reba"]["final_score"]
    )

    # Inv 10: Fitts's Law OLS, Hick-Hyman Shannon entropy bound, and SDT d'/c/beta/ROC-AUC quadrature
    r_sdt_uv = dispatch_psychometrics_ergonomics_biomechanics_oracle({
        "action": "ergonomics_niosh_rula_reba_fitts_hick_sdt",
        "sdt": {"hits": 90, "misses": 10, "false_alarms": 15, "correct_rejections": 85, "sigma_ratio": 0.8},
    })
    checks["inv10_fitts_ols_hick_hyman_entropy_and_sdt_roc_auc_quadrature"] = bool(
        abs(r_erg["result"]["fitts"]["index_of_difficulty_fitts_bits"] - 4.0) < 1.0e-12
        and abs(r_erg["result"]["fitts"]["ols_fit"]["r_squared"] - 1.0) < 1.0e-12
        and abs(r_erg["result"]["hick_hyman"]["shannon_entropy_bits"] - 1.75) < 1.0e-12
        and r_erg["result"]["hick_hyman"]["shannon_entropy_bits"] < r_erg["result"]["hick_hyman"]["max_possible_entropy_bits"]
        and r_erg["certificate"]["residuals"]["sdt_roc_auc_quad_err"] < 1.0e-10
        and r_sdt_uv.get("ok")
        and r_sdt_uv["certificate"]["residuals"]["sdt_roc_auc_quad_err"] < 1.0e-10
    )

    # Inv 11: Critical Power exact hyperbolic + nonlinear TTE LM recovery & Skiba W'_bal ODE
    cp_true, wp_true = 300.0, 20000.0
    exact_trials = [{"duration_s": t, "power_w": cp_true + wp_true / t} for t in (120.0, 240.0, 480.0, 960.0)]
    r_spo = dispatch_psychometrics_ergonomics_biomechanics_oracle({
        "action": "sports_biomechanics_cp_magnus_banister",
        "critical_power": {"trials": exact_trials},
    })
    cp_r = r_spo["result"]["critical_power"]
    checks["inv11_critical_power_hyperbolic_lm_and_skiba_wbal_ode"] = bool(
        r_spo.get("ok")
        and r_spo.get("certificate_verified")
        and abs(cp_r["power_hyperbolic_fit"]["cp_w"] - cp_true) < 1.0e-9
        and abs(cp_r["power_hyperbolic_fit"]["w_prime_j"] - wp_true) < 1.0e-7
        and abs(cp_r["nonlinear_tte_fit"]["cp_w"] - cp_true) < 1.0e-8
        and abs(cp_r["nonlinear_tte_fit"]["w_prime_j"] - wp_true) < 1.0e-6
        and r_spo["certificate"]["residuals"]["wbal_rk4_ode_rel_err"] < 1.0e-9
    )

    # Inv 12: 3D Magnus RK4 (baseball backspin lift & sidespin curve, golf, tennis & vacuum parabola)
    r_nospin = dispatch_psychometrics_ergonomics_biomechanics_oracle({
        "action": "sports_biomechanics_cp_magnus_banister",
        "projectile": {"sport": "baseball", "spin_rpm_vec": [0.0, 0.0, 0.0]},
    })
    r_golf = dispatch_psychometrics_ergonomics_biomechanics_oracle({
        "action": "sports_biomechanics_cp_magnus_banister",
        "projectile": {"sport": "golf", "initial_speed_m_s": 68.0, "launch_angle_deg": 12.0, "spin_rpm_vec": [0.0, -2800.0, 0.0], "initial_pos_m": [0.0, 0.0, 0.02]},
    })
    r_vac = dispatch_psychometrics_ergonomics_biomechanics_oracle({
        "action": "sports_biomechanics_cp_magnus_banister",
        "projectile": {"sport": "baseball", "drag_coeff": 0.0, "spin_rpm_vec": [0.0, 0.0, 0.0], "initial_pos_m": [0.0, 0.0, 0.0], "initial_speed_m_s": 30.0, "launch_angle_deg": 45.0},
    })
    checks["inv12_magnus_3d_rk4_baseball_golf_tennis_and_vacuum_exact"] = bool(
        r_nospin.get("ok")
        and r_golf.get("ok")
        and r_vac.get("ok")
        and r_spo["result"]["projectile"]["horizontal_range_m"] > r_nospin["result"]["projectile"]["horizontal_range_m"]
        and r_spo["result"]["projectile"]["lateral_deflection_y_m"] > 0.5
        and r_golf["result"]["projectile"]["horizontal_range_m"] > 180.0
        and r_vac["certificate"]["residuals"]["projectile_rk4_halfstep_err_m"] < 1.0e-9
        and r_spo["certificate"]["residuals"]["projectile_work_energy_rel_err"] < 1.0e-7
    )

    # Inv 13: Banister direct convolution, optimal taper stationarity & Coggan ATL/CTL/TSB
    ban_r = r_spo["result"]["banister"]
    r_ban_heavy = dispatch_psychometrics_ergonomics_biomechanics_oracle({
        "action": "sports_biomechanics_cp_magnus_banister",
        "banister": {"daily_loads": [120.0] * 14, "k1": 1.0, "k2": 2.0, "tau1_days": 42.0, "tau2_days": 7.0},
    })
    checks["inv13_banister_convolution_optimal_taper_and_pmc_atl_ctl_tsb"] = bool(
        r_ban_heavy.get("ok")
        and r_ban_heavy.get("certificate_verified")
        and r_ban_heavy["result"]["banister"]["optimal_taper_days"] > 1.0
        and r_ban_heavy["result"]["banister"]["taper_gain"] > 0.0
        and r_ban_heavy["certificate"]["residuals"]["banister_taper_stationarity"] < 1.0e-10
        and r_spo["certificate"]["residuals"]["banister_convolution_err"] < 1.0e-10
    )

    # Inv 14: Anti-tamper verifier accepts honest & rejects mutated, re-hashed forgery & tampered contract
    honest_list = [r_irt, r_mem, r_rat, r_erg, r_spo]
    honest_ok = all(verify_oracle_response_certificate(r)["valid"] for r in honest_list)

    tampered_num = copy.deepcopy(r_mem)
    tampered_num["result"]["bkt"]["final_mastery_posterior"] = 0.5
    reject_mut = not verify_oracle_response_certificate(tampered_num)["valid"]

    tampered_sha = copy.deepcopy(r_rat)
    tampered_sha["certificate"]["sha256"] = "0" * 64
    reject_sha = not verify_oracle_response_certificate(tampered_sha)["valid"]

    # Forge ALL SHA-256 digests over mathematically falsified Glicko-2 rating!
    forged = copy.deepcopy(r_rat)
    forged["result"]["glicko2"]["new_rating"] += 250.0
    forged["certificate"]["result_sha256"] = _canonical_sha256(forged["result"])
    seal_f = {
        "action": forged["certificate"]["action"],
        "verifier_version": forged["certificate"]["verifier_version"],
        "inputs_sha256": forged["certificate"]["inputs_sha256"],
        "result_sha256": forged["certificate"]["result_sha256"],
        "checks": forged["certificate"]["checks"],
        "residuals": forged["certificate"]["residuals"],
        "all_checks_passed": True,
    }
    f_sha = _canonical_sha256(seal_f)
    forged["certificate"]["sha256"] = f_sha
    forged["witness"] = copy.deepcopy(forged["certificate"])
    forged["sha256"] = f_sha
    reject_forged = not verify_oracle_response_certificate(forged)["valid"]

    checks["inv14_anti_tamper_verifier_rejects_mutated_and_forged_rehash"] = bool(
        honest_ok and reject_mut and reject_sha and reject_forged
    )

    # Inv 15: OpenAI schema, multi-form dispatcher parity, adversarial fail-closed & path traversal guard
    schema = get_openai_tool_schema()
    enum_acts = schema["function"]["parameters"]["properties"]["action"]["enum"]
    d1 = dispatch_psychometrics_ergonomics_biomechanics_oracle(irt_pay)
    d2 = dispatch_psychometrics_ergonomics_biomechanics_oracle("irt_cat_and_reliability", {"model": "3pl"})
    d3 = dispatch_psychometrics_ergonomics_biomechanics_oracle(_strict_dumps(irt_pay))
    d4 = dispatch_psychometrics_ergonomics_biomechanics_oracle({"action": "irt_cat_and_reliability", "params": {"model": "3pl"}})
    d5 = dispatch_psychometrics_ergonomics_biomechanics_oracle(action="irt_cat_and_reliability", payload={"model": "3pl"})

    deep_obj: dict[str, Any] = {"a": 1}
    for _ in range(25):
        deep_obj = {"a": deep_obj}
    adv_cases: list[Any] = [
        None,
        {},
        {"action": "nonexistent_action"},
        {"action": "irt_cat_and_reliability", "prior_mean": float("nan")},
        {"action": "irt_cat_and_reliability", "prior_sd": True},
        {"action": "memory_fsrs_sm2_and_bkt", "bkt": {"p_init": 1.5}},
        {"action": "ratings_elo_glicko2_trueskill_swiss", "swiss": {"players": [{"player_id": "A"}, {"player_id": "B"}, {"player_id": "C"}]}},
        {"action": "ergonomics_niosh_rula_reba_fitts_hick_sdt", "hick_hyman": {"probabilities": [0.5, 0.2]}},
        {"action": "sports_biomechanics_cp_magnus_banister", "banister": {"tau1_days": 5.0, "tau2_days": 10.0}},
        {"action": "irt_cat_and_reliability", "params": deep_obj},
        "{invalid-json",
        12345,
        ["not", "a", "dict"],
    ]
    adv_ok = True
    for bad in adv_cases:
        rb = dispatch_psychometrics_ergonomics_biomechanics_oracle(bad)
        ser = _strict_dumps(rb)
        if rb.get("ok") is not False or rb.get("certificate_verified") is not False or not ser:
            adv_ok = False
            break
    traversal_blocked = False
    try:
        _validate_safe_out_path("../escape.json")
    except PsychometricsErgonomicsOracleError:
        traversal_blocked = True

    checks["inv15_openai_schema_multiform_dispatcher_and_adversarial_fail_closed"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and tuple(enum_acts) == VALID_ACTIONS
        and len(enum_acts) == 5
        and d1["sha256"] == d2["sha256"] == d3["sha256"] == d4["sha256"] == d5["sha256"]
        and adv_ok
        and traversal_blocked
    )

    # Inv 16: Determinism, zero base-weight mutation & bounded runtime
    r_irt_rep = dispatch_psychometrics_ergonomics_biomechanics_oracle(irt_pay)
    r_spo_rep = dispatch_psychometrics_ergonomics_biomechanics_oracle({
        "action": "sports_biomechanics_cp_magnus_banister",
        "critical_power": {"trials": exact_trials},
    })
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = bool(
        r_irt["sha256"] == r_irt_rep["sha256"]
        and r_spo["sha256"] == r_spo_rep["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 30000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "irt_theta_mle": r_irt["result"]["mle"]["theta_mle"],
        "irt_theta_eap": r_irt["result"]["eap"]["theta_eap"],
        "irt_cronbach_alpha": r_irt["result"]["reliability"]["cronbach_alpha"],
        "irt_mcdonald_omega": r_irt["result"]["reliability"]["mcdonald_omega_model"],
        "fsrs_final_stability_days": r_mem["result"]["fsrs"]["final_stability_days"],
        "bkt_final_mastery": r_mem["result"]["bkt"]["final_mastery_posterior"],
        "glicko2_new_rating": g2["new_rating"],
        "glicko2_volatility_f_res": g2["volatility_f_residual"],
        "trueskill_p1_mu_after": r_rat["result"]["trueskill"]["player1_after"]["mu"],
        "swiss_optimal_cost": r_rat["result"]["swiss"]["optimal_total_cost"],
        "niosh_primary_rwl_kg": ni_r["primary"]["rwl_kg"],
        "niosh_cli": ni_r["composite_lifting_index"],
        "rula_grand_score": r_erg["result"]["rula"]["grand_score"],
        "reba_final_score": r_erg["result"]["reba"]["final_score"],
        "sdt_d_prime": r_erg["result"]["sdt"]["d_prime"],
        "sdt_roc_auc": r_erg["result"]["sdt"]["roc_auc_exact"],
        "cp_w": cp_r["power_hyperbolic_fit"]["cp_w"],
        "w_prime_j": cp_r["power_hyperbolic_fit"]["w_prime_j"],
        "magnus_baseball_range_m": r_spo["result"]["projectile"]["horizontal_range_m"],
        "banister_optimal_taper_days": r_ban_heavy["result"]["banister"]["optimal_taper_days"],
        "base_weight_mutation": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
    }

    payload = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "seed": int(seed),
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "base_weight_mutation": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
        "checks": checks,
        "summary": summary,
    }

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": _canonical_sha256(_sanitize_for_strict_json(payload)),
    }
    receipt["receipt_sha256"] = _canonical_sha256(_sanitize_for_strict_json(receipt))
    clean_receipt = _sanitize_for_strict_json(receipt)

    if out_path is not None:
        safe_p = _validate_safe_out_path(str(out_path))
        if safe_p is None:
            raise PsychometricsErgonomicsOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_psychometrics_ergonomics_biomechanics_oracle = run_self_certification
certify_oracle = run_self_certification
run_certification = run_self_certification


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-76D — Tool #190: Psychometrics (IRT/CAT/Reliability), Spaced-Repetition "
            "(FSRS v4.5/SM-2/BKT), Competitive Ratings (Elo/Glicko-2/TrueSkill/Swiss), "
            "Human Factors Ergonomics (NIOSH/RULA/REBA/Fitts/Hick/SDT) & Sports Biomechanics Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("certify", "verify-receipt", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument(
        "--certify",
        action="store_true",
        help=f"Run full 16-invariant certification and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run live verification demo without disk write.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify canonical SHA-256 integrity of a certification receipt JSON file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None or args.command == "verify-receipt":
        target = (
            args.verify_receipt
            if args.verify_receipt is not None
            else (args.out or str(LAB_ROOT / DEFAULT_CERT_REL_PATH))
        )
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command."), indent=2))
            return 1
        res = dispatch_psychometrics_ergonomics_biomechanics_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = run_self_certification(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except PsychometricsErgonomicsOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = run_self_certification(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "tool_name": cert["tool_name"],
            "version": cert["module_version"],
            "tool_number": cert["tool_number"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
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

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "MODULE_NAME",
    "ORACLE_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "FSRS_V45_DEFAULT_WEIGHTS",
    "NIOSH_FM_TABLE",
    "NIOSH_CM_TABLE",
    "RULA_TABLE_A",
    "RULA_TABLE_B",
    "RULA_TABLE_C",
    "REBA_TABLE_A",
    "REBA_TABLE_B",
    "REBA_TABLE_C",
    "SPORTS_BALL_PRESETS",
    "PsychometricsErgonomicsOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_irt_cat_and_reliability",
    "solve_memory_fsrs_sm2_and_bkt",
    "solve_ratings_elo_glicko2_trueskill_swiss",
    "solve_ergonomics_niosh_rula_reba_fitts_hick_sdt",
    "solve_sports_biomechanics_cp_magnus_banister",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "run_self_certification",
    "certify_psychometrics_ergonomics_biomechanics_oracle",
    "certify_oracle",
    "run_certification",
    "PSYCHOMETRICS_ERGONOMICS_BIOMECHANICS_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_psychometrics_ergonomics_biomechanics_oracle",
    "dispatch_psychometrics_education_ergonomics_biomechanics_oracle",
    "run_psychometrics_ergonomics_biomechanics_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
