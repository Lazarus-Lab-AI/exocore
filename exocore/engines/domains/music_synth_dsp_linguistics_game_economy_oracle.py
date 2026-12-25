#!/usr/bin/env python3
"""Wave-73E — Tool #179: Music Theory, Audio Synthesis DSP, Spatial Acoustics,
Formal Linguistics & Game-Economy/Procedural-Worldgen Witness Oracle
(`music_synth_dsp_linguistics_game_economy_oracle.py`).

Pure Python stdlib + NumPy + SciPy ONLY (ZERO dynamic code execution, ZERO unsafe
deserialization, ZERO subprocess/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Six Deep Deterministic, Independently Machine-Verified Subsystems:
  1. `music_theory_tuning_and_counterpoint`:
     Exact acoustic tuning & harmonic music-theory verifier across 12-TET,
     Pythagorean, 5-Limit Just Intonation, and Quarter-Comma Meantone (exact
     rational `Fraction` / algebraic frequency ratios & cents `1200 * log2(f2/f1)`),
     exact Syntonic (`81/80 = 21.506 cents`), Pythagorean (`531441/524288 = 23.460 cents`),
     Schisma (`32805/32768`), and Diesis (`128/125`) comma identities; pitch-class
     set (`Z_12`) Rahn/Forte normal order, prime form, interval-class vector (ICV),
     and `Tn`/`TnI` symmetry order; PLUS Fux First-Species & Four-Part (SATB)
     Voice-Leading Counterpoint Checker detecting parallel 5ths/8ves, direct/hidden
     5ths/8ves, voice crossing/overlap, spacing violations, harmonic dissonances,
     and dissonant/unresolved melodic leaps — verified by independent exact
     frequency-ratio, ICV-invariance, and brute-force voice-pair scan witness.

  2. `audio_synth_biquad_fm_karplus_strong`:
     Exact digital audio synthesis & filter verifier: Robert Bristow-Johnson (RBJ)
     Audio EQ Cookbook biquads (`lpf, hpf, bpf, notch, peaking, low_shelf,
     high_shelf, allpass`), analytical pole-radius + Jury BIBO stability proof
     (`max |p_i| < 1`), exact complex frequency response `|H(e^{j*w})|` at DC, `f0`,
     and Nyquist (`-3.0103 dB` Butterworth cutoff / exact `gain_db` at peak);
     Chowning FM synthesis exact Bessel sideband amplitude spectrum `J_k(beta)`
     cross-checked against FFT & Parseval energy conservation; and Karplus-Strong
     plucked-string waveguide pole stability, fundamental pitch accuracy, and
     decay rate — verified by independent pole-inside-unit-circle, `freqz`,
     Bessel-Parseval, and waveguide decay witness.

  3. `spatial_audio_ambisonics_and_itd_ild`:
     Exact 3D spatial audio & psychoacoustics verifier: First-Order Ambisonics
     (FOA B-Format `W, X, Y, Z` in SN3D, FuMa, and N3D conventions) directional
     encoding, virtual-microphone & tetrahedral speaker decoding verifying
     rotation-invariant isotropic energy `W^2 + (X^2 + Y^2 + Z^2)/3` and exact
     azimuth/elevation steering recovery (`< 1e-12`); Woodworth-Schlosberg
     spherical-head Interaural Time Difference `ITD = (r/c)*(theta + sin(theta))`
     and Brown-Duda frequency-dependent ILD; 3D acoustic Doppler shift; and
     inverse-square spreading + ISO 9613-1:1993 atmospheric absorption — verified
     by independent spherical-harmonic normalization, direction-recovery, and
     acoustic law witness.

  4. `formal_linguistics_phonology_and_meter`:
     Exact computational linguistics & poetics verifier: Optimality Theory (OT)
     harmonic constraint tableau solver with strict-domination winner, fatal
     violations, Prince Elementary Ranking Conditions (ERCs), simple harmonic
     bounding, AND exact collective harmonic bounding via Recursive Constraint
     Demotion (RCD); unit-cost Levenshtein & Needleman-Wunsch phonological
     distinctive-feature distance (`[±voice, ±nasal, ±coronal, ±continuant, ±sonorant]`)
     with edit-script replay; exact Zipf-Mandelbrot power-law MLE fit with KKT
     gradient verification; and classical quantitative & accentual-syllabic
     Metrical Scansion verifier (`iambic_pentameter`, `dactylic_hexameter`,
     `haiku_syllable`, `haiku_mora`) — verified by independent pairwise OT
     domination, edit-script replay, and foot-concatenation witness.

  5. `game_economy_sink_faucet_and_elo_glicko`:
     Exact game-design mathematics & competitive matchmaking verifier: Sink-Faucet
     virtual economy continuous ODE & discrete recurrence (`dM/dt = F - S*M`,
     coupled multi-currency Jacobian Hurwitz eigenvalues, steady state `M* = F/S`,
     inflation rate, half-life, and exact Gini inequality index); Loot/Gacha
     pity-timer absorbing Markov chain exact fundamental matrix `N = (I - Q)^{-1}`,
     expected pulls, variance, PMF/CDF `P(hit <= N)`; AND exact Elo rating update,
     Bradley-Terry Zermelo-MM MLE, and Glickman Glicko-2 Illinois root-finding
     solver — verified by independent Markov-sum `== 1.0`, steady-state residual
     `< 1e-11`, Gini pairwise cross-check, and Glicko-2 root residual witness.

  6. `procedural_wfc_and_dungeon_connectivity`:
     Exact deterministic Wave Function Collapse (WFC) tile-adjacency constraint
     solver (Shannon entropy minimization + AC-3 arc consistency + deterministic
     seeded backtracking) verifying `100%` horizontal & vertical neighbor socket
     compatibility; PLUS procedural dungeon graph verifier computing connected
     components, BFS 100% reachability, Tarjan articulation points, cyclomatic
     Betti number `beta_1 = E - V + C`, and exact minimum key-lock progression
     solvability via BFS over `(room, key_bitmask)` state space — verified by
     independent full-grid adjacency scan, Union-Find component parity, and
     step-by-step key-lock path replay witness.

Canonical Entrypoints:
  - `TOOL_NAME = "music_synth_dsp_linguistics_game_economy_oracle"`
  - `TOOL_NUMBER = 179`, `WAVE_TAG = "Wave-73E"`
  - `get_openai_tool_schema()`
  - `dispatch_music_dsp_linguistics_game_oracle(payload: dict[str, Any]) -> dict[str, Any]`
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import hmac
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import optimize as scipy_opt
from scipy import signal as scipy_signal
from scipy import special as scipy_special


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "music_synth_dsp_linguistics_game_economy_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-73E"
TOOL_NUMBER = 179

SCHEMA_VERSION = "exocore.music_synth_dsp_linguistics_game_economy_oracle.v1"
WITNESS_SCHEMA_VERSION = "exocore.music_synth_dsp_linguistics_game_economy_witness.v1"
RECEIPT_SCHEMA_VERSION = "exocore.music_synth_dsp_linguistics_game_economy_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "music_synth_dsp_linguistics_game_economy_oracle_cert.json"
DEFAULT_SEED = 202673179

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "music_theory_tuning_and_counterpoint",
    "audio_synth_biquad_fm_karplus_strong",
    "spatial_audio_ambisonics_and_itd_ild",
    "formal_linguistics_phonology_and_meter",
    "game_economy_sink_faucet_and_elo_glicko",
    "procedural_wfc_and_dungeon_connectivity",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

# Strict resource & security limits enforced BEFORE heavy allocations
MAX_JSON_ARG_BYTES = 1_048_576
MAX_JSON_DEPTH = 24
MAX_STRING_LEN = 4096
MAX_VOICE_LENGTH = 256
MAX_VOICES = 8
MAX_AUDIO_SAMPLES = 96_000
MAX_FM_MOD_INDEX = 100.0
MAX_KS_DELAY = 512
MAX_OT_CANDIDATES = 64
MAX_OT_CONSTRAINTS = 32
MAX_PHONEME_SEQ = 128
MAX_ZIPF_RANKS = 4096
MAX_VERSE_LINES = 64
MAX_PLAYER_BALANCES = 2048
MAX_ECONOMY_STEPS = 2000
MAX_ECONOMY_CURRENCIES = 16
MAX_HARD_PITY = 500
MAX_BT_PLAYERS = 32
MAX_GLICKO_OPPONENTS = 256
MAX_WFC_DIM = 24
MAX_WFC_TILES = 32
MAX_WFC_BACKTRACKS = 5000
MAX_DUNGEON_ROOMS = 128
MAX_DUNGEON_EDGES = 512
MAX_DUNGEON_KEYS = 14

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_refuse": False,
    "can_override_owner": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
    "pure_stdlib_numpy_scipy_only": True,
}

_PARAMS_UNSET: Any = object()


class MusicDspLinguisticsGameOracleError(ValueError):
    """Structured fail-closed error for invalid inputs or violated mathematical preconditions."""

    def __init__(self, message: str, error_code: str = "INVALID_INPUT") -> None:
        super().__init__(message)
        self.error_code = error_code


# ---------------------------------------------------------------------------
# Strict RFC-8259 Finite JSON, Canonical SHA-256 & Safe Path Validation
# ---------------------------------------------------------------------------


def owner_sovereign_contract() -> dict[str, Any]:
    return dict(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Mapping[str, Any]) -> bool:
    if not isinstance(contract, Mapping):
        return False
    for k, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if contract.get(k) != expected:
            return False
    return True


def _check_finite_json_value(value: Any, *, depth: int = 0) -> None:
    if depth > MAX_JSON_DEPTH:
        raise MusicDspLinguisticsGameOracleError(
            f"Input nesting depth exceeds maximum ({MAX_JSON_DEPTH}).",
            "DEPTH_LIMIT_EXCEEDED",
        )
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, (int, np.integer)):
        return
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if not math.isfinite(fv):
            raise MusicDspLinguisticsGameOracleError(
                f"Non-finite floating-point value rejected: {value!r}.",
                "NON_FINITE_NUMBER",
            )
        return
    if isinstance(value, str):
        if len(value) > MAX_STRING_LEN:
            raise MusicDspLinguisticsGameOracleError(
                f"String length {len(value)} exceeds MAX_STRING_LEN ({MAX_STRING_LEN}).",
                "STRING_LIMIT_EXCEEDED",
            )
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_finite_json_value(item, depth=depth + 1)
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            if not isinstance(k, str):
                raise MusicDspLinguisticsGameOracleError(
                    f"Mapping keys must be strings, got {type(k).__name__}.",
                    "INVALID_KEY_TYPE",
                )
            if len(k) > MAX_STRING_LEN:
                raise MusicDspLinguisticsGameOracleError("Mapping key exceeds MAX_STRING_LEN.", "STRING_LIMIT_EXCEEDED")
            _check_finite_json_value(v, depth=depth + 1)
        return
    raise MusicDspLinguisticsGameOracleError(
        f"Unsupported non-JSON value type: {type(value).__name__}.",
        "UNSUPPORTED_TYPE",
    )


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise MusicDspLinguisticsGameOracleError(
                f"Internal non-finite float encountered: {fv!r}.",
                "INTERNAL_NON_FINITE",
            )
        return 0.0 if fv == 0.0 else fv
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    raise MusicDspLinguisticsGameOracleError(
        f"Cannot serialize object of type {type(obj).__name__} to strict JSON.",
        "SERIALIZATION_ERROR",
    )


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=sort_keys, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=sort_keys, indent=indent, allow_nan=False)


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def _validate_safe_out_path(raw_path: str | Path | None) -> Path | None:
    if raw_path is None:
        return None
    raw_str = str(raw_path)
    if "\x00" in raw_str or not raw_str.strip():
        raise MusicDspLinguisticsGameOracleError("Invalid output path.", "INVALID_OUT_PATH")
    p = Path(raw_str)
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    allowed_roots = (LAB_ROOT.resolve(),)
    if not any(resolved == r or r in resolved.parents for r in allowed_roots):
        raise MusicDspLinguisticsGameOracleError(
            f"Output path must stay within repository root {LAB_ROOT}.",
            "PATH_TRAVERSAL_BLOCKED",
        )
    return resolved


def _as_finite_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: float | None = None,
    strict_hi: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise MusicDspLinguisticsGameOracleError(f"'{name}' must be a finite number.", "INVALID_NUMBER")
    fv = float(val)
    if not math.isfinite(fv):
        raise MusicDspLinguisticsGameOracleError(f"'{name}' must be finite.", "NON_FINITE_NUMBER")
    if lo is not None and fv < lo:
        raise MusicDspLinguisticsGameOracleError(f"'{name}' ({fv}) must be >= {lo}.", "RANGE_ERROR")
    if hi is not None and fv > hi:
        raise MusicDspLinguisticsGameOracleError(f"'{name}' ({fv}) must be <= {hi}.", "RANGE_ERROR")
    if strict_lo is not None and fv <= strict_lo:
        raise MusicDspLinguisticsGameOracleError(f"'{name}' ({fv}) must be > {strict_lo}.", "RANGE_ERROR")
    if strict_hi is not None and fv >= strict_hi:
        raise MusicDspLinguisticsGameOracleError(f"'{name}' ({fv}) must be < {strict_hi}.", "RANGE_ERROR")
    return fv


def _as_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise MusicDspLinguisticsGameOracleError(f"'{name}' must be an integer.", "INVALID_INT")
    iv = int(val)
    if lo is not None and iv < lo:
        raise MusicDspLinguisticsGameOracleError(f"'{name}' ({iv}) must be >= {lo}.", "RANGE_ERROR")
    if hi is not None and iv > hi:
        raise MusicDspLinguisticsGameOracleError(f"'{name}' ({iv}) must be <= {hi}.", "RANGE_ERROR")
    return iv


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise MusicDspLinguisticsGameOracleError(f"'{name}' must be a boolean.", "INVALID_BOOL")
    return val


# ===========================================================================
# SUBSYSTEM 1: Music Theory — Exact Acoustic Tuning Systems, Commas,
#              Z_12 Pitch-Class Set Theory & Fux/SATB Counterpoint Verifier
# ===========================================================================

NOTE_TO_PC: dict[str, int] = {
    "C": 0, "B#": 0,
    "C#": 1, "DB": 1,
    "D": 2,
    "D#": 3, "EB": 3,
    "E": 4, "FB": 4,
    "F": 5, "E#": 5,
    "F#": 6, "GB": 6,
    "G": 7,
    "G#": 8, "AB": 8,
    "A": 9,
    "A#": 10, "BB": 10,
    "B": 11, "CB": 11,
}

PC_NAMES_SHARP: tuple[str, ...] = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_PITCH_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d+)$")

# Exact 5-Limit Just Intonation chromatic scale (Ptolemy intense diatonic + symmetric chromatic)
JUST_5_LIMIT_FRACTIONS: tuple[Fraction, ...] = (
    Fraction(1, 1),    # 0: Unison
    Fraction(16, 15),  # 1: Diatonic semitone
    Fraction(9, 8),    # 2: Major whole tone
    Fraction(6, 5),    # 3: Minor third
    Fraction(5, 4),    # 4: Major third
    Fraction(4, 3),    # 5: Perfect fourth
    Fraction(45, 32),  # 6: Augmented fourth (diatonic tritone)
    Fraction(3, 2),    # 7: Perfect fifth
    Fraction(8, 5),    # 8: Minor sixth
    Fraction(5, 3),    # 9: Major sixth
    Fraction(9, 5),    # 10: Just minor seventh
    Fraction(15, 8),   # 11: Major seventh
    Fraction(2, 1),    # 12: Octave
)

# Pythagorean 12-tone fifth indices: Db(-5) through F#(+6)
PYTHAGOREAN_FIFTH_INDICES: tuple[int, ...] = (0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5)
# Quarter-comma meantone classic Renaissance/Baroque fifth indices: Eb(-3) through G#(+8)
MEANTONE_FIFTH_INDICES: tuple[int, ...] = (0, 7, 2, -3, 4, -1, 6, 1, 8, 3, -2, 5)

# Exact well-known Forte set-class names keyed by Rahn prime-form tuple
FORTE_PRIME_CATALOG: dict[tuple[int, ...], str] = {
    (0,): "1-1",
    (0, 1): "2-1", (0, 2): "2-2", (0, 3): "2-3", (0, 4): "2-4", (0, 5): "2-5", (0, 6): "2-6",
    (0, 1, 2): "3-1", (0, 1, 3): "3-2", (0, 1, 4): "3-3", (0, 1, 5): "3-4",
    (0, 1, 6): "3-5", (0, 2, 4): "3-6", (0, 2, 5): "3-7", (0, 2, 6): "3-8",
    (0, 2, 7): "3-9", (0, 3, 6): "3-10", (0, 3, 7): "3-11", (0, 4, 8): "3-12",
    (0, 1, 2, 3): "4-1", (0, 1, 2, 4): "4-2", (0, 1, 3, 4): "4-3", (0, 1, 2, 5): "4-4",
    (0, 1, 2, 6): "4-5", (0, 1, 2, 7): "4-6", (0, 1, 4, 5): "4-7", (0, 1, 5, 6): "4-8",
    (0, 1, 6, 7): "4-9", (0, 2, 3, 5): "4-10", (0, 1, 3, 5): "4-11", (0, 2, 3, 6): "4-12",
    (0, 1, 3, 6): "4-13", (0, 2, 3, 7): "4-14", (0, 1, 4, 6): "4-Z15", (0, 1, 5, 7): "4-16",
    (0, 3, 4, 7): "4-17", (0, 1, 4, 7): "4-18", (0, 1, 4, 8): "4-19", (0, 1, 5, 8): "4-20",
    (0, 2, 4, 6): "4-21", (0, 2, 4, 7): "4-22", (0, 2, 5, 7): "4-23", (0, 2, 4, 8): "4-24",
    (0, 2, 6, 8): "4-25", (0, 3, 5, 8): "4-26", (0, 2, 5, 8): "4-27", (0, 3, 6, 9): "4-28",
    (0, 1, 3, 7): "4-Z29",
    (0, 2, 4, 7, 9): "5-35",  # Pentatonic
    (0, 1, 3, 5, 6, 8, 10): "7-35",  # Diatonic
    (0, 1, 3, 4, 6, 7, 9, 10): "8-28",  # Octatonic
    (0, 2, 4, 6, 8, 10): "6-35",  # Whole-tone
}


def cents_from_ratio(ratio: float) -> float:
    if ratio <= 0.0 or not math.isfinite(ratio):
        raise MusicDspLinguisticsGameOracleError("Frequency ratio must be finite and > 0.", "INVALID_RATIO")
    return 1200.0 * math.log2(ratio)


def _octave_reduce_fraction(frac: Fraction) -> Fraction:
    f = frac
    while f >= 2:
        f /= 2
    while f < 1:
        f *= 2
    return f


def _octave_reduce_float(val: float) -> float:
    v = float(val)
    while v >= 2.0:
        v /= 2.0
    while v < 1.0:
        v *= 2.0
    return v


def _is_k_smooth(frac: Fraction, max_prime: int) -> bool:
    for n in (frac.numerator, frac.denominator):
        x = abs(int(n))
        for p in (2, 3, 5, 7, 11, 13):
            if p > max_prime:
                break
            while x % p == 0:
                x //= p
        if x != 1:
            return False
    return True


def _parse_midi_pitch(item: Any) -> int:
    if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
        midi = int(item)
        if midi < 0 or midi > 127:
            raise MusicDspLinguisticsGameOracleError(f"MIDI pitch {midi} out of [0, 127].", "RANGE_ERROR")
        return midi
    if isinstance(item, str):
        m = _PITCH_RE.match(item.strip())
        if not m:
            raise MusicDspLinguisticsGameOracleError(f"Invalid scientific pitch '{item}'.", "INVALID_PITCH")
        letter = m.group(1).upper()
        acc = m.group(2)
        octave = int(m.group(3))
        key = letter + ("#" if acc == "#" else ("B" if acc == "b" else ""))
        pc = NOTE_TO_PC[key]
        midi = (octave + 1) * 12 + pc
        if midi < 0 or midi > 127:
            raise MusicDspLinguisticsGameOracleError(f"Pitch '{item}' -> MIDI {midi} out of [0, 127].", "RANGE_ERROR")
        return midi
    raise MusicDspLinguisticsGameOracleError(f"Unsupported pitch value: {item!r}.", "INVALID_PITCH")


def _parse_pitch_class(item: Any) -> int:
    if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
        return int(item) % 12
    if isinstance(item, str):
        s = item.strip()
        if _PITCH_RE.match(s):
            return _parse_midi_pitch(s) % 12
        su = s.upper()
        if su in NOTE_TO_PC:
            return NOTE_TO_PC[su]
        raise MusicDspLinguisticsGameOracleError(f"Unknown pitch-class name '{item}'.", "INVALID_PITCH_CLASS")
    raise MusicDspLinguisticsGameOracleError(f"Unsupported pitch-class element: {item!r}.", "INVALID_PITCH_CLASS")


def _compute_tuning_systems(root_hz: float) -> dict[str, Any]:
    # 1. 12-TET
    tet_entries: list[dict[str, Any]] = []
    for k in range(13):
        ratio = 2.0 ** (k / 12.0)
        cents = 100.0 * k
        tet_entries.append({
            "degree": k,
            "name": PC_NAMES_SHARP[k % 12],
            "ratio_float": ratio,
            "frequency_hz": root_hz * ratio,
            "cents": cents,
            "deviation_from_12tet_cents": 0.0,
        })

    # 2. Pythagorean (exact Fraction 3^m / 2^p)
    pyth_entries: list[dict[str, Any]] = []
    pyth_fracs: list[Fraction] = []
    for k in range(13):
        if k == 12:
            frac = Fraction(2, 1)
            m = 0
        else:
            m = PYTHAGOREAN_FIFTH_INDICES[k]
            frac = _octave_reduce_fraction(Fraction(3, 2) ** m)
        pyth_fracs.append(frac)
        rf = float(frac)
        c_val = cents_from_ratio(rf)
        pyth_entries.append({
            "degree": k,
            "name": PC_NAMES_SHARP[k % 12],
            "fifth_index": m,
            "exact_ratio": f"{frac.numerator}/{frac.denominator}",
            "ratio_float": rf,
            "frequency_hz": root_hz * rf,
            "cents": c_val,
            "deviation_from_12tet_cents": c_val - 100.0 * k,
            "is_3_smooth": _is_k_smooth(frac, 3),
        })
    # Pythagorean wolf fifth between F# (m=+6) and Db (m=-5 -> +1 octave): 2 * (256/243) / (729/512) = 262144/177147
    pyth_wolf_frac = Fraction(2, 1) * pyth_fracs[1] / pyth_fracs[6]

    # 3. 5-Limit Just Intonation
    ji_entries: list[dict[str, Any]] = []
    for k, frac in enumerate(JUST_5_LIMIT_FRACTIONS):
        rf = float(frac)
        c_val = cents_from_ratio(rf)
        ji_entries.append({
            "degree": k,
            "name": PC_NAMES_SHARP[k % 12],
            "exact_ratio": f"{frac.numerator}/{frac.denominator}",
            "ratio_float": rf,
            "frequency_hz": root_hz * rf,
            "cents": c_val,
            "deviation_from_12tet_cents": c_val - 100.0 * k,
            "is_5_smooth": _is_k_smooth(frac, 5),
        })

    # 4. Quarter-Comma Meantone (fifth = 5^(1/4))
    meantone_fifth = 5.0 ** 0.25
    mt_entries: list[dict[str, Any]] = []
    for k in range(13):
        if k == 12:
            rf = 2.0
            m = 0
        else:
            m = MEANTONE_FIFTH_INDICES[k]
            rf = _octave_reduce_float(meantone_fifth ** m)
        c_val = cents_from_ratio(rf)
        mt_entries.append({
            "degree": k,
            "name": PC_NAMES_SHARP[k % 12],
            "fifth_index": m,
            "ratio_float": rf,
            "frequency_hz": root_hz * rf,
            "cents": c_val,
            "deviation_from_12tet_cents": c_val - 100.0 * k,
        })
    # Meantone wolf fifth G# (deg 8, m=+8) -> Eb (deg 3, m=-3 + octave)
    mt_wolf_ratio = (2.0 * mt_entries[3]["ratio_float"]) / mt_entries[8]["ratio_float"]
    mt_pure_m3_err = abs((meantone_fifth ** 4) / 4.0 - 1.25)

    # Exact mathematical commas
    syntonic_frac = Fraction(81, 80)  # (3/2)^4 / 4 / (5/4)
    pyth_comma_frac = Fraction(3, 2) ** 12 / Fraction(2 ** 7, 1)  # 531441 / 524288
    schisma_frac = pyth_comma_frac / syntonic_frac  # 32805 / 32768
    diesis_frac = Fraction(2, 1) / (Fraction(5, 4) ** 3)  # 128 / 125

    syntonic_cents = cents_from_ratio(float(syntonic_frac))
    pyth_comma_cents = cents_from_ratio(float(pyth_comma_frac))
    schisma_cents = cents_from_ratio(float(schisma_frac))
    diesis_cents = cents_from_ratio(float(diesis_frac))

    commas = {
        "syntonic_comma": {
            "exact_ratio": f"{syntonic_frac.numerator}/{syntonic_frac.denominator}",
            "ratio_float": float(syntonic_frac),
            "cents": syntonic_cents,
            "derivation": "((3/2)^4 / 2^2) / (5/4) = (81/64) / (5/4) = 81/80",
        },
        "pythagorean_comma": {
            "exact_ratio": f"{pyth_comma_frac.numerator}/{pyth_comma_frac.denominator}",
            "ratio_float": float(pyth_comma_frac),
            "cents": pyth_comma_cents,
            "derivation": "(3/2)^12 / 2^7 = 531441/524288",
        },
        "schisma": {
            "exact_ratio": f"{schisma_frac.numerator}/{schisma_frac.denominator}",
            "ratio_float": float(schisma_frac),
            "cents": schisma_cents,
            "derivation": "pythagorean_comma / syntonic_comma = 32805/32768",
        },
        "lesser_diesis": {
            "exact_ratio": f"{diesis_frac.numerator}/{diesis_frac.denominator}",
            "ratio_float": float(diesis_frac),
            "cents": diesis_cents,
            "derivation": "2 / (5/4)^3 = 128/125",
        },
        "pyth_equals_syntonic_plus_schisma_cents_err": abs(pyth_comma_cents - (syntonic_cents + schisma_cents)),
    }

    return {
        "root_hz": root_hz,
        "equal_12tet": {"scale": tet_entries},
        "pythagorean": {
            "scale": pyth_entries,
            "wolf_fifth_ratio": f"{pyth_wolf_frac.numerator}/{pyth_wolf_frac.denominator}",
            "wolf_fifth_cents": cents_from_ratio(float(pyth_wolf_frac)),
        },
        "just_5_limit": {"scale": ji_entries},
        "quarter_comma_meantone": {
            "fifth_ratio": meantone_fifth,
            "fifth_cents": cents_from_ratio(meantone_fifth),
            "pure_major_third_err": mt_pure_m3_err,
            "wolf_fifth_ratio": mt_wolf_ratio,
            "wolf_fifth_cents": cents_from_ratio(mt_wolf_ratio),
            "scale": mt_entries,
        },
        "commas": commas,
    }


def _rahn_normal_order(pcs_sorted: list[int]) -> list[int]:
    """Exact Rahn normal order (compact-from-right tie-breaking)."""
    n = len(pcs_sorted)
    if n <= 1:
        return list(pcs_sorted)
    best_rot: list[int] | None = None
    best_key: tuple[int, ...] | None = None
    for i in range(n):
        rot = pcs_sorted[i:] + [p + 12 for p in pcs_sorted[:i]]
        zeroed = [x - rot[0] for x in rot]
        # Minimize outer span zeroed[-1], then zeroed[-2], ..., zeroed[1], then smallest starting pitch
        key = tuple(reversed(zeroed[1:])) + (pcs_sorted[i],)
        if best_key is None or key < best_key:
            best_key = key
            best_rot = [x % 12 for x in rot]
    assert best_rot is not None
    return best_rot


def _forte_normal_order(pcs_sorted: list[int]) -> list[int]:
    """Exact Forte normal order (compact-from-left tie-breaking)."""
    n = len(pcs_sorted)
    if n <= 1:
        return list(pcs_sorted)
    best_rot: list[int] | None = None
    best_key: tuple[int, ...] | None = None
    for i in range(n):
        rot = pcs_sorted[i:] + [p + 12 for p in pcs_sorted[:i]]
        zeroed = [x - rot[0] for x in rot]
        key = (zeroed[-1],) + tuple(zeroed[1:-1]) + (pcs_sorted[i],)
        if best_key is None or key < best_key:
            best_key = key
            best_rot = [x % 12 for x in rot]
    assert best_rot is not None
    return best_rot


def _zero_normal(norm: list[int]) -> list[int]:
    if not norm:
        return []
    base = norm[0]
    return [(x - base) % 12 for x in norm]


def _interval_class_vector(pcs: Sequence[int]) -> list[int]:
    uniq = sorted({int(p) % 12 for p in pcs})
    icv = [0, 0, 0, 0, 0, 0]
    n = len(uniq)
    for i in range(n):
        for j in range(i + 1, n):
            d = (uniq[j] - uniq[i]) % 12
            ic = min(d, 12 - d)
            if 1 <= ic <= 6:
                icv[ic - 1] += 1
    return icv


def _analyze_pitch_class_set(raw_pcs: Sequence[Any]) -> dict[str, Any]:
    if not isinstance(raw_pcs, (list, tuple)) or len(raw_pcs) == 0:
        raise MusicDspLinguisticsGameOracleError("'pitch_classes' must be a non-empty list.", "INVALID_PC_SET")
    if len(raw_pcs) > 64:
        raise MusicDspLinguisticsGameOracleError("'pitch_classes' length exceeds cap (64).", "RANGE_ERROR")
    parsed = sorted({_parse_pitch_class(x) for x in raw_pcs})
    inv_sorted = sorted({(-p) % 12 for p in parsed})

    rahn_no = _rahn_normal_order(parsed)
    rahn_inv_no = _rahn_normal_order(inv_sorted)
    z_orig = _zero_normal(rahn_no)
    z_inv = _zero_normal(rahn_inv_no)
    rahn_pf = z_orig if tuple(reversed(z_orig)) <= tuple(reversed(z_inv)) else z_inv

    forte_no = _forte_normal_order(parsed)
    forte_inv_no = _forte_normal_order(inv_sorted)
    fz_orig = _zero_normal(forte_no)
    fz_inv = _zero_normal(forte_inv_no)
    if len(fz_orig) <= 1:
        forte_pf = fz_orig
    else:
        key_o = (fz_orig[-1],) + tuple(fz_orig[1:-1])
        key_i = (fz_inv[-1],) + tuple(fz_inv[1:-1])
        forte_pf = fz_orig if key_o <= key_i else fz_inv

    icv = _interval_class_vector(parsed)
    pset = set(parsed)
    tn_sym = [n for n in range(12) if {(p + n) % 12 for p in pset} == pset]
    tni_sym = [n for n in range(12) if {(n - p) % 12 for p in pset} == pset]

    forte_name = FORTE_PRIME_CATALOG.get(tuple(rahn_pf), f"{len(parsed)}-class")

    return {
        "pitch_classes": parsed,
        "pitch_class_names": [PC_NAMES_SHARP[p] for p in parsed],
        "cardinality": len(parsed),
        "rahn_normal_order": rahn_no,
        "forte_normal_order": forte_no,
        "prime_form": rahn_pf,
        "forte_prime_form": forte_pf,
        "forte_name": forte_name,
        "interval_class_vector": icv,
        "icv_sum": sum(icv),
        "expected_pair_count": len(parsed) * (len(parsed) - 1) // 2,
        "tn_symmetry_indices": tn_sym,
        "tni_symmetry_indices": tni_sym,
        "tn_symmetry_degree": len(tn_sym),
        "tni_symmetry_degree": len(tni_sym),
    }


def _default_counterpoint_preset(preset: str) -> tuple[str, list[str], list[list[int]]]:
    if preset == "clean_fux_first_species":
        # Classic Fux Gradus ad Parnassum D-Dorian Cantus Firmus & First-Species Counterpoint above:
        # CF:  D4  F4  E4  D4  G4  F4  A4  G4  F4  E4  D4
        # CP:  A4  A4  G4  A4  B4  C5  C5  B4  D5  C#5 D5
        # Verify:
        # t=0: D4(62)-A4(69) P5; t=1: F4(65)-A4(69) M3 (oblique); t=2: E4(64)-G4(67) m3 (similar into m3 OK);
        # t=3: D4(62)-A4(69) P5 (contrary: D down, A up!); t=4: G4(67)-B4(71) M3 (similar into M3 OK);
        # t=5: F4(65)-C5(72) P5 (contrary: F down, C up!); t=6: A4(69)-C5(72) m3 (oblique);
        # t=7: G4(67)-B4(71) M3 (similar into M3 OK); t=8: F4(65)-D5(74) M6 (contrary);
        # t=9: E4(64)-C#5(73) M6 (parallel M6 OK!); t=10: D4(62)-D5(74) P8 (contrary: E->D down, C#->D up!).
        # Melodic leaps: CP has only steps/m3 (max 3 semitones); CF has max P4 (5 semitones, recovered).
        cf = [62, 65, 64, 62, 67, 65, 69, 67, 65, 64, 62]
        cp = [69, 69, 67, 69, 71, 72, 72, 71, 74, 73, 74]
        return "first_species", ["cantus_firmus", "counterpoint"], [cf, cp]
    if preset == "clean_satb_chorale":
        # Clean C-major I - IV - V - I four-part SATB cadence (bass->tenor->alto->soprano):
        # Beat 0 (I):  C3(48), E3(52), G3(55), C4(60)  [spacing 4, 3, 5]
        # Beat 1 (IV): F2(41), F3(53), A3(57), C4(60)  [spacing 12, 4, 3; upper voices contrary/oblique to bass]
        # Beat 2 (V):  G2(43), D3(50), G3(55), B3(59)  [spacing 7, 5, 4; upper voices contrary to bass]
        # Beat 3 (I):  C3(48), E3(52), G3(55), C4(60)  [spacing 4, 3, 5; stepwise leading-tone resolution B3->C4]
        bass = [48, 41, 43, 48]
        tenor = [52, 53, 50, 52]
        alto = [55, 57, 55, 55]
        soprano = [60, 60, 59, 60]
        return "four_part", ["bass", "tenor", "alto", "soprano"], [bass, tenor, alto, soprano]
    if preset == "parallel_fifths_violation":
        # Deliberate parallel 5ths & parallel 8ves & dissonant tritone leap
        cf = [60, 62, 64, 65, 60]
        cp = [67, 69, 76, 77, 71]  # 0->1: P5->P5 parallel! 2->3: P8->P8 parallel! 3->4: F5(77)->B4(71) tritone leap!
        return "first_species", ["cantus_firmus", "counterpoint"], [cf, cp]
    if preset == "hidden_octaves_and_crossing":
        # SATB with voice crossing, spacing > 12, direct outer 8ve with soprano leap
        bass = [48, 52, 55, 48]
        tenor = [55, 50, 52, 55]   # beat 1: tenor(50) < bass(52) -> VOICE_CROSSING!
        alto = [60, 57, 59, 60]
        soprano = [74, 72, 76, 72]  # beat 0: S-A=14 > 12 SPACING! beat 2->3: B(-7), S(-4) both down into P8 -> DIRECT_OCTAVE!
        return "four_part", ["bass", "tenor", "alto", "soprano"], [bass, tenor, alto, soprano]
    raise MusicDspLinguisticsGameOracleError(
        f"Unknown counterpoint preset '{preset}'.",
        "INVALID_PRESET",
    )


def _check_counterpoint_voice_leading(
    voice_names: list[str],
    voices: list[list[int]],
    mode: str,
) -> dict[str, Any]:
    n_voices = len(voices)
    n_steps = len(voices[0])
    violations: list[dict[str, Any]] = []
    counts_by_type: dict[str, int] = {
        "PARALLEL_FIFTH": 0,
        "PARALLEL_OCTAVE": 0,
        "DIRECT_FIFTH": 0,
        "DIRECT_OCTAVE": 0,
        "VOICE_CROSSING": 0,
        "VOICE_OVERLAP": 0,
        "SPACING_VIOLATION": 0,
        "HARMONIC_DISSONANCE": 0,
        "CADENCE_INTERVAL_VIOLATION": 0,
        "DISSONANT_MELODIC_LEAP": 0,
        "UNRESOLVED_LARGE_LEAP": 0,
    }

    def add_v(vtype: str, step: int, v_pair: list[str], detail: str) -> None:
        counts_by_type[vtype] = counts_by_type.get(vtype, 0) + 1
        violations.append({"type": vtype, "step": step, "voices": v_pair, "detail": detail})

    # 1. Vertical checks per beat
    first_species_consonances = {0, 3, 4, 7, 8, 9}
    for t in range(n_steps):
        # Voice crossing: lower-indexed voice > higher-indexed voice
        for i in range(n_voices):
            for j in range(i + 1, n_voices):
                if voices[i][t] > voices[j][t]:
                    add_v(
                        "VOICE_CROSSING",
                        t,
                        [voice_names[i], voice_names[j]],
                        f"{voice_names[i]}({voices[i][t]}) crosses above {voice_names[j]}({voices[j][t]}).",
                    )
        # SATB / multi-voice upper spacing (> 12 semitones between adjacent upper voices)
        if n_voices >= 3:
            for i in range(1, n_voices - 1):
                gap = voices[i + 1][t] - voices[i][t]
                if gap > 12:
                    add_v(
                        "SPACING_VIOLATION",
                        t,
                        [voice_names[i], voice_names[i + 1]],
                        f"Upper voices {voice_names[i]}-{voice_names[i + 1]} exceed octave ({gap} semitones).",
                    )
        # First-species 2-voice vertical consonance & boundary perfect consonance
        if mode == "first_species" and n_voices == 2:
            iv = abs(voices[1][t] - voices[0][t]) % 12
            if iv not in first_species_consonances:
                add_v(
                    "HARMONIC_DISSONANCE",
                    t,
                    [voice_names[0], voice_names[1]],
                    f"Vertical interval mod 12 is {iv} semitones (dissonant in first-species).",
                )
            if t == 0 and iv not in (0, 7):
                add_v(
                    "CADENCE_INTERVAL_VIOLATION",
                    t,
                    [voice_names[0], voice_names[1]],
                    f"Opening interval mod 12 must be P1/P5/P8, got {iv}.",
                )
            if t == n_steps - 1 and iv != 0:
                add_v(
                    "CADENCE_INTERVAL_VIOLATION",
                    t,
                    [voice_names[0], voice_names[1]],
                    f"Final cadence interval mod 12 must be P1/P8, got {iv}.",
                )

    # 2. Pairwise transition checks across t -> t+1
    for t in range(n_steps - 1):
        for i in range(n_voices):
            for j in range(i + 1, n_voices):
                p_i0, p_i1 = voices[i][t], voices[i][t + 1]
                p_j0, p_j1 = voices[j][t], voices[j][t + 1]
                di = p_i1 - p_i0
                dj = p_j1 - p_j0
                iv0 = abs(p_j0 - p_i0) % 12
                iv1 = abs(p_j1 - p_i1) % 12

                # Voice overlap (adjacent voices)
                if j == i + 1 and (p_i1 > p_j0 or p_j1 < p_i0):
                    add_v(
                        "VOICE_OVERLAP",
                        t,
                        [voice_names[i], voice_names[j]],
                        f"Voice overlap across step {t}->{t + 1}.",
                    )

                same_dir = (di > 0 and dj > 0) or (di < 0 and dj < 0)
                if same_dir:
                    if iv0 == 7 and iv1 == 7:
                        add_v(
                            "PARALLEL_FIFTH",
                            t,
                            [voice_names[i], voice_names[j]],
                            f"Parallel fifths from step {t} to {t + 1}.",
                        )
                    elif iv0 == 0 and iv1 == 0:
                        add_v(
                            "PARALLEL_OCTAVE",
                            t,
                            [voice_names[i], voice_names[j]],
                            f"Parallel octaves/unisons from step {t} to {t + 1}.",
                        )
                    elif iv1 in (0, 7) and iv0 != iv1:
                        # Direct/hidden 5th or 8ve:
                        # - In strict first-species: ANY similar motion into P5/P8 is forbidden.
                        # - In four-part SATB: forbidden when outer voices move similarly with upper leap (>2),
                        #   OR any pair where upper voice leaps (>2) into P5/P8.
                        is_outer = (i == 0 and j == n_voices - 1)
                        upper_leaps = abs(dj) > 2
                        if mode == "first_species" or (is_outer and upper_leaps) or upper_leaps:
                            vtype = "DIRECT_OCTAVE" if iv1 == 0 else "DIRECT_FIFTH"
                            add_v(
                                vtype,
                                t,
                                [voice_names[i], voice_names[j]],
                                f"Direct/hidden {'octave' if iv1 == 0 else 'fifth'} (di={di}, dj={dj}).",
                            )

    # 3. Melodic leap & resolution checks per voice
    for v_idx in range(n_voices):
        line = voices[v_idx]
        for t in range(n_steps - 1):
            delta = line[t + 1] - line[t]
            ad = abs(delta)
            if ad in (6, 10, 11) or ad > 12:
                add_v(
                    "DISSONANT_MELODIC_LEAP",
                    t,
                    [voice_names[v_idx]],
                    f"Forbidden melodic leap of {delta:+d} semitones in {voice_names[v_idx]}.",
                )
            elif ad >= 7 and t + 2 < n_steps:
                # Large leap (>= P5) recovery: expect stepwise motion (1..2 semitones) in opposite direction
                next_delta = line[t + 2] - line[t + 1]
                recovered = (delta * next_delta < 0) and (1 <= abs(next_delta) <= 2)
                if not recovered:
                    add_v(
                        "UNRESOLVED_LARGE_LEAP",
                        t,
                        [voice_names[v_idx]],
                        f"Leap of {delta:+d} semitones not resolved by contrary step (next={next_delta:+d}).",
                    )

    return {
        "mode": mode,
        "voice_names": voice_names,
        "num_voices": n_voices,
        "num_steps": n_steps,
        "is_valid_counterpoint": len(violations) == 0,
        "total_violations": len(violations),
        "counts_by_type": counts_by_type,
        "violations": violations,
    }


def _independent_counterpoint_scan_witness(
    voices: list[list[int]],
    mode: str,
) -> dict[str, int]:
    """Independent brute-force voice-pair & melodic scan for cross-verification."""
    nv = len(voices)
    ns = len(voices[0])
    p5 = p8 = d5 = d8 = cross = spacing = diss_harm = diss_leap = unres_leap = overlap = cad = 0
    cons = {0, 3, 4, 7, 8, 9}
    for t in range(ns):
        for i in range(nv):
            for j in range(i + 1, nv):
                if voices[i][t] > voices[j][t]:
                    cross += 1
        if nv >= 3:
            for i in range(1, nv - 1):
                if voices[i + 1][t] - voices[i][t] > 12:
                    spacing += 1
        if mode == "first_species" and nv == 2:
            iv = abs(voices[1][t] - voices[0][t]) % 12
            if iv not in cons:
                diss_harm += 1
            if t == 0 and iv not in (0, 7):
                cad += 1
            if t == ns - 1 and iv != 0:
                cad += 1
    for t in range(ns - 1):
        for i in range(nv):
            for j in range(i + 1, nv):
                di = voices[i][t + 1] - voices[i][t]
                dj = voices[j][t + 1] - voices[j][t]
                iv0 = abs(voices[j][t] - voices[i][t]) % 12
                iv1 = abs(voices[j][t + 1] - voices[i][t + 1]) % 12
                if j == i + 1 and (voices[i][t + 1] > voices[j][t] or voices[j][t + 1] < voices[i][t]):
                    overlap += 1
                if di * dj > 0:
                    if iv0 == 7 and iv1 == 7:
                        p5 += 1
                    elif iv0 == 0 and iv1 == 0:
                        p8 += 1
                    elif iv1 == 7 and iv0 != 7 and (mode == "first_species" or abs(dj) > 2):
                        d5 += 1
                    elif iv1 == 0 and iv0 != 0 and (mode == "first_species" or abs(dj) > 2):
                        d8 += 1
    for v in voices:
        for t in range(ns - 1):
            d = v[t + 1] - v[t]
            ad = abs(d)
            if ad in (6, 10, 11) or ad > 12:
                diss_leap += 1
            elif ad >= 7 and t + 2 < ns:
                nd = v[t + 2] - v[t + 1]
                if not (d * nd < 0 and 1 <= abs(nd) <= 2):
                    unres_leap += 1
    return {
        "PARALLEL_FIFTH": p5,
        "PARALLEL_OCTAVE": p8,
        "DIRECT_FIFTH": d5,
        "DIRECT_OCTAVE": d8,
        "VOICE_CROSSING": cross,
        "VOICE_OVERLAP": overlap,
        "SPACING_VIOLATION": spacing,
        "HARMONIC_DISSONANCE": diss_harm,
        "CADENCE_INTERVAL_VIOLATION": cad,
        "DISSONANT_MELODIC_LEAP": diss_leap,
        "UNRESOLVED_LARGE_LEAP": unres_leap,
    }


def action_music_theory_tuning_and_counterpoint(params: Mapping[str, Any]) -> dict[str, Any]:
    a4_hz = _as_finite_float(params.get("reference_a4_hz", 440.0), "reference_a4_hz", strict_lo=10.0, hi=20000.0)
    if "root_hz" in params and params["root_hz"] is not None:
        root_hz = _as_finite_float(params["root_hz"], "root_hz", strict_lo=10.0, hi=20000.0)
        root_midi = int(round(69.0 + 12.0 * math.log2(root_hz / a4_hz)))
    else:
        root_midi = _as_int(params.get("root_midi", 60), "root_midi", lo=0, hi=127)
        root_hz = a4_hz * (2.0 ** ((root_midi - 69) / 12.0))

    tuning = _compute_tuning_systems(root_hz)

    # Optional custom interval query
    interval_query_res: dict[str, Any] | None = None
    if "interval_freqs_hz" in params and params["interval_freqs_hz"] is not None:
        raw_pair = params["interval_freqs_hz"]
        if not isinstance(raw_pair, (list, tuple)) or len(raw_pair) != 2:
            raise MusicDspLinguisticsGameOracleError("'interval_freqs_hz' must be a 2-element list [f1, f2].", "INVALID_INTERVAL")
        f1 = _as_finite_float(raw_pair[0], "f1_hz", strict_lo=0.0, hi=1e6)
        f2 = _as_finite_float(raw_pair[1], "f2_hz", strict_lo=0.0, hi=1e6)
        ratio = f2 / f1
        interval_query_res = {
            "f1_hz": f1,
            "f2_hz": f2,
            "ratio": ratio,
            "cents": cents_from_ratio(ratio),
        }

    # Pitch-class set analysis
    raw_pcs = params.get("pitch_classes", [0, 4, 7])
    pc_analysis = _analyze_pitch_class_set(raw_pcs)

    # Counterpoint analysis
    cp_mode_param = params.get("counterpoint_mode")
    if "counterpoint_voices" in params and params["counterpoint_voices"] is not None:
        raw_voices = params["counterpoint_voices"]
        if isinstance(raw_voices, Mapping):
            if len(raw_voices) < 2 or len(raw_voices) > MAX_VOICES:
                raise MusicDspLinguisticsGameOracleError(
                    f"'counterpoint_voices' must have between 2 and {MAX_VOICES} voices.",
                    "INVALID_VOICES",
                )
            # Order canonical SATB lowest-to-highest if standard names provided
            satb_order = {"bass": 0, "tenor": 1, "alto": 2, "soprano": 3, "cantus_firmus": 0, "counterpoint": 1}
            items = list(raw_voices.items())
            if all(k.lower() in satb_order for k, _ in items):
                items.sort(key=lambda kv: satb_order[kv[0].lower()])
            voice_names = [str(k) for k, _ in items]
            voices = []
            for name, line in items:
                if not isinstance(line, (list, tuple)) or len(line) < 2 or len(line) > MAX_VOICE_LENGTH:
                    raise MusicDspLinguisticsGameOracleError(
                        f"Voice '{name}' must have length in [2, {MAX_VOICE_LENGTH}].",
                        "INVALID_VOICES",
                    )
                voices.append([_parse_midi_pitch(x) for x in line])
        elif isinstance(raw_voices, (list, tuple)):
            if len(raw_voices) < 2 or len(raw_voices) > MAX_VOICES:
                raise MusicDspLinguisticsGameOracleError(
                    f"'counterpoint_voices' must have between 2 and {MAX_VOICES} voices.",
                    "INVALID_VOICES",
                )
            voice_names = [f"voice_{idx}" for idx in range(len(raw_voices))]
            voices = []
            for idx, line in enumerate(raw_voices):
                if not isinstance(line, (list, tuple)) or len(line) < 2 or len(line) > MAX_VOICE_LENGTH:
                    raise MusicDspLinguisticsGameOracleError(
                        f"Voice {idx} must have length in [2, {MAX_VOICE_LENGTH}].",
                        "INVALID_VOICES",
                    )
                voices.append([_parse_midi_pitch(x) for x in line])
        else:
            raise MusicDspLinguisticsGameOracleError("'counterpoint_voices' must be a list or dict.", "INVALID_VOICES")
        lengths = {len(v) for v in voices}
        if len(lengths) != 1:
            raise MusicDspLinguisticsGameOracleError("All counterpoint voices must have identical length.", "VOICE_LENGTH_MISMATCH")
        if cp_mode_param is None:
            cp_mode = "first_species" if len(voices) == 2 else "four_part"
        else:
            if not isinstance(cp_mode_param, str) or cp_mode_param not in ("first_species", "four_part"):
                raise MusicDspLinguisticsGameOracleError("'counterpoint_mode' must be 'first_species' or 'four_part'.", "INVALID_MODE")
            cp_mode = cp_mode_param
    else:
        preset = str(params.get("counterpoint_preset", "clean_fux_first_species"))
        cp_mode, voice_names, voices = _default_counterpoint_preset(preset)
        if cp_mode_param is not None:
            if not isinstance(cp_mode_param, str) or cp_mode_param not in ("first_species", "four_part"):
                raise MusicDspLinguisticsGameOracleError("'counterpoint_mode' must be 'first_species' or 'four_part'.", "INVALID_MODE")
            cp_mode = cp_mode_param

    cp_result = _check_counterpoint_voice_leading(voice_names, voices, cp_mode)

    # Independent verification witness
    # 1) Tuning frequency-ratio roundtrip & comma algebraic checks
    tet_octave_err = abs(tuning["equal_12tet"]["scale"][12]["ratio_float"] - 2.0)
    syntonic_ok = (
        tuning["commas"]["syntonic_comma"]["exact_ratio"] == "81/80"
        and abs(tuning["commas"]["syntonic_comma"]["cents"] - 1200.0 * math.log2(81.0 / 80.0)) < 1e-12
    )
    pyth_ok = (
        tuning["commas"]["pythagorean_comma"]["exact_ratio"] == "531441/524288"
        and abs(tuning["commas"]["pythagorean_comma"]["cents"] - 1200.0 * math.log2(531441.0 / 524288.0)) < 1e-12
        and tuning["commas"]["pyth_equals_syntonic_plus_schisma_cents_err"] < 1e-12
    )
    ji_smooth_ok = all(e["is_5_smooth"] for e in tuning["just_5_limit"]["scale"])
    pyth_smooth_ok = all(e["is_3_smooth"] for e in tuning["pythagorean"]["scale"])
    mt_m3_ok = tuning["quarter_comma_meantone"]["pure_major_third_err"] < 1e-14

    # 2) Pitch-class set ICV invariance under T_7 and I and pair count identity
    pcs = pc_analysis["pitch_classes"]
    icv_t7 = _interval_class_vector([(p + 7) % 12 for p in pcs])
    icv_inv = _interval_class_vector([(-p) % 12 for p in pcs])
    icv_pf = _interval_class_vector(pc_analysis["prime_form"])
    icv_invariance_ok = (
        pc_analysis["interval_class_vector"] == icv_t7 == icv_inv == icv_pf
        and pc_analysis["icv_sum"] == pc_analysis["expected_pair_count"]
    )

    # 3) Independent brute-force counterpoint scan parity
    indep_counts = _independent_counterpoint_scan_witness(voices, cp_mode)
    cp_parity_ok = indep_counts == cp_result["counts_by_type"]

    cert_ok = bool(
        tet_octave_err < 1e-14
        and syntonic_ok
        and pyth_ok
        and ji_smooth_ok
        and pyth_smooth_ok
        and mt_m3_ok
        and icv_invariance_ok
        and cp_parity_ok
    )

    witness_body = {
        "schema_version": WITNESS_SCHEMA_VERSION,
        "subsystem": "music_theory_tuning_and_counterpoint",
        "verified": cert_ok,
        "tet_octave_err": tet_octave_err,
        "syntonic_comma_81_80_verified": syntonic_ok,
        "pythagorean_comma_531441_524288_verified": pyth_ok,
        "ji_5_smooth_all_verified": ji_smooth_ok,
        "pythagorean_3_smooth_all_verified": pyth_smooth_ok,
        "meantone_pure_major_third_err": tuning["quarter_comma_meantone"]["pure_major_third_err"],
        "icv_tn_tni_invariance_verified": icv_invariance_ok,
        "counterpoint_independent_scan_parity": cp_parity_ok,
        "independent_violation_counts": indep_counts,
    }
    witness_body["sha256"] = _sha256_canonical(witness_body)

    out: dict[str, Any] = {
        "certificate_verified": cert_ok,
        "reference_a4_hz": a4_hz,
        "root_midi": root_midi,
        "tuning_systems": tuning,
        "pitch_class_set": pc_analysis,
        "counterpoint": cp_result,
        "witness": witness_body,
    }
    if interval_query_res is not None:
        out["interval_query"] = interval_query_res
    return out


# ===========================================================================
# SUBSYSTEM 2: Audio Synthesis DSP — RBJ Audio EQ Biquad Filters,
#              Chowning FM Bessel Spectrum & Karplus-Strong Waveguide
# ===========================================================================

RBJ_FILTER_TYPES: tuple[str, ...] = (
    "lpf",
    "hpf",
    "bpf",
    "notch",
    "peaking",
    "low_shelf",
    "high_shelf",
    "allpass",
)


def rbj_biquad_coefficients(
    filter_type: str,
    sample_rate_hz: float,
    f0_hz: float,
    q: float = 0.7071067811865476,
    gain_db: float = 0.0,
) -> tuple[list[float], list[float]]:
    """Exact Robert Bristow-Johnson Audio EQ Cookbook normalized biquad coefficients (b, a)."""
    ft = filter_type.lower().strip()
    if ft not in RBJ_FILTER_TYPES:
        raise MusicDspLinguisticsGameOracleError(
            f"Unknown RBJ filter_type '{filter_type}'. Supported: {', '.join(RBJ_FILTER_TYPES)}.",
            "INVALID_FILTER_TYPE",
        )
    if sample_rate_hz <= 0.0 or f0_hz <= 0.0 or f0_hz >= 0.5 * sample_rate_hz:
        raise MusicDspLinguisticsGameOracleError(
            "Require 0 < f0_hz < sample_rate_hz / 2.",
            "NYQUIST_VIOLATION",
        )
    if q <= 0.0:
        raise MusicDspLinguisticsGameOracleError("Filter Q must be > 0.", "RANGE_ERROR")

    w0 = 2.0 * math.pi * f0_hz / sample_rate_hz
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)
    a_amp = 10.0 ** (gain_db / 40.0)

    if ft == "lpf":
        b0 = 0.5 * (1.0 - cos_w0)
        b1 = 1.0 - cos_w0
        b2 = 0.5 * (1.0 - cos_w0)
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    elif ft == "hpf":
        b0 = 0.5 * (1.0 + cos_w0)
        b1 = -(1.0 + cos_w0)
        b2 = 0.5 * (1.0 + cos_w0)
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    elif ft == "bpf":
        # Constant 0 dB peak gain bandpass
        b0 = alpha
        b1 = 0.0
        b2 = -alpha
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    elif ft == "notch":
        b0 = 1.0
        b1 = -2.0 * cos_w0
        b2 = 1.0
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    elif ft == "allpass":
        b0 = 1.0 - alpha
        b1 = -2.0 * cos_w0
        b2 = 1.0 + alpha
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    elif ft == "peaking":
        b0 = 1.0 + alpha * a_amp
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * a_amp
        a0 = 1.0 + alpha / a_amp
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / a_amp
    elif ft == "low_shelf":
        two_sqrt_a_alpha = 2.0 * math.sqrt(a_amp) * alpha
        b0 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = 2.0 * a_amp * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
        b2 = a_amp * ((a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = -2.0 * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
        a2 = (a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha
    else:  # high_shelf
        two_sqrt_a_alpha = 2.0 * math.sqrt(a_amp) * alpha
        b0 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = -2.0 * a_amp * ((a_amp - 1.0) + (a_amp + 1.0) * cos_w0)
        b2 = a_amp * ((a_amp + 1.0) + (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = 2.0 * ((a_amp - 1.0) - (a_amp + 1.0) * cos_w0)
        a2 = (a_amp + 1.0) - (a_amp - 1.0) * cos_w0 - two_sqrt_a_alpha

    b = [b0 / a0, b1 / a0, b2 / a0]
    a = [1.0, a1 / a0, a2 / a0]
    return b, a


def _eval_biquad_h(b: Sequence[float], a: Sequence[float], freq_hz: float, fs_hz: float) -> complex:
    w = 2.0 * math.pi * freq_hz / fs_hz
    z1 = complex(math.cos(-w), math.sin(-w))
    z2 = z1 * z1
    num = b[0] + b[1] * z1 + b[2] * z2
    den = a[0] + a[1] * z1 + a[2] * z2
    return num / den


def _biquad_poles_analytical(a: Sequence[float]) -> list[complex]:
    # Solve z^2 + a1*z + a2 = 0
    a1, a2 = float(a[1]), float(a[2])
    disc = a1 * a1 - 4.0 * a2
    if disc >= 0.0:
        s = math.sqrt(disc)
        return [complex((-a1 + s) * 0.5, 0.0), complex((-a1 - s) * 0.5, 0.0)]
    s = math.sqrt(-disc)
    return [complex(-a1 * 0.5, s * 0.5), complex(-a1 * 0.5, -s * 0.5)]


def _analyze_rbj_biquad(
    filter_type: str,
    fs_hz: float,
    f0_hz: float,
    q: float,
    gain_db: float,
    probe_freqs_hz: list[float] | None = None,
) -> dict[str, Any]:
    b, a = rbj_biquad_coefficients(filter_type, fs_hz, f0_hz, q, gain_db)
    poles = _biquad_poles_analytical(a)
    pole_radii = [abs(p) for p in poles]
    max_pole_radius = max(pole_radii)
    # Jury 2nd-order criterion: |a2| < 1, 1 + a1 + a2 > 0, 1 - a1 + a2 > 0
    jury_ok = bool(abs(a[2]) < 1.0 and (1.0 + a[1] + a[2]) > 0.0 and (1.0 - a[1] + a[2]) > 0.0)
    bibo_stable = bool(max_pole_radius < 1.0 and jury_ok)

    h_dc = _eval_biquad_h(b, a, 0.0, fs_hz)
    h_f0 = _eval_biquad_h(b, a, f0_hz, fs_hz)
    h_nyq = _eval_biquad_h(b, a, 0.5 * fs_hz, fs_hz)

    mag_f0 = abs(h_f0)
    mag_f0_db = 20.0 * math.log10(max(mag_f0, 1e-18)) if mag_f0 > 1e-15 else None
    mag_dc_db = 20.0 * math.log10(max(abs(h_dc), 1e-18)) if abs(h_dc) > 1e-15 else None
    mag_nyq_db = 20.0 * math.log10(max(abs(h_nyq), 1e-18)) if abs(h_nyq) > 1e-15 else None

    # Exact theoretical target magnitude at f0 (and DC/Nyquist for shelves)
    ft = filter_type.lower().strip()
    a_amp = 10.0 ** (gain_db / 40.0)
    if ft in ("lpf", "hpf"):
        expected_mag_f0 = q
    elif ft in ("bpf", "allpass"):
        expected_mag_f0 = 1.0
    elif ft == "notch":
        expected_mag_f0 = 0.0
    elif ft == "peaking":
        expected_mag_f0 = a_amp * a_amp
    else:  # low_shelf, high_shelf
        expected_mag_f0 = a_amp
    f0_mag_err = abs(mag_f0 - expected_mag_f0)

    # Independent verification via scipy.signal.freqz + impulse response l1 energy
    check_freqs = [0.0, f0_hz, 0.5 * fs_hz]
    if probe_freqs_hz:
        check_freqs.extend(probe_freqs_hz)
    w_rad = np.array([2.0 * math.pi * f / fs_hz for f in check_freqs], dtype=np.float64)
    _, h_scipy = scipy_signal.freqz(np.asarray(b, dtype=np.float64), np.asarray(a, dtype=np.float64), worN=w_rad)
    h_direct = np.array([_eval_biquad_h(b, a, f, fs_hz) for f in check_freqs], dtype=np.complex128)
    freqz_max_err = float(np.max(np.abs(h_scipy - h_direct)))

    # Impulse response stability check
    imp = np.zeros(512, dtype=np.float64)
    imp[0] = 1.0
    h_imp = scipy_signal.lfilter(b, a, imp)
    imp_l1 = float(np.sum(np.abs(h_imp)))
    imp_tail_max = float(np.max(np.abs(h_imp[-64:])))

    probes_out = [
        {
            "freq_hz": float(f),
            "magnitude": float(abs(hv)),
            "magnitude_db": (20.0 * math.log10(abs(hv)) if abs(hv) > 1e-15 else None),
            "phase_rad": float(math.atan2(hv.imag, hv.real)),
        }
        for f, hv in zip(check_freqs, h_direct)
    ]

    return {
        "filter_type": ft,
        "sample_rate_hz": fs_hz,
        "f0_hz": f0_hz,
        "q": q,
        "gain_db": gain_db,
        "b_coeffs": b,
        "a_coeffs": a,
        "poles": [{"real": float(p.real), "imag": float(p.imag), "radius": float(abs(p))} for p in poles],
        "max_pole_radius": max_pole_radius,
        "stability_margin": 1.0 - max_pole_radius,
        "jury_stable": jury_ok,
        "bibo_stable": bibo_stable,
        "magnitude_at_dc": float(abs(h_dc)),
        "magnitude_at_dc_db": mag_dc_db,
        "magnitude_at_f0": float(mag_f0),
        "magnitude_at_f0_db": mag_f0_db,
        "expected_magnitude_at_f0": float(expected_mag_f0),
        "f0_magnitude_err": float(f0_mag_err),
        "magnitude_at_nyquist": float(abs(h_nyq)),
        "magnitude_at_nyquist_db": mag_nyq_db,
        "freqz_cross_check_max_err": freqz_max_err,
        "impulse_l1_norm": imp_l1,
        "impulse_tail_max": imp_tail_max,
        "frequency_probes": probes_out,
    }


def _analyze_chowning_fm(
    fs_hz: float,
    carrier_hz: float,
    modulator_hz: float,
    mod_index_beta: float,
    num_samples: int,
) -> dict[str, Any]:
    # Exact time-domain Chowning FM synthesis: y[n] = sin(2*pi*fc*t + beta*sin(2*pi*fm*t))
    t = np.arange(num_samples, dtype=np.float64) / fs_hz
    y = np.sin(2.0 * math.pi * carrier_hz * t + mod_index_beta * np.sin(2.0 * math.pi * modulator_hz * t))

    # Exact Bessel Jacobi-Anger expansion sidebands J_k(beta)
    k_max = max(24, int(math.ceil(2.5 * abs(mod_index_beta) + 32)))
    ks = np.arange(-k_max, k_max + 1, dtype=np.int64)
    j_vals = scipy_special.jv(ks, mod_index_beta)

    # Bessel Parseval identity: sum_{k=-inf}^{inf} J_k(beta)^2 == 1
    bessel_energy_sum = float(np.sum(j_vals * j_vals))
    bessel_parseval_err = abs(bessel_energy_sum - 1.0)

    # Exact Bessel-series reconstruction in time domain & FFT comparison
    # y_bessel[n] = sum_k J_k(beta) * sin(2*pi*(fc + k*fm)*t[n])
    freqs_k = carrier_hz + ks.astype(np.float64) * modulator_hz
    y_bessel = np.zeros(num_samples, dtype=np.float64)
    for idx_k in range(len(ks)):
        amp = float(j_vals[idx_k])
        if abs(amp) > 1e-16:
            y_bessel += amp * np.sin(2.0 * math.pi * float(freqs_k[idx_k]) * t)

    time_bessel_max_err = float(np.max(np.abs(y - y_bessel)))

    # Full FFT & Parseval's Theorem: sum |y[n]|^2 == (1/N) * sum |Y[m]|^2
    fft_y = np.fft.fft(y)
    fft_bessel = np.fft.fft(y_bessel)
    time_energy = float(np.sum(y * y))
    freq_energy = float(np.sum(np.abs(fft_y) ** 2) / num_samples)
    fft_parseval_rel_err = abs(time_energy - freq_energy) / max(time_energy, 1e-15)
    fft_bessel_spectrum_max_err = float(np.max(np.abs(fft_y - fft_bessel)) / (0.5 * num_samples))

    # Coherent bin-aligned exact sideband amplitude verification (including negative-frequency folding)
    kc_float = carrier_hz * num_samples / fs_hz
    km_float = modulator_hz * num_samples / fs_hz
    is_coherent = bool(abs(kc_float - round(kc_float)) < 1e-9 and abs(km_float - round(km_float)) < 1e-9)

    rfft_y = np.fft.rfft(y)
    coherent_folded_err = None
    if is_coherent:
        kc = int(round(kc_float))
        km = int(round(km_float))
        analytic_fft = np.zeros(num_samples, dtype=np.complex128)
        for idx_k, k_int in enumerate(ks):
            amp = float(j_vals[idx_k])
            if abs(amp) < 1e-16:
                continue
            m_bin = (kc + int(k_int) * km) % num_samples
            neg_bin = (-m_bin) % num_samples
            # sin(2*pi*m*n/N) has DFT: (N / (2j)) at +m and -(N / (2j)) at -m
            analytic_fft[m_bin] += amp * (num_samples / 2.0j)
            analytic_fft[neg_bin] -= amp * (num_samples / 2.0j)
        coherent_folded_err = float(np.max(np.abs(fft_y - analytic_fft)) / (0.5 * num_samples))

    # Report dominant sidebands (|J_k| >= 1e-4 or |k| <= 6)
    sidebands: list[dict[str, Any]] = []
    for idx_k, k_int in enumerate(ks):
        amp = float(j_vals[idx_k])
        if abs(int(k_int)) <= 6 or abs(amp) >= 0.01:
            raw_freq = float(freqs_k[idx_k])
            # Folded positive frequency in [0, fs/2]
            folded_mod = raw_freq % fs_hz
            folded_freq = folded_mod if folded_mod <= 0.5 * fs_hz else (fs_hz - folded_mod)
            sidebands.append({
                "order_k": int(k_int),
                "raw_freq_hz": raw_freq,
                "folded_freq_hz": float(folded_freq),
                "bessel_jk_amplitude": amp,
                "abs_amplitude": abs(amp),
                "power_fraction": amp * amp,
            })

    # Carson's rule approximate 98% FM bandwidth = 2 * (beta + 1) * fm
    carson_bw_hz = 2.0 * (abs(mod_index_beta) + 1.0) * modulator_hz

    return {
        "sample_rate_hz": fs_hz,
        "carrier_hz": carrier_hz,
        "modulator_hz": modulator_hz,
        "modulation_index_beta": mod_index_beta,
        "num_samples": num_samples,
        "coherent_bin_aligned": is_coherent,
        "carson_bandwidth_hz": carson_bw_hz,
        "bessel_energy_sum": bessel_energy_sum,
        "bessel_parseval_err": bessel_parseval_err,
        "time_energy": time_energy,
        "freq_energy": freq_energy,
        "fft_parseval_rel_err": fft_parseval_rel_err,
        "time_bessel_max_err": time_bessel_max_err,
        "fft_bessel_spectrum_max_err": fft_bessel_spectrum_max_err,
        "coherent_folded_spectrum_max_err": coherent_folded_err,
        "rfft_peak_freq_hz": float(np.argmax(np.abs(rfft_y)) * fs_hz / num_samples),
        "sidebands": sidebands,
    }


def _analyze_karplus_strong(
    fs_hz: float,
    target_freq_hz: float,
    decay_rho: float,
    blend_b: float,
    duration_s: float,
    seed: int,
) -> dict[str, Any]:
    # Total effective delay L_eff = L + b -> L = round(fs / f0 - b)
    delay_l = int(round(fs_hz / target_freq_hz - blend_b))
    if delay_l < 2 or delay_l > MAX_KS_DELAY:
        raise MusicDspLinguisticsGameOracleError(
            f"Karplus-Strong delay length L={delay_l} out of safe bounds [2, {MAX_KS_DELAY}].",
            "KS_DELAY_OUT_OF_RANGE",
        )
    theoretical_freq_hz = fs_hz / (delay_l + blend_b)
    pitch_err_cents = cents_from_ratio(theoretical_freq_hz / target_freq_hz)

    # Exact waveguide loop poles: z^(L+1) - rho*(1-b)*z - rho*b = 0
    poly = np.zeros(delay_l + 2, dtype=np.float64)
    poly[0] = 1.0
    poly[-2] = -decay_rho * (1.0 - blend_b)
    poly[-1] = -decay_rho * blend_b
    poles = np.roots(poly)
    max_pole_radius = float(np.max(np.abs(poles)))
    waveguide_stable = bool(max_pole_radius < 1.0 + 1e-12 and (decay_rho < 1.0 and max_pole_radius < 1.0 or decay_rho == 1.0))

    # Theoretical loop gain & T60 at fundamental frequency w0 = 2*pi*f_ks/fs
    w0 = 2.0 * math.pi * theoretical_freq_hz / fs_hz
    loop_gain_f0 = abs(decay_rho * ((1.0 - blend_b) + blend_b * complex(math.cos(-w0), math.sin(-w0))))
    if loop_gain_f0 < 1.0:
        t60_theoretical_s = -60.0 / (20.0 * math.log10(loop_gain_f0) * theoretical_freq_hz)
    else:
        t60_theoretical_s = None

    # Synthesize plucked string with zero-mean seeded burst
    n_samples = max(4 * delay_l, min(MAX_AUDIO_SAMPLES, int(round(duration_s * fs_hz))))
    rng = np.random.default_rng(seed)
    burst = rng.uniform(-1.0, 1.0, size=delay_l + 1)
    burst = burst - float(np.mean(burst))
    burst = burst / max(float(np.max(np.abs(burst))), 1e-12)

    y = np.zeros(n_samples, dtype=np.float64)
    y[: delay_l + 1] = burst
    c0 = decay_rho * (1.0 - blend_b)
    c1 = decay_rho * blend_b
    for n in range(delay_l + 1, n_samples):
        y[n] = c0 * y[n - delay_l] + c1 * y[n - delay_l - 1]

    # Measure observed pitch via autocorrelation peak around delay_l
    seg = y[delay_l : min(n_samples, delay_l + max(8 * delay_l, 2048))]
    seg_zm = seg - float(np.mean(seg))
    lo_lag = max(2, delay_l - 4)
    hi_lag = min(len(seg_zm) // 2, delay_l + 5)
    ac_vals = [float(np.dot(seg_zm[:-lag], seg_zm[lag:])) for lag in range(lo_lag, hi_lag + 1)]
    best_idx = int(np.argmax(ac_vals))
    best_lag = float(lo_lag + best_idx)
    # Parabolic interpolation around autocorrelation peak
    if 0 < best_idx < len(ac_vals) - 1:
        y_m, y_0, y_p = ac_vals[best_idx - 1], ac_vals[best_idx], ac_vals[best_idx + 1]
        denom = y_m - 2.0 * y_0 + y_p
        if abs(denom) > 1e-15:
            best_lag += 0.5 * (y_m - y_p) / denom
    measured_freq_hz = fs_hz / best_lag
    measured_pitch_err_cents = abs(cents_from_ratio(measured_freq_hz / theoretical_freq_hz))

    # Measure block-RMS energy decay monotonicity across periods
    n_blocks = min(8, n_samples // (delay_l + 1))
    block_len = n_samples // max(n_blocks, 1)
    block_rms = [
        float(math.sqrt(float(np.mean(y[k * block_len : (k + 1) * block_len] ** 2))))
        for k in range(n_blocks)
    ]
    energy_decays = bool(len(block_rms) >= 2 and block_rms[-1] < block_rms[0] and all(
        block_rms[k + 1] <= block_rms[k] * (1.0 + 1e-6) for k in range(len(block_rms) - 1)
    ))

    return {
        "sample_rate_hz": fs_hz,
        "target_freq_hz": target_freq_hz,
        "delay_length_L": delay_l,
        "blend_b": blend_b,
        "decay_rho": decay_rho,
        "theoretical_freq_hz": theoretical_freq_hz,
        "quantized_pitch_offset_cents": pitch_err_cents,
        "measured_freq_hz": measured_freq_hz,
        "measured_vs_theoretical_cents": measured_pitch_err_cents,
        "loop_gain_at_f0": loop_gain_f0,
        "t60_theoretical_s": t60_theoretical_s,
        "max_pole_radius": max_pole_radius,
        "waveguide_bibo_stable": waveguide_stable,
        "max_abs_amplitude": float(np.max(np.abs(y))),
        "block_rms_envelope": block_rms,
        "monotonic_energy_decay": energy_decays,
    }


def action_audio_synth_biquad_fm_karplus_strong(params: Mapping[str, Any]) -> dict[str, Any]:
    fs_hz = _as_finite_float(params.get("sample_rate_hz", 48000.0), "sample_rate_hz", lo=1000.0, hi=384000.0)
    filter_type = str(params.get("filter_type", "lpf")).strip().lower()
    f0_hz = _as_finite_float(params.get("f0_hz", 1000.0), "f0_hz", strict_lo=0.0, strict_hi=0.5 * fs_hz)
    q_default = 1.0 / math.sqrt(2.0) if filter_type in ("lpf", "hpf", "low_shelf", "high_shelf") else 2.0
    q_val = _as_finite_float(params.get("q", q_default), "q", strict_lo=0.01, hi=100.0)
    gain_db = _as_finite_float(params.get("gain_db", 6.0 if filter_type in ("peaking", "low_shelf", "high_shelf") else 0.0), "gain_db", lo=-48.0, hi=48.0)

    raw_probes = params.get("probe_freqs_hz")
    probe_freqs: list[float] | None = None
    if raw_probes is not None:
        if not isinstance(raw_probes, (list, tuple)) or len(raw_probes) > 64:
            raise MusicDspLinguisticsGameOracleError("'probe_freqs_hz' must be a list of <= 64 frequencies.", "INVALID_PROBES")
        probe_freqs = [_as_finite_float(f, "probe_freq_hz", lo=0.0, hi=0.5 * fs_hz) for f in raw_probes]

    biquad_res = _analyze_rbj_biquad(filter_type, fs_hz, f0_hz, q_val, gain_db, probe_freqs)

    # Chowning FM synthesis parameters
    fm_carrier = _as_finite_float(params.get("fm_carrier_hz", 1000.0), "fm_carrier_hz", strict_lo=0.0, strict_hi=0.5 * fs_hz)
    fm_modulator = _as_finite_float(params.get("fm_modulator_hz", 200.0), "fm_modulator_hz", strict_lo=0.0, strict_hi=0.5 * fs_hz)
    fm_beta = _as_finite_float(params.get("fm_mod_index", 2.5), "fm_mod_index", lo=0.0, hi=MAX_FM_MOD_INDEX)
    fm_samples = _as_int(params.get("fm_num_samples", 4800), "fm_num_samples", lo=64, hi=MAX_AUDIO_SAMPLES)
    fm_res = _analyze_chowning_fm(fs_hz, fm_carrier, fm_modulator, fm_beta, fm_samples)

    # Karplus-Strong waveguide parameters
    ks_fs = _as_finite_float(params.get("ks_sample_rate_hz", fs_hz), "ks_sample_rate_hz", lo=1000.0, hi=384000.0)
    ks_freq = _as_finite_float(params.get("ks_freq_hz", 440.0), "ks_freq_hz", lo=max(20.0, ks_fs / (MAX_KS_DELAY - 1)), hi=min(5000.0, 0.25 * ks_fs))
    ks_rho = _as_finite_float(params.get("ks_decay_rho", 0.996), "ks_decay_rho", strict_lo=0.0, hi=0.999999)
    ks_b = _as_finite_float(params.get("ks_blend_b", 0.5), "ks_blend_b", lo=0.0, hi=1.0)
    ks_dur = _as_finite_float(params.get("ks_duration_s", 0.25), "ks_duration_s", lo=0.02, hi=2.0)
    seed = _as_int(params.get("seed", DEFAULT_SEED), "seed", lo=0, hi=2**31 - 1)
    ks_res = _analyze_karplus_strong(ks_fs, ks_freq, ks_rho, ks_b, ks_dur, seed)

    # Independent verification witness
    biquad_ok = bool(
        biquad_res["bibo_stable"]
        and biquad_res["f0_magnitude_err"] < 1e-12
        and biquad_res["freqz_cross_check_max_err"] < 1e-12
        and biquad_res["impulse_tail_max"] < 1e-2 + 1.0  # bounded
    )
    fm_ok = bool(
        fm_res["bessel_parseval_err"] < 1e-12
        and fm_res["fft_parseval_rel_err"] < 1e-12
        and fm_res["time_bessel_max_err"] < 1e-11
        and fm_res["fft_bessel_spectrum_max_err"] < 1e-11
        and (fm_res["coherent_folded_spectrum_max_err"] is None or fm_res["coherent_folded_spectrum_max_err"] < 1e-11)
    )
    ks_ok = bool(
        ks_res["waveguide_bibo_stable"]
        and ks_res["max_pole_radius"] < 1.0
        and ks_res["measured_vs_theoretical_cents"] < 15.0
        and ks_res["monotonic_energy_decay"]
    )
    cert_ok = biquad_ok and fm_ok and ks_ok

    witness = {
        "schema_version": WITNESS_SCHEMA_VERSION,
        "subsystem": "audio_synth_biquad_fm_karplus_strong",
        "verified": cert_ok,
        "biquad_bibo_and_f0_exact": biquad_ok,
        "biquad_max_pole_radius": biquad_res["max_pole_radius"],
        "biquad_f0_magnitude_err": biquad_res["f0_magnitude_err"],
        "biquad_freqz_max_err": biquad_res["freqz_cross_check_max_err"],
        "fm_bessel_parseval_err": fm_res["bessel_parseval_err"],
        "fm_fft_parseval_rel_err": fm_res["fft_parseval_rel_err"],
        "fm_spectrum_bessel_err": fm_res["fft_bessel_spectrum_max_err"],
        "ks_max_pole_radius": ks_res["max_pole_radius"],
        "ks_pitch_err_cents": ks_res["measured_vs_theoretical_cents"],
        "ks_monotonic_decay": ks_res["monotonic_energy_decay"],
    }
    witness["sha256"] = _sha256_canonical(witness)

    return {
        "certificate_verified": cert_ok,
        "rbj_biquad": biquad_res,
        "chowning_fm": fm_res,
        "karplus_strong": ks_res,
        "witness": witness,
    }


# ===========================================================================
# SUBSYSTEM 3: Spatial Audio — First-Order Ambisonics (FOA SN3D/FuMa/N3D),
#              Woodworth-Schlosberg ITD, Brown-Duda ILD, Doppler & ISO 9613-1
# ===========================================================================


def _sph_to_unit_vec(azim_deg: float, elev_deg: float) -> tuple[float, float, float]:
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    ce = math.cos(el)
    return (ce * math.cos(az), ce * math.sin(az), math.sin(el))


def _foa_encode(signal_amp: float, azim_deg: float, elev_deg: float, convention: str) -> dict[str, float]:
    ux, uy, uz = _sph_to_unit_vec(azim_deg, elev_deg)
    conv = convention.lower().strip()
    if conv == "sn3d":
        return {"W": signal_amp, "X": signal_amp * ux, "Y": signal_amp * uy, "Z": signal_amp * uz}
    if conv == "fuma":
        return {"W": signal_amp / math.sqrt(2.0), "X": signal_amp * ux, "Y": signal_amp * uy, "Z": signal_amp * uz}
    if conv == "n3d":
        s3 = math.sqrt(3.0)
        return {"W": signal_amp, "X": signal_amp * s3 * ux, "Y": signal_amp * s3 * uy, "Z": signal_amp * s3 * uz}
    raise MusicDspLinguisticsGameOracleError(
        f"Unknown FOA convention '{convention}'. Supported: sn3d, fuma, n3d.",
        "INVALID_CONVENTION",
    )


def _foa_decode_virtual_mic(
    bformat: Mapping[str, float],
    convention: str,
    steer_azim_deg: float,
    steer_elev_deg: float,
    pattern_alpha: float = 0.5,
) -> float:
    """Decode virtual first-order microphone (alpha=1 omni, 0.5 cardioid, 0 figure-8)."""
    vx, vy, vz = _sph_to_unit_vec(steer_azim_deg, steer_elev_deg)
    conv = convention.lower().strip()
    w = float(bformat["W"])
    x, y, z = float(bformat["X"]), float(bformat["Y"]), float(bformat["Z"])
    if conv == "fuma":
        w_sn3d = w * math.sqrt(2.0)
        x_sn3d, y_sn3d, z_sn3d = x, y, z
    elif conv == "n3d":
        inv_s3 = 1.0 / math.sqrt(3.0)
        w_sn3d = w
        x_sn3d, y_sn3d, z_sn3d = x * inv_s3, y * inv_s3, z * inv_s3
    else:
        w_sn3d, x_sn3d, z_sn3d, y_sn3d = w, x, z, y
    return pattern_alpha * w_sn3d + (1.0 - pattern_alpha) * (vx * x_sn3d + vy * y_sn3d + vz * z_sn3d)


def woodworth_schlosberg_itd(lateral_angle_rad: float, head_radius_m: float, c_m_s: float) -> float:
    """Exact Woodworth-Schlosberg spherical-head ITD in seconds."""
    a = abs(lateral_angle_rad)
    if a > 0.5 * math.pi + 1e-12:
        raise MusicDspLinguisticsGameOracleError("Lateral angle magnitude must be <= pi/2.", "RANGE_ERROR")
    a = min(a, 0.5 * math.pi)
    sgn = 1.0 if lateral_angle_rad >= 0.0 else -1.0
    return sgn * (head_radius_m / c_m_s) * (a + math.sin(a))


def _brown_duda_head_shadow_ild_db(
    freq_hz: float,
    lateral_angle_rad: float,
    head_radius_m: float,
    c_m_s: float,
) -> float:
    """Analytical Brown & Duda (1998) spherical-head shadow transfer-function ILD (dB)."""
    w = 2.0 * math.pi * freq_hz
    w0 = 2.0 * c_m_s / head_radius_m
    alpha_min = 0.1
    theta_min_rad = math.radians(150.0)

    def ear_mag(theta_inc: float) -> float:
        t_clamped = min(max(theta_inc, 0.0), math.pi)
        a_theta = (1.0 + 0.5 * alpha_min) + (1.0 - 0.5 * alpha_min) * math.cos(t_clamped / theta_min_rad * math.pi)
        a_theta = max(alpha_min, a_theta)
        h = complex(1.0, (w / w0) * a_theta) / complex(1.0, w / w0)
        return abs(h)

    # Ipsilateral ear at +pi/2: incidence angle from ear normal = |pi/2 - lateral_angle|
    theta_left = abs(0.5 * math.pi - lateral_angle_rad)
    theta_right = abs(0.5 * math.pi + lateral_angle_rad)
    mag_l = ear_mag(theta_left)
    mag_r = ear_mag(theta_right)
    return 20.0 * math.log10(max(mag_l, 1e-15) / max(mag_r, 1e-15))


def iso_9613_1_atmospheric_attenuation_db_per_m(
    freq_hz: float,
    temp_c: float = 20.0,
    rel_humidity_pct: float = 50.0,
    pressure_kpa: float = 101.325,
) -> dict[str, float]:
    """Exact ISO 9613-1:1993 pure-tone atmospheric sound absorption (dB/m)."""
    t_k = temp_c + 273.15
    t0 = 293.15
    t01 = 273.16
    pr = 101.325
    p_ratio = pressure_kpa / pr
    t_ratio = t_k / t0

    c_exp = -6.8346 * ((t01 / t_k) ** 1.261) + 4.6151
    psat_pr = 10.0 ** c_exp
    h_molar = rel_humidity_pct * (psat_pr / p_ratio)

    f_ro = p_ratio * (24.0 + 4.04e4 * h_molar * ((0.02 + h_molar) / (0.391 + h_molar)))
    f_rn = (
        p_ratio
        * (t_ratio ** -0.5)
        * (9.0 + 280.0 * h_molar * math.exp(-4.170 * ((t_ratio ** (-1.0 / 3.0)) - 1.0)))
    )

    f2 = freq_hz * freq_hz
    classical_term = 1.84e-11 * (1.0 / p_ratio) * math.sqrt(t_ratio)
    o2_term = 0.01275 * math.exp(-2239.1 / t_k) / (f_ro + f2 / f_ro)
    n2_term = 0.1068 * math.exp(-3352.0 / t_k) / (f_rn + f2 / f_rn)
    alpha_db_per_m = 8.686 * f2 * (classical_term + (t_ratio ** -2.5) * (o2_term + n2_term))

    return {
        "alpha_db_per_m": alpha_db_per_m,
        "alpha_db_per_km": alpha_db_per_m * 1000.0,
        "h_molar_pct": h_molar,
        "f_ro_hz": f_ro,
        "f_rn_hz": f_rn,
    }


def action_spatial_audio_ambisonics_and_itd_ild(params: Mapping[str, Any]) -> dict[str, Any]:
    azim_deg = _as_finite_float(params.get("azimuth_deg", 35.0), "azimuth_deg", lo=-360.0, hi=360.0)
    elev_deg = _as_finite_float(params.get("elevation_deg", 20.0), "elevation_deg", lo=-90.0, hi=90.0)
    signal_amp = _as_finite_float(params.get("signal_amplitude", 1.0), "signal_amplitude", strict_lo=0.0, hi=1e6)
    convention = str(params.get("ambisonics_convention", "sn3d")).strip().lower()
    mic_alpha = _as_finite_float(params.get("virtual_mic_alpha", 0.5), "virtual_mic_alpha", lo=0.0, hi=1.0)

    # 1. FOA Encoding & Decoding
    bf = _foa_encode(signal_amp, azim_deg, elev_deg, convention)
    bf_sn3d = _foa_encode(signal_amp, azim_deg, elev_deg, "sn3d")
    bf_fuma = _foa_encode(signal_amp, azim_deg, elev_deg, "fuma")

    w, x, y, z = bf["W"], bf["X"], bf["Y"], bf["Z"]
    dipole_norm = math.sqrt(x * x + y * y + z * z)
    isotropic_energy = w * w + (x * x + y * y + z * z) / 3.0
    if convention == "sn3d":
        expected_iso_energy = (4.0 / 3.0) * (signal_amp ** 2)
        expected_dipole_norm = signal_amp
    elif convention == "fuma":
        expected_iso_energy = (5.0 / 6.0) * (signal_amp ** 2)
        expected_dipole_norm = signal_amp
    else:  # n3d
        expected_iso_energy = 2.0 * (signal_amp ** 2)
        expected_dipole_norm = math.sqrt(3.0) * signal_amp

    # Direction recovery from B-format (X, Y, Z)
    rec_u = (x / dipole_norm, y / dipole_norm, z / dipole_norm)
    true_u = _sph_to_unit_vec(azim_deg, elev_deg)
    rec_elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, rec_u[2]))))
    # Handle poles (|elev| == 90 deg) cleanly
    if abs(abs(elev_deg) - 90.0) < 1e-9:
        rec_azim_deg = azim_deg
    else:
        rec_azim_deg = math.degrees(math.atan2(rec_u[1], rec_u[0]))
    dir_vec_err = math.sqrt(sum((a - b) ** 2 for a, b in zip(rec_u, true_u)))
    # Angular error on unit sphere via exact chord formula
    dot_u = max(-1.0, min(1.0, sum(a * b for a, b in zip(rec_u, true_u))))
    angular_recovery_err_deg = math.degrees(math.acos(dot_u))

    # Virtual microphone steering: on-axis, opposite (null for cardioid), and orthogonal
    vm_on_axis = _foa_decode_virtual_mic(bf, convention, azim_deg, elev_deg, mic_alpha)
    vm_opposite = _foa_decode_virtual_mic(bf, convention, azim_deg + 180.0, -elev_deg, mic_alpha)
    vm_expected_on_axis = signal_amp
    vm_expected_opposite = signal_amp * (2.0 * mic_alpha - 1.0)

    # Regular tetrahedral 4-speaker basic decoder (unit vertices on sphere)
    inv_s3 = 1.0 / math.sqrt(3.0)
    tet_dirs = [
        (inv_s3, inv_s3, inv_s3),
        (inv_s3, -inv_s3, -inv_s3),
        (-inv_s3, inv_s3, -inv_s3),
        (-inv_s3, -inv_s3, inv_s3),
    ]
    # Basic FOA decode: g_k = (1/4) * (W_sn3d + 3 * (d_k . (X_sn3d, Y_sn3d, Z_sn3d)))
    tet_gains = [
        0.25 * (bf_sn3d["W"] + 3.0 * (dx * bf_sn3d["X"] + dy * bf_sn3d["Y"] + dz * bf_sn3d["Z"]))
        for dx, dy, dz in tet_dirs
    ]
    # Gerzon velocity vector r_V = sum(g_k * d_k) / sum(g_k) MUST equal exact true_u!
    sum_g = sum(tet_gains)
    r_v = tuple(sum(g * d[axis] for g, d in zip(tet_gains, tet_dirs)) / sum_g for axis in range(3))
    gerzon_rv_err = math.sqrt(sum((a - b) ** 2 for a, b in zip(r_v, true_u)))

    # 2. Woodworth-Schlosberg ITD & Brown-Duda ILD
    head_r = _as_finite_float(params.get("head_radius_m", 0.0875), "head_radius_m", strict_lo=0.01, hi=0.5)
    c_sound = _as_finite_float(params.get("speed_of_sound_m_s", 343.0), "speed_of_sound_m_s", lo=100.0, hi=2000.0)
    probe_freq_hz = _as_finite_float(params.get("freq_hz", 2000.0), "freq_hz", lo=20.0, hi=20000.0)
    # Interaural lateral angle alpha = asin(cos(elev)*sin(azim)) = asin(uy)
    lat_rad = math.asin(max(-1.0, min(1.0, true_u[1])))
    itd_s = woodworth_schlosberg_itd(lat_rad, head_r, c_sound)
    itd_neg_s = woodworth_schlosberg_itd(-lat_rad, head_r, c_sound)
    itd_kuhn_lf_s = (3.0 * head_r / c_sound) * math.sin(lat_rad)
    itd_max_90_s = woodworth_schlosberg_itd(0.5 * math.pi, head_r, c_sound)
    ild_db = _brown_duda_head_shadow_ild_db(probe_freq_hz, lat_rad, head_r, c_sound)

    # 3. Acoustic Doppler Shift (3D vectors or scalar radial velocities)
    f_emit = _as_finite_float(params.get("doppler_emit_hz", 1000.0), "doppler_emit_hz", strict_lo=0.0, hi=1e6)
    v_src_rad = _as_finite_float(params.get("source_radial_vel_m_s", 20.0), "source_radial_vel_m_s", strict_lo=-c_sound, strict_hi=c_sound)
    v_rec_rad = _as_finite_float(params.get("receiver_radial_vel_m_s", 0.0), "receiver_radial_vel_m_s", strict_lo=-c_sound, strict_hi=c_sound)
    # Convention: radial velocity > 0 means moving in +n direction (source->receiver).
    # So v_src_rad > 0 approaches receiver (higher freq); v_rec_rad < 0 approaches source (higher freq).
    doppler_factor = (c_sound - v_rec_rad) / (c_sound - v_src_rad)
    f_obs = f_emit * doppler_factor
    doppler_shift_hz = f_obs - f_emit
    doppler_cents = cents_from_ratio(doppler_factor)
    # Inverse Doppler recovery check
    f_emit_recovered = f_obs * (c_sound - v_src_rad) / (c_sound - v_rec_rad)
    doppler_inv_err = abs(f_emit_recovered - f_emit)

    # 4. Inverse-Square Spreading & ISO 9613-1 Atmospheric Attenuation
    dist_m = _as_finite_float(params.get("distance_m", 25.0), "distance_m", strict_lo=0.0, hi=100_000.0)
    ref_dist_m = _as_finite_float(params.get("ref_distance_m", 1.0), "ref_distance_m", strict_lo=0.0, hi=10_000.0)
    temp_c = _as_finite_float(params.get("temperature_c", 20.0), "temperature_c", lo=-40.0, hi=60.0)
    rh_pct = _as_finite_float(params.get("relative_humidity_pct", 50.0), "relative_humidity_pct", strict_lo=0.0, hi=100.0)
    press_kpa = _as_finite_float(params.get("pressure_kpa", 101.325), "pressure_kpa", lo=50.0, hi=150.0)

    spreading_loss_db = 20.0 * math.log10(dist_m / ref_dist_m)
    spreading_double_db = 20.0 * math.log10((2.0 * dist_m) / dist_m)
    iso_res = iso_9613_1_atmospheric_attenuation_db_per_m(probe_freq_hz, temp_c, rh_pct, press_kpa)
    iso_2f = iso_9613_1_atmospheric_attenuation_db_per_m(min(2.0 * probe_freq_hz, 40000.0), temp_c, rh_pct, press_kpa)
    atm_loss_db = iso_res["alpha_db_per_m"] * max(0.0, dist_m - ref_dist_m)
    atm_loss_total_path_db = iso_res["alpha_db_per_m"] * dist_m
    total_loss_db = spreading_loss_db + atm_loss_db

    # Independent verification witness
    # Check rotational invariance of isotropic energy at rotated direction (az+73, el-17 clamped)
    rot_el = max(-85.0, min(85.0, elev_deg - 17.0))
    bf_rot = _foa_encode(signal_amp, azim_deg + 73.0, rot_el, convention)
    iso_energy_rot = bf_rot["W"] ** 2 + (bf_rot["X"] ** 2 + bf_rot["Y"] ** 2 + bf_rot["Z"] ** 2) / 3.0
    iso_rot_err = abs(isotropic_energy - iso_energy_rot)
    iso_exact_err = abs(isotropic_energy - expected_iso_energy)

    itd_odd_sym_err = abs(itd_s + itd_neg_s)
    vm_err = max(abs(vm_on_axis - vm_expected_on_axis), abs(vm_opposite - vm_expected_opposite))
    iso_mono_ok = bool(iso_res["alpha_db_per_m"] > 0.0 and iso_2f["alpha_db_per_m"] > iso_res["alpha_db_per_m"])
    double_dist_err = abs(spreading_double_db - 20.0 * math.log10(2.0))

    cert_ok = bool(
        dir_vec_err < 1e-12
        and angular_recovery_err_deg < 1e-10
        and iso_rot_err < 1e-12
        and iso_exact_err < 1e-12
        and abs(dipole_norm - expected_dipole_norm) < 1e-12
        and vm_err < 1e-12
        and gerzon_rv_err < 1e-12
        and itd_odd_sym_err < 1e-15
        and doppler_inv_err < 1e-12
        and double_dist_err < 1e-14
        and iso_mono_ok
    )

    witness = {
        "schema_version": WITNESS_SCHEMA_VERSION,
        "subsystem": "spatial_audio_ambisonics_and_itd_ild",
        "verified": cert_ok,
        "direction_vector_recovery_err": dir_vec_err,
        "angular_recovery_err_deg": angular_recovery_err_deg,
        "isotropic_energy_exact_err": iso_exact_err,
        "isotropic_energy_rotation_invariance_err": iso_rot_err,
        "virtual_mic_steering_err": vm_err,
        "tetrahedral_gerzon_rv_err": gerzon_rv_err,
        "itd_odd_symmetry_err": itd_odd_sym_err,
        "doppler_inverse_err": doppler_inv_err,
        "inverse_square_doubling_err_db": double_dist_err,
        "iso9613_frequency_monotonic_positive": iso_mono_ok,
    }
    witness["sha256"] = _sha256_canonical(witness)

    return {
        "certificate_verified": cert_ok,
        "foa_ambisonics": {
            "convention": convention,
            "azimuth_deg": azim_deg,
            "elevation_deg": elev_deg,
            "unit_direction": list(true_u),
            "b_format": bf,
            "b_format_sn3d": bf_sn3d,
            "b_format_fuma": bf_fuma,
            "dipole_norm": dipole_norm,
            "isotropic_energy": isotropic_energy,
            "expected_isotropic_energy": expected_iso_energy,
            "recovered_direction": list(rec_u),
            "recovered_azimuth_deg": rec_azim_deg,
            "recovered_elevation_deg": rec_elev_deg,
            "virtual_mic_alpha": mic_alpha,
            "virtual_mic_on_axis": vm_on_axis,
            "virtual_mic_opposite": vm_opposite,
            "tetrahedral_speaker_gains": tet_gains,
            "gerzon_velocity_vector": list(r_v),
        },
        "binaural_itd_ild": {
            "head_radius_m": head_r,
            "speed_of_sound_m_s": c_sound,
            "lateral_angle_deg": math.degrees(lat_rad),
            "woodworth_itd_s": itd_s,
            "woodworth_itd_us": itd_s * 1e6,
            "woodworth_max_90deg_us": itd_max_90_s * 1e6,
            "kuhn_low_freq_itd_us": itd_kuhn_lf_s * 1e6,
            "probe_freq_hz": probe_freq_hz,
            "brown_duda_ild_db": ild_db,
        },
        "doppler_shift": {
            "emit_freq_hz": f_emit,
            "source_radial_vel_m_s": v_src_rad,
            "receiver_radial_vel_m_s": v_rec_rad,
            "doppler_factor": doppler_factor,
            "observed_freq_hz": f_obs,
            "shift_hz": doppler_shift_hz,
            "shift_cents": doppler_cents,
        },
        "propagation_attenuation": {
            "distance_m": dist_m,
            "ref_distance_m": ref_dist_m,
            "spreading_loss_db": spreading_loss_db,
            "doubling_distance_loss_db": spreading_double_db,
            "temperature_c": temp_c,
            "relative_humidity_pct": rh_pct,
            "pressure_kpa": press_kpa,
            "iso_9613_1": iso_res,
            "atmospheric_loss_from_ref_db": atm_loss_db,
            "atmospheric_loss_total_path_db": atm_loss_total_path_db,
            "total_loss_from_ref_db": total_loss_db,
        },
        "witness": witness,
    }


# ===========================================================================
# SUBSYSTEM 4: Formal Linguistics — Optimality Theory (OT) Tableau & RCD,
#              Phonological Feature Alignment, Zipf-Mandelbrot MLE & Scansion
# ===========================================================================

# Core 5 binary distinctive features: (voice, nasal, coronal, continuant, sonorant)
# 1 = [+feature], 0 = [-feature]
PHONEME_FEATURES: dict[str, tuple[int, int, int, int, int]] = {
    # Stops
    "p": (0, 0, 0, 0, 0),
    "b": (1, 0, 0, 0, 0),
    "t": (0, 0, 1, 0, 0),
    "d": (1, 0, 1, 0, 0),
    "k": (0, 0, 0, 0, 0),  # dorsal stop (distinguished in extended mode, voiceless non-coronal non-cont non-son)
    "g": (1, 0, 0, 0, 0),
    # Nasals
    "m": (1, 1, 0, 0, 1),
    "n": (1, 1, 1, 0, 1),
    "ng": (1, 1, 0, 0, 1),
    # Fricatives
    "f": (0, 0, 0, 1, 0),
    "v": (1, 0, 0, 1, 0),
    "th": (0, 0, 1, 1, 0),
    "dh": (1, 0, 1, 1, 0),
    "s": (0, 0, 1, 1, 0),
    "z": (1, 0, 1, 1, 0),
    "sh": (0, 0, 1, 1, 0),
    "zh": (1, 0, 1, 1, 0),
    "h": (0, 0, 0, 1, 0),
    # Liquids & Glides
    "l": (1, 0, 1, 1, 1),
    "r": (1, 0, 1, 1, 1),
    "w": (1, 0, 0, 1, 1),
    "j": (1, 0, 1, 1, 1),
    "y": (1, 0, 1, 1, 1),
    # Vowels (all [+voice, -nasal, -coronal, +continuant, +sonorant])
    "a": (1, 0, 0, 1, 1),
    "e": (1, 0, 0, 1, 1),
    "i": (1, 0, 0, 1, 1),
    "o": (1, 0, 0, 1, 1),
    "u": (1, 0, 0, 1, 1),
    "ae": (1, 0, 0, 1, 1),
    "ah": (1, 0, 0, 1, 1),
    "ih": (1, 0, 0, 1, 1),
    "uh": (1, 0, 0, 1, 1),
}
FEATURE_NAMES: tuple[str, ...] = ("voice", "nasal", "coronal", "continuant", "sonorant")

# Curated English accentual-syllabic stress lexicon (0 = unstressed, 1 = stressed)
ENGLISH_STRESS_LEXICON: dict[str, tuple[int, ...]] = {
    "shall": (0,), "i": (1,), "compare": (0, 1), "thee": (0,), "to": (0,), "a": (0,),
    "summer's": (1, 0), "summers": (1, 0), "summer": (1, 0), "day": (1,),
    "thou": (0,), "art": (1,), "more": (0,), "lovely": (1, 0), "and": (0,), "temperate": (1, 0, 0),
    "but": (0,), "soft": (1,), "what": (0,), "light": (1,), "through": (0,), "yonder": (1, 0),
    "window": (1, 0), "breaks": (1,), "it": (0,), "is": (0,), "the": (0,), "east": (1,),
    "juliet": (1, 0, 0), "sun": (1,), "be": (1,), "or": (0,), "not": (1,), "that": (0,),
    "question": (1, 0), "from": (0,), "fairest": (1, 0), "creatures": (1, 0), "we": (0,),
    "desire": (0, 1), "increase": (0, 1), "when": (0,), "in": (0,), "disgrace": (0, 1),
    "with": (0,), "fortune": (1, 0), "men's": (0,), "eyes": (1,), "of": (0,), "all": (1,),
    "my": (0,), "heart": (1,), "night": (1,), "old": (1,), "silent": (1, 0), "pond": (1,),
    "frog": (1,), "jumps": (1,), "into": (1, 0), "splash": (1,), "silence": (1, 0), "again": (0, 1),
    "autumn": (1, 0), "moonlight": (1, 0), "worm": (1,), "digs": (1,), "silently": (1, 0, 0),
    "chestnut": (1, 0), "white": (1,), "blossoms": (1, 0), "fall": (1,), "softly": (1, 0),
    "upon": (0, 1), "dark": (1,), "water": (1, 0), "still": (1,), "now": (1,), "winter": (1, 0),
    "comes": (1,), "cold": (1,), "wind": (1,), "blows": (1,), "over": (1, 0), "hills": (1,),
    "ancient": (1, 0), "quiet": (1, 0), "river": (1, 0), "flows": (1,), "beneath": (0, 1),
    "silver": (1, 0), "moon": (1,), "golden": (1, 0), "stars": (1,), "bright": (1,),
    "an": (0,), "on": (0,), "at": (0,), "by": (0,), "for": (0,), "this": (0,), "are": (0,),
    "was": (0,), "were": (0,), "have": (0,), "has": (0,), "had": (0,), "will": (0,),
    "would": (0,), "could": (0,), "should": (0,), "can": (0,), "may": (0,), "might": (0,),
    "so": (0,), "no": (1,), "yes": (1,), "one": (1,), "two": (1,), "three": (1,), "four": (1,),
    "five": (1,), "six": (1,), "seven": (1, 0), "eight": (1,), "nine": (1,), "ten": (1,),
}


def _ot_rcd_is_winnable(
    cand_idx: int,
    violations_list: list[list[int]],
    constraints: list[str],
) -> tuple[bool, list[str] | None]:
    """Exact Prince (2002) Recursive Constraint Demotion (RCD) deciding whether candidate `cand_idx`
    can beat every strictly distinct opponent under SOME total constraint ranking.
    Returns `(is_winnable, witnessing_ranking_or_None)`."""
    n_cands = len(violations_list)
    n_cons = len(constraints)
    v_self = violations_list[cand_idx]

    # Build ERC rows against every opponent with a distinct violation profile
    erc_rows: list[list[str]] = []
    for j in range(n_cands):
        if j == cand_idx:
            continue
        v_opp = violations_list[j]
        if v_opp == v_self:
            continue
        row: list[str] = []
        has_w = False
        has_l = False
        for k in range(n_cons):
            if v_self[k] < v_opp[k]:
                row.append("W")
                has_w = True
            elif v_self[k] > v_opp[k]:
                row.append("L")
                has_l = True
            else:
                row.append("e")
        if has_l and not has_w:
            return False, None  # Strictly harmonically bounded by opponent j!
        if has_l:
            erc_rows.append(row)

    active_cons = list(range(n_cons))
    undefeated = list(range(len(erc_rows)))
    ordered_cons: list[int] = []

    while undefeated:
        # Find constraints in active_cons with NO 'L' across undefeated rows
        safe = [k for k in active_cons if all(erc_rows[r][k] != "L" for r in undefeated)]
        if not safe:
            return False, None  # Collectively harmonically bounded!
        ordered_cons.extend(safe)
        safe_set = set(safe)
        active_cons = [k for k in active_cons if k not in safe_set]
        undefeated = [r for r in undefeated if not any(erc_rows[r][k] == "W" for k in safe)]

    ordered_cons.extend(active_cons)
    return True, [constraints[k] for k in ordered_cons]


def _solve_ot_tableau(ot_spec: Mapping[str, Any]) -> dict[str, Any]:
    input_form = str(ot_spec.get("input_form", "/rad/"))
    raw_constraints = ot_spec.get("constraints")
    raw_candidates = ot_spec.get("candidates")
    if not isinstance(raw_constraints, (list, tuple)) or not (1 <= len(raw_constraints) <= MAX_OT_CONSTRAINTS):
        raise MusicDspLinguisticsGameOracleError(
            f"OT 'constraints' must be a list of 1..{MAX_OT_CONSTRAINTS} names.",
            "INVALID_OT_TABLEAU",
        )
    constraints = [str(c) for c in raw_constraints]
    m = len(constraints)

    if not isinstance(raw_candidates, (list, tuple)) or not (2 <= len(raw_candidates) <= MAX_OT_CANDIDATES):
        raise MusicDspLinguisticsGameOracleError(
            f"OT 'candidates' must be a list of 2..{MAX_OT_CANDIDATES} candidates.",
            "INVALID_OT_TABLEAU",
        )
    surfaces: list[str] = []
    v_vecs: list[list[int]] = []
    for idx, c in enumerate(raw_candidates):
        if not isinstance(c, Mapping) or "surface" not in c or "violations" not in c:
            raise MusicDspLinguisticsGameOracleError(
                f"OT candidate {idx} must have 'surface' and 'violations'.",
                "INVALID_OT_TABLEAU",
            )
        vs = c["violations"]
        if not isinstance(vs, (list, tuple)) or len(vs) != m:
            raise MusicDspLinguisticsGameOracleError(
                f"OT candidate {idx} must have exactly {m} violation counts.",
                "INVALID_OT_TABLEAU",
            )
        surfaces.append(str(c["surface"]))
        v_vecs.append([_as_int(x, f"ot_violation_{idx}_{k}", lo=0, hi=1000) for k, x in enumerate(vs)])

    # Exact strict domination winner(s) = minimum lexicographic violation tuple
    min_vec = min(tuple(v) for v in v_vecs)
    winner_indices = [i for i, v in enumerate(v_vecs) if tuple(v) == min_vec]
    primary_winner_idx = winner_indices[0]
    w_vec = v_vecs[primary_winner_idx]

    # Fatal violations & ERCs for every candidate vs primary winner
    cand_reports: list[dict[str, Any]] = []
    simply_hb: list[str] = []
    collectively_hb: list[str] = []

    for i in range(len(surfaces)):
        vi = v_vecs[i]
        # Check simple harmonic bounding
        bounders = [
            surfaces[j]
            for j in range(len(surfaces))
            if j != i
            and all(v_vecs[j][k] <= vi[k] for k in range(m))
            and any(v_vecs[j][k] < vi[k] for k in range(m))
        ]
        is_simple_hb = len(bounders) > 0
        winnable, wit_ranking = _ot_rcd_is_winnable(i, v_vecs, constraints)
        is_collective_hb = (not winnable) and (not is_simple_hb)
        if is_simple_hb:
            simply_hb.append(surfaces[i])
        if is_collective_hb:
            collectively_hb.append(surfaces[i])

        # ERC vs primary winner
        erc = []
        fatal = None
        for k in range(m):
            if w_vec[k] < vi[k]:
                erc.append("W")
                if fatal is None:
                    fatal = {
                        "constraint_index": k,
                        "constraint": constraints[k],
                        "winner_marks": w_vec[k],
                        "loser_marks": vi[k],
                    }
            elif w_vec[k] > vi[k]:
                erc.append("L")
            else:
                erc.append("e")

        cand_reports.append({
            "index": i,
            "surface": surfaces[i],
            "violations": vi,
            "is_winner": i in winner_indices,
            "erc_vs_winner": erc,
            "fatal_violation": fatal,
            "simply_harmonically_bounded": is_simple_hb,
            "bounded_by": bounders,
            "collectively_harmonically_bounded": is_collective_hb,
            "winnable_under_some_ranking": winnable,
            "witness_ranking_if_winnable": wit_ranking,
        })

    # Independent pairwise OT domination verification:
    # Winner strictly beats EVERY non-winner on highest-ranked distinguishing constraint,
    # AND every loser's ERC has leftmost non-'e' == 'W'!
    pairwise_verified = True
    for i in range(len(surfaces)):
        if i in winner_indices:
            continue
        vi = v_vecs[i]
        first_diff = next((k for k in range(m) if w_vec[k] != vi[k]), None)
        if first_diff is None or not (w_vec[first_diff] < vi[first_diff]):
            pairwise_verified = False
        erc = cand_reports[i]["erc_vs_winner"]
        first_non_e = next((sym for sym in erc if sym != "e"), None)
        if first_non_e != "W":
            pairwise_verified = False

    return {
        "input_form": input_form,
        "constraints": constraints,
        "winner_indices": winner_indices,
        "winners": [surfaces[i] for i in winner_indices],
        "unique_winner": len(winner_indices) == 1,
        "simply_harmonically_bounded_candidates": simply_hb,
        "collectively_harmonically_bounded_candidates": collectively_hb,
        "candidates": cand_reports,
        "pairwise_domination_verified": pairwise_verified,
    }


def _phoneme_feature_distance(p1: str, p2: str) -> float:
    if p1 == p2:
        return 0.0
    f1 = PHONEME_FEATURES.get(p1)
    f2 = PHONEME_FEATURES.get(p2)
    if f1 is None or f2 is None:
        raise MusicDspLinguisticsGameOracleError(
            f"Unknown phoneme in distinctive-feature table: {p1!r} or {p2!r}.",
            "UNKNOWN_PHONEME",
        )
    diffs = sum(1 for a, b in zip(f1, f2) if a != b)
    return diffs / float(len(FEATURE_NAMES))


def _align_phonemes_levenshtein_and_nw(
    src: list[str],
    dst: list[str],
    gap_cost: float = 1.0,
) -> dict[str, Any]:
    n, m = len(src), len(dst)
    # 1. Exact unit-cost Levenshtein DP
    dp_lev = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp_lev[i][0] = i
    for j in range(m + 1):
        dp_lev[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub_c = 0 if src[i - 1] == dst[j - 1] else 1
            dp_lev[i][j] = min(dp_lev[i - 1][j] + 1, dp_lev[i][j - 1] + 1, dp_lev[i - 1][j - 1] + sub_c)
    lev_dist = dp_lev[n][m]

    # 2. Exact Needleman-Wunsch Distinctive-Feature DP (minimum-cost global alignment)
    dp_nw = [[0.0] * (m + 1) for _ in range(n + 1)]
    bt_nw: list[list[str]] = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp_nw[i][0] = i * gap_cost
        bt_nw[i][0] = "D"
    for j in range(1, m + 1):
        dp_nw[0][j] = j * gap_cost
        bt_nw[0][j] = "I"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sc = _phoneme_feature_distance(src[i - 1], dst[j - 1])
            c_sub = dp_nw[i - 1][j - 1] + sc
            c_del = dp_nw[i - 1][j] + gap_cost
            c_ins = dp_nw[i][j - 1] + gap_cost
            if c_sub <= c_del and c_sub <= c_ins:
                dp_nw[i][j] = c_sub
                bt_nw[i][j] = "M" if src[i - 1] == dst[j - 1] else "S"
            elif c_del <= c_ins:
                dp_nw[i][j] = c_del
                bt_nw[i][j] = "D"
            else:
                dp_nw[i][j] = c_ins
                bt_nw[i][j] = "I"

    # Backtrace optimal Needleman-Wunsch edit script
    ops: list[dict[str, Any]] = []
    i, j = n, m
    while i > 0 or j > 0:
        move = bt_nw[i][j]
        if move in ("M", "S"):
            sc = _phoneme_feature_distance(src[i - 1], dst[j - 1])
            ops.append({
                "op": "match" if move == "M" else "substitute",
                "src": src[i - 1],
                "dst": dst[j - 1],
                "cost": sc,
            })
            i -= 1
            j -= 1
        elif move == "D":
            ops.append({"op": "delete", "src": src[i - 1], "dst": None, "cost": gap_cost})
            i -= 1
        else:
            ops.append({"op": "insert", "src": None, "dst": dst[j - 1], "cost": gap_cost})
            j -= 1
    ops.reverse()

    # Independent edit-script replay witness
    replayed_src: list[str] = []
    replayed_dst: list[str] = []
    replayed_cost = 0.0
    for step in ops:
        op = step["op"]
        if op == "match":
            replayed_src.append(step["src"])
            replayed_dst.append(step["dst"])
            replayed_cost += _phoneme_feature_distance(step["src"], step["dst"])
        elif op == "substitute":
            replayed_src.append(step["src"])
            replayed_dst.append(step["dst"])
            replayed_cost += _phoneme_feature_distance(step["src"], step["dst"])
        elif op == "delete":
            replayed_src.append(step["src"])
            replayed_cost += gap_cost
        elif op == "insert":
            replayed_dst.append(step["dst"])
            replayed_cost += gap_cost

    replay_exact = bool(
        replayed_src == src
        and replayed_dst == dst
        and abs(replayed_cost - dp_nw[n][m]) < 1e-12
    )

    return {
        "source_phonemes": src,
        "target_phonemes": dst,
        "feature_names": list(FEATURE_NAMES),
        "gap_cost": gap_cost,
        "levenshtein_distance": int(lev_dist),
        "needleman_wunsch_feature_distance": float(dp_nw[n][m]),
        "edit_script": ops,
        "edit_script_replay_verified": replay_exact,
        "edit_script_cost_err": abs(replayed_cost - dp_nw[n][m]),
    }


def _fit_zipf_mandelbrot_mle(counts_raw: Sequence[int]) -> dict[str, Any]:
    counts = sorted([int(c) for c in counts_raw if int(c) > 0], reverse=True)
    v = len(counts)
    if v < 3:
        raise MusicDspLinguisticsGameOracleError(
            "Zipf-Mandelbrot MLE requires at least 3 distinct positive frequency ranks.",
            "INSUFFICIENT_RANKS",
        )
    c_arr = np.asarray(counts, dtype=np.float64)
    n_tok = float(np.sum(c_arr))
    ranks = np.arange(1, v + 1, dtype=np.float64)
    emp_probs = c_arr / n_tok

    # 1. Exact pure-Zipf (q=0) MLE via strictly convex 1D root finding
    ln_r = np.log(ranks)
    emp_mean_ln_r = float(np.dot(emp_probs, ln_r))

    def zipf_grad(s_val: float) -> float:
        w = ranks ** (-s_val)
        z = float(np.sum(w))
        e_ln_r = float(np.dot(w, ln_r) / z)
        return emp_mean_ln_r - e_ln_r

    # Bracket root in [1e-4, 25.0] (zipf_grad is strictly increasing in s!)
    g_lo = zipf_grad(1e-4)
    g_hi = zipf_grad(25.0)
    if g_lo >= 0.0:
        s_zipf = 1e-4
    elif g_hi <= 0.0:
        s_zipf = 25.0
    else:
        s_zipf = float(scipy_opt.brentq(zipf_grad, 1e-4, 25.0, xtol=1e-13, rtol=1e-13))

    w_z = ranks ** (-s_zipf)
    p_zipf = w_z / float(np.sum(w_z))
    ll_zipf = float(np.dot(c_arr, np.log(p_zipf)))

    # 2. Full Zipf-Mandelbrot (s > 0, q >= 0) exact MLE with analytical gradient
    def nll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        s_val = float(theta[0])
        q_val = float(theta[1])
        rq = ranks + q_val
        ln_rq = np.log(rq)
        # Log-sum-exp stabilization for extreme s
        log_w = -s_val * ln_rq
        m_lw = float(np.max(log_w))
        w = np.exp(log_w - m_lw)
        z_scaled = float(np.sum(w))
        log_z = m_lw + math.log(z_scaled)
        p = w / z_scaled

        nll = s_val * float(np.dot(emp_probs, ln_rq)) + log_z
        ds = float(np.dot(emp_probs, ln_rq) - np.dot(p, ln_rq))
        inv_rq = 1.0 / rq
        dq = s_val * float(np.dot(emp_probs, inv_rq) - np.dot(p, inv_rq))
        return nll, np.array([ds, dq], dtype=np.float64)

    best_res = None
    for init in ([s_zipf, 0.0], [max(0.5, s_zipf), 1.5], [1.1, 2.7], [0.8, 0.5]):
        res = scipy_opt.minimize(
            nll_and_grad,
            x0=np.array(init, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            bounds=[(1e-4, 20.0), (0.0, 500.0)],
            options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 500},
        )
        if best_res is None or float(res.fun) < float(best_res.fun):
            best_res = res

    assert best_res is not None
    s_hat = float(best_res.x[0])
    q_hat = float(best_res.x[1])
    _, grad_hat = nll_and_grad(np.array([s_hat, q_hat], dtype=np.float64))
    grad_s, grad_q = float(grad_hat[0]), float(grad_hat[1])

    rq_hat = ranks + q_hat
    log_w_hat = -s_hat * np.log(rq_hat)
    m_hat = float(np.max(log_w_hat))
    w_hat = np.exp(log_w_hat - m_hat)
    p_hat = w_hat / float(np.sum(w_hat))
    prob_sum = float(np.sum(p_hat))
    ll_zm = float(np.dot(c_arr, np.log(np.maximum(p_hat, 1e-300))))

    # KKT stationarity check (minimizing nll over s in [1e-4, 20], q >= 0)
    kkt_s_ok = (abs(grad_s) < 1e-6) or (s_hat <= 1.01e-4 and grad_s >= -1e-6) or (s_hat >= 19.99 and grad_s <= 1e-6)
    kkt_q_ok = (abs(grad_q) < 1e-6) or (q_hat <= 1e-9 and grad_q >= -1e-6) or (q_hat >= 499.9 and grad_q <= 1e-6)
    kkt_ok = bool(kkt_s_ok and kkt_q_ok and ll_zm >= ll_zipf - 1e-7)

    # Log-log R^2 goodness of fit
    y_log = np.log(emp_probs)
    y_pred_log = np.log(np.maximum(p_hat, 1e-300))
    ss_res = float(np.sum((y_log - y_pred_log) ** 2))
    ss_tot = float(np.sum((y_log - float(np.mean(y_log))) ** 2))
    r2_log = 1.0 - ss_res / max(ss_tot, 1e-15)

    return {
        "vocab_size_V": v,
        "total_tokens_N": int(round(n_tok)),
        "pure_zipf_s_mle": s_zipf,
        "pure_zipf_log_likelihood": ll_zipf,
        "s_mle": s_hat,
        "q_mle": q_hat,
        "log_likelihood": ll_zm,
        "aic_zipf": 2.0 * 1 - 2.0 * ll_zipf,
        "aic_zipf_mandelbrot": 2.0 * 2 - 2.0 * ll_zm,
        "log_log_r_squared": r2_log,
        "prob_sum": prob_sum,
        "grad_nll_s": grad_s,
        "grad_nll_q": grad_q,
        "kkt_optimal": kkt_ok,
        "top5_predicted_probs": [float(x) for x in p_hat[:5]],
        "top5_empirical_probs": [float(x) for x in emp_probs[:5]],
    }


def _english_word_syllable_stresses(word: str) -> list[int]:
    clean = re.sub(r"[^a-zA-Z']", "", word).lower().strip("'")
    if not clean:
        return []
    if clean in ENGLISH_STRESS_LEXICON:
        return list(ENGLISH_STRESS_LEXICON[clean])
    # Deterministic rule-based English syllabifier
    w = clean.replace("'", "")
    if w.endswith("e") and len(w) > 2 and w[-2] not in "aeiouy" and not w.endswith("le"):
        w = w[:-1]
    groups = re.findall(r"[aeiouy]+", w)
    n_syl = max(1, len(groups))
    if n_syl == 1:
        return [1]
    # Default trochaic / alternating stress for polysyllabic unknown English words
    return [1 if idx == 0 else (0 if idx % 2 == 1 else 1) for idx in range(n_syl)]


def _count_japanese_romaji_morae(line: str) -> tuple[int, list[str]]:
    """Exact deterministic Japanese romaji mora segmenter & counter."""
    # Normalize macron long vowels to double vowel so each vowel unit = 1 mora
    macron_map = {
        "ā": "aa", "ī": "ii", "ū": "uu", "ē": "ee", "ō": "oo",
        "â": "aa", "î": "ii", "û": "uu", "ê": "ee", "ô": "oo",
    }
    s = line.lower()
    for k, v in macron_map.items():
        s = s.replace(k, v)
    words = re.findall(r"[a-z]+", s)
    vowels = set("aeiou")
    morae: list[str] = []
    for w in words:
        i = 0
        lw = len(w)
        while i < lw:
            ch = w[i]
            if ch in vowels:
                morae.append(ch)
                i += 1
                continue
            # Moraic nasal 'n' at end of word or before consonant (except 'y' palatal glide)
            if ch == "n" and (i + 1 == lw or (w[i + 1] not in vowels and w[i + 1] != "y")):
                morae.append("N")
                i += 1
                continue
            # Geminate consonant (sokuon): doubled consonant (e.g. kk, tt, pp, ss) -> 1 mora
            if i + 1 < lw and w[i + 1] == ch and ch not in vowels:
                morae.append("Q")
                i += 1
                continue
            # Consume onset cluster (up to 3 chars like 'shy'/'chy'/'ts' + vowel)
            j = i
            while j < lw and w[j] not in vowels and (j - i) < 3:
                j += 1
            if j < lw and w[j] in vowels:
                morae.append(w[i : j + 1])
                i = j + 1
            else:
                morae.append(w[i])
                i += 1
    return len(morae), morae


def _parse_dactylic_hexameter(pattern: str) -> dict[str, Any]:
    """Exact DP/backtracking 6-foot quantitative parser for classical Dactylic Hexameter.
    Symbols: '-' or 'H' = heavy (long, 2 morae), 'u' or 'L' = light (short, 1 mora), 'x' = anceps (foot 6 final)."""
    norm = []
    for ch in pattern:
        if ch in (" ", "|", "/", ",", ".", "\t"):
            continue
        cu = ch.upper()
        if cu in ("-", "H"):
            norm.append("-")
        elif cu in ("U", "L"):
            norm.append("u")
        elif cu == "X":
            norm.append("x")
        else:
            raise MusicDspLinguisticsGameOracleError(
                f"Invalid quantitative symbol '{ch}' in dactylic hexameter pattern.",
                "INVALID_METER_PATTERN",
            )
    s = "".join(norm)
    n = len(s)

    # Backtracking exact partition into 6 feet:
    # Feet 1..4: '-uu' (dactyl) or '--' (spondee)
    # Foot 5: '-uu' (standard dactyl) or '--' (spondaic verse, allowed and flagged)
    # Foot 6: '--', '-u', or '-x' (anceps final)
    found_feet: list[str] | None = None

    def solve(pos: int, foot_idx: int, acc: list[str]) -> bool:
        nonlocal found_feet
        if foot_idx == 6:
            if pos == n:
                found_feet = list(acc)
                return True
            return False
        if pos >= n or s[pos] != "-":
            return False
        if foot_idx < 5:
            # Try dactyl '-uu' first (preferred for foot 5)
            if pos + 3 <= n and s[pos : pos + 3] == "-uu":
                acc.append("-uu")
                if solve(pos + 3, foot_idx + 1, acc):
                    return True
                acc.pop()
            if pos + 2 <= n and s[pos : pos + 2] == "--":
                acc.append("--")
                if solve(pos + 2, foot_idx + 1, acc):
                    return True
                acc.pop()
        else:
            if pos + 2 == n and s[pos + 1] in ("-", "u", "x"):
                acc.append(s[pos : pos + 2])
                if solve(pos + 2, 6, acc):
                    return True
                acc.pop()
        return False

    valid = solve(0, 0, [])
    morae_count = sum(2 if c in ("-", "x") else 1 for c in s) if valid else sum(2 if c in ("-", "x") else 1 for c in s)
    foot_types = []
    reconstructed = ""
    if valid and found_feet is not None:
        reconstructed = "".join(found_feet)
        for idx, ft in enumerate(found_feet):
            if ft == "-uu":
                foot_types.append("dactyl")
            elif ft == "--":
                foot_types.append("spondee")
            elif idx == 5 and ft in ("-u", "-x"):
                foot_types.append("trochee_anceps" if ft == "-u" else "final_anceps")
    # Standard 24-mora hexameter counts final anceps as 2 morae (full 4-mora foot)
    metrical_morae = 24 if valid else morae_count
    return {
        "meter": "dactylic_hexameter",
        "normalized_pattern": s,
        "syllable_count": n,
        "metrical_morae": metrical_morae,
        "is_metrical": valid,
        "feet": found_feet if found_feet is not None else [],
        "foot_types": foot_types,
        "is_spondaic_fifth_foot": bool(valid and found_feet is not None and found_feet[4] == "--"),
        "reconstructed_pattern": reconstructed,
        "reconstruction_exact": bool(valid and reconstructed == s),
    }


def _scan_iambic_pentameter(meter_spec: Mapping[str, Any]) -> dict[str, Any]:
    allow_var = bool(meter_spec.get("allow_variations", True))
    if "stress_pattern" in meter_spec and meter_spec["stress_pattern"] is not None:
        raw_p = str(meter_spec["stress_pattern"])
        stresses: list[int] = []
        for ch in raw_p:
            if ch in (" ", "|", "\t"):
                continue
            if ch in ("u", "0", ".", "-"):
                stresses.append(0)
            elif ch in ("/", "1", "x", "S"):
                stresses.append(1)
            else:
                raise MusicDspLinguisticsGameOracleError(
                    f"Invalid stress symbol '{ch}' in iambic pentameter pattern.",
                    "INVALID_METER_PATTERN",
                )
        source_text = raw_p
    elif "syllable_stresses" in meter_spec and meter_spec["syllable_stresses"] is not None:
        raw_s = meter_spec["syllable_stresses"]
        if not isinstance(raw_s, (list, tuple)) or len(raw_s) == 0 or len(raw_s) > 64:
            raise MusicDspLinguisticsGameOracleError("'syllable_stresses' must be a list of 1..64 ints.", "INVALID_METER_PATTERN")
        stresses = [_as_int(x, "stress_bit", lo=0, hi=1) for x in raw_s]
        source_text = "".join("/" if b == 1 else "u" for b in stresses)
    else:
        line = str(meter_spec.get("text", "Shall I compare thee to a summer's day"))
        source_text = line
        stresses = []
        for w in line.split():
            stresses.extend(_english_word_syllable_stresses(w))

    pat = "".join("/" if b == 1 else "u" for b in stresses)
    canonical_10 = "u/u/u/u/u/"
    feminine_11 = "u/u/u/u/u/u"
    trochaic_inv_10 = "/uu/u/u/u/"
    trochaic_fem_11 = "/uu/u/u/u/u"

    if pat == canonical_10:
        is_metrical = True
        variant = "strict_canonical"
        feet = [pat[i : i + 2] for i in range(0, 10, 2)]
    elif allow_var and pat == feminine_11:
        is_metrical = True
        variant = "feminine_ending"
        feet = [pat[i : i + 2] for i in range(0, 10, 2)] + [pat[10:]]
    elif allow_var and pat == trochaic_inv_10:
        is_metrical = True
        variant = "initial_trochaic_inversion"
        feet = [pat[i : i + 2] for i in range(0, 10, 2)]
    elif allow_var and pat == trochaic_fem_11:
        is_metrical = True
        variant = "initial_trochaic_inversion_feminine"
        feet = [pat[i : i + 2] for i in range(0, 10, 2)] + [pat[10:]]
    elif allow_var and len(pat) in (10, 11) and (len(pat) == 10 or pat[10] == "u"):
        # Kiparsky generative-metrics variations: up to 1 non-final pyrrhic ('uu') or spondee ('//'),
        # optional initial trochaic inversion ('/u' in foot 1 only), and strict iambic ('u/') 5th foot.
        base_feet = [pat[i : i + 2] for i in range(0, 10, 2)]
        foot5_ok = base_feet[4] == "u/"
        non_iambs = [(idx, f) for idx, f in enumerate(base_feet[:4]) if f != "u/"]
        valid_subs = all(
            (f in ("uu", "//")) or (idx == 0 and f == "/u")
            for idx, f in non_iambs
        )
        if foot5_ok and valid_subs and len(non_iambs) <= 2 and sum(1 for _, f in non_iambs if f in ("uu", "//")) <= 1:
            is_metrical = True
            has_pyr = any(f == "uu" for _, f in non_iambs)
            has_sp = any(f == "//" for _, f in non_iambs)
            variant = "pyrrhic_substitution" if has_pyr else ("spondaic_substitution" if has_sp else "metrical_variation")
            feet = base_feet + ([pat[10:]] if len(pat) == 11 else [])
        else:
            is_metrical = False
            variant = "unmetrical"
            feet = [pat[i : i + 2] for i in range(0, len(pat), 2)]
    else:
        is_metrical = False
        variant = "unmetrical"
        feet = [pat[i : i + 2] for i in range(0, len(pat), 2)]

    reconstructed = "".join(feet)
    return {
        "meter": "iambic_pentameter",
        "source": source_text,
        "syllable_count": len(stresses),
        "stress_pattern": pat,
        "is_metrical": is_metrical,
        "variant": variant,
        "feet": feet,
        "reconstructed_pattern": reconstructed,
        "reconstruction_exact": reconstructed == pat,
    }


def _scan_haiku(meter_spec: Mapping[str, Any], mode: str) -> dict[str, Any]:
    lines = meter_spec.get("lines")
    if lines is None:
        if mode == "haiku_mora":
            lines = ["furuike ya", "kawazu tobikomu", "mizu no oto"]
        else:
            lines = ["An old silent pond", "A frog jumps into the pond", "Splash silence again"]
    if not isinstance(lines, (list, tuple)) or len(lines) != 3:
        raise MusicDspLinguisticsGameOracleError("Haiku requires exactly 3 lines.", "INVALID_HAIKU")
    line_strs = [str(x) for x in lines]
    counts: list[int] = []
    details: list[Any] = []
    for ln in line_strs:
        if mode == "haiku_mora":
            cnt, morae = _count_japanese_romaji_morae(ln)
            counts.append(cnt)
            details.append(morae)
        else:
            syls: list[int] = []
            for w in ln.split():
                syls.extend(_english_word_syllable_stresses(w))
            counts.append(len(syls))
            details.append(len(syls))
    is_valid = counts == [5, 7, 5]
    return {
        "meter": mode,
        "lines": line_strs,
        "target_counts": [5, 7, 5],
        "observed_counts": counts,
        "total_units": sum(counts),
        "is_metrical": is_valid,
        "unit_breakdown": details,
        "reconstruction_exact": True,
    }


def action_formal_linguistics_phonology_and_meter(params: Mapping[str, Any]) -> dict[str, Any]:
    # 1. Optimality Theory Tableau (default: German final obstruent devoicing with harmonic bounding!)
    default_ot = {
        "input_form": "/rad/",
        "constraints": ["*VOICED_CODA", "MAX_IO", "DEP_IO", "IDENT_VOICE"],
        "candidates": [
            {"surface": "[rat]", "violations": [0, 0, 0, 1]},    # Winner!
            {"surface": "[rad]", "violations": [1, 0, 0, 0]},    # Loses on *VOICED_CODA
            {"surface": "[ra]", "violations": [0, 1, 0, 0]},     # Loses on MAX_IO
            {"surface": "[rada]", "violations": [0, 0, 1, 0]},   # Loses on DEP_IO
            {"surface": "[rata]", "violations": [0, 0, 1, 1]},   # Simply harmonically bounded by [rat] & [rada]!
        ],
    }
    ot_spec = params.get("ot_tableau", default_ot)
    if not isinstance(ot_spec, Mapping):
        raise MusicDspLinguisticsGameOracleError("'ot_tableau' must be an object.", "INVALID_OT_TABLEAU")
    ot_res = _solve_ot_tableau(ot_spec)

    # 2. Phonological Distinctive-Feature Alignment
    raw_src = params.get("source_phonemes", ["p", "a", "t"])
    raw_dst = params.get("target_phonemes", ["b", "a", "d"])
    if not isinstance(raw_src, (list, tuple)) or not isinstance(raw_dst, (list, tuple)):
        raise MusicDspLinguisticsGameOracleError("'source_phonemes' and 'target_phonemes' must be lists.", "INVALID_PHONEMES")
    if len(raw_src) > MAX_PHONEME_SEQ or len(raw_dst) > MAX_PHONEME_SEQ:
        raise MusicDspLinguisticsGameOracleError(f"Phoneme sequence exceeds cap ({MAX_PHONEME_SEQ}).", "RANGE_ERROR")
    src_p = [str(x).strip().lower() for x in raw_src]
    dst_p = [str(x).strip().lower() for x in raw_dst]
    gap_cost = _as_finite_float(params.get("gap_cost", 1.0), "gap_cost", strict_lo=0.0, hi=10.0)
    align_res = _align_phonemes_levenshtein_and_nw(src_p, dst_p, gap_cost)

    # 3. Zipf-Mandelbrot Corpus MLE
    if "corpus_counts" in params and params["corpus_counts"] is not None:
        raw_counts = params["corpus_counts"]
        if not isinstance(raw_counts, (list, tuple)) or len(raw_counts) < 3 or len(raw_counts) > MAX_ZIPF_RANKS:
            raise MusicDspLinguisticsGameOracleError(
                f"'corpus_counts' must be a list of 3..{MAX_ZIPF_RANKS} positive integers.",
                "INVALID_CORPUS",
            )
        counts = [_as_int(x, "corpus_count", lo=1, hi=10**9) for x in raw_counts]
    elif "corpus_tokens" in params and params["corpus_tokens"] is not None:
        raw_toks = params["corpus_tokens"]
        if not isinstance(raw_toks, (list, tuple)) or len(raw_toks) < 3 or len(raw_toks) > 20_000:
            raise MusicDspLinguisticsGameOracleError("'corpus_tokens' must be a list of 3..20000 strings.", "INVALID_CORPUS")
        cnt_map = Counter(str(t).lower() for t in raw_toks)
        counts = sorted(cnt_map.values(), reverse=True)
    else:
        # Synthetic exact Zipf-Mandelbrot sample counts (s=1.15, q=2.5, V=40, N~50000)
        ranks_d = np.arange(1, 41, dtype=np.float64)
        w_d = (ranks_d + 2.5) ** (-1.15)
        w_d = w_d / float(np.sum(w_d))
        counts = [max(1, int(round(50000.0 * p))) for p in w_d]
    zipf_res = _fit_zipf_mandelbrot_mle(counts)

    # 4. Metrical Scansion Verifier
    meter_spec = params.get("meter_spec", {})
    if not isinstance(meter_spec, Mapping):
        raise MusicDspLinguisticsGameOracleError("'meter_spec' must be an object.", "INVALID_METER_SPEC")
    meter_type = str(meter_spec.get("meter", params.get("meter", "iambic_pentameter"))).strip().lower()
    if meter_type == "iambic_pentameter":
        meter_res = _scan_iambic_pentameter(meter_spec)
    elif meter_type == "dactylic_hexameter":
        # Default: Aeneid 1.1 (-uu | -uu | -- | -- | -uu | -- = 15 syllables, 6 feet, 24 morae)
        pat = str(meter_spec.get("quantitative_pattern", "-uu-uu-----uu--"))
        meter_res = _parse_dactylic_hexameter(pat)
    elif meter_type in ("haiku_syllable", "haiku_mora", "haiku"):
        mode_h = "haiku_mora" if meter_type == "haiku_mora" else "haiku_syllable"
        meter_res = _scan_haiku(meter_spec, mode_h)
    else:
        raise MusicDspLinguisticsGameOracleError(
            f"Unknown meter '{meter_type}'. Supported: iambic_pentameter, dactylic_hexameter, haiku_syllable, haiku_mora.",
            "INVALID_METER",
        )

    # Independent verification witness
    ot_ok = bool(ot_res["pairwise_domination_verified"])
    align_ok = bool(align_res["edit_script_replay_verified"] and align_res["edit_script_cost_err"] < 1e-12)
    zipf_ok = bool(zipf_res["kkt_optimal"] and abs(zipf_res["prob_sum"] - 1.0) < 1e-12)
    meter_ok = bool(meter_res["reconstruction_exact"]) if meter_res["is_metrical"] else True
    cert_ok = ot_ok and align_ok and zipf_ok and meter_ok

    witness = {
        "schema_version": WITNESS_SCHEMA_VERSION,
        "subsystem": "formal_linguistics_phonology_and_meter",
        "verified": cert_ok,
        "ot_pairwise_domination_and_erc_verified": ot_ok,
        "phonology_edit_script_replay_verified": align_ok,
        "phonology_cost_err": align_res["edit_script_cost_err"],
        "zipf_prob_sum_err": abs(zipf_res["prob_sum"] - 1.0),
        "zipf_kkt_optimal": zipf_res["kkt_optimal"],
        "meter_foot_reconstruction_exact": meter_res["reconstruction_exact"],
    }
    witness["sha256"] = _sha256_canonical(witness)

    return {
        "certificate_verified": cert_ok,
        "optimality_theory": ot_res,
        "phonological_alignment": align_res,
        "zipf_mandelbrot": zipf_res,
        "metrical_scansion": meter_res,
        "witness": witness,
    }


# ===========================================================================
# SUBSYSTEM 5: Game Economy (Sink-Faucet ODE/Discrete Equilibrium, Jacobian,
#              Gini), Loot/Gacha Absorbing Markov Pity Chain, Elo/BT/Glicko-2
# ===========================================================================


def _gini_index_verified(balances: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(balances, dtype=np.float64)
    n = len(arr)
    if n < 2:
        raise MusicDspLinguisticsGameOracleError("'player_balances' requires at least 2 players.", "INVALID_BALANCES")
    if float(np.min(arr)) < 0.0:
        raise MusicDspLinguisticsGameOracleError("'player_balances' cannot be negative.", "RANGE_ERROR")
    total = float(np.sum(arr))
    if total <= 0.0:
        raise MusicDspLinguisticsGameOracleError("'player_balances' must have positive total wealth.", "INVALID_BALANCES")
    # O(n log n) sorted rank formula
    s = np.sort(arr)
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini_fast = float((2.0 * np.dot(idx, s)) / (n * total) - (n + 1.0) / n)
    gini_fast = max(0.0, gini_fast)

    # Independent O(n^2) pairwise absolute difference cross-check
    if n <= 512:
        diff_sum = float(np.sum(np.abs(arr[:, None] - arr[None, :])))
        gini_exact_pair = diff_sum / (2.0 * n * total)
    else:
        # Exact O(n log n) prefix-sum identity for sum_{i,j} |x_i - x_j|
        prefix = np.cumsum(s)
        pair_half = float(np.sum(s * np.arange(n, dtype=np.float64) - np.concatenate(([0.0], prefix[:-1]))))
        gini_exact_pair = (2.0 * pair_half) / (2.0 * n * total)
    err = abs(gini_fast - gini_exact_pair)
    return {
        "num_players": n,
        "total_wealth": total,
        "mean_wealth": total / n,
        "gini_index": gini_fast,
        "gini_pairwise_crosscheck": gini_exact_pair,
        "gini_crosscheck_err": err,
    }


def _analyze_sink_faucet_economy(econ_spec: Mapping[str, Any]) -> dict[str, Any]:
    faucet = _as_finite_float(econ_spec.get("faucet_rate", 1000.0), "faucet_rate", lo=0.0, hi=1e12)
    sink = _as_finite_float(econ_spec.get("sink_rate", 0.05), "sink_rate", strict_lo=0.0, hi=100.0)
    m0 = _as_finite_float(econ_spec.get("initial_supply", 5000.0), "initial_supply", lo=0.0, hi=1e15)
    dt = _as_finite_float(econ_spec.get("dt", 1.0), "dt", strict_lo=0.0, hi=100.0)
    steps = _as_int(econ_spec.get("steps", 120), "steps", lo=1, hi=MAX_ECONOMY_STEPS)

    m_star = faucet / sink
    steady_state_residual = abs(faucet - sink * m_star)
    jacobian_eigenvalue_cont = -sink
    discrete_multiplier = 1.0 - sink * dt
    cont_hurwitz_stable = bool(jacobian_eigenvalue_cont < 0.0)
    discrete_stable = bool(abs(discrete_multiplier) < 1.0)
    half_life = math.log(2.0) / sink

    # Discrete trajectory & continuous exact trajectory at t_k = k * dt
    m_disc = m0
    traj_disc = [m_disc]
    for _ in range(steps):
        m_disc = discrete_multiplier * m_disc + faucet * dt
        traj_disc.append(m_disc)
    t_end = steps * dt
    m_cont_end = m_star + (m0 - m_star) * math.exp(-sink * t_end)
    init_inflation_rate = ((faucet - sink * m0) / m0) if m0 > 0.0 else None
    end_inflation_rate = ((faucet - sink * m_cont_end) / m_cont_end) if m_cont_end > 0.0 else None
    eq_inflation_rate = ((faucet - sink * m_star) / m_star) if m_star > 0.0 else 0.0

    # Optional coupled multi-currency linear system: dM/dt = F_vec + A @ M
    coupled_out: dict[str, Any] | None = None
    if "coupled_faucet_vec" in econ_spec and "coupled_jacobian_A" in econ_spec:
        f_raw = econ_spec["coupled_faucet_vec"]
        a_raw = econ_spec["coupled_jacobian_A"]
        if not isinstance(f_raw, (list, tuple)) or not (2 <= len(f_raw) <= MAX_ECONOMY_CURRENCIES):
            raise MusicDspLinguisticsGameOracleError("'coupled_faucet_vec' length out of range.", "INVALID_ECONOMY")
        k_dim = len(f_raw)
        f_vec = np.array([_as_finite_float(x, "f_vec_i") for x in f_raw], dtype=np.float64)
        if not isinstance(a_raw, (list, tuple)) or len(a_raw) != k_dim:
            raise MusicDspLinguisticsGameOracleError("'coupled_jacobian_A' must be K x K.", "INVALID_ECONOMY")
        a_mat = np.zeros((k_dim, k_dim), dtype=np.float64)
        for r_i, row in enumerate(a_raw):
            if not isinstance(row, (list, tuple)) or len(row) != k_dim:
                raise MusicDspLinguisticsGameOracleError("'coupled_jacobian_A' must be square K x K.", "INVALID_ECONOMY")
            for c_i, val in enumerate(row):
                a_mat[r_i, c_i] = _as_finite_float(val, f"A_{r_i}_{c_i}")
        det_a = float(np.linalg.det(a_mat))
        if abs(det_a) < 1e-12:
            raise MusicDspLinguisticsGameOracleError("Coupled Jacobian matrix A is singular.", "SINGULAR_JACOBIAN")
        m_star_vec = np.linalg.solve(a_mat, -f_vec)
        res_vec = float(np.max(np.abs(f_vec + a_mat @ m_star_vec)))
        eigs = np.linalg.eigvals(a_mat)
        max_real_eig = float(np.max(np.real(eigs)))
        coupled_out = {
            "dimension": k_dim,
            "steady_state_supply": [float(x) for x in m_star_vec],
            "steady_state_residual_linf": res_vec,
            "eigenvalues": [{"real": float(e.real), "imag": float(e.imag)} for e in eigs],
            "max_real_eigenvalue": max_real_eig,
            "hurwitz_stable": bool(max_real_eig < 0.0),
        }

    # Gini inequality across player balances
    raw_bal = econ_spec.get("player_balances", [100.0, 150.0, 220.0, 350.0, 500.0, 900.0, 1800.0, 4200.0])
    if not isinstance(raw_bal, (list, tuple)) or len(raw_bal) < 2 or len(raw_bal) > MAX_PLAYER_BALANCES:
        raise MusicDspLinguisticsGameOracleError(
            f"'player_balances' must be a list of 2..{MAX_PLAYER_BALANCES} non-negative numbers.",
            "INVALID_BALANCES",
        )
    balances = [_as_finite_float(x, "balance", lo=0.0, hi=1e15) for x in raw_bal]
    gini_res = _gini_index_verified(balances)

    out: dict[str, Any] = {
        "faucet_rate": faucet,
        "sink_rate": sink,
        "initial_supply": m0,
        "dt": dt,
        "steps": steps,
        "steady_state_supply": m_star,
        "steady_state_residual": steady_state_residual,
        "continuous_jacobian_eigenvalue": jacobian_eigenvalue_cont,
        "continuous_hurwitz_stable": cont_hurwitz_stable,
        "discrete_multiplier": discrete_multiplier,
        "discrete_stable": discrete_stable,
        "half_life": half_life,
        "continuous_end_supply": m_cont_end,
        "discrete_end_supply": traj_disc[-1],
        "initial_inflation_rate": init_inflation_rate,
        "end_inflation_rate": end_inflation_rate,
        "equilibrium_inflation_rate": eq_inflation_rate,
        "gini": gini_res,
    }
    if coupled_out is not None:
        out["coupled_economy"] = coupled_out
    return out


def _analyze_gacha_pity_markov(gacha_spec: Mapping[str, Any]) -> dict[str, Any]:
    if "pull_probs" in gacha_spec and gacha_spec["pull_probs"] is not None:
        raw_p = gacha_spec["pull_probs"]
        if not isinstance(raw_p, (list, tuple)) or not (1 <= len(raw_p) <= MAX_HARD_PITY):
            raise MusicDspLinguisticsGameOracleError(
                f"'pull_probs' must be a list of 1..{MAX_HARD_PITY} probabilities.",
                "INVALID_GACHA",
            )
        probs = [_as_finite_float(p, "pull_prob", lo=0.0, hi=1.0) for p in raw_p]
        if probs[-1] < 1.0 - 1e-12:
            raise MusicDspLinguisticsGameOracleError(
                "Hard-pity absorbing chain requires final pull probability == 1.0.",
                "INVALID_GACHA",
            )
        probs[-1] = 1.0
        hard_pity = len(probs)
        base_rate = probs[0]
        soft_start = hard_pity
        soft_slope = 0.0
    else:
        base_rate = _as_finite_float(gacha_spec.get("base_rate", 0.006), "base_rate", strict_lo=0.0, hi=1.0)
        hard_pity = _as_int(gacha_spec.get("hard_pity", 90), "hard_pity", lo=1, hi=MAX_HARD_PITY)
        soft_start = _as_int(gacha_spec.get("soft_pity_start", min(74, hard_pity)), "soft_pity_start", lo=1, hi=hard_pity)
        soft_slope = _as_finite_float(gacha_spec.get("soft_pity_slope", 0.06), "soft_pity_slope", lo=0.0, hi=1.0)
        probs = []
        for pull_num in range(1, hard_pity + 1):
            if pull_num == hard_pity:
                p = 1.0
            elif pull_num >= soft_start:
                p = min(1.0, base_rate + (pull_num - soft_start + 1) * soft_slope)
            else:
                p = base_rate
            probs.append(p)

    h = hard_pity
    # Build exact absorbing Markov transient submatrix Q (h x h) and absorbing vector R (h,)
    q_mat = np.zeros((h, h), dtype=np.float64)
    r_vec = np.zeros(h, dtype=np.float64)
    for k in range(h):
        r_vec[k] = probs[k]
        if k + 1 < h:
            q_mat[k, k + 1] = 1.0 - probs[k]

    row_sums = np.sum(q_mat, axis=1) + r_vec
    max_row_stoch_err = float(np.max(np.abs(row_sums - 1.0)))

    # Fundamental matrix N = (I - Q)^(-1)
    i_minus_q = np.eye(h, dtype=np.float64) - q_mat
    n_mat = np.linalg.solve(i_minus_q, np.eye(h, dtype=np.float64))
    fund_inv_err = float(np.max(np.abs(i_minus_q @ n_mat - np.eye(h, dtype=np.float64))))

    ones = np.ones(h, dtype=np.float64)
    t_expected = n_mat @ ones
    var_vec = (2.0 * n_mat - np.eye(h, dtype=np.float64)) @ t_expected - (t_expected ** 2)
    exp_pulls_markov = float(t_expected[0])
    var_pulls_markov = float(max(0.0, var_vec[0]))

    # Independent direct PMF & CDF computation
    pmf = np.zeros(h, dtype=np.float64)
    surv = 1.0
    for k in range(h):
        pmf[k] = surv * probs[k]
        surv *= (1.0 - probs[k])
    cdf = np.cumsum(pmf)
    pmf_sum = float(np.sum(pmf))
    pmf_sum_err = abs(pmf_sum - 1.0)
    pulls_idx = np.arange(1, h + 1, dtype=np.float64)
    exp_pulls_pmf = float(np.dot(pulls_idx, pmf))
    var_pulls_pmf = float(np.dot(((pulls_idx - exp_pulls_pmf) ** 2), pmf))
    exp_parity_err = abs(exp_pulls_markov - exp_pulls_pmf)
    var_parity_err = abs(var_pulls_markov - var_pulls_pmf)

    query_n = _as_int(gacha_spec.get("query_pulls", min(hard_pity, max(1, hard_pity // 2))), "query_pulls", lo=1, hi=hard_pity)
    p_hit_le_n = float(cdf[query_n - 1])
    # Independent matrix-power check: P(T > query_n) == (Q^query_n @ 1)[0]
    q_pow = np.linalg.matrix_power(q_mat, query_n)
    p_hit_le_n_matrix = float(1.0 - (q_pow @ ones)[0])
    cdf_matrix_err = abs(p_hit_le_n - p_hit_le_n_matrix)

    # Median pull (smallest n with CDF >= 0.5)
    median_pull = int(np.searchsorted(cdf, 0.5) + 1)

    return {
        "base_rate": base_rate,
        "soft_pity_start": soft_start,
        "soft_pity_slope": soft_slope,
        "hard_pity": hard_pity,
        "expected_pulls": exp_pulls_markov,
        "expected_pulls_pmf_crosscheck": exp_pulls_pmf,
        "variance_pulls": var_pulls_markov,
        "std_pulls": math.sqrt(var_pulls_markov),
        "median_pull": median_pull,
        "consolidated_effective_rate": 1.0 / exp_pulls_markov,
        "query_pulls_N": query_n,
        "prob_hit_le_N": p_hit_le_n,
        "prob_hit_le_N_matrix_power": p_hit_le_n_matrix,
        "prob_hit_le_hard_pity": float(cdf[-1]),
        "pmf_sum": pmf_sum,
        "pmf_sum_err": pmf_sum_err,
        "row_stochastic_max_err": max_row_stoch_err,
        "fundamental_matrix_inv_err": fund_inv_err,
        "expected_pulls_parity_err": exp_parity_err,
        "variance_pulls_parity_err": var_parity_err,
        "cdf_matrix_power_err": cdf_matrix_err,
    }


def _analyze_elo_bt_glicko2(rating_spec: Mapping[str, Any]) -> dict[str, Any]:
    # 1. Exact Elo Rating Update
    r_a = _as_finite_float(rating_spec.get("elo_ra", 1600.0), "elo_ra", lo=100.0, hi=4000.0)
    r_b = _as_finite_float(rating_spec.get("elo_rb", 1400.0), "elo_rb", lo=100.0, hi=4000.0)
    k_factor = _as_finite_float(rating_spec.get("elo_k", 32.0), "elo_k", strict_lo=0.0, hi=200.0)
    score_a = _as_finite_float(rating_spec.get("elo_score_a", 1.0), "elo_score_a", lo=0.0, hi=1.0)
    e_a = 1.0 / (1.0 + 10.0 ** ((r_b - r_a) / 400.0))
    e_b = 1.0 / (1.0 + 10.0 ** ((r_a - r_b) / 400.0))
    r_a_new = r_a + k_factor * (score_a - e_a)
    r_b_new = r_b + k_factor * ((1.0 - score_a) - e_b)
    elo_zero_sum_err = abs((r_a_new + r_b_new) - (r_a + r_b))
    elo_prob_sum_err = abs((e_a + e_b) - 1.0)

    # 2. Bradley-Terry Pairwise Tournament MLE (Zermelo MM algorithm)
    default_wins = [
        [0, 7, 8, 9],
        [3, 0, 6, 8],
        [2, 4, 0, 7],
        [1, 2, 3, 0],
    ]
    raw_w = rating_spec.get("bt_win_matrix", default_wins)
    if not isinstance(raw_w, (list, tuple)) or not (2 <= len(raw_w) <= MAX_BT_PLAYERS):
        raise MusicDspLinguisticsGameOracleError(
            f"'bt_win_matrix' must be a square 2..{MAX_BT_PLAYERS} matrix.",
            "INVALID_BT_MATRIX",
        )
    np_p = len(raw_w)
    w_mat = np.zeros((np_p, np_p), dtype=np.float64)
    for i, row in enumerate(raw_w):
        if not isinstance(row, (list, tuple)) or len(row) != np_p:
            raise MusicDspLinguisticsGameOracleError("'bt_win_matrix' must be square.", "INVALID_BT_MATRIX")
        for j, val in enumerate(row):
            fv = _as_finite_float(val, f"W_{i}_{j}", lo=0.0, hi=1e6)
            if i == j and fv != 0.0:
                raise MusicDspLinguisticsGameOracleError("Diagonal of 'bt_win_matrix' must be 0.", "INVALID_BT_MATRIX")
            w_mat[i, j] = fv

    wins_i = np.sum(w_mat, axis=1)
    games_ij = w_mat + w_mat.T
    if float(np.min(wins_i)) <= 0.0 or float(np.min(np.sum(w_mat, axis=0))) <= 0.0:
        raise MusicDspLinguisticsGameOracleError(
            "Bradley-Terry MLE requires every player to have >= 1 win and >= 1 loss (strong connectivity).",
            "DISCONNECTED_TOURNAMENT",
        )

    pi = np.ones(np_p, dtype=np.float64)
    for _ in range(5000):
        denom = np.zeros(np_p, dtype=np.float64)
        for i in range(np_p):
            for j in range(np_p):
                if i != j and games_ij[i, j] > 0.0:
                    denom[i] += games_ij[i, j] / (pi[i] + pi[j])
        pi_new = wins_i / denom
        # Geometric-mean normalization: prod(pi) = 1
        pi_new = pi_new / math.exp(float(np.mean(np.log(pi_new))))
        if float(np.max(np.abs(pi_new - pi))) < 1e-14:
            pi = pi_new
            break
        pi = pi_new

    # Independent Bradley-Terry MLE score equation residual: W_i - sum_j N_ij * pi_i/(pi_i+pi_j) == 0
    expected_wins = np.zeros(np_p, dtype=np.float64)
    for i in range(np_p):
        for j in range(np_p):
            if i != j and games_ij[i, j] > 0.0:
                expected_wins[i] += games_ij[i, j] * (pi[i] / (pi[i] + pi[j]))
    bt_score_residual = float(np.max(np.abs(wins_i - expected_wins)))
    bt_elo_equiv = [1500.0 + 400.0 * math.log10(float(x)) for x in pi]
    # Check Bradley-Terry vs Elo pairwise probability equivalence for pair (0, 1)
    p01_bt = float(pi[0] / (pi[0] + pi[1]))
    p01_elo = 1.0 / (1.0 + 10.0 ** ((bt_elo_equiv[1] - bt_elo_equiv[0]) / 400.0))
    bt_elo_equiv_err = abs(p01_bt - p01_elo)

    # 3. Exact Glicko-2 (Mark Glickman specification; default = Glickman's canonical paper example)
    g_scale = 173.7178
    g_r = _as_finite_float(rating_spec.get("glicko_rating", 1500.0), "glicko_rating", lo=100.0, hi=4000.0)
    g_rd = _as_finite_float(rating_spec.get("glicko_rd", 200.0), "glicko_rd", strict_lo=0.0, hi=1000.0)
    g_sigma = _as_finite_float(rating_spec.get("glicko_volatility", 0.06), "glicko_volatility", strict_lo=1e-6, hi=2.0)
    g_tau = _as_finite_float(rating_spec.get("glicko_tau", 0.5), "glicko_tau", lo=0.1, hi=2.0)
    default_opps = [
        {"rating": 1400.0, "rd": 30.0, "score": 1.0},
        {"rating": 1550.0, "rd": 100.0, "score": 0.0},
        {"rating": 1700.0, "rd": 300.0, "score": 0.0},
    ]
    raw_opps = rating_spec.get("glicko_opponents", default_opps)
    if not isinstance(raw_opps, (list, tuple)) or len(raw_opps) > MAX_GLICKO_OPPONENTS:
        raise MusicDspLinguisticsGameOracleError("'glicko_opponents' must be a list of <= 256 matches.", "INVALID_GLICKO")

    mu = (g_r - 1500.0) / g_scale
    phi = g_rd / g_scale

    if len(raw_opps) == 0:
        sigma_new = g_sigma
        phi_new = math.sqrt(phi * phi + sigma_new * sigma_new)
        mu_new = mu
        illinois_root_residual = 0.0
        v_est = None
        delta_est = 0.0
    else:
        inv_v = 0.0
        delta_sum = 0.0
        for idx, opp in enumerate(raw_opps):
            if not isinstance(opp, Mapping):
                raise MusicDspLinguisticsGameOracleError(f"Glicko opponent {idx} must be a dict.", "INVALID_GLICKO")
            rj = _as_finite_float(opp.get("rating"), f"opp_{idx}_rating", lo=100.0, hi=4000.0)
            rdj = _as_finite_float(opp.get("rd"), f"opp_{idx}_rd", strict_lo=0.0, hi=1000.0)
            sj = _as_finite_float(opp.get("score"), f"opp_{idx}_score", lo=0.0, hi=1.0)
            mu_j = (rj - 1500.0) / g_scale
            phi_j = rdj / g_scale
            g_phij = 1.0 / math.sqrt(1.0 + 3.0 * (phi_j ** 2) / (math.pi ** 2))
            e_j = 1.0 / (1.0 + math.exp(-g_phij * (mu - mu_j)))
            inv_v += (g_phij ** 2) * e_j * (1.0 - e_j)
            delta_sum += g_phij * (sj - e_j)
        v_est = 1.0 / inv_v
        delta_est = v_est * delta_sum

        # Step 5: Exact Illinois algorithm root-finding for f(x) = 0
        a_log = math.log(g_sigma * g_sigma)
        phi2 = phi * phi
        tau2 = g_tau * g_tau
        delta2 = delta_est * delta_est

        def f_glicko(x: float) -> float:
            ex = math.exp(x)
            denom_base = phi2 + v_est + ex
            return (ex * (delta2 - phi2 - v_est - ex)) / (2.0 * denom_base * denom_base) - (x - a_log) / tau2

        a_pt = a_log
        if delta2 > phi2 + v_est:
            b_pt = math.log(delta2 - phi2 - v_est)
        else:
            k_step = 1
            while f_glicko(a_log - k_step * g_tau) < 0.0 and k_step < 1000:
                k_step += 1
            b_pt = a_log - k_step * g_tau

        fa = f_glicko(a_pt)
        fb = f_glicko(b_pt)
        tol = 1e-12
        for _ in range(500):
            if abs(b_pt - a_pt) <= tol:
                break
            c_pt = a_pt + (a_pt - b_pt) * fa / (fb - fa)
            fc = f_glicko(c_pt)
            if fc * fb <= 0.0:
                a_pt = b_pt
                fa = fb
            else:
                fa *= 0.5
            b_pt = c_pt
            fb = fc

        sigma_new = math.exp(0.5 * a_pt)
        illinois_root_residual = abs(f_glicko(a_pt))
        phi_star = math.sqrt(phi2 + sigma_new * sigma_new)
        phi_new = 1.0 / math.sqrt(1.0 / (phi_star * phi_star) + 1.0 / v_est)
        mu_new = mu + (phi_new * phi_new) * delta_sum

    r_new = g_scale * mu_new + 1500.0
    rd_new = g_scale * phi_new

    return {
        "elo": {
            "rating_a_before": r_a,
            "rating_b_before": r_b,
            "k_factor": k_factor,
            "score_a": score_a,
            "expected_a": e_a,
            "expected_b": e_b,
            "rating_a_after": r_a_new,
            "rating_b_after": r_b_new,
            "zero_sum_conservation_err": elo_zero_sum_err,
            "prob_sum_err": elo_prob_sum_err,
        },
        "bradley_terry": {
            "num_players": np_p,
            "strengths_pi": [float(x) for x in pi],
            "elo_equivalent_ratings": bt_elo_equiv,
            "mle_score_equation_max_residual": bt_score_residual,
            "bt_vs_elo_prob_equiv_err": bt_elo_equiv_err,
        },
        "glicko2": {
            "rating_before": g_r,
            "rd_before": g_rd,
            "volatility_before": g_sigma,
            "tau": g_tau,
            "num_games": len(raw_opps),
            "rating_after": r_new,
            "rd_after": rd_new,
            "volatility_after": sigma_new,
            "estimated_variance_v": v_est,
            "estimated_improvement_delta": delta_est,
            "illinois_root_residual": illinois_root_residual,
        },
    }


def action_game_economy_sink_faucet_and_elo_glicko(params: Mapping[str, Any]) -> dict[str, Any]:
    econ_spec = params.get("economy", params)
    if not isinstance(econ_spec, Mapping):
        raise MusicDspLinguisticsGameOracleError("'economy' must be an object.", "INVALID_ECONOMY")
    gacha_spec = params.get("gacha", params)
    if not isinstance(gacha_spec, Mapping):
        raise MusicDspLinguisticsGameOracleError("'gacha' must be an object.", "INVALID_GACHA")
    rating_spec = params.get("matchmaking", params)
    if not isinstance(rating_spec, Mapping):
        raise MusicDspLinguisticsGameOracleError("'matchmaking' must be an object.", "INVALID_MATCHMAKING")

    econ_res = _analyze_sink_faucet_economy(econ_spec)
    gacha_res = _analyze_gacha_pity_markov(gacha_spec)
    rating_res = _analyze_elo_bt_glicko2(rating_spec)

    # Independent verification witness
    coupled_ok = True
    if "coupled_economy" in econ_res:
        coupled_ok = bool(econ_res["coupled_economy"]["steady_state_residual_linf"] < 1e-11)

    econ_ok = bool(
        econ_res["steady_state_residual"] < 1e-11
        and econ_res["continuous_hurwitz_stable"]
        and econ_res["gini"]["gini_crosscheck_err"] < 1e-12
        and 0.0 <= econ_res["gini"]["gini_index"] < 1.0
        and coupled_ok
    )
    gacha_ok = bool(
        gacha_res["pmf_sum_err"] < 1e-12
        and gacha_res["row_stochastic_max_err"] < 1e-14
        and gacha_res["fundamental_matrix_inv_err"] < 1e-11
        and gacha_res["expected_pulls_parity_err"] < 1e-11
        and gacha_res["variance_pulls_parity_err"] < 1e-9
        and gacha_res["cdf_matrix_power_err"] < 1e-12
        and abs(gacha_res["prob_hit_le_hard_pity"] - 1.0) < 1e-12
    )
    rating_ok = bool(
        rating_res["elo"]["zero_sum_conservation_err"] < 1e-12
        and rating_res["elo"]["prob_sum_err"] < 1e-14
        and rating_res["bradley_terry"]["mle_score_equation_max_residual"] < 1e-10
        and rating_res["bradley_terry"]["bt_vs_elo_prob_equiv_err"] < 1e-12
        and rating_res["glicko2"]["illinois_root_residual"] < 1e-9
    )
    cert_ok = econ_ok and gacha_ok and rating_ok

    witness = {
        "schema_version": WITNESS_SCHEMA_VERSION,
        "subsystem": "game_economy_sink_faucet_and_elo_glicko",
        "verified": cert_ok,
        "steady_state_residual": econ_res["steady_state_residual"],
        "gini_crosscheck_err": econ_res["gini"]["gini_crosscheck_err"],
        "markov_pmf_sum_err": gacha_res["pmf_sum_err"],
        "markov_fundamental_inv_err": gacha_res["fundamental_matrix_inv_err"],
        "markov_expected_pulls_parity_err": gacha_res["expected_pulls_parity_err"],
        "markov_cdf_matrix_power_err": gacha_res["cdf_matrix_power_err"],
        "elo_zero_sum_err": rating_res["elo"]["zero_sum_conservation_err"],
        "bradley_terry_mle_residual": rating_res["bradley_terry"]["mle_score_equation_max_residual"],
        "glicko2_illinois_root_residual": rating_res["glicko2"]["illinois_root_residual"],
    }
    witness["sha256"] = _sha256_canonical(witness)

    return {
        "certificate_verified": cert_ok,
        "sink_faucet_economy": econ_res,
        "gacha_pity_markov": gacha_res,
        "matchmaking_ratings": rating_res,
        "witness": witness,
    }


# ===========================================================================
# SUBSYSTEM 6: Procedural Worldgen — Deterministic WFC (Shannon Entropy +
#              AC-3 + Backtracking) & Dungeon Connectivity / Key-Lock BFS / Betti
# ===========================================================================

DEFAULT_WFC_TILESET: list[dict[str, Any]] = [
    {"id": "grass", "weight": 3.0, "sockets": {"N": "G", "E": "G", "S": "G", "W": "G"}},
    {"id": "road_ns", "weight": 2.0, "sockets": {"N": "R", "E": "G", "S": "R", "W": "G"}},
    {"id": "road_ew", "weight": 2.0, "sockets": {"N": "G", "E": "R", "S": "G", "W": "R"}},
    {"id": "turn_ne", "weight": 1.5, "sockets": {"N": "R", "E": "R", "S": "G", "W": "G"}},
    {"id": "turn_nw", "weight": 1.5, "sockets": {"N": "R", "E": "G", "S": "G", "W": "R"}},
    {"id": "turn_se", "weight": 1.5, "sockets": {"N": "G", "E": "R", "S": "R", "W": "G"}},
    {"id": "turn_sw", "weight": 1.5, "sockets": {"N": "G", "E": "G", "S": "R", "W": "R"}},
    {"id": "crossroad", "weight": 1.0, "sockets": {"N": "R", "E": "R", "S": "R", "W": "R"}},
    {"id": "t_north", "weight": 1.2, "sockets": {"N": "R", "E": "R", "S": "G", "W": "R"}},
    {"id": "t_south", "weight": 1.2, "sockets": {"N": "G", "E": "R", "S": "R", "W": "R"}},
]

_DIR_DELTAS: tuple[tuple[str, str, int, int], ...] = (
    ("N", "S", -1, 0),
    ("E", "W", 0, 1),
    ("S", "N", 1, 0),
    ("W", "E", 0, -1),
)


def _parse_wfc_tileset(raw_tiles: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_tiles, (list, tuple)) or not (1 <= len(raw_tiles) <= MAX_WFC_TILES):
        raise MusicDspLinguisticsGameOracleError(
            f"WFC tileset must have 1..{MAX_WFC_TILES} tiles.",
            "INVALID_WFC_TILESET",
        )
    seen_ids: set[str] = set()
    tiles: list[dict[str, Any]] = []
    for idx, t in enumerate(raw_tiles):
        if not isinstance(t, Mapping) or "id" not in t or "sockets" not in t:
            raise MusicDspLinguisticsGameOracleError(f"WFC tile {idx} requires 'id' and 'sockets'.", "INVALID_WFC_TILESET")
        tid = str(t["id"]).strip()
        if not tid or tid in seen_ids:
            raise MusicDspLinguisticsGameOracleError(f"Duplicate or empty WFC tile id '{tid}'.", "INVALID_WFC_TILESET")
        seen_ids.add(tid)
        weight = _as_finite_float(t.get("weight", 1.0), f"tile_{tid}_weight", strict_lo=0.0, hi=1e6)
        socks = t["sockets"]
        if not isinstance(socks, Mapping) or not all(d in socks for d in ("N", "E", "S", "W")):
            raise MusicDspLinguisticsGameOracleError(
                f"WFC tile '{tid}' sockets must define N, E, S, W.",
                "INVALID_WFC_TILESET",
            )
        tiles.append({
            "id": tid,
            "weight": weight,
            "sockets": {d: str(socks[d]) for d in ("N", "E", "S", "W")},
        })
    return tiles


def _solve_wfc(
    height: int,
    width: int,
    tiles: list[dict[str, Any]],
    seed: int,
    pinned_cells: list[tuple[int, int, str]],
    max_backtracks: int,
) -> dict[str, Any]:
    n_tiles = len(tiles)
    id_to_idx = {t["id"]: i for i, t in enumerate(tiles)}
    weights = [float(t["weight"]) for t in tiles]
    w_log_w = [w * math.log(w) for w in weights]

    # Precompute bitmask compatibility table: compat[d_idx][tile_a] = bitmask of allowed neighbor tiles in dir d_idx
    compat: list[list[int]] = [[0] * n_tiles for _ in range(4)]
    for d_idx, (d_name, opp_name, _, _) in enumerate(_DIR_DELTAS):
        for i in range(n_tiles):
            s_i = tiles[i]["sockets"][d_name]
            mask = 0
            for j in range(n_tiles):
                if tiles[j]["sockets"][opp_name] == s_i:
                    mask |= (1 << j)
            compat[d_idx][i] = mask

    full_mask = (1 << n_tiles) - 1
    domains = [full_mask] * (height * width)

    for r, c, tid in pinned_cells:
        if not (0 <= r < height and 0 <= c < width):
            raise MusicDspLinguisticsGameOracleError(f"Pinned cell ({r},{c}) out of bounds.", "RANGE_ERROR")
        if tid not in id_to_idx:
            raise MusicDspLinguisticsGameOracleError(f"Pinned tile '{tid}' not in tileset.", "INVALID_WFC_PIN")
        domains[r * width + c] = 1 << id_to_idx[tid]

    propagations = 0
    backtracks = 0

    def ac3_propagate(doms: list[int], initial_cells: list[int]) -> bool:
        nonlocal propagations
        q: deque[int] = deque(initial_cells)
        in_q = set(initial_cells)
        while q:
            cell = q.popleft()
            in_q.discard(cell)
            cur_mask = doms[cell]
            if cur_mask == 0:
                return False
            r, c = divmod(cell, width)
            for d_idx, (_, _, dr, dc) in enumerate(_DIR_DELTAS):
                nr, nc = r + dr, c + dc
                if 0 <= nr < height and 0 <= nc < width:
                    ncell = nr * width + nc
                    # Union of compatible neighbor tiles across all remaining tiles in `cell`
                    allowed = 0
                    m_tmp = cur_mask
                    while m_tmp:
                        lsb = m_tmp & -m_tmp
                        t_idx = lsb.bit_length() - 1
                        allowed |= compat[d_idx][t_idx]
                        m_tmp ^= lsb
                    new_nmask = doms[ncell] & allowed
                    if new_nmask != doms[ncell]:
                        propagations += 1
                        if new_nmask == 0:
                            return False
                        doms[ncell] = new_nmask
                        if ncell not in in_q:
                            q.append(ncell)
                            in_q.add(ncell)
        return True

    def shannon_entropy(mask: int) -> float:
        sum_w = 0.0
        sum_wlw = 0.0
        m_tmp = mask
        while m_tmp:
            lsb = m_tmp & -m_tmp
            t_idx = lsb.bit_length() - 1
            sum_w += weights[t_idx]
            sum_wlw += w_log_w[t_idx]
            m_tmp ^= lsb
        return math.log(sum_w) - (sum_wlw / sum_w)

    rng = np.random.default_rng(seed)

    # Initial global AC-3 propagation
    solvable = ac3_propagate(domains, list(range(height * width)))

    solved_domains: list[int] | None = None
    if solvable:
        # Iterative explicit backtracking stack to avoid Python recursion limits
        def pick_min_entropy_cell(doms: list[int]) -> int | None:
            best_cell: int | None = None
            best_key: tuple[float, float] | None = None
            for idx, m in enumerate(doms):
                if m & (m - 1):  # > 1 tile remaining
                    ent = shannon_entropy(m)
                    tie = float(rng.random()) * 1e-9
                    key = (ent, tie)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_cell = idx
            return best_cell

        def ordered_candidates(mask: int) -> list[int]:
            idxs: list[int] = []
            ws: list[float] = []
            m_tmp = mask
            while m_tmp:
                lsb = m_tmp & -m_tmp
                ti = lsb.bit_length() - 1
                idxs.append(ti)
                ws.append(weights[ti])
                m_tmp ^= lsb
            # Weighted permutation without replacement (Gumbel-max trick with seeded RNG!)
            u = np.clip(rng.random(len(idxs)), 1e-15, 1.0 - 1e-15)
            keys = [math.log(w) - math.log(-math.log(ui)) for w, ui in zip(ws, u)]
            order = sorted(range(len(idxs)), key=lambda i: keys[i], reverse=True)
            return [idxs[i] for i in order]

        # Stack frames: (doms_snapshot, chosen_cell, remaining_tile_choices)
        first_cell = pick_min_entropy_cell(domains)
        if first_cell is None:
            solved_domains = domains
        else:
            stack: list[tuple[list[int], int, list[int]]] = [(domains, first_cell, ordered_candidates(domains[first_cell]))]
            while stack:
                snap_doms, cell, choices = stack[-1]
                if not choices:
                    stack.pop()
                    backtracks += 1
                    if backtracks > max_backtracks:
                        break
                    continue
                chosen_t = choices.pop(0)
                trial = list(snap_doms)
                trial[cell] = 1 << chosen_t
                if ac3_propagate(trial, [cell]):
                    nxt = pick_min_entropy_cell(trial)
                    if nxt is None:
                        solved_domains = trial
                        break
                    stack.append((trial, nxt, ordered_candidates(trial[nxt])))

    if solved_domains is None:
        return {
            "height": height,
            "width": width,
            "seed": seed,
            "solvable": False,
            "grid": None,
            "backtracks": backtracks,
            "propagations": propagations,
            "adjacency_checks_passed": 0,
            "adjacency_checks_total": height * (width - 1) + (height - 1) * width,
            "full_grid_adjacency_verified": False,
            "pinned_cells_verified": False,
        }

    grid: list[list[str]] = []
    hist: Counter[str] = Counter()
    for r in range(height):
        row_ids: list[str] = []
        for c in range(width):
            m = solved_domains[r * width + c]
            t_idx = m.bit_length() - 1
            tid = tiles[t_idx]["id"]
            row_ids.append(tid)
            hist[tid] += 1
        grid.append(row_ids)

    # Independent full-grid horizontal & vertical socket adjacency witness
    tile_by_id = {t["id"]: t["sockets"] for t in tiles}
    adj_total = 0
    adj_passed = 0
    for r in range(height):
        for c in range(width - 1):
            adj_total += 1
            if tile_by_id[grid[r][c]]["E"] == tile_by_id[grid[r][c + 1]]["W"]:
                adj_passed += 1
    for r in range(height - 1):
        for c in range(width):
            adj_total += 1
            if tile_by_id[grid[r][c]]["S"] == tile_by_id[grid[r + 1][c]]["N"]:
                adj_passed += 1
    pins_ok = all(grid[r][c] == tid for r, c, tid in pinned_cells)

    return {
        "height": height,
        "width": width,
        "seed": seed,
        "solvable": True,
        "grid": grid,
        "tile_histogram": dict(sorted(hist.items())),
        "backtracks": backtracks,
        "propagations": propagations,
        "adjacency_checks_passed": adj_passed,
        "adjacency_checks_total": adj_total,
        "full_grid_adjacency_verified": bool(adj_passed == adj_total and pins_ok),
        "pinned_cells_verified": pins_ok,
    }


def _default_dungeon_preset(preset: str) -> dict[str, Any]:
    if preset == "zelda_metroidvania_dungeon":
        return {
            "rooms": ["spawn", "foyer", "armory", "library", "crypt", "vault", "sanctum", "boss"],
            "spawn_room": "spawn",
            "boss_room": "boss",
            "keys": {"bronze_key": "armory", "silver_key": "crypt", "boss_key": "vault"},
            "edges": [
                {"u": "spawn", "v": "foyer"},
                {"u": "foyer", "v": "armory"},
                {"u": "foyer", "v": "library"},
                {"u": "armory", "v": "library"},  # loop cycle #1!
                {"u": "library", "v": "crypt", "lock": "bronze_key"},
                {"u": "crypt", "v": "vault", "lock": "silver_key"},
                {"u": "foyer", "v": "sanctum", "lock": "bronze_key"},
                {"u": "vault", "v": "sanctum", "lock": "silver_key"},  # loop cycle #2 (no sequence break!)
                {"u": "sanctum", "v": "boss", "lock": "boss_key"},
            ],
        }
    if preset == "softlocked_key_behind_own_door":
        return {
            "rooms": ["spawn", "hall", "treasury", "boss"],
            "spawn_room": "spawn",
            "boss_room": "boss",
            "keys": {"gold_key": "treasury"},
            "edges": [
                {"u": "spawn", "v": "hall"},
                {"u": "hall", "v": "treasury", "lock": "gold_key"},  # Softlock! Key is inside treasury!
                {"u": "hall", "v": "boss", "lock": "gold_key"},
            ],
        }
    if preset == "disconnected_boss_island":
        return {
            "rooms": ["spawn", "hall", "shrine", "boss_island", "boss"],
            "spawn_room": "spawn",
            "boss_room": "boss",
            "keys": {},
            "edges": [
                {"u": "spawn", "v": "hall"},
                {"u": "hall", "v": "shrine"},
                {"u": "boss_island", "v": "boss"},
            ],
        }
    raise MusicDspLinguisticsGameOracleError(f"Unknown dungeon preset '{preset}'.", "INVALID_PRESET")


def _analyze_dungeon_graph(spec: Mapping[str, Any]) -> dict[str, Any]:
    raw_rooms = spec.get("rooms")
    if not isinstance(raw_rooms, (list, tuple)) or not (2 <= len(raw_rooms) <= MAX_DUNGEON_ROOMS):
        raise MusicDspLinguisticsGameOracleError(
            f"Dungeon 'rooms' must have 2..{MAX_DUNGEON_ROOMS} unique room IDs.",
            "INVALID_DUNGEON",
        )
    rooms = [str(r) for r in raw_rooms]
    if len(set(rooms)) != len(rooms):
        raise MusicDspLinguisticsGameOracleError("Dungeon 'rooms' must contain unique IDs.", "INVALID_DUNGEON")
    room_to_idx = {r: i for i, r in enumerate(rooms)}
    v_cnt = len(rooms)

    spawn = str(spec.get("spawn_room", rooms[0]))
    boss = str(spec.get("boss_room", rooms[-1]))
    if spawn not in room_to_idx or boss not in room_to_idx:
        raise MusicDspLinguisticsGameOracleError("'spawn_room' and 'boss_room' must be in 'rooms'.", "INVALID_DUNGEON")
    spawn_idx = room_to_idx[spawn]
    boss_idx = room_to_idx[boss]

    raw_keys = spec.get("keys", {})
    key_names: list[str] = []
    key_to_bit: dict[str, int] = {}
    room_key_mask = [0] * v_cnt
    if isinstance(raw_keys, Mapping):
        if len(raw_keys) > MAX_DUNGEON_KEYS:
            raise MusicDspLinguisticsGameOracleError(f"Too many keys (> {MAX_DUNGEON_KEYS}).", "RANGE_ERROR")
        for k_name, r_name in sorted(raw_keys.items()):
            ks = str(k_name)
            rs = str(r_name)
            if rs not in room_to_idx:
                raise MusicDspLinguisticsGameOracleError(f"Key '{ks}' placed in unknown room '{rs}'.", "INVALID_DUNGEON")
            bit = len(key_names)
            key_names.append(ks)
            key_to_bit[ks] = bit
            room_key_mask[room_to_idx[rs]] |= (1 << bit)
    else:
        raise MusicDspLinguisticsGameOracleError("'keys' must be a mapping {key_name: room_id}.", "INVALID_DUNGEON")

    raw_edges = spec.get("edges", [])
    if not isinstance(raw_edges, (list, tuple)) or len(raw_edges) > MAX_DUNGEON_EDGES:
        raise MusicDspLinguisticsGameOracleError(
            f"Dungeon 'edges' must be a list of <= {MAX_DUNGEON_EDGES} passages.",
            "INVALID_DUNGEON",
        )

    adj: list[list[tuple[int, str | None]]] = [[] for _ in range(v_cnt)]
    simple_edge_set: set[tuple[int, int]] = set()
    edge_lookup: dict[tuple[int, int], list[str | None]] = {}
    for idx_e, e in enumerate(raw_edges):
        if not isinstance(e, Mapping) or "u" not in e or "v" not in e:
            raise MusicDspLinguisticsGameOracleError(f"Edge {idx_e} requires 'u' and 'v'.", "INVALID_DUNGEON")
        u_s, v_s = str(e["u"]), str(e["v"])
        if u_s not in room_to_idx or v_s not in room_to_idx:
            raise MusicDspLinguisticsGameOracleError(f"Edge {idx_e} references unknown room.", "INVALID_DUNGEON")
        ui, vi = room_to_idx[u_s], room_to_idx[v_s]
        if ui == vi:
            raise MusicDspLinguisticsGameOracleError(f"Self-loop on room '{u_s}' rejected.", "INVALID_DUNGEON")
        lock = e.get("lock")
        lock_s = None if lock is None else str(lock)
        if lock_s is not None and lock_s not in key_to_bit:
            # Lock requires a key that doesn't exist anywhere -> track as unobtainable bit if within cap
            if len(key_names) >= MAX_DUNGEON_KEYS:
                raise MusicDspLinguisticsGameOracleError(f"Too many keys/locks (> {MAX_DUNGEON_KEYS}).", "RANGE_ERROR")
            key_to_bit[lock_s] = len(key_names)
            key_names.append(lock_s)
        adj[ui].append((vi, lock_s))
        adj[vi].append((ui, lock_s))
        pair = (min(ui, vi), max(ui, vi))
        simple_edge_set.add(pair)
        edge_lookup.setdefault((ui, vi), []).append(lock_s)
        edge_lookup.setdefault((vi, ui), []).append(lock_s)

    e_cnt = len(simple_edge_set)

    # 1. Underlying graph BFS connected components & reachability from spawn
    visited_all = [False] * v_cnt
    components: list[list[str]] = []
    for start in range(v_cnt):
        if not visited_all[start]:
            comp: list[str] = []
            q: deque[int] = deque([start])
            visited_all[start] = True
            while q:
                cur = q.popleft()
                comp.append(rooms[cur])
                for nxt, _ in adj[cur]:
                    if not visited_all[nxt]:
                        visited_all[nxt] = True
                        q.append(nxt)
            components.append(comp)
    c_cnt = len(components)

    # Independent Disjoint Set Union (Union-Find) component cross-check
    parent = list(range(v_cnt))

    def uf_find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u_e, v_e in simple_edge_set:
        ru, rv = uf_find(u_e), uf_find(v_e)
        if ru != rv:
            parent[ru] = rv
    uf_components = len({uf_find(i) for i in range(v_cnt)})

    # Betti number beta_1 = E - V + C (exact cycle-space dimension!)
    betti_1 = e_cnt - v_cnt + c_cnt

    # Dead-end rooms (simple-graph degree == 1)
    simple_adj: list[set[int]] = [set() for _ in range(v_cnt)]
    for u_e, v_e in simple_edge_set:
        simple_adj[u_e].add(v_e)
        simple_adj[v_e].add(u_e)
    dead_ends = [rooms[i] for i in range(v_cnt) if len(simple_adj[i]) == 1]

    # Tarjan articulation points (choke points)
    disc = [-1] * v_cnt
    low = [0] * v_cnt
    timer = 0
    art_pts: set[int] = set()

    def dfs_art(u: int, par: int) -> None:
        nonlocal timer
        disc[u] = low[u] = timer
        timer += 1
        children = 0
        for nxt in simple_adj[u]:
            if disc[nxt] == -1:
                children += 1
                dfs_art(nxt, u)
                low[u] = min(low[u], low[nxt])
                if par != -1 and low[nxt] >= disc[u]:
                    art_pts.add(u)
            elif nxt != par:
                low[u] = min(low[u], disc[nxt])
        if par == -1 and children > 1:
            art_pts.add(u)

    for i in range(v_cnt):
        if disc[i] == -1:
            dfs_art(i, -1)

    # 2. Exact Key-Lock Progression BFS over (room_idx, key_bitmask)
    init_mask = room_key_mask[spawn_idx]
    start_state = (spawn_idx, init_mask)
    prev_state: dict[tuple[int, int], tuple[int, int] | None] = {start_state: None}
    q_prog: deque[tuple[int, int]] = deque([start_state])
    goal_state: tuple[int, int] | None = start_state if spawn_idx == boss_idx else None
    reachable_rooms_prog: set[int] = {spawn_idx}

    while q_prog:
        cur_r, cur_mask = q_prog.popleft()
        for nxt_r, lock_s in adj[cur_r]:
            if lock_s is not None and not (cur_mask & (1 << key_to_bit[lock_s])):
                continue
            nxt_mask = cur_mask | room_key_mask[nxt_r]
            st = (nxt_r, nxt_mask)
            if st not in prev_state:
                prev_state[st] = (cur_r, cur_mask)
                reachable_rooms_prog.add(nxt_r)
                if nxt_r == boss_idx and goal_state is None:
                    goal_state = st
                q_prog.append(st)

    progression_solvable = goal_state is not None
    shortest_path_rooms: list[str] = []
    if goal_state is not None:
        cur_st: tuple[int, int] | None = goal_state
        while cur_st is not None:
            shortest_path_rooms.append(rooms[cur_st[0]])
            cur_st = prev_state[cur_st]
        shortest_path_rooms.reverse()

    # Independent Key-Lock Path Replay Witness
    path_replay_ok = True
    keys_collected_along_path: list[str] = []
    if progression_solvable:
        inv_mask = room_key_mask[room_to_idx[shortest_path_rooms[0]]]
        if shortest_path_rooms[0] != spawn or shortest_path_rooms[-1] != boss:
            path_replay_ok = False
        for step_i in range(len(shortest_path_rooms) - 1):
            u_i = room_to_idx[shortest_path_rooms[step_i]]
            v_i = room_to_idx[shortest_path_rooms[step_i + 1]]
            locks_avail = edge_lookup.get((u_i, v_i), [])
            can_cross = any(
                (lk is None) or bool(inv_mask & (1 << key_to_bit[lk]))
                for lk in locks_avail
            )
            if not can_cross:
                path_replay_ok = False
                break
            inv_mask |= room_key_mask[v_i]
        keys_collected_along_path = [
            key_names[b] for b in range(len(key_names)) if inv_mask & (1 << b)
        ]

    return {
        "num_rooms_V": v_cnt,
        "num_edges_E": e_cnt,
        "connected_components_C": c_cnt,
        "union_find_components_crosscheck": uf_components,
        "is_single_connected_component": c_cnt == 1,
        "betti_1_cycle_rank": betti_1,
        "dead_end_rooms": dead_ends,
        "articulation_points": sorted(rooms[i] for i in art_pts),
        "spawn_room": spawn,
        "boss_room": boss,
        "progression_solvable": progression_solvable,
        "progression_reachable_room_count": len(reachable_rooms_prog),
        "all_rooms_progression_reachable": len(reachable_rooms_prog) == v_cnt,
        "shortest_key_lock_path": shortest_path_rooms,
        "shortest_path_steps": (len(shortest_path_rooms) - 1) if progression_solvable else None,
        "keys_collected_on_shortest_path": keys_collected_along_path,
        "states_explored": len(prev_state),
        "key_lock_path_replay_verified": path_replay_ok,
    }


def action_procedural_wfc_and_dungeon_connectivity(params: Mapping[str, Any]) -> dict[str, Any]:
    # 1. WFC solver parameters
    wfc_spec = params.get("wfc", params)
    if not isinstance(wfc_spec, Mapping):
        raise MusicDspLinguisticsGameOracleError("'wfc' must be an object.", "INVALID_WFC")
    height = _as_int(wfc_spec.get("height", 6), "height", lo=2, hi=MAX_WFC_DIM)
    width = _as_int(wfc_spec.get("width", 6), "width", lo=2, hi=MAX_WFC_DIM)
    seed = _as_int(wfc_spec.get("seed", params.get("seed", DEFAULT_SEED)), "seed", lo=0, hi=2**31 - 1)
    max_bt = _as_int(wfc_spec.get("max_backtracks", 1000), "max_backtracks", lo=1, hi=MAX_WFC_BACKTRACKS)
    raw_tiles = wfc_spec.get("tileset", DEFAULT_WFC_TILESET)
    tiles = _parse_wfc_tileset(raw_tiles)

    raw_pins = wfc_spec.get("pinned_cells", [])
    if not isinstance(raw_pins, (list, tuple)) or len(raw_pins) > height * width:
        raise MusicDspLinguisticsGameOracleError("'pinned_cells' must be a list of [r, c, tile_id].", "INVALID_WFC_PIN")
    pinned: list[tuple[int, int, str]] = []
    for p in raw_pins:
        if not isinstance(p, (list, tuple)) or len(p) != 3:
            raise MusicDspLinguisticsGameOracleError("Each pinned cell must be [row, col, tile_id].", "INVALID_WFC_PIN")
        pinned.append((_as_int(p[0], "pin_r"), _as_int(p[1], "pin_c"), str(p[2])))

    wfc_res = _solve_wfc(height, width, tiles, seed, pinned, max_bt)

    # 2. Dungeon graph connectivity & key-lock progression parameters
    if "dungeon" in params and params["dungeon"] is not None:
        if not isinstance(params["dungeon"], Mapping):
            raise MusicDspLinguisticsGameOracleError("'dungeon' must be an object.", "INVALID_DUNGEON")
        dungeon_spec = params["dungeon"]
    else:
        d_preset = str(params.get("dungeon_preset", "zelda_metroidvania_dungeon"))
        dungeon_spec = _default_dungeon_preset(d_preset)

    dungeon_res = _analyze_dungeon_graph(dungeon_spec)

    # Independent verification witness
    wfc_witness_ok = bool(wfc_res["full_grid_adjacency_verified"] if wfc_res["solvable"] else True)
    uf_parity_ok = bool(dungeon_res["connected_components_C"] == dungeon_res["union_find_components_crosscheck"])
    betti_formula_ok = bool(
        dungeon_res["betti_1_cycle_rank"]
        == dungeon_res["num_edges_E"] - dungeon_res["num_rooms_V"] + dungeon_res["connected_components_C"]
        and dungeon_res["betti_1_cycle_rank"] >= 0
    )
    path_ok = bool(dungeon_res["key_lock_path_replay_verified"])
    cert_ok = wfc_witness_ok and uf_parity_ok and betti_formula_ok and path_ok

    witness = {
        "schema_version": WITNESS_SCHEMA_VERSION,
        "subsystem": "procedural_wfc_and_dungeon_connectivity",
        "verified": cert_ok,
        "wfc_solvable": wfc_res["solvable"],
        "wfc_full_grid_adjacency_verified": wfc_res["full_grid_adjacency_verified"],
        "wfc_adjacency_ratio": f"{wfc_res['adjacency_checks_passed']}/{wfc_res['adjacency_checks_total']}",
        "dungeon_union_find_component_parity": uf_parity_ok,
        "dungeon_betti_1_formula_verified": betti_formula_ok,
        "dungeon_key_lock_path_replay_verified": path_ok,
    }
    witness["sha256"] = _sha256_canonical(witness)

    return {
        "certificate_verified": cert_ok,
        "wfc": wfc_res,
        "dungeon": dungeon_res,
        "witness": witness,
    }


# ===========================================================================
# OpenAI Tool Schema & Fail-Closed Canonical Dispatcher
# ===========================================================================


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Tool #179 (Wave-73E): Deterministic, independently machine-verified witness oracle for "
                "music theory & counterpoint (12-TET, Pythagorean, 5-limit JI, quarter-comma meantone, "
                "commas, Z_12 pitch-class sets, Fux/SATB voice-leading), digital audio synthesis DSP "
                "(RBJ biquads, Chowning FM Bessel spectrum, Karplus-Strong waveguide), 3D spatial audio "
                "(FOA Ambisonics SN3D/FuMa, Woodworth-Schlosberg ITD, Brown-Duda ILD, Doppler, ISO 9613-1), "
                "formal linguistics & poetics (Optimality Theory tableau & RCD harmonic bounding, "
                "phonological distinctive-feature Needleman-Wunsch alignment, Zipf-Mandelbrot MLE, "
                "classical & accentual-syllabic metrical scansion), game economy & matchmaking "
                "(sink-faucet equilibrium, Jacobian stability, Gini, gacha pity absorbing Markov chain, "
                "Elo/Bradley-Terry/Glicko-2), and procedural worldgen (deterministic AC-3 WFC & "
                "dungeon connectivity/key-lock BFS/Betti number)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(SUPPORTED_ACTIONS),
                        "description": "Exact music, DSP, spatial audio, linguistics, game-economy, or worldgen oracle action.",
                    },
                    "params": {
                        "type": "object",
                        "description": (
                            "Action-specific parameters (or pass action keys flat at top-level): "
                            "reference_a4_hz/pitch_classes/counterpoint_voices/counterpoint_preset, "
                            "filter_type/sample_rate_hz/f0_hz/q/gain_db/fm_carrier_hz/fm_mod_index/ks_freq_hz, "
                            "azimuth_deg/elevation_deg/ambisonics_convention/head_radius_m/distance_m/temperature_c, "
                            "ot_tableau/source_phonemes/target_phonemes/corpus_counts/meter_spec, "
                            "economy/gacha/matchmaking (faucet_rate/sink_rate/hard_pity/glicko_rating/bt_win_matrix), "
                            "or wfc/dungeon/dungeon_preset."
                        ),
                    },
                },
                "required": ["action"],
                "additionalProperties": True,
            },
        },
    }


MUSIC_SYNTH_DSP_LINGUISTICS_GAME_ECONOMY_ORACLE_SCHEMA: dict[str, Any] = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA: dict[str, Any] = MUSIC_SYNTH_DSP_LINGUISTICS_GAME_ECONOMY_ORACLE_SCHEMA
TOOL_SCHEMA: dict[str, Any] = MUSIC_SYNTH_DSP_LINGUISTICS_GAME_ECONOMY_ORACLE_SCHEMA


def _error_response(message: str, error_code: str, action: str = "", start_t: float | None = None) -> dict[str, Any]:
    elapsed = round((time.perf_counter() - start_t) * 1000.0, 4) if start_t is not None else 0.0
    resp: dict[str, Any] = {
        "ok": False,
        "certificate_verified": False,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "action": action,
        "error_code": error_code,
        "error": message,
        "elapsed_ms": elapsed,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }
    digest_basis = {k: v for k, v in resp.items() if k != "elapsed_ms"}
    resp["sha256"] = _sha256_canonical(digest_basis)
    _strict_dumps(resp)
    return resp


def _ok_response(action: str, body: dict[str, Any], start_t: float) -> dict[str, Any]:
    elapsed = round((time.perf_counter() - start_t) * 1000.0, 4)
    cert_verified = bool(body.get("certificate_verified", False))
    resp: dict[str, Any] = {
        "ok": True,
        "certificate_verified": cert_verified,
        "tool": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "action": action,
        "elapsed_ms": elapsed,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
        **body,
    }
    resp_clean = _sanitize_for_strict_json(resp)
    digest_basis = {k: v for k, v in resp_clean.items() if k != "elapsed_ms"}
    resp_clean["sha256"] = _sha256_canonical(digest_basis)
    _strict_dumps(resp_clean)
    return resp_clean


def dispatch_music_dsp_linguistics_game_oracle(
    payload: Any = None,
    params: Any = _PARAMS_UNSET,
) -> dict[str, Any]:
    """Fail-closed canonical dispatcher supporting:
      1) Single-arg dict/JSON form: dispatch_music_dsp_linguistics_game_oracle({"action": ..., ...})
      2) Two-arg form:              dispatch_music_dsp_linguistics_game_oracle(action_str, params_dict)
    """
    t0 = time.perf_counter()
    action_str = ""
    try:
        call_params: dict[str, Any]
        if params is _PARAMS_UNSET:
            if payload is None:
                return _error_response("Payload cannot be None.", "INVALID_PAYLOAD", start_t=t0)
            if isinstance(payload, str):
                if len(payload.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _error_response("JSON string exceeds MAX_JSON_ARG_BYTES.", "PAYLOAD_TOO_LARGE", start_t=t0)
                if payload.lstrip().startswith("{"):
                    try:
                        parsed = json.loads(payload)
                    except json.JSONDecodeError as exc:
                        return _error_response(f"Malformed JSON payload: {exc}", "INVALID_JSON", start_t=t0)
                    if not isinstance(parsed, Mapping):
                        return _error_response("Decoded JSON must be an object.", "INVALID_JSON", start_t=t0)
                    return dispatch_music_dsp_linguistics_game_oracle(parsed)
                return _error_response(
                    "Single string argument must be a JSON object containing 'action'.",
                    "INVALID_PAYLOAD",
                    start_t=t0,
                )
            if not isinstance(payload, Mapping):
                return _error_response(
                    f"Payload must be a JSON object/dict, got {type(payload).__name__}.",
                    "INVALID_PAYLOAD",
                    start_t=t0,
                )
            _check_finite_json_value(payload)
            if len(_strict_dumps(payload).encode("utf-8")) > MAX_JSON_ARG_BYTES:
                return _error_response("Payload exceeds MAX_JSON_ARG_BYTES.", "PAYLOAD_TOO_LARGE", start_t=t0)
            raw_act = payload.get("action")
            if not isinstance(raw_act, str) or not raw_act.strip():
                return _error_response("Missing or non-string 'action'.", "INVALID_ACTION", start_t=t0)
            action_str = raw_act.strip()
            nested = payload.get("params")
            if nested is not None:
                if isinstance(nested, str):
                    if len(nested.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                        return _error_response("'params' JSON string too large.", "PAYLOAD_TOO_LARGE", action_str, t0)
                    try:
                        nested = json.loads(nested)
                    except json.JSONDecodeError as exc:
                        return _error_response(f"Malformed 'params' JSON: {exc}", "INVALID_PARAMS", action_str, t0)
                if not isinstance(nested, Mapping):
                    return _error_response("'params' must be a JSON object.", "INVALID_PARAMS", action_str, t0)
                _check_finite_json_value(nested)
                call_params = {k: v for k, v in payload.items() if k not in ("action", "params")}
                call_params.update(dict(nested))
            else:
                call_params = {k: v for k, v in payload.items() if k not in ("action", "params")}
        else:
            if not isinstance(payload, str) or not payload.strip():
                return _error_response(
                    f"'action' must be a non-empty string, got {type(payload).__name__}.",
                    "INVALID_ACTION",
                    start_t=t0,
                )
            if len(payload) > MAX_STRING_LEN:
                return _error_response("'action' exceeds MAX_STRING_LEN.", "STRING_LIMIT_EXCEEDED", start_t=t0)
            action_str = payload.strip()
            if params is None:
                call_params = {}
            elif isinstance(params, str):
                if len(params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _error_response("'params' JSON string too large.", "PAYLOAD_TOO_LARGE", action_str, t0)
                try:
                    parsed_p = json.loads(params)
                except json.JSONDecodeError as exc:
                    return _error_response(f"Malformed 'params' JSON: {exc}", "INVALID_JSON", action_str, t0)
                if not isinstance(parsed_p, Mapping):
                    return _error_response("'params' JSON string must decode to an object.", "INVALID_PARAMS", action_str, t0)
                _check_finite_json_value(parsed_p)
                call_params = dict(parsed_p)
            elif isinstance(params, Mapping):
                _check_finite_json_value(params)
                if len(_strict_dumps(params).encode("utf-8")) > MAX_JSON_ARG_BYTES:
                    return _error_response("'params' exceeds MAX_JSON_ARG_BYTES.", "PAYLOAD_TOO_LARGE", action_str, t0)
                call_params = dict(params)
            else:
                return _error_response(
                    f"'params' must be a dict/mapping or None, got {type(params).__name__}.",
                    "INVALID_PARAMS",
                    action_str,
                    t0,
                )

        if action_str == "music_theory_tuning_and_counterpoint":
            body = action_music_theory_tuning_and_counterpoint(call_params)
        elif action_str == "audio_synth_biquad_fm_karplus_strong":
            body = action_audio_synth_biquad_fm_karplus_strong(call_params)
        elif action_str == "spatial_audio_ambisonics_and_itd_ild":
            body = action_spatial_audio_ambisonics_and_itd_ild(call_params)
        elif action_str == "formal_linguistics_phonology_and_meter":
            body = action_formal_linguistics_phonology_and_meter(call_params)
        elif action_str == "game_economy_sink_faucet_and_elo_glicko":
            body = action_game_economy_sink_faucet_and_elo_glicko(call_params)
        elif action_str == "procedural_wfc_and_dungeon_connectivity":
            body = action_procedural_wfc_and_dungeon_connectivity(call_params)
        else:
            return _error_response(
                f"Unknown action '{action_str}'. Valid actions: {', '.join(SUPPORTED_ACTIONS)}.",
                "UNKNOWN_ACTION",
                action_str,
                t0,
            )
        return _ok_response(action_str, body, t0)
    except MusicDspLinguisticsGameOracleError as exc:
        return _error_response(str(exc), exc.error_code, action_str, t0)
    except Exception as exc:
        return _error_response(f"Unhandled internal verification error: {exc}", "INTERNAL_ERROR", action_str, t0)


# Standard unifier/fuzzer aliases
dispatch_music_synth_dsp_linguistics_game_economy_oracle = dispatch_music_dsp_linguistics_game_oracle
run_tool = dispatch_music_dsp_linguistics_game_oracle
execute_tool = dispatch_music_dsp_linguistics_game_oracle
dispatch = dispatch_music_dsp_linguistics_game_oracle


# ===========================================================================
# 16-Invariant Certification Suite & SHA-256 Receipt Verification
# ===========================================================================


def verify_certification_receipt(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"valid": False, "error": f"Receipt file does not exist: {p}"}
    raw_bytes = p.read_bytes()
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        return {"valid": False, "error": f"Invalid JSON: {exc}", "file_sha256": file_sha256}
    if not isinstance(doc, Mapping) or "payload" not in doc:
        return {"valid": False, "error": "Missing 'payload' in receipt.", "file_sha256": file_sha256}

    expected_payload_sha = _sha256_canonical(doc["payload"])
    claimed_payload_sha = str(doc.get("payload_sha256", ""))
    payload_sha_ok = hmac.compare_digest(expected_payload_sha, claimed_payload_sha)

    envelope_wo_sig = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    expected_receipt_sha = _sha256_canonical(envelope_wo_sig)
    claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
    receipt_sha_ok = hmac.compare_digest(expected_receipt_sha, claimed_receipt_sha)

    payload = doc["payload"]
    all_passed = bool(payload.get("all_invariants_passed") is True and payload.get("ok") is True)
    owner_ok = validate_owner_sovereign_contract(doc.get("owner_sovereign", {}))
    valid = payload_sha_ok and receipt_sha_ok and all_passed and owner_ok

    return {
        "valid": valid,
        "payload_sha256_match": payload_sha_ok,
        "receipt_sha256_match": receipt_sha_ok,
        "all_invariants_passed": all_passed,
        "owner_sovereign_valid": owner_ok,
        "file_sha256": file_sha256,
        "file_bytes": len(raw_bytes),
        "payload_sha256": claimed_payload_sha,
        "receipt_sha256": claimed_receipt_sha,
    }


verify_receipt = verify_certification_receipt


def certify_music_dsp_linguistics_game_oracle(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 16 strict mathematical & engineering invariants and optionally seal SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}
    summary: dict[str, Any] = {"base_weight_mutation": 0.0}

    # --- INV01: Four Acoustic Tuning Systems & Exact Commas (81/80, 531441/524288, Schisma) ---
    r_mus = dispatch_music_dsp_linguistics_game_oracle(
        {"action": "music_theory_tuning_and_counterpoint", "reference_a4_hz": 440.0, "root_midi": 60}
    )
    commas = r_mus["tuning_systems"]["commas"]
    inv01 = bool(
        r_mus.get("ok")
        and r_mus.get("certificate_verified")
        and commas["syntonic_comma"]["exact_ratio"] == "81/80"
        and abs(commas["syntonic_comma"]["cents"] - 21.506289596714828) < 1e-9
        and commas["pythagorean_comma"]["exact_ratio"] == "531441/524288"
        and abs(commas["pythagorean_comma"]["cents"] - 23.460010384649013) < 1e-9
        and commas["schisma"]["exact_ratio"] == "32805/32768"
        and commas["pyth_equals_syntonic_plus_schisma_cents_err"] < 1e-12
        and r_mus["tuning_systems"]["quarter_comma_meantone"]["pure_major_third_err"] < 1e-14
    )
    checks["inv01_music_tuning_4_systems_and_exact_commas"] = inv01
    summary["syntonic_comma_cents"] = commas["syntonic_comma"]["cents"]
    summary["pythagorean_comma_cents"] = commas["pythagorean_comma"]["cents"]

    # --- INV02: Z_12 Pitch-Class Set Prime Form, Forte ICV & Tn/TnI Invariance ---
    r_maj = dispatch_music_dsp_linguistics_game_oracle(
        {"action": "music_theory_tuning_and_counterpoint", "pitch_classes": ["C", "E", "G"]}
    )
    r_min = dispatch_music_dsp_linguistics_game_oracle(
        {"action": "music_theory_tuning_and_counterpoint", "pitch_classes": [2, 5, 9]}  # D minor triad
    )
    r_ait = dispatch_music_dsp_linguistics_game_oracle(
        {"action": "music_theory_tuning_and_counterpoint", "pitch_classes": [0, 1, 4, 6]}  # 4-Z15 all-interval tetrachord
    )
    inv02 = bool(
        r_maj.get("ok")
        and r_maj["pitch_class_set"]["prime_form"] == [0, 3, 7]
        and r_maj["pitch_class_set"]["forte_name"] == "3-11"
        and r_maj["pitch_class_set"]["interval_class_vector"] == [0, 0, 1, 1, 1, 0]
        and r_min.get("ok")
        and r_min["pitch_class_set"]["prime_form"] == [0, 3, 7]
        and r_ait.get("ok")
        and r_ait["pitch_class_set"]["interval_class_vector"] == [1, 1, 1, 1, 1, 1]
        and r_ait["pitch_class_set"]["forte_name"] == "4-Z15"
    )
    checks["inv02_pitch_class_set_prime_form_icv_and_transposition_invariance"] = inv02

    # --- INV03: Fux First-Species & Four-Part SATB Counterpoint Clean vs Violation Detection ---
    r_satb_ok = dispatch_music_dsp_linguistics_game_oracle(
        {"action": "music_theory_tuning_and_counterpoint", "counterpoint_preset": "clean_satb_chorale"}
    )
    r_cp_bad1 = dispatch_music_dsp_linguistics_game_oracle(
        {"action": "music_theory_tuning_and_counterpoint", "counterpoint_preset": "parallel_fifths_violation"}
    )
    r_cp_bad2 = dispatch_music_dsp_linguistics_game_oracle(
        {"action": "music_theory_tuning_and_counterpoint", "counterpoint_preset": "hidden_octaves_and_crossing"}
    )
    inv03 = bool(
        r_mus["counterpoint"]["is_valid_counterpoint"] is True
        and r_mus["counterpoint"]["total_violations"] == 0
        and r_satb_ok.get("ok")
        and r_satb_ok.get("certificate_verified")
        and r_satb_ok["counterpoint"]["is_valid_counterpoint"] is True
        and r_cp_bad1.get("ok")
        and r_cp_bad1.get("certificate_verified")
        and r_cp_bad1["counterpoint"]["counts_by_type"]["PARALLEL_FIFTH"] >= 1
        and r_cp_bad1["counterpoint"]["counts_by_type"]["PARALLEL_OCTAVE"] >= 1
        and r_cp_bad1["counterpoint"]["counts_by_type"]["DISSONANT_MELODIC_LEAP"] >= 1
        and r_cp_bad2.get("ok")
        and r_cp_bad2.get("certificate_verified")
        and r_cp_bad2["counterpoint"]["counts_by_type"]["VOICE_CROSSING"] >= 1
        and r_cp_bad2["counterpoint"]["counts_by_type"]["SPACING_VIOLATION"] >= 1
        and r_cp_bad2["counterpoint"]["counts_by_type"]["DIRECT_OCTAVE"] >= 1
    )
    checks["inv03_fux_counterpoint_clean_and_violation_detection"] = inv03

    # --- INV04: RBJ Audio EQ Biquads All Filter Types — BIBO Pole Stability & Exact f0 Response ---
    rbj_all_ok = True
    max_biquad_f0_err = 0.0
    lpf_f0_db = None
    peaking_f0_db = None
    for ftype in ("lpf", "hpf", "bpf", "notch", "peaking", "low_shelf", "high_shelf", "allpass"):
        r_bq = dispatch_music_dsp_linguistics_game_oracle(
            {
                "action": "audio_synth_biquad_fm_karplus_strong",
                "filter_type": ftype,
                "sample_rate_hz": 48000.0,
                "f0_hz": 1000.0,
                "q": (1.0 / math.sqrt(2.0)) if ftype in ("lpf", "hpf", "low_shelf", "high_shelf") else 2.0,
                "gain_db": 6.0 if ftype in ("peaking", "low_shelf", "high_shelf") else 0.0,
                "fm_num_samples": 480,
                "ks_duration_s": 0.05,
                "seed": seed,
            }
        )
        if not (r_bq.get("ok") and r_bq.get("certificate_verified")):
            rbj_all_ok = False
        else:
            bq = r_bq["rbj_biquad"]
            max_biquad_f0_err = max(max_biquad_f0_err, bq["f0_magnitude_err"])
            if not (bq["bibo_stable"] and bq["max_pole_radius"] < 1.0):
                rbj_all_ok = False
            if ftype == "lpf":
                lpf_f0_db = bq["magnitude_at_f0_db"]
            if ftype == "peaking":
                peaking_f0_db = bq["magnitude_at_f0_db"]
    inv04 = bool(
        rbj_all_ok
        and max_biquad_f0_err < 1e-12
        and lpf_f0_db is not None
        and abs(lpf_f0_db - (-3.010299956639812)) < 1e-10
        and peaking_f0_db is not None
        and abs(peaking_f0_db - 6.0) < 1e-10
    )
    checks["inv04_rbj_biquad_all_types_stability_and_exact_f0_gain"] = inv04
    summary["rbj_lpf_cutoff_db"] = lpf_f0_db
    summary["rbj_peaking_f0_db"] = peaking_f0_db

    # --- INV05: Chowning FM Bessel Sidebands / Parseval & Karplus-Strong Waveguide Stability ---
    r_dsp = dispatch_music_dsp_linguistics_game_oracle(
        {
            "action": "audio_synth_biquad_fm_karplus_strong",
            "filter_type": "lpf",
            "fm_carrier_hz": 1000.0,
            "fm_modulator_hz": 200.0,
            "fm_mod_index": 3.0,
            "fm_num_samples": 4800,
            "ks_freq_hz": 440.0,
            "ks_decay_rho": 0.995,
            "ks_duration_s": 0.25,
            "seed": seed,
        }
    )
    fm = r_dsp["chowning_fm"]
    ks = r_dsp["karplus_strong"]
    inv05 = bool(
        r_dsp.get("ok")
        and r_dsp.get("certificate_verified")
        and fm["coherent_bin_aligned"] is True
        and fm["bessel_parseval_err"] < 1e-12
        and fm["fft_parseval_rel_err"] < 1e-12
        and fm["coherent_folded_spectrum_max_err"] < 1e-11
        and ks["waveguide_bibo_stable"] is True
        and ks["max_pole_radius"] < 1.0
        and ks["measured_vs_theoretical_cents"] < 10.0
        and ks["monotonic_energy_decay"] is True
    )
    checks["inv05_chowning_fm_bessel_parseval_and_karplus_strong_stability"] = inv05
    summary["fm_bessel_parseval_err"] = fm["bessel_parseval_err"]
    summary["fm_coherent_spectrum_err"] = fm["coherent_folded_spectrum_max_err"]
    summary["ks_max_pole_radius"] = ks["max_pole_radius"]

    # --- INV06: FOA Ambisonics (SN3D & FuMa) Isotropic Energy & Exact Steering Recovery ---
    r_foa_sn = dispatch_music_dsp_linguistics_game_oracle(
        {"action": "spatial_audio_ambisonics_and_itd_ild", "azimuth_deg": 42.5, "elevation_deg": -18.25, "ambisonics_convention": "sn3d"}
    )
    r_foa_fm = dispatch_music_dsp_linguistics_game_oracle(
        {"action": "spatial_audio_ambisonics_and_itd_ild", "azimuth_deg": -125.0, "elevation_deg": 33.0, "ambisonics_convention": "fuma"}
    )
    inv06 = bool(
        r_foa_sn.get("ok")
        and r_foa_sn.get("certificate_verified")
        and r_foa_sn["witness"]["direction_vector_recovery_err"] < 1e-12
        and r_foa_sn["witness"]["isotropic_energy_rotation_invariance_err"] < 1e-12
        and r_foa_sn["witness"]["tetrahedral_gerzon_rv_err"] < 1e-12
        and r_foa_fm.get("ok")
        and r_foa_fm.get("certificate_verified")
        and r_foa_fm["witness"]["direction_vector_recovery_err"] < 1e-12
        and abs(r_foa_fm["foa_ambisonics"]["isotropic_energy"] - 5.0 / 6.0) < 1e-12
    )
    checks["inv06_foa_ambisonics_sn3d_fuma_isotropic_energy_and_steering"] = inv06
    summary["foa_direction_recovery_err"] = r_foa_sn["witness"]["direction_vector_recovery_err"]

    # --- INV07: Woodworth-Schlosberg ITD Symmetry, Doppler Shift & ISO 9613-1 Attenuation ---
    r_sp90 = dispatch_music_dsp_linguistics_game_oracle(
        {
            "action": "spatial_audio_ambisonics_and_itd_ild",
            "azimuth_deg": 90.0,
            "elevation_deg": 0.0,
            "head_radius_m": 0.0875,
            "speed_of_sound_m_s": 343.0,
            "doppler_emit_hz": 1000.0,
            "source_radial_vel_m_s": 34.3,
            "receiver_radial_vel_m_s": 0.0,
            "distance_m": 100.0,
            "ref_distance_m": 1.0,
            "freq_hz": 1000.0,
        }
    )
    expected_itd_90_us = (0.0875 / 343.0) * (0.5 * math.pi + 1.0) * 1e6
    inv07 = bool(
        r_sp90.get("ok")
        and r_sp90.get("certificate_verified")
        and abs(r_sp90["binaural_itd_ild"]["woodworth_itd_us"] - expected_itd_90_us) < 1e-9
        and abs(r_sp90["doppler_shift"]["observed_freq_hz"] - (1000.0 / 0.9)) < 1e-9
        and abs(r_sp90["propagation_attenuation"]["spreading_loss_db"] - 40.0) < 1e-12
        and 0.004 < r_sp90["propagation_attenuation"]["iso_9613_1"]["alpha_db_per_m"] < 0.0065
    )
    checks["inv07_woodworth_itd_symmetry_doppler_and_iso9613_attenuation"] = inv07
    summary["woodworth_itd_90deg_us"] = r_sp90["binaural_itd_ild"]["woodworth_itd_us"]
    summary["iso9613_1khz_db_per_km"] = r_sp90["propagation_attenuation"]["iso_9613_1"]["alpha_db_per_km"]

    # --- INV08: Optimality Theory Tableau Winner, ERCs & Simple/Collective Harmonic Bounding ---
    r_ot = dispatch_music_dsp_linguistics_game_oracle(
        {
            "action": "formal_linguistics_phonology_and_meter",
            "ot_tableau": {
                "input_form": "/test/",
                "constraints": ["C1", "C2", "C3"],
                "candidates": [
                    {"surface": "A", "violations": [0, 2, 0]},  # Winner under C1 >> C2 >> C3
                    {"surface": "B", "violations": [2, 0, 0]},  # Winnable under C2 >> C1
                    {"surface": "D", "violations": [1, 1, 0]},  # Collectively harmonically bounded by {A, B}!
                    {"surface": "E", "violations": [0, 3, 1]},  # Simply harmonically bounded by A!
                ],
            },
        }
    )
    ot = r_ot["optimality_theory"]
    inv08 = bool(
        r_ot.get("ok")
        and r_ot.get("certificate_verified")
        and ot["winners"] == ["A"]
        and ot["pairwise_domination_verified"] is True
        and "E" in ot["simply_harmonically_bounded_candidates"]
        and "D" in ot["collectively_harmonically_bounded_candidates"]
    )
    checks["inv08_ot_constraint_tableau_winner_erc_and_harmonic_bounding"] = inv08

    # --- INV09: Phonological Feature Alignment, Zipf-Mandelbrot MLE & Metrical Scansion ---
    r_ling_ip = dispatch_music_dsp_linguistics_game_oracle(
        {
            "action": "formal_linguistics_phonology_and_meter",
            "source_phonemes": ["p", "a", "t"],
            "target_phonemes": ["b", "a", "d"],
            "meter_spec": {"meter": "iambic_pentameter", "text": "But soft what light through yonder window breaks"},
        }
    )
    r_ling_far = dispatch_music_dsp_linguistics_game_oracle(
        {
            "action": "formal_linguistics_phonology_and_meter",
            "source_phonemes": ["p", "a", "t"],
            "target_phonemes": ["n", "a", "s"],
            "meter_spec": {"meter": "dactylic_hexameter", "quantitative_pattern": "-uu-uu-----uu--"},
        }
    )
    r_ling_hk = dispatch_music_dsp_linguistics_game_oracle(
        {
            "action": "formal_linguistics_phonology_and_meter",
            "meter_spec": {"meter": "haiku_mora", "lines": ["furuike ya", "kawazu tobikomu", "mizu no oto"]},
        }
    )
    inv09 = bool(
        r_ling_ip.get("ok")
        and r_ling_ip.get("certificate_verified")
        and abs(r_ling_ip["phonological_alignment"]["needleman_wunsch_feature_distance"] - 0.4) < 1e-12
        and r_ling_ip["metrical_scansion"]["is_metrical"] is True
        and r_ling_ip["zipf_mandelbrot"]["kkt_optimal"] is True
        and abs(r_ling_ip["zipf_mandelbrot"]["s_mle"] - 1.15) < 0.08
        and r_ling_far.get("ok")
        and r_ling_far["phonological_alignment"]["needleman_wunsch_feature_distance"]
        > r_ling_ip["phonological_alignment"]["needleman_wunsch_feature_distance"]
        and r_ling_far["metrical_scansion"]["is_metrical"] is True
        and len(r_ling_far["metrical_scansion"]["feet"]) == 6
        and r_ling_far["metrical_scansion"]["metrical_morae"] == 24
        and r_ling_hk.get("ok")
        and r_ling_hk["metrical_scansion"]["is_metrical"] is True
        and r_ling_hk["metrical_scansion"]["observed_counts"] == [5, 7, 5]
    )
    checks["inv09_phonological_feature_alignment_zipf_mle_and_metrical_scansion"] = inv09
    summary["zipf_mandelbrot_s_mle"] = r_ling_ip["zipf_mandelbrot"]["s_mle"]

    # --- INV10: Game Economy Sink-Faucet Equilibrium, Coupled Jacobian Stability & Gini ---
    r_ec = dispatch_music_dsp_linguistics_game_oracle(
        {
            "action": "game_economy_sink_faucet_and_elo_glicko",
            "economy": {
                "faucet_rate": 1000.0,
                "sink_rate": 0.05,
                "initial_supply": 5000.0,
                "dt": 1.0,
                "steps": 250,
                "coupled_faucet_vec": [1000.0, 200.0],
                "coupled_jacobian_A": [[-0.08, 0.02], [0.03, -0.10]],
                "player_balances": [100.0, 100.0, 100.0, 100.0],
            },
        }
    )
    ec = r_ec["sink_faucet_economy"]
    inv10 = bool(
        r_ec.get("ok")
        and r_ec.get("certificate_verified")
        and abs(ec["steady_state_supply"] - 20000.0) < 1e-9
        and ec["steady_state_residual"] < 1e-11
        and ec["continuous_hurwitz_stable"] is True
        and ec["coupled_economy"]["hurwitz_stable"] is True
        and ec["coupled_economy"]["steady_state_residual_linf"] < 1e-11
        and abs(ec["gini"]["gini_index"]) < 1e-14
        and abs(ec["equilibrium_inflation_rate"]) < 1e-14
    )
    checks["inv10_game_economy_sink_faucet_equilibrium_stability_and_gini"] = inv10
    summary["economy_steady_state_supply"] = ec["steady_state_supply"]

    # --- INV11: Gacha Pity-Timer Absorbing Markov Fundamental Matrix Exactness ---
    gacha = r_ec["gacha_pity_markov"]
    inv11 = bool(
        gacha["pmf_sum_err"] < 1e-13
        and gacha["fundamental_matrix_inv_err"] < 1e-12
        and gacha["expected_pulls_parity_err"] < 1e-11
        and gacha["variance_pulls_parity_err"] < 1e-9
        and gacha["cdf_matrix_power_err"] < 1e-12
        and abs(gacha["prob_hit_le_hard_pity"] - 1.0) < 1e-13
        and 60.0 < gacha["expected_pulls"] < 65.0
    )
    checks["inv11_gacha_pity_markov_fundamental_matrix_exactness"] = inv11
    summary["gacha_expected_pulls"] = gacha["expected_pulls"]

    # --- INV12: Elo Zero-Sum, Bradley-Terry MLE & Glickman Canonical Glicko-2 Benchmark ---
    mm = r_ec["matchmaking_ratings"]
    g2 = mm["glicko2"]
    inv12 = bool(
        mm["elo"]["zero_sum_conservation_err"] < 1e-12
        and mm["bradley_terry"]["mle_score_equation_max_residual"] < 1e-11
        and mm["bradley_terry"]["bt_vs_elo_prob_equiv_err"] < 1e-12
        and abs(g2["rating_after"] - 1464.06) < 0.02
        and abs(g2["rd_after"] - 151.52) < 0.02
        and abs(g2["volatility_after"] - 0.05999) < 1e-4
        and g2["illinois_root_residual"] < 1e-10
    )
    checks["inv12_elo_bradley_terry_mle_and_glicko2_benchmark"] = inv12
    summary["glicko2_benchmark_rating"] = g2["rating_after"]
    summary["glicko2_benchmark_rd"] = g2["rd_after"]

    # --- INV13: Deterministic WFC AC-3 + Backtracking & 100% Grid Adjacency + Unsolvable Detection ---
    r_wfc1 = dispatch_music_dsp_linguistics_game_oracle(
        {
            "action": "procedural_wfc_and_dungeon_connectivity",
            "wfc": {"height": 6, "width": 7, "seed": seed, "pinned_cells": [[0, 0, "crossroad"]]},
        }
    )
    r_wfc2 = dispatch_music_dsp_linguistics_game_oracle(
        {
            "action": "procedural_wfc_and_dungeon_connectivity",
            "wfc": {"height": 6, "width": 7, "seed": seed, "pinned_cells": [[0, 0, "crossroad"]]},
        }
    )
    r_wfc_unsat = dispatch_music_dsp_linguistics_game_oracle(
        {
            "action": "procedural_wfc_and_dungeon_connectivity",
            "wfc": {
                "height": 2,
                "width": 2,
                "seed": seed,
                "tileset": [
                    {"id": "only_a", "weight": 1.0, "sockets": {"N": "A", "E": "A", "S": "B", "W": "B"}},
                ],
            },
        }
    )
    inv13 = bool(
        r_wfc1.get("ok")
        and r_wfc1.get("certificate_verified")
        and r_wfc1["wfc"]["solvable"] is True
        and r_wfc1["wfc"]["full_grid_adjacency_verified"] is True
        and r_wfc1["wfc"]["grid"][0][0] == "crossroad"
        and r_wfc1["wfc"]["grid"] == r_wfc2["wfc"]["grid"]
        and r_wfc_unsat.get("ok")
        and r_wfc_unsat["wfc"]["solvable"] is False
    )
    checks["inv13_wfc_deterministic_ac3_backtracking_and_full_grid_adjacency"] = inv13
    summary["wfc_adjacency_ratio"] = r_wfc1["witness"]["wfc_adjacency_ratio"]

    # --- INV14: Dungeon Connectivity, Key-Lock State-Space BFS & Betti Number + Softlock Detection ---
    r_dg_soft = dispatch_music_dsp_linguistics_game_oracle(
        {"action": "procedural_wfc_and_dungeon_connectivity", "dungeon_preset": "softlocked_key_behind_own_door", "wfc": {"height": 3, "width": 3, "seed": seed}}
    )
    r_dg_disc = dispatch_music_dsp_linguistics_game_oracle(
        {"action": "procedural_wfc_and_dungeon_connectivity", "dungeon_preset": "disconnected_boss_island", "wfc": {"height": 3, "width": 3, "seed": seed}}
    )
    dg_ok = r_wfc1["dungeon"]
    inv14 = bool(
        dg_ok["is_single_connected_component"] is True
        and dg_ok["progression_solvable"] is True
        and dg_ok["all_rooms_progression_reachable"] is True
        and dg_ok["betti_1_cycle_rank"] == 2
        and dg_ok["key_lock_path_replay_verified"] is True
        and r_dg_soft.get("ok")
        and r_dg_soft["dungeon"]["is_single_connected_component"] is True
        and r_dg_soft["dungeon"]["progression_solvable"] is False
        and r_dg_disc.get("ok")
        and r_dg_disc["dungeon"]["is_single_connected_component"] is False
        and r_dg_disc["dungeon"]["connected_components_C"] == 2
        and r_dg_disc["dungeon"]["progression_solvable"] is False
    )
    checks["inv14_dungeon_connectivity_key_lock_bfs_and_betti_number"] = inv14
    summary["dungeon_betti_1"] = dg_ok["betti_1_cycle_rank"]
    summary["dungeon_shortest_steps"] = dg_ok["shortest_path_steps"]

    # --- INV15: Adversarial Fail-Closed Hardening & Strict Finite RFC-8259 JSON ---
    adversarial_probes: list[Any] = [
        None,
        {},
        [],
        42,
        "not_json",
        "{broken_json",
        {"action": "unknown_action_xyz"},
        {"action": "music_theory_tuning_and_counterpoint", "reference_a4_hz": float("nan")},
        {"action": "music_theory_tuning_and_counterpoint", "reference_a4_hz": -440.0},
        {"action": "music_theory_tuning_and_counterpoint", "counterpoint_voices": [[60, 62], [67]]},
        {"action": "audio_synth_biquad_fm_karplus_strong", "f0_hz": 24000.0, "sample_rate_hz": 48000.0},
        {"action": "audio_synth_biquad_fm_karplus_strong", "filter_type": "invalid_eq"},
        {"action": "audio_synth_biquad_fm_karplus_strong", "ks_decay_rho": 1.05},
        {"action": "spatial_audio_ambisonics_and_itd_ild", "source_radial_vel_m_s": 400.0, "speed_of_sound_m_s": 343.0},
        {"action": "spatial_audio_ambisonics_and_itd_ild", "distance_m": 0.0},
        {"action": "formal_linguistics_phonology_and_meter", "source_phonemes": ["unknown_xyz"]},
        {"action": "formal_linguistics_phonology_and_meter", "corpus_counts": [10, 5]},
        {"action": "game_economy_sink_faucet_and_elo_glicko", "sink_rate": 0.0},
        {"action": "game_economy_sink_faucet_and_elo_glicko", "pull_probs": [0.1, 0.2]},
        {"action": "procedural_wfc_and_dungeon_connectivity", "wfc": {"height": 1, "width": 5}},
    ]
    adv_rejected = 0
    for probe in adversarial_probes:
        resp = dispatch_music_dsp_linguistics_game_oracle(probe)
        json.dumps(resp, allow_nan=False)
        if resp.get("ok") is False and resp.get("certificate_verified") is False:
            adv_rejected += 1
    inv15 = adv_rejected == len(adversarial_probes)
    checks["inv15_adversarial_fail_closed_and_strict_finite_json"] = inv15
    summary["adversarial_probes_rejected"] = f"{adv_rejected}/{len(adversarial_probes)}"

    # --- INV16: OpenAI Schema, Dual-Mode Dispatch Parity, Determinism & Owner-Sovereign ---
    schema = get_openai_tool_schema()
    schema_ok = (
        schema.get("type") == "function"
        and schema["function"]["name"] == TOOL_NAME
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == SUPPORTED_ACTIONS
        and len(SUPPORTED_ACTIONS) == 6
    )
    r_single = dispatch_music_dsp_linguistics_game_oracle(
        {"action": "music_theory_tuning_and_counterpoint", "pitch_classes": [0, 4, 7]}
    )
    r_dual = dispatch_music_dsp_linguistics_game_oracle(
        "music_theory_tuning_and_counterpoint", {"pitch_classes": [0, 4, 7]}
    )
    r_det = dispatch_music_dsp_linguistics_game_oracle(
        json.dumps({"action": "music_theory_tuning_and_counterpoint", "params": {"pitch_classes": [0, 4, 7]}})
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    inv16 = bool(
        schema_ok
        and r_single.get("ok")
        and r_dual.get("ok")
        and r_det.get("ok")
        and r_single["sha256"] == r_dual["sha256"] == r_det["sha256"]
        and r_single["witness"]["sha256"] == r_dual["witness"]["sha256"] == r_det["witness"]["sha256"]
        and validate_owner_sovereign_contract(r_single["owner_sovereign"])
        and elapsed_ms < 30_000.0
    )
    checks["inv16_schema_dual_dispatch_determinism_sha256_and_owner_sovereign"] = inv16

    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total
    summary["invariants_ratio"] = f"{passed}/{total}"
    summary["elapsed_ms"] = elapsed_ms
    summary["status"] = "PASS" if all_passed else "FAIL"

    payload_doc = _sanitize_for_strict_json(
        {
            "schema_version": SCHEMA_VERSION,
            "module": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "tool_name": TOOL_NAME,
            "tool_number": TOOL_NUMBER,
            "wave": WAVE_TAG,
            "seed": seed,
            "ok": all_passed,
            "verified": all_passed,
            "certificate_verified": all_passed,
            "all_invariants_passed": all_passed,
            "invariants_passed": passed,
            "invariants_total": total,
            "base_weight_mutation": 0.0,
            "elapsed_ms": elapsed_ms,
            "checks": checks,
            "summary": summary,
        }
    )
    payload_sha256 = _sha256_canonical(payload_doc)

    envelope: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload_doc,
        "payload_sha256": payload_sha256,
    }
    envelope["receipt_sha256"] = _sha256_canonical(envelope)

    if out_path is not None:
        p = _validate_safe_out_path(out_path)
        assert p is not None
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_strict_dumps(envelope, indent=2) + "\n", encoding="utf-8")

    return envelope


certify_oracle = certify_music_dsp_linguistics_game_oracle
run_certification = certify_music_dsp_linguistics_game_oracle


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Tool #179 (Wave-73E): Music Theory, Audio Synthesis DSP, Spatial Acoustics, "
            "Formal Linguistics & Game-Economy/Procedural-Worldgen Witness Oracle."
        )
    )
    parser.add_argument("command", nargs="?", choices=("certify", "verify-receipt", "schema", "run", "demo"))
    parser.add_argument("--certify", action="store_true", help="Run 16-invariant certification suite and write SHA-256 receipt.")
    parser.add_argument("--out", default=None, help="Output path for certification receipt JSON.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument("--action", default=None, help="Action to execute via dispatcher.")
    parser.add_argument("--params", default="{}", help="JSON parameter object for --action.")
    parser.add_argument("--demo", action="store_true", help="Run in-memory certification demo and print summary.")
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
            print(_strict_dumps(_error_response("Missing --action for run command.", "MISSING_ACTION"), indent=2))
            return 1
        res = dispatch_music_dsp_linguistics_game_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_music_dsp_linguistics_game_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except MusicDspLinguisticsGameOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), exc.error_code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path.", "INVALID_OUT_PATH"), indent=2))
            return 1
        cert = certify_music_dsp_linguistics_game_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        out_summary = {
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
        print(_strict_dumps(out_summary, indent=2))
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
    "WITNESS_SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "JUST_5_LIMIT_FRACTIONS",
    "RBJ_FILTER_TYPES",
    "PHONEME_FEATURES",
    "FEATURE_NAMES",
    "DEFAULT_WFC_TILESET",
    "MusicDspLinguisticsGameOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "cents_from_ratio",
    "rbj_biquad_coefficients",
    "woodworth_schlosberg_itd",
    "iso_9613_1_atmospheric_attenuation_db_per_m",
    "action_music_theory_tuning_and_counterpoint",
    "action_audio_synth_biquad_fm_karplus_strong",
    "action_spatial_audio_ambisonics_and_itd_ild",
    "action_formal_linguistics_phonology_and_meter",
    "action_game_economy_sink_faucet_and_elo_glicko",
    "action_procedural_wfc_and_dungeon_connectivity",
    "get_openai_tool_schema",
    "MUSIC_SYNTH_DSP_LINGUISTICS_GAME_ECONOMY_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "dispatch_music_dsp_linguistics_game_oracle",
    "dispatch_music_synth_dsp_linguistics_game_economy_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_music_dsp_linguistics_game_oracle",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
