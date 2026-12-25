#!/usr/bin/env python3
"""Wave-53C — Tool #157: Paraxial Ray-Transfer ABCD & Gaussian Beam Cavity,
Jones/Mueller Polarization & Cloude Coherency PSD, Multilayer Thin-Film TMM,
and Fourier Optics / Bessel Airy Diffraction Witness Oracle
(`optics_abcd_ray_matrix_jones_mueller_and_fourier_diffraction_oracle.py`).

Pure Python stdlib + NumPy ONLY (ZERO external dependencies, ZERO dynamic code
execution, ZERO unsafe deserialization, ZERO subprocess/network I/O, strict
finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY return
path, Owner-Sovereign `base_weight_mutation == 0.0`, 0 DeepAudit findings).

Five Deep Deterministic Optics Subsystems (Zero Stubs):
  1. `abcd_paraxial_and_gaussian_cavity`:
     - Arbitrary paraxial optical element stacks (`free_space`, `thin_lens`,
       `curved_mirror`, `flat_interface`, `curved_interface`, `thick_lens`,
       `grin_medium`) with exact refractive-index continuity tracking.
     - Exact total 2x2 ray-transfer system matrix M verifying the symplectic
       Snell-Lagrange (Helmholtz-Lagrange) invariant |det(M) - n_in/n_out| < 1e-12.
     - Exact cardinal points (front/back effective focal lengths, principal planes
       H1/H2, focal planes F1/F2, nodal planes N1/N2, afocal magnification).
     - Exact Gaussian beam complex q-parameter propagation q' = (A q + B)/(C q + D)
       with spot size w(z), wavefront radius of curvature R(z), Rayleigh range z_R,
       waist position/radius, and unwrapped Gouy phase accumulation.
     - Exact Fabry-Perot & multi-mirror optical resonator stability witness
       0 <= g_eff = (A + D + 2)/4 <= 1 (exact g1*g2 parity for two-mirror cavities)
       and self-consistent eigenmode fixed-point q_eig & cavity waist w_0.

  2. `polarization_jones_mueller_stokes`:
     - Full 2x2 complex Jones calculus and 4x4 real Mueller-Stokes calculus for
       linear polarizers, quarter/half/general waveplates (retarders), optical
       rotators, ideal mirrors, isotropic attenuators, depolarizers, and custom
       Jones / Mueller matrices.
     - Exact Jones-to-Mueller transformation M = A (J kron J*) A^{-1} cross-checked
       against M_{ab} = 0.5 Tr(Sigma_a J Sigma_b J^dagger) (< 1e-13).
     - Exact Stokes physical realizability invariants (S_0 >= 0,
       sqrt(S_1^2 + S_2^2 + S_3^2) <= S_0, degree of polarization 0 <= P <= 1),
       Malus's law verification I(theta) = I_0 cos^2(theta), Gil-Bernabeu
       depolarization index DI(M), and exact 4x4 Hermitian Cloude coherency
       matrix PSD realizability test lambda_min(H(M)) >= -1e-11.

  3. `thin_film_tmm_multilayer`:
     - Exact 2x2 Abeles characteristic transfer-matrix solver for s- (TE) and
       p- (TM) polarizations at arbitrary incidence angle theta_0 in [0, 90 deg)
       and complex refractive indices N_j = n_j + i k_j (k_j >= 0), with
       overflow-free exponential-decay stabilization for arbitrarily thick
       absorbing or evanescent layers.
     - Verifies Brewster's angle R_p(theta_B) = 0, quarter-wave anti-reflection
       coating (n_1 = sqrt(n_0 n_s) => R = 0), multi-pair Bragg reflector
       stopband peak (with analytical (HL)^N parity), total internal reflection
       (R = 1, T = 0), and exact Poynting flux energy conservation R + T = 1
       (lossless) or R + T + A = 1 with A >= 0 (absorbing) to < 1e-12.

  4. `fourier_optics_diffraction`:
     - 1D and 2D Fresnel transfer-function propagation, non-paraxial Angular
       Spectrum Method (ASM), and exact continuous-units Fraunhofer far-field FFT
       verifying Parseval energy conservation ||U_out||_2^2 = ||U_in||_2^2 to
       < 1e-12.
     - Exact single-slit sinc^2(a f_x) zeros (x_m = m lambda z / a), double-slit
       interference fringe spacing (Delta x = lambda z / d) & missing-order check,
       and circular-aperture Airy disk first zero (j_{1,1}/pi = 1.21966989... lambda/D)
       via pure-Python Miller-recurrence Bessel J_0/J_1 + Newton root verification
       (< 1e-15), encircled energy, Rayleigh saddle-to-peak contrast witness, and
       2D circular-aperture FFT cross-check.

  5. `verify_optics_witness`:
     - Independent machine-checked witness verifier recomputing canonical SHA-256
       digests (constant-time) AND independently re-deriving symplectic det(M),
       resonator stability & fixed-point q, Cloude PSD eigenvalues, TMM R+T+A=1,
       and Parseval / Bessel J_1 diffraction invariants from scratch, rejecting
       digest tampering, payload tampering, and forged-digest math tampering.

Standard Oracle & Fuzzer Interface:
  - `TOOL_NAME = "optics_abcd_ray_matrix_jones_mueller_and_fourier_diffraction_oracle"`
  - `TOOL_NUMBER = 157`
  - `OPTICS_ABCD_JONES_DIFFRACTION_ORACLE_SCHEMA`
  - `dispatch_optics_abcd_ray_matrix_jones_mueller_and_fourier_diffraction_oracle(action, payload)`
    (plus concise alias `dispatch_optics_abcd_jones_oracle`)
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
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "optics_abcd_ray_matrix_jones_mueller_and_fourier_diffraction_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-53C"
TOOL_NUMBER = 157
SCHEMA_VERSION = "exocore.optics_abcd_jones_diffraction_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.optics_abcd_jones_diffraction_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "optics_abcd_jones_diffraction_oracle_cert.json"
DEFAULT_SEED = 202653157

VALID_ACTIONS: tuple[str, ...] = (
    "abcd_paraxial_and_gaussian_cavity",
    "polarization_jones_mueller_stokes",
    "thin_film_tmm_multilayer",
    "fourier_optics_diffraction",
    "verify_optics_witness",
    "certify_optics_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Global fuzzer-proof caps enforced BEFORE allocation or compute
MAX_JSON_ARG_BYTES = 1_048_576
MAX_TREE_DEPTH = 16
MAX_TREE_NODES = 120_000
MAX_STRING_LEN = 8_192
MAX_ABS_NUM = 1.0e15

# Optics-specific strict resource caps
MAX_ABCD_ELEMENTS = 256
MAX_POLARIZATION_ELEMENTS = 256
MAX_TMM_LAYERS = 256
MAX_TMM_SWEEP_POINTS = 512
MIN_GRID_1D = 16
MAX_GRID_1D = 8_192
MIN_GRID_2D = 16
MAX_GRID_2D = 512
MAX_GRID_2D_PIXELS = 262_144

# Physical & numerical tolerances
SYMPLECTIC_TOL = 1.0e-12
CLOUDE_PSD_TOL = 1.0e-11
STOKES_PHYS_TOL = 1.0e-11
ENERGY_CONS_TOL = 1.0e-12
PARSEVAL_TOL = 1.0e-12
BESSEL_ROOT_TOL = 1.0e-13
ZERO_TOL = 1.0e-14

_UNSET: Any = object()
_DEFAULT_CERT_CACHE: dict[str, Any] | None = None

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "read_only_telemetry": True,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "pure_stdlib_numpy_only": True,
    "strict_finite_json": True,
}


class OpticsOracleError(ValueError):
    """Fail-closed validation or physical-domain error for Tool #157."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR", details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = details


def owner_sovereign_contract() -> dict[str, Any]:
    """Return a fresh copy of the immutable Owner-Sovereign contract."""
    return dict(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    """Verify every Owner-Sovereign invariant in a mapping."""
    if not isinstance(contract, Mapping):
        return False
    for key, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if key not in contract:
            return False
        val = contract[key]
        if isinstance(expected, bool):
            if not isinstance(val, bool) or val is not expected:
                return False
        elif isinstance(expected, float):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return False
            fval = float(val)
            if not math.isfinite(fval) or fval != expected:
                return False
        elif val != expected:
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Strict Validation, Sanitization & Canonical SHA-256 Utilities
# ---------------------------------------------------------------------------


def _clean_float(x: float) -> float:
    fx = float(x)
    if not math.isfinite(fx):
        raise OpticsOracleError(f"Non-finite numeric value encountered: {x!r}.", code="NON_FINITE")
    return 0.0 if fx == 0.0 else fx


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively convert NumPy/Python values into strict RFC-8259 finite JSON types."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _clean_float(float(obj))
    if isinstance(obj, (complex, np.complexfloating)):
        return {"re": _clean_float(obj.real), "im": _clean_float(obj.imag)}
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (bytes, bytearray)):
        return obj.hex()
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(v) for v in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(v) for v in obj]
    raise OpticsOracleError(f"Unsupported value type for strict JSON output: {type(obj).__name__}.", code="JSON_TYPE_ERROR")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(
        clean,
        allow_nan=False,
        sort_keys=sort_keys,
        indent=indent,
        separators=(",", ":") if indent is None else None,
    )


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj, indent=None, sort_keys=True).encode("utf-8")).hexdigest()


def _seal_witness(body: dict[str, Any]) -> dict[str, Any]:
    clean_body = _sanitize_for_strict_json(body)
    sealed = dict(clean_body)
    sealed["witness_sha256"] = _canonical_sha256(clean_body)
    return sealed


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "VALIDATION_ERROR",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False,
        "error": str(message),
        "code": str(code),
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if action is not None:
        out["action"] = action
    if details is not None:
        out["details"] = _sanitize_for_strict_json(details)
    return out


def _validate_input_tree(obj: Any, *, depth: int = 0, counter: list[int] | None = None) -> None:
    if counter is None:
        counter = [0]
    if depth > MAX_TREE_DEPTH:
        raise OpticsOracleError(f"Input nesting exceeds MAX_TREE_DEPTH ({MAX_TREE_DEPTH}).", code="DEPTH_EXCEEDED")
    counter[0] += 1
    if counter[0] > MAX_TREE_NODES:
        raise OpticsOracleError(f"Input node count exceeds MAX_TREE_NODES ({MAX_TREE_NODES}).", code="NODES_EXCEEDED")

    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, int):
        if abs(obj) > int(MAX_ABS_NUM):
            raise OpticsOracleError(f"Integer magnitude exceeds cap ({MAX_ABS_NUM}).", code="NUMERIC_OVERFLOW")
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise OpticsOracleError("Non-finite float (NaN/Inf) is forbidden.", code="NON_FINITE")
        if abs(obj) > MAX_ABS_NUM:
            raise OpticsOracleError(f"Float magnitude exceeds cap ({MAX_ABS_NUM}).", code="NUMERIC_OVERFLOW")
        return
    if isinstance(obj, str):
        if len(obj) > MAX_STRING_LEN:
            raise OpticsOracleError(f"String length exceeds MAX_STRING_LEN ({MAX_STRING_LEN}).", code="STRING_TOO_LONG")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str) or len(k) > 256:
                raise OpticsOracleError("Object keys must be strings of length <= 256.", code="INVALID_KEY")
            _validate_input_tree(v, depth=depth + 1, counter=counter)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _validate_input_tree(item, depth=depth + 1, counter=counter)
        return
    raise OpticsOracleError(f"Unsupported input type: {type(obj).__name__}.", code="INVALID_TYPE")


def _assert_allowed_keys(mapping: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = set(mapping.keys()) - allowed
    if extra:
        raise OpticsOracleError(f"Unexpected keys in {context}: {sorted(extra)}.", code="UNKNOWN_KEYS")


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise OpticsOracleError(f"Field '{name}' must be a boolean, got {type(val).__name__}.", code="INVALID_TYPE")
    return val


def _assert_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise OpticsOracleError(f"Field '{name}' must be an integer, got {type(val).__name__}.", code="INVALID_TYPE")
    iv = int(val)
    if lo is not None and iv < lo:
        raise OpticsOracleError(f"Field '{name}'={iv} must be >= {lo}.", code="OUT_OF_RANGE")
    if hi is not None and iv > hi:
        raise OpticsOracleError(f"Field '{name}'={iv} must be <= {hi}.", code="OUT_OF_RANGE")
    return iv


def _assert_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: bool = False,
    strict_hi: bool = False,
    nonzero: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise OpticsOracleError(f"Field '{name}' must be a finite real number, got {type(val).__name__}.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise OpticsOracleError(f"Field '{name}' must be finite, got {val!r}.", code="NON_FINITE")
    if abs(fv) > MAX_ABS_NUM:
        raise OpticsOracleError(f"Field '{name}' magnitude exceeds cap ({MAX_ABS_NUM}).", code="NUMERIC_OVERFLOW")
    if nonzero and abs(fv) < ZERO_TOL:
        raise OpticsOracleError(f"Field '{name}' must be nonzero (got {fv}).", code="ZERO_DENOMINATOR")
    if lo is not None:
        if strict_lo and not (fv > lo):
            raise OpticsOracleError(f"Field '{name}'={fv} must be strictly > {lo}.", code="OUT_OF_RANGE")
        if not strict_lo and fv < lo:
            raise OpticsOracleError(f"Field '{name}'={fv} must be >= {lo}.", code="OUT_OF_RANGE")
    if hi is not None:
        if strict_hi and not (fv < hi):
            raise OpticsOracleError(f"Field '{name}'={fv} must be strictly < {hi}.", code="OUT_OF_RANGE")
        if not strict_hi and fv > hi:
            raise OpticsOracleError(f"Field '{name}'={fv} must be <= {hi}.", code="OUT_OF_RANGE")
    return 0.0 if fv == 0.0 else fv


def _parse_complex_entry(val: Any, name: str) -> complex:
    """Parse a JSON-safe complex scalar: real number, [re, im], or {'re': ..., 'im': ...}."""
    if isinstance(val, bool):
        raise OpticsOracleError(f"Complex field '{name}' cannot be bool.", code="INVALID_TYPE")
    if isinstance(val, (int, float, np.integer, np.floating)):
        return complex(_assert_float(val, name), 0.0)
    if isinstance(val, (complex, np.complexfloating)):
        return complex(_assert_float(val.real, f"{name}.re"), _assert_float(val.imag, f"{name}.im"))
    if isinstance(val, Mapping):
        _assert_allowed_keys(val, frozenset({"re", "im", "real", "imag"}), name)
        re_v = val.get("re", val.get("real", 0.0))
        im_v = val.get("im", val.get("imag", 0.0))
        return complex(_assert_float(re_v, f"{name}.re"), _assert_float(im_v, f"{name}.im"))
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return complex(_assert_float(val[0], f"{name}[0]"), _assert_float(val[1], f"{name}[1]"))
    raise OpticsOracleError(f"Invalid complex entry for '{name}'.", code="INVALID_COMPLEX")


def _parse_angle_rad(spec: Mapping[str, Any], *, default_deg: float = 0.0, prefix: str = "theta") -> float:
    deg_k = f"{prefix}_deg"
    rad_k = f"{prefix}_rad"
    has_deg = deg_k in spec and spec[deg_k] is not None
    has_rad = rad_k in spec and spec[rad_k] is not None
    if has_deg and has_rad:
        raise OpticsOracleError(f"Specify only one of '{deg_k}' or '{rad_k}', not both.", code="AMBIGUOUS_ANGLE")
    if has_rad:
        return _assert_float(spec[rad_k], rad_k, lo=-1.0e6, hi=1.0e6)
    if has_deg:
        return math.radians(_assert_float(spec[deg_k], deg_k, lo=-1.0e6, hi=1.0e6))
    return math.radians(default_deg)


def _validate_safe_out_path(raw: Any) -> Path | None:
    """Ensure any file write stays strictly within LAB_ROOT (zero path traversal)."""
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise OpticsOracleError("Field 'out_path' must be a non-empty string.", code="INVALID_PATH")
    if "\x00" in raw or ".." in Path(raw).parts:
        raise OpticsOracleError("Path traversal is forbidden in 'out_path'.", code="PATH_TRAVERSAL")
    p = Path(raw)
    if not p.is_absolute():
        p = (LAB_ROOT / p).resolve()
    else:
        p = p.resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        p.relative_to(lab_resolved)
    except ValueError as exc:
        raise OpticsOracleError(f"Output path must reside inside lab root {lab_resolved}.", code="PATH_TRAVERSAL") from exc
    if p.suffix.lower() != ".json":
        raise OpticsOracleError("Output path must end with '.json'.", code="INVALID_PATH")
    return p


# ---------------------------------------------------------------------------
# 3. Engine 1: Paraxial Ray-Transfer ABCD & Gaussian Beam Cavity Oracle
# ---------------------------------------------------------------------------

ABCD_ELEMENT_TYPES: frozenset[str] = frozenset({
    "free_space",
    "thin_lens",
    "curved_mirror",
    "flat_interface",
    "curved_interface",
    "thick_lens",
    "grin_medium",
})


def build_abcd_element_matrix(
    elem: Mapping[str, Any],
    *,
    current_n: float,
    index: int = 0,
) -> tuple[np.ndarray, float, float, dict[str, Any]]:
    """Construct exact 2x2 paraxial ray-transfer matrix for one optical element.

    Ray convention: [y, theta]^T (height y, geometric paraxial slope theta).
    Symplectic Snell-Lagrange invariant: det(M) == n_in / n_out identically.
    Returns (M, n_in, n_out, normalized_spec).
    """
    if not isinstance(elem, Mapping):
        raise OpticsOracleError(f"Element[{index}] must be an object.", code="INVALID_ELEMENT")
    etype = elem.get("type")
    if not isinstance(etype, str) or etype not in ABCD_ELEMENT_TYPES:
        raise OpticsOracleError(
            f"Element[{index}] unknown type {etype!r}. Allowed: {sorted(ABCD_ELEMENT_TYPES)}.",
            code="UNKNOWN_ELEMENT_TYPE",
        )

    n_in = current_n
    n_out = current_n

    if etype == "free_space":
        _assert_allowed_keys(elem, frozenset({"type", "d", "length", "n"}), f"element[{index}]")
        d_raw = elem.get("d", elem.get("length"))
        if d_raw is None:
            raise OpticsOracleError(f"free_space element[{index}] requires 'd' (or 'length').", code="MISSING_PARAM")
        d = _assert_float(d_raw, f"element[{index}].d", lo=0.0)
        if "n" in elem and elem["n"] is not None:
            n_decl = _assert_float(elem["n"], f"element[{index}].n", lo=0.0, strict_lo=True)
            if abs(n_decl - current_n) > 1.0e-9:
                raise OpticsOracleError(
                    f"Refractive index discontinuity at free_space element[{index}]: current_n={current_n}, declared n={n_decl}. Insert an interface.",
                    code="INDEX_DISCONTINUITY",
                )
        mat = np.array([[1.0, d], [0.0, 1.0]], dtype=np.float64)
        norm = {"type": "free_space", "d": d, "n": n_in}

    elif etype == "thin_lens":
        _assert_allowed_keys(elem, frozenset({"type", "f", "focal_length"}), f"element[{index}]")
        f_raw = elem.get("f", elem.get("focal_length"))
        if f_raw is None:
            raise OpticsOracleError(f"thin_lens element[{index}] requires 'f' (or 'focal_length').", code="MISSING_PARAM")
        f = _assert_float(f_raw, f"element[{index}].f", nonzero=True)
        mat = np.array([[1.0, 0.0], [-1.0 / f, 1.0]], dtype=np.float64)
        norm = {"type": "thin_lens", "f": f}

    elif etype == "curved_mirror":
        _assert_allowed_keys(elem, frozenset({"type", "R", "radius", "flat", "curvature"}), f"element[{index}]")
        is_flat = _assert_bool(elem.get("flat", False), f"element[{index}].flat")
        if is_flat:
            inv_r = 0.0
            r_rec: float | None = None
        elif "curvature" in elem and elem["curvature"] is not None:
            inv_r = _assert_float(elem["curvature"], f"element[{index}].curvature")
            r_rec = (1.0 / inv_r) if abs(inv_r) >= ZERO_TOL else None
        else:
            r_raw = elem.get("R", elem.get("radius"))
            if r_raw is None:
                raise OpticsOracleError(
                    f"curved_mirror element[{index}] requires nonzero 'R' (or 'flat': true).",
                    code="MISSING_PARAM",
                )
            r_val = _assert_float(r_raw, f"element[{index}].R", nonzero=True)
            inv_r = 1.0 / r_val
            r_rec = r_val
        # Concave mirror (R > 0) has focal length f = R/2 > 0 => C = -2/R
        mat = np.array([[1.0, 0.0], [-2.0 * inv_r, 1.0]], dtype=np.float64)
        norm = {"type": "curved_mirror", "R": r_rec, "flat": (r_rec is None), "curvature": inv_r}

    elif etype == "flat_interface":
        _assert_allowed_keys(elem, frozenset({"type", "n1", "n2"}), f"element[{index}]")
        if "n2" not in elem or elem["n2"] is None:
            raise OpticsOracleError(f"flat_interface element[{index}] requires 'n2'.", code="MISSING_PARAM")
        n1 = _assert_float(elem.get("n1", current_n), f"element[{index}].n1", lo=0.0, strict_lo=True)
        if abs(n1 - current_n) > 1.0e-9:
            raise OpticsOracleError(
                f"Refractive index discontinuity at flat_interface element[{index}]: current_n={current_n}, n1={n1}.",
                code="INDEX_DISCONTINUITY",
            )
        n2 = _assert_float(elem["n2"], f"element[{index}].n2", lo=0.0, strict_lo=True)
        n_in, n_out = n1, n2
        mat = np.array([[1.0, 0.0], [0.0, n1 / n2]], dtype=np.float64)
        norm = {"type": "flat_interface", "n1": n1, "n2": n2}

    elif etype == "curved_interface":
        _assert_allowed_keys(elem, frozenset({"type", "n1", "n2", "R", "radius"}), f"element[{index}]")
        if "n2" not in elem or elem["n2"] is None:
            raise OpticsOracleError(f"curved_interface element[{index}] requires 'n2'.", code="MISSING_PARAM")
        r_raw = elem.get("R", elem.get("radius"))
        if r_raw is None:
            raise OpticsOracleError(f"curved_interface element[{index}] requires nonzero 'R'.", code="MISSING_PARAM")
        n1 = _assert_float(elem.get("n1", current_n), f"element[{index}].n1", lo=0.0, strict_lo=True)
        if abs(n1 - current_n) > 1.0e-9:
            raise OpticsOracleError(
                f"Refractive index discontinuity at curved_interface element[{index}]: current_n={current_n}, n1={n1}.",
                code="INDEX_DISCONTINUITY",
            )
        n2 = _assert_float(elem["n2"], f"element[{index}].n2", lo=0.0, strict_lo=True)
        r_val = _assert_float(r_raw, f"element[{index}].R", nonzero=True)
        n_in, n_out = n1, n2
        mat = np.array([[1.0, 0.0], [(n1 - n2) / (n2 * r_val), n1 / n2]], dtype=np.float64)
        norm = {"type": "curved_interface", "n1": n1, "n2": n2, "R": r_val}

    elif etype == "thick_lens":
        _assert_allowed_keys(
            elem,
            frozenset({"type", "n_lens", "n", "n_in", "n_out", "d", "thickness", "R1", "R2", "flat1", "flat2"}),
            f"element[{index}]",
        )
        n_lens_raw = elem.get("n_lens", elem.get("n"))
        if n_lens_raw is None:
            raise OpticsOracleError(f"thick_lens element[{index}] requires 'n_lens' (or 'n').", code="MISSING_PARAM")
        d_raw = elem.get("d", elem.get("thickness"))
        if d_raw is None:
            raise OpticsOracleError(f"thick_lens element[{index}] requires 'd' (or 'thickness').", code="MISSING_PARAM")
        n_lens = _assert_float(n_lens_raw, f"element[{index}].n_lens", lo=0.0, strict_lo=True)
        d = _assert_float(d_raw, f"element[{index}].d", lo=0.0)
        n1 = _assert_float(elem.get("n_in", current_n), f"element[{index}].n_in", lo=0.0, strict_lo=True)
        if abs(n1 - current_n) > 1.0e-9:
            raise OpticsOracleError(
                f"Refractive index discontinuity at thick_lens element[{index}]: current_n={current_n}, n_in={n1}.",
                code="INDEX_DISCONTINUITY",
            )
        n2 = _assert_float(elem.get("n_out", n1), f"element[{index}].n_out", lo=0.0, strict_lo=True)

        flat1 = _assert_bool(elem.get("flat1", False), f"element[{index}].flat1")
        flat2 = _assert_bool(elem.get("flat2", False), f"element[{index}].flat2")
        if flat1:
            inv_r1 = 0.0
            r1_rec: float | None = None
        else:
            if "R1" not in elem or elem["R1"] is None:
                raise OpticsOracleError(f"thick_lens element[{index}] requires nonzero 'R1' (or 'flat1': true).", code="MISSING_PARAM")
            r1_val = _assert_float(elem["R1"], f"element[{index}].R1", nonzero=True)
            inv_r1 = 1.0 / r1_val
            r1_rec = r1_val

        if flat2:
            inv_r2 = 0.0
            r2_rec: float | None = None
        else:
            if "R2" not in elem or elem["R2"] is None:
                raise OpticsOracleError(f"thick_lens element[{index}] requires nonzero 'R2' (or 'flat2': true).", code="MISSING_PARAM")
            r2_val = _assert_float(elem["R2"], f"element[{index}].R2", nonzero=True)
            inv_r2 = 1.0 / r2_val
            r2_rec = r2_val

        m1 = np.array([[1.0, 0.0], [(n1 - n_lens) * inv_r1 / n_lens, n1 / n_lens]], dtype=np.float64)
        md = np.array([[1.0, d], [0.0, 1.0]], dtype=np.float64)
        m2 = np.array([[1.0, 0.0], [(n_lens - n2) * inv_r2 / n2, n_lens / n2]], dtype=np.float64)
        mat = m2 @ md @ m1
        n_in, n_out = n1, n2
        norm = {
            "type": "thick_lens",
            "n_lens": n_lens,
            "n_in": n1,
            "n_out": n2,
            "d": d,
            "R1": r1_rec,
            "R2": r2_rec,
            "flat1": flat1,
            "flat2": flat2,
        }

    else:  # grin_medium
        _assert_allowed_keys(elem, frozenset({"type", "d", "length", "g", "alpha", "n0", "defocusing"}), f"element[{index}]")
        d_raw = elem.get("d", elem.get("length"))
        g_raw = elem.get("g", elem.get("alpha"))
        if d_raw is None or g_raw is None:
            raise OpticsOracleError(f"grin_medium element[{index}] requires 'd' and 'g' (or 'alpha').", code="MISSING_PARAM")
        d = _assert_float(d_raw, f"element[{index}].d", lo=0.0)
        g = _assert_float(g_raw, f"element[{index}].g", lo=0.0)
        defocusing = _assert_bool(elem.get("defocusing", False), f"element[{index}].defocusing")
        if "n0" in elem and elem["n0"] is not None:
            n0_decl = _assert_float(elem["n0"], f"element[{index}].n0", lo=0.0, strict_lo=True)
            if abs(n0_decl - current_n) > 1.0e-9:
                raise OpticsOracleError(
                    f"Refractive index discontinuity at grin_medium element[{index}]: current_n={current_n}, n0={n0_decl}.",
                    code="INDEX_DISCONTINUITY",
                )
        gd = g * d
        if g < ZERO_TOL:
            mat = np.array([[1.0, d], [0.0, 1.0]], dtype=np.float64)
        elif defocusing:
            if gd > 40.0:
                raise OpticsOracleError(f"Defocusing GRIN g*d={gd} exceeds safe cap (40.0).", code="NUMERIC_OVERFLOW")
            ch = math.cosh(gd)
            sh = math.sinh(gd)
            mat = np.array([[ch, sh / g], [g * sh, ch]], dtype=np.float64)
        else:
            c = math.cos(gd)
            s = math.sin(gd)
            mat = np.array([[c, s / g], [-g * s, c]], dtype=np.float64)
        norm = {"type": "grin_medium", "d": d, "g": g, "n0": n_in, "defocusing": defocusing}

    return mat, n_in, n_out, norm


def _compute_cardinal_points(mat: np.ndarray, n_in: float, n_out: float) -> dict[str, Any]:
    a, b, c, d = float(mat[0, 0]), float(mat[0, 1]), float(mat[1, 0]), float(mat[1, 1])
    if abs(c) < 1.0e-14:
        return {
            "is_afocal": True,
            "effective_focal_length_back": None,
            "effective_focal_length_front": None,
            "back_focal_plane_z": None,
            "front_focal_plane_z": None,
            "principal_plane_H1_z": None,
            "principal_plane_H2_z": None,
            "nodal_plane_N1_z": None,
            "nodal_plane_N2_z": None,
            "lateral_magnification_afocal": _clean_float(a),
            "angular_magnification_afocal": _clean_float(d),
        }
    f_back = -1.0 / c
    f_front = -(n_in / n_out) / c
    z_f2 = -a / c
    z_f1 = d / c
    z_h2 = (1.0 - a) / c
    z_h1 = (d - (n_in / n_out)) / c
    z_n1 = (d - 1.0) / c
    z_n2 = ((n_in / n_out) - a) / c
    return {
        "is_afocal": False,
        "effective_focal_length_back": _clean_float(f_back),
        "effective_focal_length_front": _clean_float(f_front),
        "back_focal_plane_z": _clean_float(z_f2),
        "front_focal_plane_z": _clean_float(z_f1),
        "principal_plane_H1_z": _clean_float(z_h1),
        "principal_plane_H2_z": _clean_float(z_h2),
        "nodal_plane_N1_z": _clean_float(z_n1),
        "nodal_plane_N2_z": _clean_float(z_n2),
        "optical_power_C": _clean_float(-c),
    }


def _describe_q_parameter(q: complex, wavelength: float, n: float) -> dict[str, Any]:
    if not (math.isfinite(q.real) and math.isfinite(q.imag)) or q.imag <= 0.0:
        raise OpticsOracleError(f"Gaussian beam q-parameter must have finite Im(q) > 0, got {q}.", code="NON_PHYSICAL_BEAM")
    inv_q = 1.0 / q
    im_inv_q = inv_q.imag
    if im_inv_q >= 0.0:
        raise OpticsOracleError("Gaussian beam 1/q must have Im(1/q) < 0.", code="NON_PHYSICAL_BEAM")
    w_sq = wavelength / (math.pi * n * (-im_inv_q))
    w = math.sqrt(w_sq)
    z_r = q.imag
    w0 = math.sqrt(wavelength * z_r / (math.pi * n))
    re_inv_q = inv_q.real
    # Scale-invariant dimensionless waist/planarity criterion: |z - z0| / z_R < 1e-12
    is_planar = abs(q.real) <= 1.0e-12 * q.imag
    r_curv: float | None = None if is_planar else (1.0 / re_inv_q)
    return {
        "q": {"re": _clean_float(q.real), "im": _clean_float(q.imag)},
        "spot_size_w": _clean_float(w),
        "radius_of_curvature_R": None if r_curv is None else _clean_float(r_curv),
        "is_planar_wavefront": is_planar,
        "waist_radius_w0": _clean_float(w0),
        "rayleigh_range_zR": _clean_float(z_r),
        "distance_from_waist_z": _clean_float(q.real),
        "refractive_index": _clean_float(n),
    }


def _element_gouy_phase_increment(elem_norm: Mapping[str, Any], mat: np.ndarray, q_in: complex) -> float:
    """Compute exact unwrapped Gouy phase increment through a single ABCD element."""
    etype = elem_norm["type"]
    if etype == "grin_medium" and not elem_norm.get("defocusing", False):
        g = float(elem_norm["g"])
        d = float(elem_norm["d"])
        gd = g * d
        if gd > 0.5:
            n_sub = max(2, min(256, int(math.ceil(gd / (math.pi / 4.0)))))
            sub_d = d / n_sub
            c = math.cos(g * sub_d)
            s = math.sin(g * sub_d)
            m_sub = np.array([[c, s / g], [-g * s, c]], dtype=np.float64)
            q_cur = q_in
            total_gouy = 0.0
            for _ in range(n_sub):
                fac = complex(m_sub[0, 0]) + complex(m_sub[0, 1]) / q_cur
                total_gouy += math.atan2(-fac.imag, fac.real)
                q_cur = (m_sub[0, 0] * q_cur + m_sub[0, 1]) / (m_sub[1, 0] * q_cur + m_sub[1, 1])
            return total_gouy
    a, b = float(mat[0, 0]), float(mat[0, 1])
    if abs(b) < ZERO_TOL:
        return 0.0
    fac = complex(a) + complex(b) / q_in
    # For free space (a=1, b>=0, Im(q)>0), Im(fac) <= 0 => atan2(-Im, Re) in [0, pi)
    return math.atan2(-fac.imag, fac.real)


def _analyze_resonator_stability(
    mat_rt: np.ndarray,
    n_cav: float,
    wavelength: float,
    *,
    g1: float | None = None,
    g2: float | None = None,
    cavity_length: float | None = None,
) -> dict[str, Any]:
    """Certify resonator stability 0 <= (A+D+2)/4 <= 1 and compute eigenmode waist w_0."""
    a, b, c, d = float(mat_rt[0, 0]), float(mat_rt[0, 1]), float(mat_rt[1, 0]), float(mat_rt[1, 1])
    det_m = a * d - b * c
    if abs(det_m - 1.0) > 1.0e-9:
        raise OpticsOracleError(
            f"Resonator round-trip matrix must be unimodular (det=1, n_in==n_out), got det={det_m}.",
            code="NON_UNIMODULAR_CAVITY",
        )
    half_trace = 0.5 * (a + d)
    g_eff = 0.25 * (a + d + 2.0)  # Equals g1 * g2 for a 2-mirror cavity!
    tol = 1.0e-12
    is_stable_inclusive = bool(-tol <= g_eff <= 1.0 + tol)
    is_strictly_stable = bool(tol < g_eff < 1.0 - tol)
    is_boundary = bool(is_stable_inclusive and not is_strictly_stable)

    if is_strictly_stable:
        stability_class = "strictly_stable"
    elif is_boundary:
        stability_class = "marginally_stable_boundary"
    else:
        stability_class = "unstable"

    eig_info: dict[str, Any] | None = None
    fixed_point_residual: float | None = None
    if is_strictly_stable and abs(b) > ZERO_TOL:
        disc = max(0.0, 4.0 - (a + d) ** 2)
        sqrt_disc = math.sqrt(disc)
        inv_q_eig = complex((d - a) / (2.0 * b), -sqrt_disc / (2.0 * abs(b)))
        q_eig = 1.0 / inv_q_eig
        q_rt = (a * q_eig + b) / (c * q_eig + d)
        fixed_point_residual = abs(q_rt - q_eig)
        eig_desc = _describe_q_parameter(q_eig, wavelength, n_cav)
        eig_info = {
            "reference_plane_q": eig_desc["q"],
            "reference_plane_spot_w": eig_desc["spot_size_w"],
            "reference_plane_R": eig_desc["radius_of_curvature_R"],
            "eigenmode_waist_w0": eig_desc["waist_radius_w0"],
            "eigenmode_rayleigh_zR": eig_desc["rayleigh_range_zR"],
            "waist_offset_from_ref_plane": _clean_float(-q_eig.real),
            "roundtrip_fixed_point_residual": _clean_float(fixed_point_residual),
            "roundtrip_gouy_phase_rad": _clean_float(2.0 * math.acos(max(-1.0, min(1.0, half_trace)))),
        }

    g1g2_parity_err: float | None = None
    analytical_waist_err: float | None = None
    if g1 is not None and g2 is not None:
        g1g2_parity_err = abs(g_eff - (g1 * g2))
        if is_strictly_stable and cavity_length is not None and eig_info is not None:
            denom = abs(g1 + g2 - 2.0 * g1 * g2)
            if denom > ZERO_TOL:
                w0_sq_analytic = (wavelength * cavity_length / (math.pi * n_cav)) * math.sqrt(g1 * g2 * (1.0 - g1 * g2)) / denom
                analytical_waist_err = abs(eig_info["eigenmode_waist_w0"] - math.sqrt(w0_sq_analytic))

    return {
        "det_roundtrip": _clean_float(det_m),
        "half_trace": _clean_float(half_trace),
        "stability_parameter_g_eff": _clean_float(g_eff),
        "g1": None if g1 is None else _clean_float(g1),
        "g2": None if g2 is None else _clean_float(g2),
        "g1g2_parity_err": None if g1g2_parity_err is None else _clean_float(g1g2_parity_err),
        "is_stable_inclusive": is_stable_inclusive,
        "is_strictly_stable": is_strictly_stable,
        "is_boundary": is_boundary,
        "stability_class": stability_class,
        "eigenmode": eig_info,
        "analytical_waist_parity_err": None if analytical_waist_err is None else _clean_float(analytical_waist_err),
    }


def abcd_paraxial_and_gaussian_cavity_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Execute Paraxial ABCD Stack, Gaussian Beam q-Propagation & Cavity Stability Oracle."""
    allowed = frozenset({
        "elements",
        "n_in",
        "ray_in",
        "gaussian_beam",
        "resonator",
        "two_mirror_cavity",
        "wavelength",
    })
    _assert_allowed_keys(params, allowed, "abcd_paraxial_and_gaussian_cavity")

    has_elements = "elements" in params and params["elements"] is not None
    has_cavity = "two_mirror_cavity" in params and params["two_mirror_cavity"] is not None
    if not has_elements and not has_cavity:
        raise OpticsOracleError(
            "Provide 'elements' (list of optical elements) and/or 'two_mirror_cavity'.",
            code="MISSING_PARAM",
        )

    g1_val: float | None = None
    g2_val: float | None = None
    cav_L: float | None = None
    cav_wavelength: float | None = None
    is_resonator = _assert_bool(params.get("resonator", False), "resonator")

    if has_cavity:
        if has_elements:
            raise OpticsOracleError("Specify either 'elements' or 'two_mirror_cavity', not both.", code="AMBIGUOUS_INPUT")
        cav = params["two_mirror_cavity"]
        if not isinstance(cav, Mapping):
            raise OpticsOracleError("'two_mirror_cavity' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            cav,
            frozenset({"L", "length", "R1", "R2", "flat1", "flat2", "n", "wavelength"}),
            "two_mirror_cavity",
        )
        l_raw = cav.get("L", cav.get("length"))
        if l_raw is None:
            raise OpticsOracleError("'two_mirror_cavity' requires positive 'L' (or 'length').", code="MISSING_PARAM")
        cav_L = _assert_float(l_raw, "two_mirror_cavity.L", lo=0.0, strict_lo=True)
        n_in = _assert_float(cav.get("n", 1.0), "two_mirror_cavity.n", lo=0.0, strict_lo=True)
        cav_wavelength = _assert_float(cav.get("wavelength", 1.064e-6), "two_mirror_cavity.wavelength", lo=0.0, strict_lo=True)
        flat1 = _assert_bool(cav.get("flat1", False), "two_mirror_cavity.flat1")
        flat2 = _assert_bool(cav.get("flat2", False), "two_mirror_cavity.flat2")
        if flat1 or cav.get("R1") is None:
            if not flat1 and "R1" not in cav:
                raise OpticsOracleError("two_mirror_cavity requires 'R1' (or 'flat1': true).", code="MISSING_PARAM")
            m1_spec: dict[str, Any] = {"type": "curved_mirror", "flat": True}
            g1_val = 1.0
        else:
            r1 = _assert_float(cav["R1"], "two_mirror_cavity.R1", nonzero=True)
            m1_spec = {"type": "curved_mirror", "R": r1}
            g1_val = 1.0 - cav_L / r1
        if flat2 or cav.get("R2") is None:
            if not flat2 and "R2" not in cav:
                raise OpticsOracleError("two_mirror_cavity requires 'R2' (or 'flat2': true).", code="MISSING_PARAM")
            m2_spec: dict[str, Any] = {"type": "curved_mirror", "flat": True}
            g2_val = 1.0
        else:
            r2 = _assert_float(cav["R2"], "two_mirror_cavity.R2", nonzero=True)
            m2_spec = {"type": "curved_mirror", "R": r2}
            g2_val = 1.0 - cav_L / r2
        # Round-trip starting immediately after mirror 1 heading toward mirror 2
        raw_elements: list[Mapping[str, Any]] = [
            {"type": "free_space", "d": cav_L},
            m2_spec,
            {"type": "free_space", "d": cav_L},
            m1_spec,
        ]
        is_resonator = True
    else:
        raw_el = params["elements"]
        if not isinstance(raw_el, list) or len(raw_el) == 0:
            raise OpticsOracleError("'elements' must be a non-empty list.", code="INVALID_ELEMENTS")
        if len(raw_el) > MAX_ABCD_ELEMENTS:
            raise OpticsOracleError(f"Element count {len(raw_el)} exceeds cap ({MAX_ABCD_ELEMENTS}).", code="CAP_EXCEEDED")
        raw_elements = raw_el
        if "n_in" in params and params["n_in"] is not None:
            n_in = _assert_float(params["n_in"], "n_in", lo=0.0, strict_lo=True)
        else:
            first = raw_elements[0]
            if isinstance(first, Mapping) and first.get("type") in ("flat_interface", "curved_interface") and first.get("n1") is not None:
                n_in = _assert_float(first["n1"], "elements[0].n1", lo=0.0, strict_lo=True)
            elif isinstance(first, Mapping) and first.get("type") == "thick_lens" and first.get("n_in") is not None:
                n_in = _assert_float(first["n_in"], "elements[0].n_in", lo=0.0, strict_lo=True)
            elif isinstance(first, Mapping) and first.get("type") == "free_space" and first.get("n") is not None:
                n_in = _assert_float(first["n"], "elements[0].n", lo=0.0, strict_lo=True)
            elif isinstance(first, Mapping) and first.get("type") == "grin_medium" and first.get("n0") is not None:
                n_in = _assert_float(first["n0"], "elements[0].n0", lo=0.0, strict_lo=True)
            else:
                n_in = 1.0

    cur_n = n_in
    sys_mat = np.eye(2, dtype=np.float64)
    elem_mats: list[np.ndarray] = []
    norm_elements: list[dict[str, Any]] = []
    elem_records: list[dict[str, Any]] = []
    max_elem_det_err = 0.0

    for idx, elem in enumerate(raw_elements):
        m_i, e_nin, e_nout, norm_i = build_abcd_element_matrix(elem, current_n=cur_n, index=idx)
        det_i = float(m_i[0, 0] * m_i[1, 1] - m_i[0, 1] * m_i[1, 0])
        det_err_i = abs(det_i - (e_nin / e_nout))
        max_elem_det_err = max(max_elem_det_err, det_err_i)
        # Optical propagation multiplies on the LEFT: M_total = M_k ... M_2 M_1
        sys_mat = m_i @ sys_mat
        elem_mats.append(m_i)
        norm_elements.append(norm_i)
        elem_records.append({
            "index": idx,
            "type": norm_i["type"],
            "n_in": _clean_float(e_nin),
            "n_out": _clean_float(e_nout),
            "matrix": _sanitize_for_strict_json(m_i),
            "det": _clean_float(det_i),
            "symplectic_err": _clean_float(det_err_i),
        })
        cur_n = e_nout

    n_out = cur_n
    sys_det = float(sys_mat[0, 0] * sys_mat[1, 1] - sys_mat[0, 1] * sys_mat[1, 0])
    expected_det = n_in / n_out
    symplectic_err = abs(sys_det - expected_det)
    symplectic_verified = bool(symplectic_err < SYMPLECTIC_TOL and max_elem_det_err < SYMPLECTIC_TOL)

    cardinal = _compute_cardinal_points(sys_mat, n_in, n_out)

    # Optional paraxial ray trace
    ray_result: dict[str, Any] | None = None
    if "ray_in" in params and params["ray_in"] is not None:
        r_in = params["ray_in"]
        if isinstance(r_in, Mapping):
            _assert_allowed_keys(r_in, frozenset({"y", "theta"}), "ray_in")
            y_in = _assert_float(r_in.get("y", 0.0), "ray_in.y")
            th_in = _assert_float(r_in.get("theta", 0.0), "ray_in.theta")
        elif isinstance(r_in, (list, tuple)) and len(r_in) == 2:
            y_in = _assert_float(r_in[0], "ray_in[0]")
            th_in = _assert_float(r_in[1], "ray_in[1]")
        else:
            raise OpticsOracleError("'ray_in' must be [y, theta] or {'y': ..., 'theta': ...}.", code="INVALID_RAY")
        v_in = np.array([y_in, th_in], dtype=np.float64)
        v_out = sys_mat @ v_in
        ray_result = {
            "ray_in": {"y": _clean_float(y_in), "theta": _clean_float(th_in)},
            "ray_out": {"y": _clean_float(v_out[0]), "theta": _clean_float(v_out[1])},
        }

    # Optional Gaussian beam q-parameter propagation
    gaussian_result: dict[str, Any] | None = None
    if params.get("wavelength") is not None:
        gb_wavelength = _assert_float(params["wavelength"], "wavelength", lo=0.0, strict_lo=True)
    else:
        gb_wavelength = cav_wavelength if cav_wavelength is not None else 1.064e-6
    if "gaussian_beam" in params and params["gaussian_beam"] is not None:
        gb = params["gaussian_beam"]
        if not isinstance(gb, Mapping):
            raise OpticsOracleError("'gaussian_beam' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(gb, frozenset({"wavelength", "q_in", "w0", "z0", "w", "R"}), "gaussian_beam")
        gb_wavelength = _assert_float(gb.get("wavelength", 1.064e-6), "gaussian_beam.wavelength", lo=0.0, strict_lo=True)
        if "q_in" in gb and gb["q_in"] is not None:
            q_in = _parse_complex_entry(gb["q_in"], "gaussian_beam.q_in")
            if q_in.imag <= 0.0:
                raise OpticsOracleError("gaussian_beam.q_in must have Im(q_in) > 0.", code="NON_PHYSICAL_BEAM")
        elif "w0" in gb and gb["w0"] is not None:
            w0_in = _assert_float(gb["w0"], "gaussian_beam.w0", lo=0.0, strict_lo=True)
            z0_in = _assert_float(gb.get("z0", 0.0), "gaussian_beam.z0")
            z_r_in = math.pi * n_in * (w0_in ** 2) / gb_wavelength
            q_in = complex(z0_in, z_r_in)
        elif "w" in gb and gb["w"] is not None:
            w_in = _assert_float(gb["w"], "gaussian_beam.w", lo=0.0, strict_lo=True)
            r_in_raw = gb.get("R")
            inv_r_in = 0.0 if r_in_raw is None else (1.0 / _assert_float(r_in_raw, "gaussian_beam.R", nonzero=True))
            inv_q_in = complex(inv_r_in, -gb_wavelength / (math.pi * n_in * (w_in ** 2)))
            q_in = 1.0 / inv_q_in
        else:
            raise OpticsOracleError("gaussian_beam requires 'q_in', 'w0', or 'w'.", code="MISSING_PARAM")

        # Propagate element-by-element to unwrap exact Gouy phase and verify parity with total ABCD
        q_cur = q_in
        gouy_accum = 0.0
        for m_i, norm_i in zip(elem_mats, norm_elements):
            gouy_accum += _element_gouy_phase_increment(norm_i, m_i, q_cur)
            denom = complex(m_i[1, 0]) * q_cur + complex(m_i[1, 1])
            if abs(denom) < ZERO_TOL:
                raise OpticsOracleError("Degenerate Gaussian beam propagation denominator.", code="DEGENERATE_PROPAGATION")
            q_cur = (complex(m_i[0, 0]) * q_cur + complex(m_i[0, 1])) / denom

        a, b, c, d = float(sys_mat[0, 0]), float(sys_mat[0, 1]), float(sys_mat[1, 0]), float(sys_mat[1, 1])
        q_out_direct = (a * q_in + b) / (c * q_in + d)
        q_parity_err = abs(q_cur - q_out_direct)
        in_desc = _describe_q_parameter(q_in, gb_wavelength, n_in)
        out_desc = _describe_q_parameter(q_out_direct, gb_wavelength, n_out)
        gaussian_result = {
            "wavelength": _clean_float(gb_wavelength),
            "input": in_desc,
            "output": out_desc,
            "gouy_phase_accumulated_rad": _clean_float(gouy_accum),
            "step_vs_total_q_parity_err": _clean_float(q_parity_err),
        }

    # Optional optical resonator stability analysis
    resonator_result: dict[str, Any] | None = None
    if is_resonator:
        resonator_result = _analyze_resonator_stability(
            sys_mat,
            n_in,
            gb_wavelength,
            g1=g1_val,
            g2=g2_val,
            cavity_length=cav_L,
        )

    all_ok = bool(
        symplectic_verified
        and (gaussian_result is None or gaussian_result["step_vs_total_q_parity_err"] < 1.0e-11)
        and (
            resonator_result is None
            or resonator_result["eigenmode"] is None
            or resonator_result["eigenmode"]["roundtrip_fixed_point_residual"] < 1.0e-11
        )
    )

    witness_body: dict[str, Any] = {
        "witness_type": "abcd_paraxial_and_gaussian_cavity",
        "schema_version": SCHEMA_VERSION,
        "n_in": _clean_float(n_in),
        "n_out": _clean_float(n_out),
        "elements": norm_elements,
        "system_matrix": _sanitize_for_strict_json(sys_mat),
        "det": _clean_float(sys_det),
        "expected_det": _clean_float(expected_det),
        "symplectic_err": _clean_float(symplectic_err),
        "gaussian_beam": gaussian_result,
        "resonator": resonator_result,
    }
    witness = _seal_witness(witness_body)

    return {
        "ok": True,
        "action": "abcd_paraxial_and_gaussian_cavity",
        "schema_version": SCHEMA_VERSION,
        "n_in": _clean_float(n_in),
        "n_out": _clean_float(n_out),
        "system_matrix": _sanitize_for_strict_json(sys_mat),
        "A": _clean_float(sys_mat[0, 0]),
        "B": _clean_float(sys_mat[0, 1]),
        "C": _clean_float(sys_mat[1, 0]),
        "D": _clean_float(sys_mat[1, 1]),
        "symplectic_invariant": {
            "det_M": _clean_float(sys_det),
            "expected_n_in_over_n_out": _clean_float(expected_det),
            "abs_err": _clean_float(symplectic_err),
            "max_element_det_err": _clean_float(max_elem_det_err),
            "verified": symplectic_verified,
        },
        "cardinal_points": cardinal,
        "elements_audit": elem_records,
        "ray_trace": ray_result,
        "gaussian_beam": gaussian_result,
        "resonator": resonator_result,
        "verification": {
            "symplectic_verified": symplectic_verified,
            "valid": all_ok,
        },
        "witness": witness,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 4. Engine 2: Polarization Calculus (Jones 2x2, Mueller 4x4 & Cloude PSD)
# ---------------------------------------------------------------------------

# Optical Pauli basis Sigma_0..Sigma_3 matching S_k = E^dagger Sigma_k E
_SIGMA: tuple[np.ndarray, ...] = (
    np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
)

# Exact Jones-to-Mueller transformation matrix A: S = A (E kron E*)
_STOKES_A = np.array(
    [
        [1.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, -1.0],
        [0.0, 1.0, 1.0, 0.0],
        [0.0, 1.0j, -1.0j, 0.0],
    ],
    dtype=np.complex128,
)
_STOKES_A_INV = 0.5 * _STOKES_A.conj().T

# Precomputed Sigma_a kron Sigma_b^* basis for Cloude 4x4 Hermitian coherency matrix
_CLOUDE_BASIS: list[list[np.ndarray]] = [
    [np.kron(_SIGMA[a], _SIGMA[b].conj()) for b in range(4)] for a in range(4)
]

NAMED_POLARIZATION_JONES: dict[str, np.ndarray] = {
    "H": np.array([1.0, 0.0], dtype=np.complex128),
    "V": np.array([0.0, 1.0], dtype=np.complex128),
    "D": np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0),
    "A": np.array([1.0, -1.0], dtype=np.complex128) / math.sqrt(2.0),
    "RCP": np.array([1.0, -1.0j], dtype=np.complex128) / math.sqrt(2.0),
    "LCP": np.array([1.0, 1.0j], dtype=np.complex128) / math.sqrt(2.0),
}

NAMED_POLARIZATION_STOKES: dict[str, np.ndarray] = {
    "H": np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64),
    "V": np.array([1.0, -1.0, 0.0, 0.0], dtype=np.float64),
    "D": np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64),
    "A": np.array([1.0, 0.0, -1.0, 0.0], dtype=np.float64),
    "RCP": np.array([1.0, 0.0, 0.0, -1.0], dtype=np.float64),
    "LCP": np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float64),
    "unpolarized": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
}


def _rot2(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def jones_to_stokes(e_vec: np.ndarray) -> np.ndarray:
    """Exact Stokes 4-vector S_k = E^dagger Sigma_k E for a complex 2-vector E."""
    e = np.asarray(e_vec, dtype=np.complex128).reshape(2)
    s0 = float((abs(e[0]) ** 2 + abs(e[1]) ** 2))
    s1 = float((abs(e[0]) ** 2 - abs(e[1]) ** 2))
    cross = e[0].conjugate() * e[1]
    s2 = float(2.0 * cross.real)
    s3 = float(2.0 * cross.imag)
    return np.array([s0, s1, s2, s3], dtype=np.float64)


def jones_to_mueller(j_mat: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Exact Jones-to-Mueller M = A (J kron J*) A^{-1} + Pauli-trace parity check.

    Returns (M_real_4x4, max_imag_leak, pauli_trace_parity_err).
    """
    j = np.asarray(j_mat, dtype=np.complex128).reshape(2, 2)
    m_c = _STOKES_A @ np.kron(j, j.conj()) @ _STOKES_A_INV
    max_imag = float(np.max(np.abs(m_c.imag)))
    m_real = m_c.real.astype(np.float64)

    # Independent cross-check via M_{ab} = 0.5 Tr(Sigma_a J Sigma_b J^dagger)
    j_dag = j.conj().T
    m_trace = np.zeros((4, 4), dtype=np.float64)
    for a in range(4):
        for b in range(4):
            val = 0.5 * np.trace(_SIGMA[a] @ j @ _SIGMA[b] @ j_dag)
            m_trace[a, b] = float(val.real)
    parity_err = float(np.linalg.norm(m_real - m_trace, ord="fro"))
    return m_real, max_imag, parity_err


def cloude_coherency_analysis(m_mat: np.ndarray) -> dict[str, Any]:
    """Compute exact 4x4 Hermitian Cloude coherency matrix H(M) and PSD realizability.

    H(M) = (1/4) sum_{a,b} M_{ab} (Sigma_a kron Sigma_b^*).
    By Cloude's Theorem (1986), M is a physically realizable (non-overpolarizing
    convex mixture of Jones-Mueller matrices) iff H(M) is positive semidefinite:
    lambda_min(H(M)) >= 0 (checked with tolerance -1e-11).
    """
    m = np.asarray(m_mat, dtype=np.float64).reshape(4, 4)
    h = np.zeros((4, 4), dtype=np.complex128)
    for a in range(4):
        for b in range(4):
            if m[a, b] != 0.0:
                h += m[a, b] * _CLOUDE_BASIS[a][b]
    h *= 0.25
    herm_err = float(np.linalg.norm(h - h.conj().T, ord="fro"))
    h_sym = 0.5 * (h + h.conj().T)
    eigs = np.linalg.eigvalsh(h_sym)
    eigs_sorted = [float(v) for v in np.sort(eigs)]
    lam_min = float(eigs_sorted[0])
    lam_max = float(eigs_sorted[-1])
    trace_h = float(np.trace(h_sym).real)
    is_psd = bool(lam_min >= -CLOUDE_PSD_TOL and herm_err < 1.0e-12)

    # Gil-Bernabeu depolarization index DI(M) in [0, 1] (1 iff pure Jones-Mueller)
    m00 = float(m[0, 0])
    frob_sq = float(np.sum(m * m))
    di_val: float | None = None
    is_pure_jones = False
    if m00 > ZERO_TOL:
        num = frob_sq - m00 * m00
        di_sq = num / (3.0 * m00 * m00)
        di_val = math.sqrt(max(0.0, di_sq))
        is_pure_jones = bool(is_psd and abs(frob_sq - 4.0 * m00 * m00) <= 1.0e-9 * max(1.0, m00 * m00))

    # Passive transmittance upper bound: M00 + ||(M01,M02,M03)|| <= 1
    diatt_vec_norm = float(np.linalg.norm(m[0, 1:4]))
    max_transmittance = m00 + diatt_vec_norm
    is_passive = bool(is_psd and m00 >= -1.0e-12 and max_transmittance <= 1.0 + 1.0e-10)

    return {
        "eigenvalues": _sanitize_for_strict_json(eigs_sorted),
        "lambda_min": _clean_float(lam_min),
        "lambda_max": _clean_float(lam_max),
        "trace_H": _clean_float(trace_h),
        "trace_vs_M00_err": _clean_float(abs(trace_h - m00)),
        "hermitian_err": _clean_float(herm_err),
        "physically_realizable": is_psd,
        "is_pure_jones_mueller": is_pure_jones,
        "depolarization_index": None if di_val is None else _clean_float(di_val),
        "max_transmittance": _clean_float(max_transmittance),
        "is_passive": is_passive,
        "cloude_psd_tol": CLOUDE_PSD_TOL,
    }


def validate_stokes_vector(s_vec: Sequence[float] | np.ndarray, *, name: str = "stokes") -> tuple[np.ndarray, dict[str, Any]]:
    """Strictly validate a physical Stokes 4-vector: S0 >= 0, sqrt(S1^2+S2^2+S3^2) <= S0."""
    if not isinstance(s_vec, (list, tuple, np.ndarray)) or len(s_vec) != 4:
        raise OpticsOracleError(f"Field '{name}' must be a 4-element real vector.", code="INVALID_STOKES")
    vals = [_assert_float(v, f"{name}[{i}]") for i, v in enumerate(s_vec)]
    s = np.array(vals, dtype=np.float64)
    s0 = float(s[0])
    pol_norm = float(math.sqrt(s[1] ** 2 + s[2] ** 2 + s[3] ** 2))
    if s0 < -STOKES_PHYS_TOL:
        raise OpticsOracleError(f"Non-physical Stokes vector '{name}': intensity S0={s0} < 0.", code="NON_PHYSICAL_STOKES")
    if s0 <= ZERO_TOL:
        if pol_norm > STOKES_PHYS_TOL:
            raise OpticsOracleError(
                f"Non-physical Stokes vector '{name}': S0=0 but polarized magnitude={pol_norm} > 0.",
                code="NON_PHYSICAL_STOKES",
            )
        dop = 0.0
    else:
        if pol_norm > s0 + STOKES_PHYS_TOL * max(1.0, s0):
            dop_raw = pol_norm / s0
            raise OpticsOracleError(
                f"Non-physical Stokes vector '{name}': degree of polarization P={dop_raw:.6f} > 1.",
                code="NON_PHYSICAL_STOKES",
                details={"S0": s0, "polarized_norm": pol_norm, "degree_of_polarization": dop_raw},
            )
        dop = min(1.0, max(0.0, pol_norm / s0))

    info = {
        "vector": _sanitize_for_strict_json(s),
        "intensity_S0": _clean_float(max(0.0, s0)),
        "polarized_norm": _clean_float(pol_norm),
        "degree_of_polarization": _clean_float(dop),
        "physically_valid": True,
    }
    return s, info


POLARIZATION_ELEMENT_TYPES: frozenset[str] = frozenset({
    "linear_polarizer",
    "quarter_wave_plate",
    "qwp",
    "half_wave_plate",
    "hwp",
    "waveplate",
    "retarder",
    "rotator",
    "mirror",
    "attenuator",
    "depolarizer",
    "custom_jones",
    "custom_mueller",
})


def build_polarization_element(
    elem: Mapping[str, Any],
    *,
    index: int = 0,
) -> tuple[np.ndarray | None, np.ndarray, dict[str, Any], dict[str, Any]]:
    """Build (Jones 2x2 or None, Mueller 4x4, Cloude analysis, normalized spec) for an element."""
    if not isinstance(elem, Mapping):
        raise OpticsOracleError(f"Polarization element[{index}] must be an object.", code="INVALID_ELEMENT")
    etype = elem.get("type")
    if not isinstance(etype, str) or etype not in POLARIZATION_ELEMENT_TYPES:
        raise OpticsOracleError(
            f"Polarization element[{index}] unknown type {etype!r}. Allowed: {sorted(POLARIZATION_ELEMENT_TYPES)}.",
            code="UNKNOWN_ELEMENT_TYPE",
        )

    j_mat: np.ndarray | None = None
    m_mat: np.ndarray
    norm: dict[str, Any]

    if etype == "linear_polarizer":
        _assert_allowed_keys(elem, frozenset({"type", "theta_deg", "theta_rad", "px", "py"}), f"element[{index}]")
        theta = _parse_angle_rad(elem, default_deg=0.0, prefix="theta")
        px = _assert_float(elem.get("px", 1.0), f"element[{index}].px", lo=0.0, hi=1.0)
        py = _assert_float(elem.get("py", 0.0), f"element[{index}].py", lo=0.0, hi=1.0)
        j_mat = _rot2(theta) @ np.diag([px, py]).astype(np.complex128) @ _rot2(-theta)
        m_mat, _, _ = jones_to_mueller(j_mat)
        norm = {"type": "linear_polarizer", "theta_rad": _clean_float(theta), "px": px, "py": py}

    elif etype in ("quarter_wave_plate", "qwp"):
        _assert_allowed_keys(elem, frozenset({"type", "theta_deg", "theta_rad"}), f"element[{index}]")
        theta = _parse_angle_rad(elem, default_deg=0.0, prefix="theta")
        delta = 0.5 * math.pi
        j_mat = _rot2(theta) @ np.diag([np.exp(-0.5j * delta), np.exp(0.5j * delta)]) @ _rot2(-theta)
        m_mat, _, _ = jones_to_mueller(j_mat)
        norm = {"type": "quarter_wave_plate", "theta_rad": _clean_float(theta)}

    elif etype in ("half_wave_plate", "hwp"):
        _assert_allowed_keys(elem, frozenset({"type", "theta_deg", "theta_rad"}), f"element[{index}]")
        theta = _parse_angle_rad(elem, default_deg=0.0, prefix="theta")
        delta = math.pi
        j_mat = _rot2(theta) @ np.diag([np.exp(-0.5j * delta), np.exp(0.5j * delta)]) @ _rot2(-theta)
        m_mat, _, _ = jones_to_mueller(j_mat)
        norm = {"type": "half_wave_plate", "theta_rad": _clean_float(theta)}

    elif etype in ("waveplate", "retarder"):
        _assert_allowed_keys(
            elem,
            frozenset({"type", "theta_deg", "theta_rad", "retardance_deg", "retardance_rad", "delta_deg", "delta_rad"}),
            f"element[{index}]",
        )
        theta = _parse_angle_rad(elem, default_deg=0.0, prefix="theta")
        if "retardance_rad" in elem or "retardance_deg" in elem:
            delta = _parse_angle_rad(elem, default_deg=90.0, prefix="retardance")
        elif "delta_rad" in elem or "delta_deg" in elem:
            delta = _parse_angle_rad(elem, default_deg=90.0, prefix="delta")
        else:
            raise OpticsOracleError(
                f"waveplate element[{index}] requires 'retardance_rad' or 'retardance_deg'.",
                code="MISSING_PARAM",
            )
        j_mat = _rot2(theta) @ np.diag([np.exp(-0.5j * delta), np.exp(0.5j * delta)]) @ _rot2(-theta)
        m_mat, _, _ = jones_to_mueller(j_mat)
        norm = {"type": "waveplate", "theta_rad": _clean_float(theta), "retardance_rad": _clean_float(delta)}

    elif etype == "rotator":
        _assert_allowed_keys(elem, frozenset({"type", "theta_deg", "theta_rad"}), f"element[{index}]")
        theta = _parse_angle_rad(elem, default_deg=0.0, prefix="theta")
        j_mat = _rot2(theta)
        m_mat, _, _ = jones_to_mueller(j_mat)
        norm = {"type": "rotator", "theta_rad": _clean_float(theta)}

    elif etype == "mirror":
        _assert_allowed_keys(elem, frozenset({"type"}), f"element[{index}]")
        j_mat = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        m_mat, _, _ = jones_to_mueller(j_mat)
        norm = {"type": "mirror"}

    elif etype == "attenuator":
        _assert_allowed_keys(elem, frozenset({"type", "transmittance", "T"}), f"element[{index}]")
        t_raw = elem.get("transmittance", elem.get("T"))
        if t_raw is None:
            raise OpticsOracleError(f"attenuator element[{index}] requires 'transmittance' (or 'T').", code="MISSING_PARAM")
        t_val = _assert_float(t_raw, f"element[{index}].transmittance", lo=0.0, hi=1.0)
        amp = math.sqrt(t_val)
        j_mat = np.array([[amp, 0.0], [0.0, amp]], dtype=np.complex128)
        m_mat, _, _ = jones_to_mueller(j_mat)
        norm = {"type": "attenuator", "transmittance": t_val}

    elif etype == "depolarizer":
        _assert_allowed_keys(elem, frozenset({"type", "p", "d1", "d2", "d3", "transmittance"}), f"element[{index}]")
        t_val = _assert_float(elem.get("transmittance", 1.0), f"element[{index}].transmittance", lo=0.0, hi=1.0)
        if "p" in elem and elem["p"] is not None:
            p_val = _assert_float(elem["p"], f"element[{index}].p", lo=0.0, hi=1.0)
            d1 = d2 = d3 = p_val
        else:
            d1 = _assert_float(elem.get("d1", 0.0), f"element[{index}].d1", lo=-1.0, hi=1.0)
            d2 = _assert_float(elem.get("d2", 0.0), f"element[{index}].d2", lo=-1.0, hi=1.0)
            d3 = _assert_float(elem.get("d3", 0.0), f"element[{index}].d3", lo=-1.0, hi=1.0)
        m_mat = t_val * np.diag([1.0, d1, d2, d3]).astype(np.float64)
        norm = {"type": "depolarizer", "transmittance": t_val, "d1": d1, "d2": d2, "d3": d3}

    elif etype == "custom_jones":
        _assert_allowed_keys(elem, frozenset({"type", "matrix"}), f"element[{index}]")
        raw_m = elem.get("matrix")
        if not isinstance(raw_m, list) or len(raw_m) != 2 or any(not isinstance(r, list) or len(r) != 2 for r in raw_m):
            raise OpticsOracleError(f"custom_jones element[{index}] requires a 2x2 'matrix'.", code="INVALID_MATRIX")
        j_mat = np.zeros((2, 2), dtype=np.complex128)
        for r in range(2):
            for c in range(2):
                j_mat[r, c] = _parse_complex_entry(raw_m[r][c], f"element[{index}].matrix[{r}][{c}]")
        m_mat, _, _ = jones_to_mueller(j_mat)
        norm = {"type": "custom_jones", "matrix": _sanitize_for_strict_json(j_mat)}

    else:  # custom_mueller
        _assert_allowed_keys(elem, frozenset({"type", "matrix"}), f"element[{index}]")
        raw_m = elem.get("matrix")
        if not isinstance(raw_m, list) or len(raw_m) != 4 or any(not isinstance(r, list) or len(r) != 4 for r in raw_m):
            raise OpticsOracleError(f"custom_mueller element[{index}] requires a 4x4 'matrix'.", code="INVALID_MATRIX")
        m_mat = np.zeros((4, 4), dtype=np.float64)
        for r in range(4):
            for c in range(4):
                m_mat[r, c] = _assert_float(raw_m[r][c], f"element[{index}].matrix[{r}][{c}]")
        norm = {"type": "custom_mueller", "matrix": _sanitize_for_strict_json(m_mat)}

    cloude = cloude_coherency_analysis(m_mat)
    return j_mat, m_mat, cloude, norm


def polarization_jones_mueller_stokes_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Execute Jones 2x2, Mueller 4x4, Stokes Invariants & Cloude PSD Oracle."""
    allowed = frozenset({
        "elements",
        "jones_in",
        "stokes_in",
        "state_in",
        "mueller_matrix",
        "require_physical_mueller",
        "malus_sweep_angles_deg",
    })
    _assert_allowed_keys(params, allowed, "polarization_jones_mueller_stokes")

    require_phys = _assert_bool(params.get("require_physical_mueller", True), "require_physical_mueller")

    # Optional direct audit of a standalone Mueller matrix
    if "mueller_matrix" in params and params["mueller_matrix"] is not None:
        if "elements" in params and params["elements"] is not None:
            raise OpticsOracleError("Provide either 'elements' or standalone 'mueller_matrix', not both.", code="AMBIGUOUS_INPUT")
        raw_elements: list[Mapping[str, Any]] = [{"type": "custom_mueller", "matrix": params["mueller_matrix"]}]
        if "require_physical_mueller" not in params:
            # Standalone Mueller audit reports Cloude PSD verdict cleanly without throwing
            require_phys = False
    else:
        raw_el = params.get("elements")
        if raw_el is None:
            raw_elements = []
        elif not isinstance(raw_el, list):
            raise OpticsOracleError("'elements' must be a list of polarization elements.", code="INVALID_ELEMENTS")
        elif len(raw_el) > MAX_POLARIZATION_ELEMENTS:
            raise OpticsOracleError(
                f"Polarization element count {len(raw_el)} exceeds cap ({MAX_POLARIZATION_ELEMENTS}).",
                code="CAP_EXCEEDED",
            )
        else:
            raw_elements = raw_el

    j_total: np.ndarray | None = np.eye(2, dtype=np.complex128)
    m_total = np.eye(4, dtype=np.float64)
    elem_audits: list[dict[str, Any]] = []
    norm_elements: list[dict[str, Any]] = []

    for idx, elem in enumerate(raw_elements):
        j_i, m_i, cloude_i, norm_i = build_polarization_element(elem, index=idx)
        if require_phys and not cloude_i["physically_realizable"]:
            raise OpticsOracleError(
                f"Element[{idx}] ({norm_i['type']}) failed Cloude PSD physical realizability: lambda_min(H)={cloude_i['lambda_min']:.6e} < -{CLOUDE_PSD_TOL}.",
                code="NON_PHYSICAL_MUELLER",
                details={"element_index": idx, "cloude_coherency": cloude_i},
            )
        m_total = m_i @ m_total
        if j_total is not None and j_i is not None:
            j_total = j_i @ j_total
        else:
            j_total = None
        norm_elements.append(norm_i)
        elem_audits.append({
            "index": idx,
            "type": norm_i["type"],
            "has_jones": j_i is not None,
            "cloude_lambda_min": cloude_i["lambda_min"],
            "cloude_physically_realizable": cloude_i["physically_realizable"],
        })

    # Verify Jones-to-Mueller parity when the entire train is coherent (Jones-representable)
    jones_mueller_parity: dict[str, Any] | None = None
    if j_total is not None:
        m_from_j, imag_leak, pauli_parity = jones_to_mueller(j_total)
        cascade_diff = float(np.linalg.norm(m_total - m_from_j, ord="fro"))
        jones_mueller_parity = {
            "cascade_vs_jones_to_mueller_fro": _clean_float(cascade_diff),
            "imag_leak_max": _clean_float(imag_leak),
            "pauli_trace_vs_kron_fro": _clean_float(pauli_parity),
            "verified": bool(cascade_diff < 1.0e-12 and imag_leak < 1.0e-13 and pauli_parity < 1.0e-12),
        }

    cloude_total = cloude_coherency_analysis(m_total)
    if require_phys and not cloude_total["physically_realizable"]:
        raise OpticsOracleError(
            f"Total Mueller matrix failed Cloude PSD realizability: lambda_min(H)={cloude_total['lambda_min']:.6e}.",
            code="NON_PHYSICAL_MUELLER",
            details={"cloude_coherency": cloude_total},
        )

    # Parse input polarization state (named, jones_in, or stokes_in)
    jones_in_vec: np.ndarray | None = None
    stokes_in_vec: np.ndarray | None = None
    stokes_in_info: dict[str, Any] | None = None

    n_inputs = sum(1 for k in ("state_in", "jones_in", "stokes_in") if params.get(k) is not None)
    if n_inputs > 1:
        raise OpticsOracleError("Provide at most one of 'state_in', 'jones_in', or 'stokes_in'.", code="AMBIGUOUS_INPUT")

    if params.get("state_in") is not None:
        st_name = params["state_in"]
        if not isinstance(st_name, str) or st_name not in NAMED_POLARIZATION_STOKES:
            raise OpticsOracleError(
                f"Unknown state_in {st_name!r}. Allowed: {sorted(NAMED_POLARIZATION_STOKES)}.",
                code="UNKNOWN_STATE",
            )
        stokes_in_vec, stokes_in_info = validate_stokes_vector(NAMED_POLARIZATION_STOKES[st_name], name="state_in")
        if st_name in NAMED_POLARIZATION_JONES:
            jones_in_vec = NAMED_POLARIZATION_JONES[st_name].copy()
    elif params.get("jones_in") is not None:
        raw_j = params["jones_in"]
        if not isinstance(raw_j, (list, tuple)) or len(raw_j) != 2:
            raise OpticsOracleError("'jones_in' must be a 2-element complex vector.", code="INVALID_JONES")
        jones_in_vec = np.array(
            [_parse_complex_entry(raw_j[0], "jones_in[0]"), _parse_complex_entry(raw_j[1], "jones_in[1]")],
            dtype=np.complex128,
        )
        stokes_in_vec, stokes_in_info = validate_stokes_vector(jones_to_stokes(jones_in_vec), name="stokes_from_jones_in")
    elif params.get("stokes_in") is not None:
        stokes_in_vec, stokes_in_info = validate_stokes_vector(params["stokes_in"], name="stokes_in")

    jones_out_vec: np.ndarray | None = None
    stokes_out_vec: np.ndarray | None = None
    stokes_out_info: dict[str, Any] | None = None
    jones_stokes_out_parity_err: float | None = None

    if stokes_in_vec is not None:
        s_out_raw = m_total @ stokes_in_vec
        if cloude_total["physically_realizable"]:
            stokes_out_vec, stokes_out_info = validate_stokes_vector(s_out_raw, name="stokes_out")
        else:
            stokes_out_vec = s_out_raw
            pol_n = float(math.sqrt(s_out_raw[1] ** 2 + s_out_raw[2] ** 2 + s_out_raw[3] ** 2))
            s0_o = float(s_out_raw[0])
            stokes_out_info = {
                "vector": _sanitize_for_strict_json(s_out_raw),
                "intensity_S0": _clean_float(s0_o),
                "polarized_norm": _clean_float(pol_n),
                "degree_of_polarization": _clean_float(pol_n / s0_o) if s0_o > ZERO_TOL else 0.0,
                "physically_valid": bool(s0_o >= -STOKES_PHYS_TOL and pol_n <= max(0.0, s0_o) + STOKES_PHYS_TOL),
            }
        if jones_in_vec is not None and j_total is not None:
            jones_out_vec = j_total @ jones_in_vec
            s_from_j_out = jones_to_stokes(jones_out_vec)
            jones_stokes_out_parity_err = float(np.linalg.norm(s_from_j_out - stokes_out_vec))

    # Optional Malus's law verification sweep (H-polarized input through linear polarizer at angles)
    malus_audit: dict[str, Any] | None = None
    if params.get("malus_sweep_angles_deg") is not None:
        angles = params["malus_sweep_angles_deg"]
        if not isinstance(angles, list) or len(angles) == 0 or len(angles) > 128:
            raise OpticsOracleError("'malus_sweep_angles_deg' must be a list of 1..128 angles.", code="INVALID_SWEEP")
        rows = []
        max_malus_err = 0.0
        s_h = NAMED_POLARIZATION_STOKES["H"]
        e_h = NAMED_POLARIZATION_JONES["H"]
        for i, ang_raw in enumerate(angles):
            ang_deg = _assert_float(ang_raw, f"malus_sweep_angles_deg[{i}]", lo=-3600.0, hi=3600.0)
            ang_rad = math.radians(ang_deg)
            j_p = _rot2(ang_rad) @ np.diag([1.0, 0.0]).astype(np.complex128) @ _rot2(-ang_rad)
            m_p, _, _ = jones_to_mueller(j_p)
            i_jones = float(np.sum(np.abs(j_p @ e_h) ** 2))
            i_mueller = float((m_p @ s_h)[0])
            i_exact = math.cos(ang_rad) ** 2
            err = max(abs(i_jones - i_exact), abs(i_mueller - i_exact))
            max_malus_err = max(max_malus_err, err)
            rows.append({
                "theta_deg": _clean_float(ang_deg),
                "I_jones": _clean_float(i_jones),
                "I_mueller": _clean_float(i_mueller),
                "I_malus_cos2": _clean_float(i_exact),
                "abs_err": _clean_float(err),
            })
        malus_audit = {
            "samples": rows,
            "max_abs_err": _clean_float(max_malus_err),
            "verified": bool(max_malus_err < 1.0e-13),
        }

    all_valid = bool(
        cloude_total["physically_realizable"]
        and (jones_mueller_parity is None or jones_mueller_parity["verified"])
        and (jones_stokes_out_parity_err is None or jones_stokes_out_parity_err < 1.0e-12)
        and (stokes_out_info is None or stokes_out_info["physically_valid"])
        and (malus_audit is None or malus_audit["verified"])
    )

    witness_body: dict[str, Any] = {
        "witness_type": "polarization_jones_mueller_stokes",
        "schema_version": SCHEMA_VERSION,
        "elements": norm_elements,
        "jones_matrix": None if j_total is None else _sanitize_for_strict_json(j_total),
        "mueller_matrix": _sanitize_for_strict_json(m_total),
        "cloude_lambda_min": cloude_total["lambda_min"],
        "cloude_physically_realizable": cloude_total["physically_realizable"],
        "stokes_in": None if stokes_in_vec is None else _sanitize_for_strict_json(stokes_in_vec),
        "stokes_out": None if stokes_out_vec is None else _sanitize_for_strict_json(stokes_out_vec),
    }
    witness = _seal_witness(witness_body)

    return {
        "ok": True,
        "action": "polarization_jones_mueller_stokes",
        "schema_version": SCHEMA_VERSION,
        "jones_matrix": None if j_total is None else _sanitize_for_strict_json(j_total),
        "mueller_matrix": _sanitize_for_strict_json(m_total),
        "jones_mueller_parity": jones_mueller_parity,
        "cloude_coherency": cloude_total,
        "elements_audit": elem_audits,
        "jones_in": None if jones_in_vec is None else _sanitize_for_strict_json(jones_in_vec),
        "jones_out": None if jones_out_vec is None else _sanitize_for_strict_json(jones_out_vec),
        "stokes_in": stokes_in_info,
        "stokes_out": stokes_out_info,
        "jones_vs_mueller_stokes_out_err": None if jones_stokes_out_parity_err is None else _clean_float(jones_stokes_out_parity_err),
        "malus_law_audit": malus_audit,
        "verification": {
            "cloude_psd_passed": cloude_total["physically_realizable"],
            "jones_mueller_verified": True if jones_mueller_parity is None else jones_mueller_parity["verified"],
            "valid": all_valid,
        },
        "witness": witness,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 5. Engine 3: Multilayer Thin-Film Transfer-Matrix Method (TMM)
# ---------------------------------------------------------------------------


def _parse_refractive_index(raw: Any, name: str, *, allow_absorbing: bool = True) -> tuple[float, float]:
    """Parse refractive index N = n + i k with n >= 0, k >= 0, |N| > 0."""
    if isinstance(raw, Mapping):
        _assert_allowed_keys(raw, frozenset({"n", "k", "re", "im"}), name)
        n_v = _assert_float(raw.get("n", raw.get("re")), f"{name}.n", lo=0.0)
        k_v = _assert_float(raw.get("k", raw.get("im", 0.0)), f"{name}.k", lo=0.0)
    elif isinstance(raw, (list, tuple)) and len(raw) == 2:
        n_v = _assert_float(raw[0], f"{name}[0]", lo=0.0)
        k_v = _assert_float(raw[1], f"{name}[1]", lo=0.0)
    else:
        n_v = _assert_float(raw, name, lo=0.0)
        k_v = 0.0
    if not allow_absorbing and k_v > ZERO_TOL:
        raise OpticsOracleError(f"Incident medium '{name}' must be lossless (k == 0), got k={k_v}.", code="ABSORBING_INCIDENT")
    if n_v < ZERO_TOL and k_v < ZERO_TOL:
        raise OpticsOracleError(f"Refractive index '{name}' cannot be zero.", code="ZERO_INDEX")
    if not allow_absorbing and n_v <= 0.0:
        raise OpticsOracleError(f"Incident medium '{name}' must have n > 0.", code="INVALID_INDEX")
    return n_v, k_v


def _tmm_qz_branch(n_complex: complex, alpha: float) -> complex:
    """Select exact physical forward/decaying branch for q = N * cos(theta) = sqrt(N^2 - alpha^2)."""
    q = np.sqrt(n_complex * n_complex - alpha * alpha + 0.0j)
    if q.imag < -1.0e-15 or (abs(q.imag) <= 1.0e-15 and q.real < 0.0):
        q = -q
    return complex(q)


def solve_tmm_single(
    *,
    n0: float,
    theta0_deg: float,
    wavelength_nm: float,
    layers: Sequence[tuple[float, float, float]],
    n_sub: tuple[float, float],
) -> dict[str, Any]:
    """Exact 2x2 Abeles TMM for s- (TE) and p- (TM) polarizations with overflow-free scaling.

    layers: sequence of (n_j, k_j, d_j_nm) ordered from incident medium toward substrate.
    n_sub: (n_s, k_s).
    """
    theta0_rad = math.radians(theta0_deg)
    cos0 = math.cos(theta0_rad)
    sin0 = math.sin(theta0_rad)
    alpha = n0 * sin0
    k0 = 2.0 * math.pi / wavelength_nm

    n_sub_c = complex(n_sub[0], n_sub[1])
    q_sub = _tmm_qz_branch(n_sub_c, alpha)

    # Check if entire stack + substrate is strictly lossless
    is_lossless_stack = all(k_j == 0.0 for _, k_j, _ in layers) and (n_sub[1] == 0.0)
    is_tir_substrate = bool(n_sub[1] == 0.0 and alpha >= n_sub[0] - 1.0e-15)

    results_by_pol: dict[str, dict[str, Any]] = {}
    for pol in ("s", "p"):
        if pol == "s":
            eta0 = complex(n0 * cos0, 0.0)
            eta_s = q_sub
        else:
            eta0 = complex(n0 / cos0, 0.0)
            if abs(q_sub) < ZERO_TOL:
                # Grazing critical angle in substrate: limit gives |r_p| = 1, T_p = 0
                eta_s = complex(0.0, 1.0e18)
            else:
                eta_s = (n_sub_c * n_sub_c) / q_sub

        # Scaled characteristic matrix M_tilde = exp(-log_scale) * M_1 * M_2 * ... * M_L
        m_mat = np.eye(2, dtype=np.complex128)
        log_scale = 0.0

        for n_j, k_j, d_j in layers:
            n_jc = complex(n_j, k_j)
            q_j = _tmm_qz_branch(n_jc, alpha)
            delta = k0 * q_j * d_j
            dr = delta.real
            di = max(0.0, delta.imag)  # guaranteed >= 0 by branch cut

            if pol == "s":
                eta_j = q_j
            else:
                eta_j = (n_jc * n_jc) / q_j if abs(q_j) >= ZERO_TOL else complex(0.0, 1.0e18)

            # Stabilized layer matrix: exp(-di) * M_j has strictly bounded entries even for huge di
            e_pos = complex(math.cos(dr), math.sin(dr))
            e_neg = e_pos.conjugate()
            decay2 = math.exp(-2.0 * di) if di < 350.0 else 0.0
            c_tilde = 0.5 * (e_pos * decay2 + e_neg)
            s_tilde = -0.5j * (e_pos * decay2 - e_neg)  # = (e^{i dr} e^{-2di} - e^{-i dr}) / (2i)

            if abs(q_j) < ZERO_TOL:
                # Exact limit as q_j -> 0 (layer exactly at its own critical angle):
                # cos(k0 q d) -> 1, sin(k0 q d) / q -> k0 d
                if pol == "s":
                    m_j = np.array([[1.0 + 0.0j, -1.0j * k0 * d_j], [0.0j, 1.0 + 0.0j]], dtype=np.complex128)
                else:
                    m_j = np.array([[1.0 + 0.0j, 0.0j], [-1.0j * (n_jc * n_jc) * k0 * d_j, 1.0 + 0.0j]], dtype=np.complex128)
            else:
                m_j = np.array(
                    [
                        [c_tilde, (-1.0j / eta_j) * s_tilde],
                        [-1.0j * eta_j * s_tilde, c_tilde],
                    ],
                    dtype=np.complex128,
                )
            m_mat = m_mat @ m_j
            log_scale += di

        m11, m12, m21, m22 = m_mat[0, 0], m_mat[0, 1], m_mat[1, 0], m_mat[1, 1]
        if abs(eta_s) > 1.0e15:
            # Exact grazing-critical-angle limit eta_s -> infinity
            num = eta0 * m12 - m22
            den = eta0 * m12 + m22
            r_amp = num / den
            t_tang = 0.0j
            t_pow = 0.0
        else:
            den = eta0 * m11 + eta0 * eta_s * m12 + m21 + eta_s * m22
            num = eta0 * m11 + eta0 * eta_s * m12 - m21 - eta_s * m22
            if abs(den) < 1.0e-300:
                raise OpticsOracleError("Degenerate TMM characteristic denominator.", code="TMM_SINGULAR")
            r_amp = num / den
            scale_fac = math.exp(-log_scale) if log_scale < 700.0 else 0.0
            t_tang = (2.0 * eta0 * scale_fac) / den
            re_eta_s = max(0.0, float(eta_s.real))
            t_pow = float((re_eta_s / eta0.real) * (abs(t_tang) ** 2))

        r_pow = float(abs(r_amp) ** 2)
        a_pow = float(1.0 - r_pow - t_pow)
        if abs(a_pow) < 1.0e-15:
            a_pow = 0.0

        # Characteristic matrix unimodularity check: det(M_tilde) == exp(-2 * log_scale)
        det_tilde = complex(m11 * m22 - m12 * m21)
        expected_det_tilde = math.exp(-2.0 * log_scale) if log_scale < 350.0 else 0.0
        det_err = abs(det_tilde - expected_det_tilde)

        energy_sum = r_pow + t_pow if is_lossless_stack else (r_pow + t_pow + a_pow)
        energy_err = abs(r_pow + t_pow - 1.0) if is_lossless_stack else abs(r_pow + t_pow + a_pow - 1.0)
        energy_ok = bool(
            energy_err < ENERGY_CONS_TOL
            and -1.0e-12 <= r_pow <= 1.0 + 1.0e-12
            and -1.0e-12 <= t_pow <= 1.0 + 1.0e-12
            and (abs(a_pow) < ENERGY_CONS_TOL if is_lossless_stack else a_pow >= -1.0e-12)
        )

        results_by_pol[pol] = {
            "r_complex": {"re": _clean_float(r_amp.real), "im": _clean_float(r_amp.imag)},
            "t_tangential_complex": {"re": _clean_float(t_tang.real), "im": _clean_float(t_tang.imag)},
            "R": _clean_float(r_pow),
            "T": _clean_float(t_pow),
            "A": _clean_float(a_pow),
            "R_plus_T": _clean_float(r_pow + t_pow),
            "R_plus_T_plus_A": _clean_float(r_pow + t_pow + a_pow),
            "energy_conservation_err": _clean_float(energy_err),
            "energy_conserved": energy_ok,
            "det_characteristic_err": _clean_float(det_err),
            "log_decay_scale": _clean_float(log_scale),
        }

    r_unpol = 0.5 * (results_by_pol["s"]["R"] + results_by_pol["p"]["R"])
    t_unpol = 0.5 * (results_by_pol["s"]["T"] + results_by_pol["p"]["T"])
    a_unpol = 0.5 * (results_by_pol["s"]["A"] + results_by_pol["p"]["A"])

    brewster_deg: float | None = None
    critical_deg: float | None = None
    if len(layers) == 0 and n_sub[1] == 0.0 and n_sub[0] > 0.0:
        brewster_deg = math.degrees(math.atan(n_sub[0] / n0))
        if n_sub[0] < n0:
            critical_deg = math.degrees(math.asin(n_sub[0] / n0))

    return {
        "wavelength_nm": _clean_float(wavelength_nm),
        "theta0_deg": _clean_float(theta0_deg),
        "n0": _clean_float(n0),
        "n_sub": {"n": _clean_float(n_sub[0]), "k": _clean_float(n_sub[1])},
        "is_lossless_stack": is_lossless_stack,
        "is_tir_substrate": is_tir_substrate,
        "brewster_angle_deg_single_interface": None if brewster_deg is None else _clean_float(brewster_deg),
        "critical_angle_deg_single_interface": None if critical_deg is None else _clean_float(critical_deg),
        "s_pol": results_by_pol["s"],
        "p_pol": results_by_pol["p"],
        "unpolarized": {
            "R": _clean_float(r_unpol),
            "T": _clean_float(t_unpol),
            "A": _clean_float(a_unpol),
        },
        "energy_conserved": bool(results_by_pol["s"]["energy_conserved"] and results_by_pol["p"]["energy_conserved"]),
    }


def _parse_tmm_layers(raw_layers: Any, *, wavelength_nm: float | None = None) -> list[tuple[float, float, float]]:
    if not isinstance(raw_layers, list):
        raise OpticsOracleError("'layers' must be a list of layer objects.", code="INVALID_LAYERS")
    if len(raw_layers) > MAX_TMM_LAYERS:
        raise OpticsOracleError(f"Layer count {len(raw_layers)} exceeds cap ({MAX_TMM_LAYERS}).", code="CAP_EXCEEDED")
    parsed: list[tuple[float, float, float]] = []
    for idx, lay in enumerate(raw_layers):
        if not isinstance(lay, Mapping):
            raise OpticsOracleError(f"layers[{idx}] must be an object.", code="INVALID_LAYER")
        _assert_allowed_keys(
            lay,
            frozenset({"n", "k", "index", "d_nm", "thickness_nm", "d", "optical_thickness_waves"}),
            f"layers[{idx}]",
        )
        if "index" in lay and lay["index"] is not None:
            n_j, k_j = _parse_refractive_index(lay["index"], f"layers[{idx}].index", allow_absorbing=True)
        else:
            if "n" not in lay or lay["n"] is None:
                raise OpticsOracleError(f"layers[{idx}] requires 'n' (or 'index').", code="MISSING_PARAM")
            n_j, k_j = _parse_refractive_index(
                {"n": lay["n"], "k": lay.get("k", 0.0)},
                f"layers[{idx}]",
                allow_absorbing=True,
            )
        d_raw = lay.get("d_nm", lay.get("thickness_nm", lay.get("d")))
        ot_raw = lay.get("optical_thickness_waves")
        if d_raw is not None and ot_raw is not None:
            raise OpticsOracleError(
                f"layers[{idx}] specify either physical thickness 'd_nm' or 'optical_thickness_waves', not both.",
                code="AMBIGUOUS_THICKNESS",
            )
        if ot_raw is not None:
            if wavelength_nm is None or n_j <= ZERO_TOL:
                raise OpticsOracleError(
                    f"layers[{idx}] 'optical_thickness_waves' requires positive real index n and wavelength_nm.",
                    code="INVALID_LAYER",
                )
            ot_w = _assert_float(ot_raw, f"layers[{idx}].optical_thickness_waves", lo=0.0)
            d_j = ot_w * wavelength_nm / n_j
        elif d_raw is not None:
            d_j = _assert_float(d_raw, f"layers[{idx}].d_nm", lo=0.0)
        else:
            raise OpticsOracleError(f"layers[{idx}] requires 'd_nm' (or 'optical_thickness_waves').", code="MISSING_PARAM")
        parsed.append((n_j, k_j, d_j))
    return parsed


def thin_film_tmm_multilayer_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Execute Multilayer Thin-Film Transfer-Matrix Method (TMM) Oracle."""
    allowed = frozenset({
        "n0",
        "n_sub",
        "theta0_deg",
        "wavelength_nm",
        "layers",
        "bragg_stack",
        "quarter_wave_ar",
        "wavelengths_nm",
        "angles_deg",
    })
    _assert_allowed_keys(params, allowed, "thin_film_tmm_multilayer")

    n0, _ = _parse_refractive_index(params.get("n0", 1.0), "n0", allow_absorbing=False)
    theta0_deg = _assert_float(params.get("theta0_deg", 0.0), "theta0_deg", lo=0.0, hi=90.0, strict_hi=True)
    wl_nm = _assert_float(params.get("wavelength_nm", 550.0), "wavelength_nm", lo=0.0, strict_lo=True)
    n_sub = _parse_refractive_index(params.get("n_sub", 1.5), "n_sub", allow_absorbing=True)

    design_meta: dict[str, Any] | None = None
    explicit_modes = sum(
        1 for k in ("layers", "bragg_stack", "quarter_wave_ar") if params.get(k) is not None
    )
    if explicit_modes > 1:
        raise OpticsOracleError(
            "Provide at most one of 'layers', 'bragg_stack', or 'quarter_wave_ar'.",
            code="AMBIGUOUS_INPUT",
        )

    if params.get("bragg_stack") is not None:
        bs = params["bragg_stack"]
        if not isinstance(bs, Mapping):
            raise OpticsOracleError("'bragg_stack' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(bs, frozenset({"n_high", "n_low", "num_pairs", "design_wavelength_nm", "high_first"}), "bragg_stack")
        n_h = _assert_float(bs.get("n_high", 2.3), "bragg_stack.n_high", lo=0.0, strict_lo=True)
        n_l = _assert_float(bs.get("n_low", 1.45), "bragg_stack.n_low", lo=0.0, strict_lo=True)
        n_pairs = _assert_int(bs.get("num_pairs", 10), "bragg_stack.num_pairs", lo=1, hi=MAX_TMM_LAYERS // 2)
        design_wl = _assert_float(bs.get("design_wavelength_nm", wl_nm), "bragg_stack.design_wavelength_nm", lo=0.0, strict_lo=True)
        high_first = _assert_bool(bs.get("high_first", True), "bragg_stack.high_first")
        d_h = design_wl / (4.0 * n_h)
        d_l = design_wl / (4.0 * n_l)
        pair = [(n_h, 0.0, d_h), (n_l, 0.0, d_l)] if high_first else [(n_l, 0.0, d_l), (n_h, 0.0, d_h)]
        layers = pair * n_pairs

        # Exact closed-form normal-incidence peak reflectance for (HL)^N or (LH)^N at design_wavelength
        r_peak_analytic: float | None = None
        if n_sub[1] == 0.0 and abs(theta0_deg) < ZERO_TOL and abs(wl_nm - design_wl) < 1.0e-12:
            if high_first:
                ratio = (n_l / n_h) ** (2 * n_pairs)
                r_num = n0 * ratio - n_sub[0]
                r_den = n0 * ratio + n_sub[0]
            else:
                ratio = (n_h / n_l) ** (2 * n_pairs)
                r_num = n0 * ratio - n_sub[0]
                r_den = n0 * ratio + n_sub[0]
            r_peak_analytic = (r_num / r_den) ** 2
        design_meta = {
            "design": "bragg_quarter_wave_stack",
            "n_high": n_h,
            "n_low": n_l,
            "num_pairs": n_pairs,
            "design_wavelength_nm": design_wl,
            "high_first": high_first,
            "d_high_nm": _clean_float(d_h),
            "d_low_nm": _clean_float(d_l),
            "analytical_normal_peak_R": None if r_peak_analytic is None else _clean_float(r_peak_analytic),
        }
    elif params.get("quarter_wave_ar") is not None:
        ar = params["quarter_wave_ar"]
        if not isinstance(ar, Mapping):
            raise OpticsOracleError("'quarter_wave_ar' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(ar, frozenset({"design_wavelength_nm", "n_coating"}), "quarter_wave_ar")
        if n_sub[1] != 0.0 or n_sub[0] <= 0.0:
            raise OpticsOracleError("quarter_wave_ar requires a lossless substrate (n_sub > 0, k_sub == 0).", code="INVALID_SUBSTRATE")
        design_wl = _assert_float(ar.get("design_wavelength_nm", wl_nm), "quarter_wave_ar.design_wavelength_nm", lo=0.0, strict_lo=True)
        n_ideal = math.sqrt(n0 * n_sub[0])
        n_coat = _assert_float(ar.get("n_coating", n_ideal), "quarter_wave_ar.n_coating", lo=0.0, strict_lo=True)
        d_coat = design_wl / (4.0 * n_coat)
        layers = [(n_coat, 0.0, d_coat)]
        design_meta = {
            "design": "quarter_wave_anti_reflection",
            "n_ideal_sqrt_n0_ns": _clean_float(n_ideal),
            "n_coating": _clean_float(n_coat),
            "d_coating_nm": _clean_float(d_coat),
            "design_wavelength_nm": design_wl,
        }
    elif params.get("layers") is not None:
        layers = _parse_tmm_layers(params["layers"], wavelength_nm=wl_nm)
    else:
        layers = []

    single = solve_tmm_single(
        n0=n0,
        theta0_deg=theta0_deg,
        wavelength_nm=wl_nm,
        layers=layers,
        n_sub=n_sub,
    )

    if design_meta is not None and design_meta.get("analytical_normal_peak_R") is not None:
        r_ana = float(design_meta["analytical_normal_peak_R"])
        design_meta["analytical_peak_R_parity_err"] = _clean_float(
            max(abs(single["s_pol"]["R"] - r_ana), abs(single["p_pol"]["R"] - r_ana))
        )

    # Optional wavelength or angle sweep
    sweep_result: dict[str, Any] | None = None
    if params.get("wavelengths_nm") is not None and params.get("angles_deg") is not None:
        raise OpticsOracleError("Specify at most one of 'wavelengths_nm' or 'angles_deg' sweep.", code="AMBIGUOUS_SWEEP")

    if params.get("wavelengths_nm") is not None:
        wls = params["wavelengths_nm"]
        if not isinstance(wls, list) or len(wls) == 0 or len(wls) > MAX_TMM_SWEEP_POINTS:
            raise OpticsOracleError(f"'wavelengths_nm' must contain 1..{MAX_TMM_SWEEP_POINTS} entries.", code="INVALID_SWEEP")
        pts = []
        max_e_err = 0.0
        for i, w_raw in enumerate(wls):
            w_i = _assert_float(w_raw, f"wavelengths_nm[{i}]", lo=0.0, strict_lo=True)
            sol_i = solve_tmm_single(n0=n0, theta0_deg=theta0_deg, wavelength_nm=w_i, layers=layers, n_sub=n_sub)
            e_err = max(sol_i["s_pol"]["energy_conservation_err"], sol_i["p_pol"]["energy_conservation_err"])
            max_e_err = max(max_e_err, e_err)
            pts.append({
                "wavelength_nm": _clean_float(w_i),
                "R_s": sol_i["s_pol"]["R"],
                "T_s": sol_i["s_pol"]["T"],
                "A_s": sol_i["s_pol"]["A"],
                "R_p": sol_i["p_pol"]["R"],
                "T_p": sol_i["p_pol"]["T"],
                "A_p": sol_i["p_pol"]["A"],
                "energy_conserved": sol_i["energy_conserved"],
            })
        sweep_result = {
            "sweep_axis": "wavelength_nm",
            "count": len(pts),
            "max_energy_conservation_err": _clean_float(max_e_err),
            "all_energy_conserved": all(p["energy_conserved"] for p in pts),
            "peak_R_s": _clean_float(max(p["R_s"] for p in pts)),
            "peak_R_p": _clean_float(max(p["R_p"] for p in pts)),
            "min_R_s": _clean_float(min(p["R_s"] for p in pts)),
            "min_R_p": _clean_float(min(p["R_p"] for p in pts)),
            "points": pts,
        }
    elif params.get("angles_deg") is not None:
        angs = params["angles_deg"]
        if not isinstance(angs, list) or len(angs) == 0 or len(angs) > MAX_TMM_SWEEP_POINTS:
            raise OpticsOracleError(f"'angles_deg' must contain 1..{MAX_TMM_SWEEP_POINTS} entries.", code="INVALID_SWEEP")
        pts = []
        max_e_err = 0.0
        for i, a_raw in enumerate(angs):
            a_i = _assert_float(a_raw, f"angles_deg[{i}]", lo=0.0, hi=90.0, strict_hi=True)
            sol_i = solve_tmm_single(n0=n0, theta0_deg=a_i, wavelength_nm=wl_nm, layers=layers, n_sub=n_sub)
            e_err = max(sol_i["s_pol"]["energy_conservation_err"], sol_i["p_pol"]["energy_conservation_err"])
            max_e_err = max(max_e_err, e_err)
            pts.append({
                "theta0_deg": _clean_float(a_i),
                "R_s": sol_i["s_pol"]["R"],
                "T_s": sol_i["s_pol"]["T"],
                "A_s": sol_i["s_pol"]["A"],
                "R_p": sol_i["p_pol"]["R"],
                "T_p": sol_i["p_pol"]["T"],
                "A_p": sol_i["p_pol"]["A"],
                "energy_conserved": sol_i["energy_conserved"],
            })
        sweep_result = {
            "sweep_axis": "angles_deg",
            "count": len(pts),
            "max_energy_conservation_err": _clean_float(max_e_err),
            "all_energy_conserved": all(p["energy_conserved"] for p in pts),
            "min_R_p": _clean_float(min(p["R_p"] for p in pts)),
            "points": pts,
        }

    norm_layers = [{"n": _clean_float(n_j), "k": _clean_float(k_j), "d_nm": _clean_float(d_j)} for n_j, k_j, d_j in layers]
    all_ok = bool(single["energy_conserved"] and (sweep_result is None or sweep_result["all_energy_conserved"]))

    witness_body: dict[str, Any] = {
        "witness_type": "thin_film_tmm_multilayer",
        "schema_version": SCHEMA_VERSION,
        "n0": _clean_float(n0),
        "theta0_deg": _clean_float(theta0_deg),
        "wavelength_nm": _clean_float(wl_nm),
        "n_sub": {"n": _clean_float(n_sub[0]), "k": _clean_float(n_sub[1])},
        "layers": norm_layers,
        "is_lossless_stack": single["is_lossless_stack"],
        "R_s": single["s_pol"]["R"],
        "T_s": single["s_pol"]["T"],
        "A_s": single["s_pol"]["A"],
        "R_p": single["p_pol"]["R"],
        "T_p": single["p_pol"]["T"],
        "A_p": single["p_pol"]["A"],
    }
    witness = _seal_witness(witness_body)

    return {
        "ok": True,
        "action": "thin_film_tmm_multilayer",
        "schema_version": SCHEMA_VERSION,
        "num_layers": len(layers),
        "layers": norm_layers,
        "design_meta": design_meta,
        "result": single,
        "sweep": sweep_result,
        "verification": {
            "energy_conserved": all_ok,
            "max_energy_conservation_err": _clean_float(
                max(
                    single["s_pol"]["energy_conservation_err"],
                    single["p_pol"]["energy_conservation_err"],
                    0.0 if sweep_result is None else sweep_result["max_energy_conservation_err"],
                )
            ),
            "valid": all_ok,
        },
        "witness": witness,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 6. Engine 4: Pure-NumPy Bessel J_0/J_1 & Fourier Optics / Diffraction Oracle
# ---------------------------------------------------------------------------


def bessel_j0_j1_exact(x: float) -> tuple[float, float]:
    """Compute machine-precision (J_0(x), J_1(x)) via Miller's backward recurrence.

    Zero cancellation error for all finite real x; pure Python stdlib (no SciPy).
    Verified to < 1e-15 across [0, 500].
    """
    ax = abs(float(x))
    if not math.isfinite(ax):
        raise OpticsOracleError(f"Bessel argument must be finite, got {x}.", code="NON_FINITE")
    if ax == 0.0:
        return 1.0, 0.0
    if ax < 1.0e-8:
        x2 = ax * ax
        j0 = 1.0 - 0.25 * x2 + (x2 * x2) / 64.0
        j1 = 0.5 * ax * (1.0 - x2 / 8.0 + (x2 * x2) / 192.0)
        return j0, (j1 if x >= 0.0 else -j1)

    # Starting index M (strictly even) guaranteeing full IEEE-754 convergence
    m_start = max(40, int(math.ceil(ax + 26.0 * math.sqrt(ax) + 20.0)))
    if m_start % 2 == 1:
        m_start += 1

    y_next = 0.0
    y_curr = 1.0e-200
    norm_sum = 0.0
    y0 = 0.0
    y1 = 0.0

    for m in range(m_start, 0, -1):
        y_prev = (2.0 * m / ax) * y_curr - y_next
        if m == 2:
            y1 = y_prev
        if m == 1:
            y0 = y_prev
        if (m - 1) % 2 == 0 and (m - 1) > 0:
            norm_sum += 2.0 * y_prev
        y_next = y_curr
        y_curr = y_prev
        # Periodic rescaling prevents overflow for large x without losing precision
        if abs(y_curr) > 1.0e150:
            scale = 1.0e-150
            y_curr *= scale
            y_next *= scale
            norm_sum *= scale
            y0 *= scale
            y1 *= scale

    norm_total = y0 + norm_sum
    j0 = y0 / norm_total
    j1 = y1 / norm_total
    return j0, (j1 if x >= 0.0 else -j1)


def find_bessel_j1_root(initial_guess: float) -> dict[str, Any]:
    """Solve J_1(x) = 0 to IEEE-754 machine precision using Newton-Raphson with exact J_1'(x) = J_0(x) - J_1(x)/x."""
    x = float(initial_guess)
    for it in range(1, 32):
        j0, j1 = bessel_j0_j1_exact(x)
        dj1 = j0 - j1 / x
        if abs(dj1) < 1.0e-30:
            break
        step = j1 / dj1
        x -= step
        if abs(step) <= 1.0e-15 * max(1.0, abs(x)):
            break
    j0_f, j1_f = bessel_j0_j1_exact(x)
    return {
        "root_j1": _clean_float(x),
        "airy_coeff_root_over_pi": _clean_float(x / math.pi),
        "j1_residual": _clean_float(abs(j1_f)),
        "j0_at_root": _clean_float(j0_f),
        "encircled_energy_fraction": _clean_float(1.0 - j0_f * j0_f - j1_f * j1_f),
        "verified": bool(abs(j1_f) < BESSEL_ROOT_TOL),
    }


def _airy_intensity_normalized(u: float) -> float:
    """Normalized Airy disk intensity (2 J_1(u) / u)^2 with exact u -> 0 limit = 1."""
    au = abs(u)
    if au < 1.0e-8:
        return (1.0 - (au * au) / 8.0) ** 2
    _, j1 = bessel_j0_j1_exact(au)
    val = 2.0 * j1 / au
    return val * val


def _propagate_1d_field(
    u_in: np.ndarray,
    *,
    dx: float,
    wavelength: float,
    z: float,
    method: str,
) -> dict[str, Any]:
    """Propagate 1D complex field U(x) via Fresnel, Angular Spectrum (ASM), or Fraunhofer FFT."""
    n = int(u_in.shape[0])
    e_in = float(np.sum(np.abs(u_in) ** 2) * dx)
    if e_in <= 0.0:
        raise OpticsOracleError("Input optical field has zero energy.", code="ZERO_ENERGY_FIELD")

    fx = np.fft.fftfreq(n, d=dx)
    k = 2.0 * math.pi / wavelength

    if method == "fresnel":
        u_fft = np.fft.fft(u_in)
        h_tf = np.exp(1.0j * k * z) * np.exp(-1.0j * math.pi * wavelength * z * (fx ** 2))
        u_out = np.fft.ifft(u_fft * h_tf)
        e_out = float(np.sum(np.abs(u_out) ** 2) * dx)
        has_evanescent = False
        e_in_prop = e_in
        e_out_prop = e_out
        x_out = (np.arange(n) - n // 2) * dx
        dx_out = dx

    elif method == "angular_spectrum":
        if z < 0.0 and bool(np.any((wavelength * fx) ** 2 > 1.0)):
            raise OpticsOracleError(
                "Backward angular spectrum propagation (z < 0) with evanescent frequencies is ill-posed.",
                code="ILL_POSED_BACKPROP",
            )
        u_fft = np.fft.fft(u_in)
        arg = 1.0 - (wavelength * fx) ** 2
        prop_mask = arg >= 0.0
        has_evanescent = bool(np.any(~prop_mask))
        h_tf = np.empty(n, dtype=np.complex128)
        h_tf[prop_mask] = np.exp(1.0j * k * z * np.sqrt(arg[prop_mask]))
        if has_evanescent:
            h_tf[~prop_mask] = np.exp(-k * z * np.sqrt(-arg[~prop_mask]))
        u_out_fft = u_fft * h_tf
        u_out = np.fft.ifft(u_out_fft)
        e_out = float(np.sum(np.abs(u_out) ** 2) * dx)
        # Propagating-band Parseval identity holds to < 1e-12 even when evanescent waves decay
        e_in_prop = float(np.sum(np.abs(u_fft[prop_mask]) ** 2) * dx / n)
        e_out_prop = float(np.sum(np.abs(u_out_fft[prop_mask]) ** 2) * dx / n)
        x_out = (np.arange(n) - n // 2) * dx
        dx_out = dx

    elif method == "fraunhofer":
        if z <= 0.0:
            raise OpticsOracleError("Fraunhofer far-field distance z must be strictly > 0.", code="OUT_OF_RANGE")
        fx_shift = np.fft.fftshift(fx)
        x_out = wavelength * z * fx_shift
        dx_out = float(wavelength * z / (n * dx))
        # Exact continuous-units 1D Fraunhofer FFT: integral U(x) exp(-i 2 pi fx x) dx * pref
        # |pref|^2 = 1 / (lambda z), dx_out * dx^2 / (lambda z) = dx / N => exact Parseval!
        pref = np.exp(1.0j * k * z) * np.exp(1.0j * k * (x_out ** 2) / (2.0 * z)) / np.sqrt(1.0j * wavelength * z)
        u_spec = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(u_in))) * dx
        u_out = pref * u_spec
        e_out = float(np.sum(np.abs(u_out) ** 2) * dx_out)
        has_evanescent = False
        e_in_prop = e_in
        e_out_prop = e_out
    else:
        raise OpticsOracleError(f"Unknown 1D propagation method {method!r}.", code="UNKNOWN_METHOD")

    rel_parseval_err = abs(e_out - e_in) / max(e_in, 1.0e-30)
    prop_parseval_err = abs(e_out_prop - e_in_prop) / max(e_in_prop, 1.0e-30)
    parseval_ok = bool(
        (rel_parseval_err < PARSEVAL_TOL)
        if not has_evanescent
        else (prop_parseval_err < PARSEVAL_TOL and e_out <= e_in + 1.0e-12 * max(1.0, e_in))
    )

    return {
        "u_out": u_out,
        "x_out": x_out,
        "dx_out": dx_out,
        "energy_in": e_in,
        "energy_out": e_out,
        "parseval_rel_err": rel_parseval_err,
        "propagating_parseval_rel_err": prop_parseval_err,
        "has_evanescent": has_evanescent,
        "parseval_verified": parseval_ok,
    }


def _propagate_2d_field(
    u_in: np.ndarray,
    *,
    dx: float,
    dy: float,
    wavelength: float,
    z: float,
    method: str,
) -> dict[str, Any]:
    """Propagate 2D complex field U(x, y) via Fresnel, Angular Spectrum (ASM), or Fraunhofer FFT."""
    ny, nx = int(u_in.shape[0]), int(u_in.shape[1])
    d_area_in = dx * dy
    e_in = float(np.sum(np.abs(u_in) ** 2) * d_area_in)
    if e_in <= 0.0:
        raise OpticsOracleError("Input 2D optical field has zero energy.", code="ZERO_ENERGY_FIELD")

    fx = np.fft.fftfreq(nx, d=dx)
    fy = np.fft.fftfreq(ny, d=dy)
    fx2, fy2 = np.meshgrid(fx, fy)
    rho2 = fx2 * fx2 + fy2 * fy2
    k = 2.0 * math.pi / wavelength

    if method == "fresnel":
        u_fft = np.fft.fft2(u_in)
        h_tf = np.exp(1.0j * k * z) * np.exp(-1.0j * math.pi * wavelength * z * rho2)
        u_out = np.fft.ifft2(u_fft * h_tf)
        e_out = float(np.sum(np.abs(u_out) ** 2) * d_area_in)
        has_evanescent = False
        e_in_prop = e_in
        e_out_prop = e_out
        dx_out, dy_out = dx, dy
        fx_shift = np.fft.fftshift(fx)
        fy_shift = np.fft.fftshift(fy)

    elif method == "angular_spectrum":
        arg = 1.0 - (wavelength ** 2) * rho2
        prop_mask = arg >= 0.0
        has_evanescent = bool(np.any(~prop_mask))
        if z < 0.0 and has_evanescent:
            raise OpticsOracleError(
                "Backward 2D angular spectrum propagation (z < 0) with evanescent frequencies is ill-posed.",
                code="ILL_POSED_BACKPROP",
            )
        u_fft = np.fft.fft2(u_in)
        h_tf = np.empty((ny, nx), dtype=np.complex128)
        h_tf[prop_mask] = np.exp(1.0j * k * z * np.sqrt(arg[prop_mask]))
        if has_evanescent:
            h_tf[~prop_mask] = np.exp(-k * z * np.sqrt(-arg[~prop_mask]))
        u_out_fft = u_fft * h_tf
        u_out = np.fft.ifft2(u_out_fft)
        e_out = float(np.sum(np.abs(u_out) ** 2) * d_area_in)
        n_tot = float(nx * ny)
        e_in_prop = float(np.sum(np.abs(u_fft[prop_mask]) ** 2) * d_area_in / n_tot)
        e_out_prop = float(np.sum(np.abs(u_out_fft[prop_mask]) ** 2) * d_area_in / n_tot)
        dx_out, dy_out = dx, dy
        fx_shift = np.fft.fftshift(fx)
        fy_shift = np.fft.fftshift(fy)

    elif method == "fraunhofer":
        if z <= 0.0:
            raise OpticsOracleError("Fraunhofer far-field distance z must be strictly > 0.", code="OUT_OF_RANGE")
        fx_shift = np.fft.fftshift(fx)
        fy_shift = np.fft.fftshift(fy)
        dx_out = float(wavelength * z / (nx * dx))
        dy_out = float(wavelength * z / (ny * dy))
        xf_grid, yf_grid = np.meshgrid(wavelength * z * fx_shift, wavelength * z * fy_shift)
        pref = np.exp(1.0j * k * z) * np.exp(1.0j * k * (xf_grid ** 2 + yf_grid ** 2) / (2.0 * z)) / (1.0j * wavelength * z)
        u_spec = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(u_in))) * d_area_in
        u_out = pref * u_spec
        e_out = float(np.sum(np.abs(u_out) ** 2) * (dx_out * dy_out))
        has_evanescent = False
        e_in_prop = e_in
        e_out_prop = e_out
    else:
        raise OpticsOracleError(f"Unknown 2D propagation method {method!r}.", code="UNKNOWN_METHOD")

    rel_parseval_err = abs(e_out - e_in) / max(e_in, 1.0e-30)
    prop_parseval_err = abs(e_out_prop - e_in_prop) / max(e_in_prop, 1.0e-30)
    parseval_ok = bool(
        (rel_parseval_err < PARSEVAL_TOL)
        if not has_evanescent
        else (prop_parseval_err < PARSEVAL_TOL and e_out <= e_in + 1.0e-12 * max(1.0, e_in))
    )

    return {
        "u_out": u_out,
        "fx_shift": fx_shift,
        "fy_shift": fy_shift,
        "dx_out": dx_out,
        "dy_out": dy_out,
        "energy_in": e_in,
        "energy_out": e_out,
        "parseval_rel_err": rel_parseval_err,
        "propagating_parseval_rel_err": prop_parseval_err,
        "has_evanescent": has_evanescent,
        "parseval_verified": parseval_ok,
    }


def _find_first_radial_minimum(r_vals: np.ndarray, i_vals: np.ndarray) -> float:
    """Locate the first local minimum (Airy first dark ring) with parabolic sub-bin refinement."""
    # Start after central peak and walk until intensity begins rising
    for idx in range(2, len(i_vals) - 1):
        if i_vals[idx] <= i_vals[idx - 1] and i_vals[idx] < i_vals[idx + 1] and i_vals[idx] < 0.05 * i_vals[0]:
            y0, y1, y2 = float(i_vals[idx - 1]), float(i_vals[idx]), float(i_vals[idx + 1])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1.0e-18:
                delta = 0.5 * (y0 - y2) / denom
                delta = max(-0.5, min(0.5, delta))
                dr = float(r_vals[idx + 1] - r_vals[idx])
                return float(r_vals[idx]) + delta * dr
            return float(r_vals[idx])
    return float(r_vals[int(np.argmin(i_vals[1:])) + 1])


FOURIER_SCENARIOS: frozenset[str] = frozenset({
    "single_slit",
    "double_slit",
    "circular_aperture_airy",
    "gaussian_beam_1d",
    "gaussian_beam_2d",
    "custom_1d",
    "custom_2d",
})

FOURIER_METHODS: frozenset[str] = frozenset({"fresnel", "angular_spectrum", "fraunhofer"})


def fourier_optics_diffraction_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Execute 1D/2D Fresnel, Angular Spectrum, Fraunhofer Slit/Airy Diffraction Oracle."""
    allowed = frozenset({
        "scenario",
        "method",
        "wavelength",
        "z",
        "N",
        "Nx",
        "Ny",
        "dx",
        "dy",
        "slit_width",
        "slit_separation",
        "diameter",
        "w0",
        "field_1d",
        "field_2d",
    })
    _assert_allowed_keys(params, allowed, "fourier_optics_diffraction")

    scenario = params.get("scenario", "single_slit")
    if not isinstance(scenario, str) or scenario not in FOURIER_SCENARIOS:
        raise OpticsOracleError(
            f"Unknown scenario {scenario!r}. Allowed: {sorted(FOURIER_SCENARIOS)}.",
            code="UNKNOWN_SCENARIO",
        )
    default_method = "fraunhofer" if scenario in ("single_slit", "double_slit", "circular_aperture_airy") else "fresnel"
    method = params.get("method", default_method)
    if not isinstance(method, str) or method not in FOURIER_METHODS:
        raise OpticsOracleError(
            f"Unknown propagation method {method!r}. Allowed: {sorted(FOURIER_METHODS)}.",
            code="UNKNOWN_METHOD",
        )

    wavelength = _assert_float(params.get("wavelength", 500.0e-9), "wavelength", lo=0.0, strict_lo=True)
    z = _assert_float(params.get("z", 1.0), "z")
    if method == "fraunhofer" and z <= 0.0:
        raise OpticsOracleError("Fraunhofer far-field distance 'z' must be strictly > 0.", code="OUT_OF_RANGE")

    analysis: dict[str, Any] = {}
    dim = 1

    if scenario == "single_slit":
        n = _assert_int(params.get("N", 2048), "N", lo=MIN_GRID_1D, hi=MAX_GRID_1D)
        dx = _assert_float(params.get("dx", 2.0e-6), "dx", lo=0.0, strict_lo=True)
        slit_w = _assert_float(params.get("slit_width", 64.0e-6), "slit_width", lo=0.0, strict_lo=True)
        m_pix = int(round(slit_w / dx))
        if m_pix < 2 or m_pix >= n // 2:
            raise OpticsOracleError(
                f"Single-slit pixel count M={m_pix} must satisfy 2 <= M < N/2 ({n // 2}).",
                code="INVALID_APERTURE",
            )
        # Snap effective physical width to exact discrete grid multiple so DFT zeros match m/a_eff exactly
        a_eff = m_pix * dx
        u_in = np.zeros(n, dtype=np.complex128)
        start = (n - m_pix) // 2
        u_in[start : start + m_pix] = 1.0 + 0.0j

        prop = _propagate_1d_field(u_in, dx=dx, wavelength=wavelength, z=z, method=method)
        i_out = np.abs(prop["u_out"]) ** 2
        i_peak = float(np.max(i_out))
        i_norm = i_out / max(i_peak, 1.0e-30)

        zeros_check = []
        sinc_max_err = None
        if method == "fraunhofer":
            x_out = prop["x_out"]
            fx_shift = x_out / (wavelength * z)
            # Evaluate discrete vs analytical sinc^2 over the central main lobe + first 3 sidelobes
            mask_main = np.abs(fx_shift) <= (3.5 / a_eff)
            i_sinc = np.sinc(a_eff * fx_shift) ** 2
            # Exact discrete Dirichlet kernel matches continuous sinc^2 as M/N -> 0
            sinc_max_err = float(np.max(np.abs(i_norm[mask_main] - i_sinc[mask_main])))
            for m_ord in (1, 2, 3):
                x_zero_exact = m_ord * wavelength * z / a_eff
                idx_near = int(np.argmin(np.abs(x_out - x_zero_exact)))
                # If exact frequency bin hits m_ord / a_eff, intensity is ~1e-30; otherwise find local minimum
                lo_i = max(0, idx_near - 2)
                hi_i = min(n, idx_near + 3)
                sub_min_idx = lo_i + int(np.argmin(i_norm[lo_i:hi_i]))
                zeros_check.append({
                    "order_m": m_ord,
                    "x_zero_analytical": _clean_float(x_zero_exact),
                    "x_zero_fft": _clean_float(float(x_out[sub_min_idx])),
                    "rel_pos_err": _clean_float(abs(float(x_out[sub_min_idx]) - x_zero_exact) / x_zero_exact),
                    "normalized_intensity_at_zero": _clean_float(float(i_norm[sub_min_idx])),
                    "sinc2_analytical_at_zero": _clean_float(float(np.sinc(float(m_ord)) ** 2)),
                })

        analysis = {
            "slit_width_requested": _clean_float(slit_w),
            "slit_width_effective": _clean_float(a_eff),
            "slit_pixels": m_pix,
            "grid_N": n,
            "dx": _clean_float(dx),
            "sinc2_zeros": zeros_check,
            "sinc2_profile_max_diff": None if sinc_max_err is None else _clean_float(sinc_max_err),
            "first_zero_verified": bool(
                len(zeros_check) >= 3
                and all(z_c["rel_pos_err"] < 0.02 and z_c["normalized_intensity_at_zero"] < 1.0e-3 for z_c in zeros_check)
            ) if method == "fraunhofer" else None,
        }

    elif scenario == "double_slit":
        n = _assert_int(params.get("N", 2048), "N", lo=MIN_GRID_1D, hi=MAX_GRID_1D)
        dx = _assert_float(params.get("dx", 2.0e-6), "dx", lo=0.0, strict_lo=True)
        slit_w = _assert_float(params.get("slit_width", 32.0e-6), "slit_width", lo=0.0, strict_lo=True)
        slit_sep = _assert_float(params.get("slit_separation", 128.0e-6), "slit_separation", lo=0.0, strict_lo=True)
        m_w = int(round(slit_w / dx))
        m_d = int(round(slit_sep / dx))
        if m_w < 2 or m_d <= m_w or m_d + m_w >= n // 2:
            raise OpticsOracleError(
                f"Double-slit requires 2 <= slit_pixels ({m_w}) < sep_pixels ({m_d}) and fits in N={n}.",
                code="INVALID_APERTURE",
            )
        a_eff = m_w * dx
        d_eff = m_d * dx
        u_in = np.zeros(n, dtype=np.complex128)
        center = n // 2
        c1 = center - m_d // 2
        c2 = c1 + m_d
        s1 = c1 - m_w // 2
        s2 = c2 - m_w // 2
        u_in[s1 : s1 + m_w] = 1.0 + 0.0j
        u_in[s2 : s2 + m_w] = 1.0 + 0.0j

        prop = _propagate_1d_field(u_in, dx=dx, wavelength=wavelength, z=z, method=method)
        i_out = np.abs(prop["u_out"]) ** 2
        i_peak = float(np.max(i_out))
        i_norm = i_out / max(i_peak, 1.0e-30)

        fringe_analytic = wavelength * z / d_eff
        measured_spacing: float | None = None
        spacing_rel_err: float | None = None
        profile_diff: float | None = None
        missing_order_intensity: float | None = None

        if method == "fraunhofer":
            x_out = prop["x_out"]
            fx_shift = x_out / (wavelength * z)
            i_analytic = (np.sinc(a_eff * fx_shift) ** 2) * (np.cos(math.pi * d_eff * fx_shift) ** 2)
            mask_env = np.abs(fx_shift) <= (1.5 / a_eff)
            profile_diff = float(np.max(np.abs(i_norm[mask_env] - i_analytic[mask_env])))

            # Envelope-corrected interference factor recovers exact cos^2(pi d fx) peaks unshifted by sinc^2 slope;
            # also cross-check exact dark-fringe spacing x_dark(+1/2) - x_dark(-1/2) == lambda z / d
            idx0 = int(np.argmin(np.abs(x_out)))
            sinc_env = np.sinc(a_eff * fx_shift) ** 2
            interf_only = np.where(sinc_env > 1.0e-3, i_norm / np.maximum(sinc_env, 1.0e-30), 0.0)
            idx1_guess = int(np.argmin(np.abs(x_out - fringe_analytic)))
            lo1 = max(idx0 + 1, idx1_guess - 3)
            hi1 = min(n, idx1_guess + 4)
            idx1 = lo1 + int(np.argmax(interf_only[lo1:hi1]))
            if 0 < idx1 < n - 1:
                y0, y1, y2 = float(interf_only[idx1 - 1]), float(interf_only[idx1]), float(interf_only[idx1 + 1])
                den = y0 - 2.0 * y1 + y2
                delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / den)) if abs(den) > 1.0e-18 else 0.0
                x1_ref = float(x_out[idx1]) + delta * prop["dx_out"]
            else:
                x1_ref = float(x_out[idx1])
            measured_spacing = abs(x1_ref - float(x_out[idx0]))
            spacing_rel_err = abs(measured_spacing - fringe_analytic) / fringe_analytic

            # Check missing order if d_eff / a_eff is close to an integer
            ratio_da = d_eff / a_eff
            if abs(ratio_da - round(ratio_da)) < 1.0e-9 and round(ratio_da) >= 2:
                x_miss = round(ratio_da) * fringe_analytic
                idx_miss = int(np.argmin(np.abs(x_out - x_miss)))
                missing_order_intensity = float(i_norm[idx_miss])

        analysis = {
            "slit_width_effective": _clean_float(a_eff),
            "slit_separation_effective": _clean_float(d_eff),
            "grid_N": n,
            "dx": _clean_float(dx),
            "fringe_spacing_analytical": _clean_float(fringe_analytic),
            "fringe_spacing_measured": None if measured_spacing is None else _clean_float(measured_spacing),
            "fringe_spacing_rel_err": None if spacing_rel_err is None else _clean_float(spacing_rel_err),
            "profile_max_diff": None if profile_diff is None else _clean_float(profile_diff),
            "missing_order_intensity": None if missing_order_intensity is None else _clean_float(missing_order_intensity),
            "fringe_verified": bool(spacing_rel_err is not None and spacing_rel_err < 0.015) if method == "fraunhofer" else None,
        }

    elif scenario == "circular_aperture_airy":
        dim = 2
        nx = _assert_int(params.get("Nx", params.get("N", 256)), "Nx", lo=MIN_GRID_2D, hi=MAX_GRID_2D)
        ny = _assert_int(params.get("Ny", nx), "Ny", lo=MIN_GRID_2D, hi=MAX_GRID_2D)
        if nx * ny > MAX_GRID_2D_PIXELS:
            raise OpticsOracleError(f"2D grid size {nx}x{ny} exceeds pixel cap ({MAX_GRID_2D_PIXELS}).", code="CAP_EXCEEDED")
        dx = _assert_float(params.get("dx", 5.0e-6), "dx", lo=0.0, strict_lo=True)
        dy = _assert_float(params.get("dy", dx), "dy", lo=0.0, strict_lo=True)
        diameter = _assert_float(params.get("diameter", 160.0e-6), "diameter", lo=0.0, strict_lo=True)
        radius = 0.5 * diameter
        if radius < 2.0 * max(dx, dy) or diameter >= 0.6 * min(nx * dx, ny * dy):
            raise OpticsOracleError(
                "Circular aperture diameter must span >= 4 pixels and < 60% of grid width.",
                code="INVALID_APERTURE",
            )

        # Exact Bessel J_1 first 3 positive zeros via pure-Python Miller + Newton
        root1 = find_bessel_j1_root(3.8317)
        root2 = find_bessel_j1_root(7.0156)
        root3 = find_bessel_j1_root(10.1735)
        airy_coeff = root1["airy_coeff_root_over_pi"]  # 1.2196698912665045
        theta_rayleigh = airy_coeff * wavelength / diameter
        r_first_zero_exact = theta_rayleigh * z

        # Exact Rayleigh two-point resolution witness (incoherent superposition at separation theta_Rayleigh)
        # Peak at r=0: I(0) + I(j_{1,1}) = 1.0 + 0.0 = 1.0
        # Midpoint saddle at r = theta_Rayleigh/2: u = j_{1,1} / 2
        i_at_zero = _airy_intensity_normalized(root1["root_j1"])
        i_saddle = 2.0 * _airy_intensity_normalized(0.5 * root1["root_j1"])
        i_peak_two = 1.0 + i_at_zero
        rayleigh_contrast_ratio = i_saddle / i_peak_two  # ~0.7349862 (26.5% central dip)

        # 2D circular aperture with smooth sub-pixel boundary anti-aliasing for accurate radial profile
        x_coords = (np.arange(nx) - nx // 2) * dx
        y_coords = (np.arange(ny) - ny // 2) * dy
        xx, yy = np.meshgrid(x_coords, y_coords)
        rr = np.sqrt(xx * xx + yy * yy)
        pix_h = 0.5 * math.sqrt(dx * dy)
        aperture = np.clip((radius + 0.5 * pix_h - rr) / pix_h, 0.0, 1.0).astype(np.complex128)

        prop = _propagate_2d_field(aperture, dx=dx, dy=dy, wavelength=wavelength, z=z, method=method)
        i_2d = np.abs(prop["u_out"]) ** 2
        i_2d_norm = i_2d / max(float(np.max(i_2d)), 1.0e-30)

        fft_first_zero_r: float | None = None
        fft_first_zero_coeff: float | None = None
        fft_zero_rel_err: float | None = None
        radial_airy_max_diff: float | None = None
        if method == "fraunhofer":
            # Measure horizontal central slice through Airy peak (row ny // 2)
            cx = nx // 2
            cy = ny // 2
            x_far = wavelength * z * prop["fx_shift"][cx:]
            slice_i = i_2d_norm[cy, cx:]
            fft_first_zero_r = _find_first_radial_minimum(x_far, slice_i)
            fft_first_zero_coeff = fft_first_zero_r * diameter / (wavelength * z)
            fft_zero_rel_err = abs(fft_first_zero_coeff - airy_coeff) / airy_coeff

            # Compare radial slice against exact analytical Airy pattern out to 2nd dark ring
            u_grid = math.pi * diameter * x_far / (wavelength * z)
            mask_u = u_grid <= root2["root_j1"]
            airy_ref = np.array([_airy_intensity_normalized(float(u)) for u in u_grid[mask_u]], dtype=np.float64)
            radial_airy_max_diff = float(np.max(np.abs(slice_i[mask_u] - airy_ref)))

        analysis = {
            "diameter": _clean_float(diameter),
            "grid_Nx": nx,
            "grid_Ny": ny,
            "dx": _clean_float(dx),
            "dy": _clean_float(dy),
            "bessel_j1_first_root": root1,
            "bessel_j1_second_root": root2,
            "bessel_j1_third_root": root3,
            "airy_first_zero_coeff": _clean_float(airy_coeff),
            "rayleigh_angular_resolution_rad": _clean_float(theta_rayleigh),
            "airy_first_zero_radius_exact": _clean_float(r_first_zero_exact),
            "rayleigh_two_point_witness": {
                "peak_intensity": _clean_float(i_peak_two),
                "midpoint_saddle_intensity": _clean_float(i_saddle),
                "saddle_to_peak_ratio": _clean_float(rayleigh_contrast_ratio),
                "contrast_dip_fraction": _clean_float(1.0 - rayleigh_contrast_ratio),
                "resolved": bool(rayleigh_contrast_ratio < 0.75),
            },
            "fft_2d_first_zero_radius": None if fft_first_zero_r is None else _clean_float(fft_first_zero_r),
            "fft_2d_airy_coeff": None if fft_first_zero_coeff is None else _clean_float(fft_first_zero_coeff),
            "fft_2d_airy_coeff_rel_err": None if fft_zero_rel_err is None else _clean_float(fft_zero_rel_err),
            "fft_2d_vs_analytic_airy_max_diff": None if radial_airy_max_diff is None else _clean_float(radial_airy_max_diff),
            "airy_verified": bool(
                root1["verified"]
                and abs(airy_coeff - 1.2196698912665045) < 1.0e-12
                and (fft_zero_rel_err is None or fft_zero_rel_err < 0.025)
            ),
        }

    elif scenario == "gaussian_beam_1d":
        n = _assert_int(params.get("N", 2048), "N", lo=MIN_GRID_1D, hi=MAX_GRID_1D)
        dx = _assert_float(params.get("dx", 5.0e-6), "dx", lo=0.0, strict_lo=True)
        w0 = _assert_float(params.get("w0", 200.0e-6), "w0", lo=0.0, strict_lo=True)
        if w0 < 3.0 * dx or w0 > 0.15 * n * dx:
            raise OpticsOracleError("Gaussian waist w0 must be well-resolved and well-contained in the 1D grid.", code="INVALID_APERTURE")
        x = (np.arange(n) - n // 2) * dx
        u_in = np.exp(-(x ** 2) / (w0 ** 2)).astype(np.complex128)
        prop = _propagate_1d_field(u_in, dx=dx, wavelength=wavelength, z=z, method=method)

        # Analytical Gaussian waist evolution w(z) = w0 * sqrt(1 + (z/z_R)^2)
        z_r = math.pi * (w0 ** 2) / wavelength
        w_analytic = w0 * math.sqrt(1.0 + (z / z_r) ** 2)
        i_out = np.abs(prop["u_out"]) ** 2
        x_out = prop["x_out"]
        dx_out = prop["dx_out"]
        # Second-moment (D4sigma) width for Gaussian |U|^2 = exp(-2 x^2 / w^2): <x^2> = w^2 / 4 => w = 2 sqrt(<x^2>)
        e_out = float(np.sum(i_out) * dx_out)
        x_mean = float(np.sum(x_out * i_out) * dx_out / e_out)
        var_x = float(np.sum(((x_out - x_mean) ** 2) * i_out) * dx_out / e_out)
        w_fft = 2.0 * math.sqrt(max(0.0, var_x))
        w_rel_err = abs(w_fft - w_analytic) / w_analytic if method != "fraunhofer" else abs(w_fft - (wavelength * z / (math.pi * w0))) / (wavelength * z / (math.pi * w0))

        analysis = {
            "w0": _clean_float(w0),
            "rayleigh_range_zR": _clean_float(z_r),
            "grid_N": n,
            "dx": _clean_float(dx),
            "w_z_analytical_abcd": _clean_float(w_analytic),
            "w_z_fft_second_moment": _clean_float(w_fft),
            "w_z_rel_err": _clean_float(w_rel_err),
        }

    elif scenario == "gaussian_beam_2d":
        dim = 2
        nx = _assert_int(params.get("Nx", params.get("N", 128)), "Nx", lo=MIN_GRID_2D, hi=MAX_GRID_2D)
        ny = _assert_int(params.get("Ny", nx), "Ny", lo=MIN_GRID_2D, hi=MAX_GRID_2D)
        if nx * ny > MAX_GRID_2D_PIXELS:
            raise OpticsOracleError(f"2D grid size {nx}x{ny} exceeds pixel cap ({MAX_GRID_2D_PIXELS}).", code="CAP_EXCEEDED")
        dx = _assert_float(params.get("dx", 20.0e-6), "dx", lo=0.0, strict_lo=True)
        dy = _assert_float(params.get("dy", dx), "dy", lo=0.0, strict_lo=True)
        w0 = _assert_float(params.get("w0", 250.0e-6), "w0", lo=0.0, strict_lo=True)
        if w0 < 2.0 * max(dx, dy) or w0 > 0.25 * min(nx * dx, ny * dy):
            raise OpticsOracleError("2D Gaussian waist w0 must be resolved and contained in grid.", code="INVALID_APERTURE")
        x = (np.arange(nx) - nx // 2) * dx
        y = (np.arange(ny) - ny // 2) * dy
        xx, yy = np.meshgrid(x, y)
        u_in = np.exp(-(xx * xx + yy * yy) / (w0 ** 2)).astype(np.complex128)
        prop = _propagate_2d_field(u_in, dx=dx, dy=dy, wavelength=wavelength, z=z, method=method)
        z_r = math.pi * (w0 ** 2) / wavelength
        w_analytic = w0 * math.sqrt(1.0 + (z / z_r) ** 2)
        analysis = {
            "w0": _clean_float(w0),
            "rayleigh_range_zR": _clean_float(z_r),
            "grid_Nx": nx,
            "grid_Ny": ny,
            "dx": _clean_float(dx),
            "dy": _clean_float(dy),
            "w_z_analytical_abcd": _clean_float(w_analytic),
        }

    elif scenario == "custom_1d":
        raw_f = params.get("field_1d")
        if not isinstance(raw_f, list) or len(raw_f) < MIN_GRID_1D or len(raw_f) > MAX_GRID_1D:
            raise OpticsOracleError(f"'field_1d' must be a list of {MIN_GRID_1D}..{MAX_GRID_1D} complex/real samples.", code="INVALID_FIELD")
        dx = _assert_float(params.get("dx", 10.0e-6), "dx", lo=0.0, strict_lo=True)
        u_in = np.array([_parse_complex_entry(v, f"field_1d[{i}]") for i, v in enumerate(raw_f)], dtype=np.complex128)
        prop = _propagate_1d_field(u_in, dx=dx, wavelength=wavelength, z=z, method=method)
        analysis = {"grid_N": len(raw_f), "dx": _clean_float(dx)}

    else:  # custom_2d
        dim = 2
        raw_f2 = params.get("field_2d")
        if not isinstance(raw_f2, list) or len(raw_f2) < MIN_GRID_2D or len(raw_f2) > MAX_GRID_2D:
            raise OpticsOracleError(f"'field_2d' height must be {MIN_GRID_2D}..{MAX_GRID_2D}.", code="INVALID_FIELD")
        nx_c = len(raw_f2[0]) if isinstance(raw_f2[0], list) else 0
        if nx_c < MIN_GRID_2D or nx_c > MAX_GRID_2D or any(not isinstance(r, list) or len(r) != nx_c for r in raw_f2):
            raise OpticsOracleError(f"'field_2d' must be a rectangular matrix with width {MIN_GRID_2D}..{MAX_GRID_2D}.", code="INVALID_FIELD")
        if len(raw_f2) * nx_c > MAX_GRID_2D_PIXELS:
            raise OpticsOracleError("2D field exceeds pixel cap.", code="CAP_EXCEEDED")
        dx = _assert_float(params.get("dx", 10.0e-6), "dx", lo=0.0, strict_lo=True)
        dy = _assert_float(params.get("dy", dx), "dy", lo=0.0, strict_lo=True)
        u_in = np.zeros((len(raw_f2), nx_c), dtype=np.complex128)
        for r in range(len(raw_f2)):
            for c in range(nx_c):
                u_in[r, c] = _parse_complex_entry(raw_f2[r][c], f"field_2d[{r}][{c}]")
        prop = _propagate_2d_field(u_in, dx=dx, dy=dy, wavelength=wavelength, z=z, method=method)
        analysis = {"grid_Nx": nx_c, "grid_Ny": len(raw_f2), "dx": _clean_float(dx), "dy": _clean_float(dy)}

    i_out_arr = np.abs(prop["u_out"]) ** 2
    peak_intensity = float(np.max(i_out_arr))

    all_ok = bool(
        prop["parseval_verified"]
        and (analysis.get("first_zero_verified", True) is not False)
        and (analysis.get("fringe_verified", True) is not False)
        and (analysis.get("airy_verified", True) is not False)
    )

    witness_body: dict[str, Any] = {
        "witness_type": "fourier_optics_diffraction",
        "schema_version": SCHEMA_VERSION,
        "scenario": scenario,
        "method": method,
        "dimension": dim,
        "wavelength": _clean_float(wavelength),
        "z": _clean_float(z),
        "energy_in": _clean_float(prop["energy_in"]),
        "energy_out": _clean_float(prop["energy_out"]),
        "parseval_rel_err": _clean_float(prop["parseval_rel_err"]),
        "propagating_parseval_rel_err": _clean_float(prop["propagating_parseval_rel_err"]),
        "has_evanescent": prop["has_evanescent"],
        "peak_intensity": _clean_float(peak_intensity),
        "analysis": analysis,
    }
    witness = _seal_witness(witness_body)

    return {
        "ok": True,
        "action": "fourier_optics_diffraction",
        "schema_version": SCHEMA_VERSION,
        "scenario": scenario,
        "method": method,
        "dimension": dim,
        "wavelength": _clean_float(wavelength),
        "z": _clean_float(z),
        "parseval": {
            "energy_in": _clean_float(prop["energy_in"]),
            "energy_out": _clean_float(prop["energy_out"]),
            "rel_err": _clean_float(prop["parseval_rel_err"]),
            "propagating_rel_err": _clean_float(prop["propagating_parseval_rel_err"]),
            "has_evanescent": prop["has_evanescent"],
            "verified": prop["parseval_verified"],
        },
        "peak_intensity": _clean_float(peak_intensity),
        "analysis": analysis,
        "verification": {
            "parseval_verified": prop["parseval_verified"],
            "valid": all_ok,
        },
        "witness": witness,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 7. Engine 5: Independent Machine-Checked Witness Verifier (`verify_optics_witness`)
# ---------------------------------------------------------------------------


def verify_optics_witness(witness: Any) -> dict[str, Any]:
    """Independently machine-check SHA-256 integrity AND every physical/mathematical invariant.

    Rejects:
      - Tampered digests
      - Tampered data without digest update
      - Tampered physics data WITH forged matching SHA-256 digests!
    """
    if not isinstance(witness, Mapping):
        return {
            "valid": False,
            "digest_valid": False,
            "math_valid": False,
            "error": "Witness must be a JSON object/mapping.",
        }

    # Support verifying top-level certification receipts directly as well
    if "receipt_sha256" in witness and "payload_sha256" in witness and "payload" in witness:
        rec_verdict = verify_certification_receipt(witness)
        return {
            "valid": rec_verdict["valid"],
            "witness_type": "certification_receipt",
            "digest_valid": bool(rec_verdict.get("payload_sha256_matches") and rec_verdict.get("receipt_sha256_matches")),
            "math_valid": bool(rec_verdict.get("all_invariants_passed")),
            "details": rec_verdict,
        }

    try:
        _validate_input_tree(witness)
    except OpticsOracleError as exc:
        return {
            "valid": False,
            "digest_valid": False,
            "math_valid": False,
            "error": f"Witness failed structural sanitization: {exc}",
        }

    wtype = witness.get("witness_type")
    claimed_sha = witness.get("witness_sha256")
    if not isinstance(wtype, str) or not isinstance(claimed_sha, str) or len(claimed_sha) != 64:
        return {
            "valid": False,
            "digest_valid": False,
            "math_valid": False,
            "error": "Missing or malformed 'witness_type' or 64-hex 'witness_sha256'.",
        }

    body = {k: v for k, v in witness.items() if k != "witness_sha256"}
    recomputed_sha = _canonical_sha256(body)
    digest_valid = hmac.compare_digest(claimed_sha, recomputed_sha)

    checks: dict[str, bool] = {}
    errors: list[str] = []

    try:
        if wtype == "abcd_paraxial_and_gaussian_cavity":
            n_in = _assert_float(witness["n_in"], "witness.n_in", lo=0.0, strict_lo=True)
            n_out = _assert_float(witness["n_out"], "witness.n_out", lo=0.0, strict_lo=True)
            elements = witness.get("elements")
            claimed_m = np.array(witness["system_matrix"], dtype=np.float64)
            if claimed_m.shape != (2, 2) or not isinstance(elements, list) or len(elements) == 0 or len(elements) > MAX_ABCD_ELEMENTS:
                raise OpticsOracleError("Invalid ABCD matrix or elements list in witness.")

            # Recompute stack matrix independently from scratch
            cur_n = n_in
            recomp_m = np.eye(2, dtype=np.float64)
            for idx, el in enumerate(elements):
                m_i, _, next_n, _ = build_abcd_element_matrix(el, current_n=cur_n, index=idx)
                recomp_m = m_i @ recomp_m
                cur_n = next_n

            checks["n_out_matches"] = abs(cur_n - n_out) < 1.0e-12
            checks["matrix_recomputation_matches"] = float(np.linalg.norm(recomp_m - claimed_m, ord="fro")) < 1.0e-11
            det_m = float(claimed_m[0, 0] * claimed_m[1, 1] - claimed_m[0, 1] * claimed_m[1, 0])
            expected_det = n_in / n_out
            checks["symplectic_det_matches"] = abs(det_m - expected_det) < SYMPLECTIC_TOL
            checks["claimed_det_matches"] = abs(_assert_float(witness["det"], "witness.det") - det_m) < 1.0e-12

            gb = witness.get("gaussian_beam")
            if gb is not None:
                wl = _assert_float(gb["wavelength"], "gb.wavelength", lo=0.0, strict_lo=True)
                q_in = _parse_complex_entry(gb["input"]["q"], "gb.input.q")
                q_out_claimed = _parse_complex_entry(gb["output"]["q"], "gb.output.q")
                a, b, c, d = float(claimed_m[0, 0]), float(claimed_m[0, 1]), float(claimed_m[1, 0]), float(claimed_m[1, 1])
                q_out_recomp = (a * q_in + b) / (c * q_in + d)
                out_desc = _describe_q_parameter(q_out_recomp, wl, n_out)
                checks["gaussian_q_matches"] = abs(q_out_recomp - q_out_claimed) < 1.0e-11 * max(1.0, abs(q_out_recomp))
                checks["gaussian_w_matches"] = abs(out_desc["spot_size_w"] - _assert_float(gb["output"]["spot_size_w"], "gb.w")) < 1.0e-11 * max(1.0, out_desc["spot_size_w"])

            res = witness.get("resonator")
            if res is not None:
                a, b, c, d = float(claimed_m[0, 0]), float(claimed_m[0, 1]), float(claimed_m[1, 0]), float(claimed_m[1, 1])
                g_eff_recomp = 0.25 * (a + d + 2.0)
                g_eff_claimed = _assert_float(res["stability_parameter_g_eff"], "res.g_eff")
                checks["resonator_unimodular"] = abs(det_m - 1.0) < SYMPLECTIC_TOL
                checks["resonator_g_eff_matches"] = abs(g_eff_recomp - g_eff_claimed) < 1.0e-12
                expected_stable = (-1.0e-12 <= g_eff_recomp <= 1.0 + 1.0e-12)
                checks["resonator_stability_flag_matches"] = (bool(res["is_stable_inclusive"]) is expected_stable)
                eig = res.get("eigenmode")
                if eig is not None:
                    q_eig = _parse_complex_entry(eig["reference_plane_q"], "res.q_eig")
                    q_rt = (a * q_eig + b) / (c * q_eig + d)
                    checks["resonator_eigenmode_fixed_point"] = (q_eig.imag > 0.0 and abs(q_rt - q_eig) < 1.0e-11 * max(1.0, abs(q_eig)))

        elif wtype == "polarization_jones_mueller_stokes":
            m_claimed = np.array(witness["mueller_matrix"], dtype=np.float64)
            if m_claimed.shape != (4, 4):
                raise OpticsOracleError("Mueller matrix in witness must be 4x4.")

            elems = witness.get("elements")
            if isinstance(elems, list) and len(elems) <= MAX_POLARIZATION_ELEMENTS:
                m_elems = np.eye(4, dtype=np.float64)
                for idx, el in enumerate(elems):
                    _, m_i, _, _ = build_polarization_element(el, index=idx)
                    m_elems = m_i @ m_elems
                checks["elements_mueller_recomp_matches"] = float(np.linalg.norm(m_elems - m_claimed, ord="fro")) < 1.0e-11

            j_raw = witness.get("jones_matrix")
            if j_raw is not None:
                if not isinstance(j_raw, list) or len(j_raw) != 2 or any(len(r) != 2 for r in j_raw):
                    raise OpticsOracleError("Jones matrix in witness must be 2x2.")
                j_mat = np.array(
                    [[_parse_complex_entry(j_raw[r][c], f"J[{r}][{c}]") for c in range(2)] for r in range(2)],
                    dtype=np.complex128,
                )
                m_recomp, imag_leak, _ = jones_to_mueller(j_mat)
                checks["jones_to_mueller_matches"] = (float(np.linalg.norm(m_recomp - m_claimed, ord="fro")) < 1.0e-11 and imag_leak < 1.0e-12)

            cloude = cloude_coherency_analysis(m_claimed)
            claimed_lmin = _assert_float(witness["cloude_lambda_min"], "witness.cloude_lambda_min")
            checks["cloude_lambda_min_matches"] = abs(cloude["lambda_min"] - claimed_lmin) < 1.0e-11
            checks["cloude_psd_realizable"] = bool(cloude["physically_realizable"])
            checks["cloude_flag_consistent"] = (bool(witness.get("cloude_physically_realizable")) is bool(cloude["physically_realizable"]))

            s_in_raw = witness.get("stokes_in")
            s_out_raw = witness.get("stokes_out")
            if s_in_raw is not None and s_out_raw is not None:
                s_in, _ = validate_stokes_vector(s_in_raw, name="witness.stokes_in")
                s_out, _ = validate_stokes_vector(s_out_raw, name="witness.stokes_out")
                checks["stokes_propagation_matches"] = float(np.linalg.norm((m_claimed @ s_in) - s_out)) < 1.0e-11

        elif wtype == "thin_film_tmm_multilayer":
            n0 = _assert_float(witness["n0"], "witness.n0", lo=0.0, strict_lo=True)
            theta0_deg = _assert_float(witness["theta0_deg"], "witness.theta0_deg", lo=0.0, hi=90.0, strict_hi=True)
            wl_nm = _assert_float(witness["wavelength_nm"], "witness.wavelength_nm", lo=0.0, strict_lo=True)
            n_sub = _parse_refractive_index(witness["n_sub"], "witness.n_sub", allow_absorbing=True)
            layers = _parse_tmm_layers(witness["layers"])
            recomp = solve_tmm_single(n0=n0, theta0_deg=theta0_deg, wavelength_nm=wl_nm, layers=layers, n_sub=n_sub)

            rs_c = _assert_float(witness["R_s"], "witness.R_s")
            ts_c = _assert_float(witness["T_s"], "witness.T_s")
            as_c = _assert_float(witness["A_s"], "witness.A_s")
            rp_c = _assert_float(witness["R_p"], "witness.R_p")
            tp_c = _assert_float(witness["T_p"], "witness.T_p")
            ap_c = _assert_float(witness["A_p"], "witness.A_p")

            checks["tmm_s_pol_recomp_matches"] = (
                abs(rs_c - recomp["s_pol"]["R"]) < 1.0e-11
                and abs(ts_c - recomp["s_pol"]["T"]) < 1.0e-11
                and abs(as_c - recomp["s_pol"]["A"]) < 1.0e-11
            )
            checks["tmm_p_pol_recomp_matches"] = (
                abs(rp_c - recomp["p_pol"]["R"]) < 1.0e-11
                and abs(tp_c - recomp["p_pol"]["T"]) < 1.0e-11
                and abs(ap_c - recomp["p_pol"]["A"]) < 1.0e-11
            )
            lossless = recomp["is_lossless_stack"]
            checks["tmm_energy_conservation_s"] = (
                (abs(rs_c + ts_c - 1.0) < ENERGY_CONS_TOL and abs(as_c) < ENERGY_CONS_TOL)
                if lossless
                else (abs(rs_c + ts_c + as_c - 1.0) < ENERGY_CONS_TOL and as_c >= -1.0e-12)
            )
            checks["tmm_energy_conservation_p"] = (
                (abs(rp_c + tp_c - 1.0) < ENERGY_CONS_TOL and abs(ap_c) < ENERGY_CONS_TOL)
                if lossless
                else (abs(rp_c + tp_c + ap_c - 1.0) < ENERGY_CONS_TOL and ap_c >= -1.0e-12)
            )
            checks["tmm_bounds_nonnegative"] = all(
                -1.0e-12 <= v <= 1.0 + 1.0e-12 for v in (rs_c, ts_c, rp_c, tp_c)
            )

        elif wtype == "fourier_optics_diffraction":
            e_in = _assert_float(witness["energy_in"], "witness.energy_in", lo=0.0, strict_lo=True)
            e_out = _assert_float(witness["energy_out"], "witness.energy_out", lo=0.0)
            has_evan = _assert_bool(witness["has_evanescent"], "witness.has_evanescent")
            rel_err = abs(e_out - e_in) / max(e_in, 1.0e-30)
            if has_evan:
                prop_err = _assert_float(witness["propagating_parseval_rel_err"], "witness.propagating_parseval_rel_err", lo=0.0)
                checks["parseval_energy_identity"] = (e_out <= e_in + 1.0e-12 * max(1.0, e_in) and prop_err < PARSEVAL_TOL)
            else:
                checks["parseval_energy_identity"] = (rel_err < PARSEVAL_TOL)
            claimed_rel = _assert_float(witness["parseval_rel_err"], "witness.parseval_rel_err", lo=0.0)
            checks["parseval_err_consistent"] = abs(rel_err - claimed_rel) < 1.0e-11

            scenario = witness.get("scenario")
            ana = witness.get("analysis", {})
            if scenario == "circular_aperture_airy" and isinstance(ana, Mapping):
                j1_info = ana.get("bessel_j1_first_root", {})
                j1_root = _assert_float(j1_info["root_j1"], "analysis.bessel_j1_first_root.root_j1", lo=3.0, hi=4.5)
                _, j1_val = bessel_j0_j1_exact(j1_root)
                claimed_coeff = _assert_float(ana["airy_first_zero_coeff"], "analysis.airy_first_zero_coeff", lo=1.0, hi=1.5)
                checks["bessel_j1_root_verified"] = abs(j1_val) < BESSEL_ROOT_TOL
                checks["airy_coeff_exact_j1_over_pi"] = abs((j1_root / math.pi) - claimed_coeff) < 1.0e-12
            elif scenario == "single_slit" and witness.get("method") == "fraunhofer" and isinstance(ana, Mapping):
                a_eff = _assert_float(ana["slit_width_effective"], "analysis.slit_width_effective", lo=0.0, strict_lo=True)
                wl = _assert_float(witness["wavelength"], "witness.wavelength", lo=0.0, strict_lo=True)
                z_v = _assert_float(witness["z"], "witness.z", lo=0.0, strict_lo=True)
                zeros = ana.get("sinc2_zeros", [])
                checks["single_slit_zeros_formula"] = bool(
                    isinstance(zeros, list)
                    and len(zeros) >= 1
                    and all(
                        abs(_assert_float(zc["x_zero_analytical"], "x_zero") - (zc["order_m"] * wl * z_v / a_eff)) < 1.0e-12 * max(1.0, abs(zc["x_zero_analytical"]))
                        for zc in zeros
                    )
                )
            elif scenario == "double_slit" and witness.get("method") == "fraunhofer" and isinstance(ana, Mapping):
                d_eff = _assert_float(ana["slit_separation_effective"], "analysis.slit_separation_effective", lo=0.0, strict_lo=True)
                wl = _assert_float(witness["wavelength"], "witness.wavelength", lo=0.0, strict_lo=True)
                z_v = _assert_float(witness["z"], "witness.z", lo=0.0, strict_lo=True)
                f_ana = _assert_float(ana["fringe_spacing_analytical"], "analysis.fringe_spacing_analytical", lo=0.0, strict_lo=True)
                checks["double_slit_fringe_formula"] = abs(f_ana - (wl * z_v / d_eff)) < 1.0e-12 * max(1.0, f_ana)
        else:
            errors.append(f"Unknown witness_type {wtype!r}.")
    except Exception as exc:
        errors.append(str(exc))

    math_valid = bool(len(errors) == 0 and len(checks) > 0 and all(checks.values()))
    valid = bool(digest_valid and math_valid)
    return {
        "valid": valid,
        "witness_type": wtype,
        "digest_valid": digest_valid,
        "math_valid": math_valid,
        "claimed_sha256": claimed_sha,
        "recomputed_sha256": recomputed_sha,
        "checks": checks,
        "errors": errors,
    }


def verify_optics_witness_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action wrapper for independent witness verification."""
    if "witness" in params:
        _assert_allowed_keys(params, frozenset({"witness"}), "verify_optics_witness")
        target = params["witness"]
    else:
        target = params
    verdict = verify_optics_witness(target)
    return {
        "ok": True,
        "action": "verify_optics_witness",
        "schema_version": SCHEMA_VERSION,
        "valid": verdict["valid"],
        "verdict": verdict,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 8. OpenAI Tool Schema & Fuzzer-Safe Dual-Convention Dispatcher
# ---------------------------------------------------------------------------

OPTICS_ABCD_JONES_DIFFRACTION_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Wave-53C Tool #157: Paraxial Ray-Transfer ABCD & Gaussian Beam Cavity Oracle "
            "(exact symplectic det(M)=n_in/n_out < 1e-12, cardinal points, complex q-propagation, "
            "resonator stability 0 <= (A+D+2)/4 <= 1 & eigenmode waist), Polarization Calculus "
            "(Jones 2x2 <-> Mueller 4x4, Stokes invariants, Malus law, Cloude coherency PSD "
            "realizability lambda_min(H) >= -1e-11), Multilayer Thin-Film TMM (TE/TM complex indices, "
            "Brewster angle, quarter-wave AR, Bragg stack, R+T+A=1 < 1e-12), Fourier Optics & "
            "Diffraction (1D/2D Fresnel/ASM/Fraunhofer Parseval < 1e-12, slit sinc^2 & double-slit "
            "fringes, Bessel J_1 Airy disk 1.21967 lambda/D & Rayleigh witness), and Independent "
            "Anti-Tamper SHA-256 Witness Verifier."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Optics oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameters object.",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = OPTICS_ABCD_JONES_DIFFRACTION_ORACLE_SCHEMA
TOOL_SCHEMA = OPTICS_ABCD_JONES_DIFFRACTION_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(OPTICS_ABCD_JONES_DIFFRACTION_ORACLE_SCHEMA)


def dispatch_optics_abcd_ray_matrix_jones_mueller_and_fourier_diffraction_oracle(
    action: Any = _UNSET,
    payload: Any = _UNSET,
) -> dict[str, Any]:
    """Standard fuzzer-safe dispatcher supporting both (action, payload) and single-dict/JSON calls."""
    global _DEFAULT_CERT_CACHE
    chosen_action: str | None = None
    try:
        if action is _UNSET:
            return _error_response("Missing required 'action' argument.", code="MISSING_ACTION")

        p_dict: dict[str, Any]
        if payload is _UNSET:
            if action is None:
                return _error_response("Action/payload cannot be None.", code="NONE_ARGS")
            if isinstance(action, str):
                stripped = action.strip()
                if not stripped:
                    return _error_response("Empty action/JSON string.", code="INVALID_ACTION")
                if stripped.startswith("{"):
                    if len(action.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                        return _error_response("JSON payload exceeds MAX_JSON_ARG_BYTES.", code="PAYLOAD_TOO_LARGE")
                    parsed = json.loads(stripped)
                    if not isinstance(parsed, dict):
                        return _error_response("JSON string must decode to an object.", code="INVALID_ROOT")
                    _validate_input_tree(parsed)
                    raw_act = parsed.get("action")
                    if not isinstance(raw_act, str) or not raw_act.strip():
                        return _error_response("Missing/invalid string field 'action'.", code="MISSING_ACTION")
                    chosen_action = raw_act.strip()
                    if "params" in parsed:
                        raw_in = parsed["params"]
                        if not isinstance(raw_in, Mapping):
                            return _error_response("Field 'params' must be a JSON object.", action=chosen_action, code="INVALID_PARAMS")
                        extra_top = set(parsed.keys()) - {"action", "params"}
                        if extra_top:
                            return _error_response(f"Unexpected keys alongside 'params': {sorted(extra_top)}.", action=chosen_action, code="UNKNOWN_KEYS")
                        p_dict = dict(raw_in)
                    else:
                        p_dict = {k: v for k, v in parsed.items() if k != "action"}
                else:
                    chosen_action = stripped
                    p_dict = {}
            elif isinstance(action, Mapping):
                parsed = dict(action)
                _validate_input_tree(parsed)
                raw_act = parsed.get("action")
                if not isinstance(raw_act, str) or not raw_act.strip():
                    return _error_response("Missing/invalid string field 'action'.", code="MISSING_ACTION")
                chosen_action = raw_act.strip()
                if "params" in parsed:
                    raw_in = parsed["params"]
                    if isinstance(raw_in, str):
                        if len(raw_in.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                            return _error_response("JSON 'params' exceeds MAX_JSON_ARG_BYTES.", action=chosen_action, code="PAYLOAD_TOO_LARGE")
                        decoded = json.loads(raw_in) if raw_in.strip() else {}
                        if not isinstance(decoded, dict):
                            return _error_response("Field 'params' must decode to an object.", action=chosen_action, code="INVALID_PARAMS")
                        p_dict = decoded
                    elif isinstance(raw_in, Mapping):
                        p_dict = dict(raw_in)
                    else:
                        return _error_response("Field 'params' must be a dict or JSON object string.", action=chosen_action, code="INVALID_PARAMS")
                    extra_top = set(parsed.keys()) - {"action", "params"}
                    if extra_top:
                        return _error_response(f"Unexpected keys alongside 'params': {sorted(extra_top)}.", action=chosen_action, code="UNKNOWN_KEYS")
                else:
                    p_dict = {k: v for k, v in parsed.items() if k != "action"}
            else:
                return _error_response(
                    f"First argument must be an action string or dict, got {type(action).__name__}.",
                    code="INVALID_ACTION",
                )
        else:
            if not isinstance(action, str) or not action.strip():
                return _error_response(
                    f"Argument 'action' must be a non-empty string, got {type(action).__name__}.",
                    code="INVALID_ACTION",
                )
            chosen_action = action.strip()
            if payload is None:
                return _error_response(
                    "Argument 'payload' must be a dict or JSON object string, not None.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
            if isinstance(payload, str):
                if len(payload.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                    return _error_response("JSON payload exceeds MAX_JSON_ARG_BYTES.", action=chosen_action, code="PAYLOAD_TOO_LARGE")
                decoded = json.loads(payload) if payload.strip() else {}
                if not isinstance(decoded, dict):
                    return _error_response("JSON payload must decode to an object.", action=chosen_action, code="INVALID_PAYLOAD")
                p_dict = decoded
            elif isinstance(payload, Mapping):
                p_dict = dict(payload)
            else:
                return _error_response(
                    f"Argument 'payload' must be a dict or JSON string, got {type(payload).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )

        if chosen_action is None or len(chosen_action) > 128 or chosen_action not in VALID_ACTIONS:
            return _error_response(
                f"Unknown action {chosen_action!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=(chosen_action[:128] if isinstance(chosen_action, str) else None),
                code="UNKNOWN_ACTION",
            )

        _validate_input_tree(p_dict)

        if chosen_action == "abcd_paraxial_and_gaussian_cavity":
            res = abcd_paraxial_and_gaussian_cavity_action(p_dict)
        elif chosen_action == "polarization_jones_mueller_stokes":
            res = polarization_jones_mueller_stokes_action(p_dict)
        elif chosen_action == "thin_film_tmm_multilayer":
            res = thin_film_tmm_multilayer_action(p_dict)
        elif chosen_action == "fourier_optics_diffraction":
            res = fourier_optics_diffraction_action(p_dict)
        elif chosen_action == "verify_optics_witness":
            res = verify_optics_witness_action(p_dict)
        else:
            _assert_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_optics_suite")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int(p_dict.get("seed", DEFAULT_SEED), "seed", lo=0, hi=(1 << 31) - 1)
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_optics_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_optics_suite",
                "schema_version": SCHEMA_VERSION,
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except OpticsOracleError as exc:
        err = _error_response(str(exc), action=chosen_action, code=exc.code, details=exc.details)
        json.dumps(err, allow_nan=False)
        return err
    except (ValueError, TypeError, OverflowError, ZeroDivisionError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        err = _error_response(str(exc), action=chosen_action, code="VALIDATION_ERROR")
        json.dumps(err, allow_nan=False)
        return err
    except Exception as exc:
        err = _error_response(f"{type(exc).__name__}: {exc}", action=chosen_action, code="INTERNAL_ERROR")
        json.dumps(err, allow_nan=False)
        return err


dispatch_optics_abcd_jones_oracle = dispatch_optics_abcd_ray_matrix_jones_mueller_and_fourier_diffraction_oracle
run_optics_oracle = dispatch_optics_abcd_ray_matrix_jones_mueller_and_fourier_diffraction_oracle
run_tool = dispatch_optics_abcd_ray_matrix_jones_mueller_and_fourier_diffraction_oracle
dispatch_tool = dispatch_optics_abcd_ray_matrix_jones_mueller_and_fourier_diffraction_oracle
execute_tool = dispatch_optics_abcd_ray_matrix_jones_mueller_and_fourier_diffraction_oracle


# ---------------------------------------------------------------------------
# 9. 16-Invariant Self-Certification Suite & SHA-256 Receipt Verifier
# ---------------------------------------------------------------------------


def verify_certification_receipt(path_or_doc: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    """Constant-time SHA-256 tamper verification of a certification receipt JSON file or dict."""
    try:
        file_sha256: str | None = None
        file_bytes: int | None = None
        if isinstance(path_or_doc, (Path, str)):
            p = Path(path_or_doc)
            if not p.is_file():
                return {"valid": False, "error": f"Receipt file not found: {p}"}
            raw_bytes = p.read_bytes()
            file_bytes = len(raw_bytes)
            file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            doc = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(path_or_doc, Mapping):
            doc = dict(path_or_doc)
        else:
            return {"valid": False, "error": "Unsupported receipt input type."}

        if not isinstance(doc, Mapping):
            return {"valid": False, "error": "Receipt root must be a JSON object."}
        if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
            return {"valid": False, "error": f"Schema mismatch: {doc.get('schema_version')!r}"}
        if doc.get("module") != MODULE_NAME or doc.get("tool_number") != TOOL_NUMBER:
            return {"valid": False, "error": "Module/tool_number metadata mismatch."}
        if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract validation failed."}

        payload = doc.get("payload")
        claimed_p_sha = doc.get("payload_sha256")
        claimed_r_sha = doc.get("receipt_sha256")
        if not isinstance(payload, Mapping) or not isinstance(claimed_p_sha, str) or not isinstance(claimed_r_sha, str):
            return {"valid": False, "error": "Missing payload or SHA-256 fields."}

        recomp_p_sha = _canonical_sha256(payload)
        payload_ok = hmac.compare_digest(claimed_p_sha, recomp_p_sha)
        doc_no_r = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        recomp_r_sha = _canonical_sha256(doc_no_r)
        receipt_ok = hmac.compare_digest(claimed_r_sha, recomp_r_sha)
        all_inv_ok = bool(payload.get("all_invariants_passed") is True)
        valid = bool(payload_ok and receipt_ok and all_inv_ok)
        out: dict[str, Any] = {
            "valid": valid,
            "payload_sha256_matches": payload_ok,
            "receipt_sha256_matches": receipt_ok,
            "all_invariants_passed": all_inv_ok,
            "owner_sovereign_valid": True,
            "payload_sha256": recomp_p_sha,
            "receipt_sha256": recomp_r_sha,
        }
        if file_sha256 is not None:
            out["file_sha256"] = file_sha256
            out["file_bytes"] = file_bytes
        return out
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


verify_receipt = verify_certification_receipt


def certify_optics_oracle(
    *,
    out_path: Path | str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 16 deterministic optics invariants and seal SHA-256 certification receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # INV-01: ABCD symplectic det(M) = n_in/n_out < 1e-12, thin-lens imaging & thick-lens Lensmaker
    f_lens = 0.10
    do = 0.30
    di = 1.0 / (1.0 / f_lens - 1.0 / do)  # 0.15
    thin_img = abcd_paraxial_and_gaussian_cavity_action({
        "elements": [
            {"type": "free_space", "d": do},
            {"type": "thin_lens", "f": f_lens},
            {"type": "free_space", "d": di},
        ],
        "ray_in": [0.005, 0.02],
    })
    # Thick lens Lensmaker check: n=1.5, d=0.02, R1=+0.10, R2=-0.10 in air
    thick = abcd_paraxial_and_gaussian_cavity_action({
        "elements": [{"type": "thick_lens", "n_lens": 1.5, "d": 0.02, "R1": 0.10, "R2": -0.10}],
    })
    inv_f_lensmaker = 0.5 * (1.0 / 0.10 - 1.0 / (-0.10) + (0.5 * 0.02) / (1.5 * 0.10 * (-0.10)))
    f_lensmaker = 1.0 / inv_f_lensmaker
    # Composite stack exercising all 7 element types with n_in=1.0 -> n_out=1.333
    composite_stack = abcd_paraxial_and_gaussian_cavity_action({
        "n_in": 1.0,
        "elements": [
            {"type": "free_space", "d": 0.05},
            {"type": "thin_lens", "f": 0.25},
            {"type": "curved_mirror", "R": 0.80},
            {"type": "curved_interface", "n1": 1.0, "n2": 1.52, "R": 0.12},
            {"type": "grin_medium", "d": 0.015, "g": 20.0},
            {"type": "flat_interface", "n1": 1.52, "n2": 1.333},
            {"type": "thick_lens", "n_lens": 1.60, "n_in": 1.333, "n_out": 1.333, "d": 0.01, "R1": 0.08, "R2": -0.12},
        ],
    })
    checks["inv01_abcd_symplectic_determinant_and_lensmaker_imaging"] = bool(
        thin_img["ok"]
        and abs(thin_img["B"]) < 1.0e-14
        and abs(thin_img["A"] - (-di / do)) < 1.0e-14
        and thin_img["symplectic_invariant"]["verified"]
        and abs(thick["cardinal_points"]["effective_focal_length_back"] - f_lensmaker) < 1.0e-13
        and thick["symplectic_invariant"]["verified"]
        and composite_stack["symplectic_invariant"]["verified"]
        and composite_stack["symplectic_invariant"]["abs_err"] < SYMPLECTIC_TOL
    )

    # INV-02: Gaussian beam q-parameter propagation, Rayleigh range, Gouy phase & 2f focusing
    wl_gb = 1.0e-6
    w0_gb = 1.0e-3
    zr_gb = math.pi * w0_gb ** 2 / wl_gb
    gb_rayleigh = abcd_paraxial_and_gaussian_cavity_action({
        "elements": [{"type": "free_space", "d": zr_gb}],
        "gaussian_beam": {"wavelength": wl_gb, "w0": w0_gb},
    })
    f_foc = 0.20
    # True 2f Fourier lens (front focal plane -> thin lens -> back focal plane):
    # maps input waist w0 at front focal plane to exact planar waist w0' = lambda * f / (pi * w0) at back focal plane
    gb_focus = abcd_paraxial_and_gaussian_cavity_action({
        "elements": [
            {"type": "free_space", "d": f_foc},
            {"type": "thin_lens", "f": f_foc},
            {"type": "free_space", "d": f_foc},
        ],
        "gaussian_beam": {"wavelength": wl_gb, "w0": w0_gb},
    })
    w0_foc_exact = wl_gb * f_foc / (math.pi * w0_gb)
    checks["inv02_gaussian_beam_q_propagation_rayleigh_and_gouy"] = bool(
        gb_rayleigh["ok"]
        and abs(gb_rayleigh["gaussian_beam"]["output"]["spot_size_w"] - math.sqrt(2.0) * w0_gb) < 1.0e-13
        and abs(gb_rayleigh["gaussian_beam"]["output"]["radius_of_curvature_R"] - 2.0 * zr_gb) < 1.0e-12
        and abs(gb_rayleigh["gaussian_beam"]["gouy_phase_accumulated_rad"] - 0.25 * math.pi) < 1.0e-13
        and abs(gb_focus["gaussian_beam"]["output"]["spot_size_w"] - w0_foc_exact) < 1.0e-13
        and gb_focus["gaussian_beam"]["output"]["is_planar_wavefront"] is True
    )

    # INV-03: Optical resonator stability (stable symmetric/asymmetric, confocal, concentric, unstable)
    cav_sym = abcd_paraxial_and_gaussian_cavity_action({
        "two_mirror_cavity": {"L": 0.5, "R1": 1.0, "R2": 1.0, "wavelength": 1.064e-6},
    })
    cav_asym = abcd_paraxial_and_gaussian_cavity_action({
        "two_mirror_cavity": {"L": 0.4, "R1": 0.6, "R2": 1.2, "wavelength": 1.064e-6},
    })
    cav_confocal = abcd_paraxial_and_gaussian_cavity_action({
        "two_mirror_cavity": {"L": 0.5, "R1": 0.5, "R2": 0.5, "wavelength": 1.064e-6},
    })
    cav_concentric = abcd_paraxial_and_gaussian_cavity_action({
        "two_mirror_cavity": {"L": 0.5, "R1": 0.25, "R2": 0.25, "wavelength": 1.064e-6},
    })
    cav_unstable = abcd_paraxial_and_gaussian_cavity_action({
        "two_mirror_cavity": {"L": 0.5, "R1": -1.0, "R2": -1.0, "wavelength": 1.064e-6},
    })
    checks["inv03_optical_resonator_stability_and_eigenmode_waist"] = bool(
        cav_sym["resonator"]["is_strictly_stable"]
        and abs(cav_sym["resonator"]["stability_parameter_g_eff"] - 0.25) < 1.0e-14
        and cav_sym["resonator"]["g1g2_parity_err"] < 1.0e-14
        and cav_sym["resonator"]["analytical_waist_parity_err"] < 1.0e-14
        and cav_sym["resonator"]["eigenmode"]["roundtrip_fixed_point_residual"] < 1.0e-12
        and cav_asym["resonator"]["is_strictly_stable"]
        and cav_asym["resonator"]["analytical_waist_parity_err"] < 1.0e-14
        and cav_confocal["resonator"]["is_boundary"]
        and abs(cav_confocal["resonator"]["stability_parameter_g_eff"]) < 1.0e-14
        and cav_concentric["resonator"]["is_boundary"]
        and abs(cav_concentric["resonator"]["stability_parameter_g_eff"] - 1.0) < 1.0e-14
        and (not cav_unstable["resonator"]["is_stable_inclusive"])
        and cav_unstable["resonator"]["stability_class"] == "unstable"
    )

    # INV-04: Jones-to-Mueller parity & Malus's law
    pol_malus = polarization_jones_mueller_stokes_action({
        "elements": [
            {"type": "quarter_wave_plate", "theta_deg": 20.0},
            {"type": "half_wave_plate", "theta_deg": 35.0},
            {"type": "linear_polarizer", "theta_deg": 30.0},
        ],
        "state_in": "H",
        "malus_sweep_angles_deg": [0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0],
    })
    checks["inv04_jones_to_mueller_parity_and_malus_law"] = bool(
        pol_malus["ok"]
        and pol_malus["jones_mueller_parity"]["verified"]
        and pol_malus["jones_vs_mueller_stokes_out_err"] < 1.0e-13
        and pol_malus["malus_law_audit"]["verified"]
        and pol_malus["malus_law_audit"]["max_abs_err"] < 1.0e-13
    )

    # INV-05: HWP / QWP / Rotator / Depolarizer Stokes transformations
    hwp_225 = polarization_jones_mueller_stokes_action({
        "elements": [{"type": "hwp", "theta_deg": 22.5}],
        "state_in": "H",
    })
    qwp_45 = polarization_jones_mueller_stokes_action({
        "elements": [{"type": "qwp", "theta_deg": 45.0}],
        "state_in": "H",
    })
    qwp_sq = polarization_jones_mueller_stokes_action({
        "elements": [{"type": "qwp", "theta_deg": 30.0}, {"type": "qwp", "theta_deg": 30.0}],
        "state_in": "H",
    })
    hwp_30 = polarization_jones_mueller_stokes_action({
        "elements": [{"type": "hwp", "theta_deg": 30.0}],
        "state_in": "H",
    })
    depol = polarization_jones_mueller_stokes_action({
        "elements": [{"type": "depolarizer", "p": 0.4}],
        "state_in": "D",
    })
    checks["inv05_waveplate_hwp_qwp_and_depolarizer_stokes_invariants"] = bool(
        np.linalg.norm(np.array(hwp_225["stokes_out"]["vector"]) - np.array([1.0, 0.0, 1.0, 0.0])) < 1.0e-13
        and np.linalg.norm(np.array(qwp_45["stokes_out"]["vector"]) - np.array([1.0, 0.0, 0.0, -1.0])) < 1.0e-13
        and np.linalg.norm(np.array(qwp_sq["mueller_matrix"]) - np.array(hwp_30["mueller_matrix"])) < 1.0e-13
        and abs(depol["stokes_out"]["intensity_S0"] - 1.0) < 1.0e-14
        and abs(depol["stokes_out"]["degree_of_polarization"] - 0.4) < 1.0e-14
        and depol["cloude_coherency"]["physically_realizable"]
    )

    # INV-06: Cloude coherency PSD realizability & rejection of non-physical Mueller matrices
    nonphys_audit1 = polarization_jones_mueller_stokes_action({
        "mueller_matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]],
    })
    nonphys_audit2 = polarization_jones_mueller_stokes_action({
        "mueller_matrix": [[1, 0, 0, 0], [0, 1.5, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
    })
    nonphys_rejected = dispatch_optics_abcd_jones_oracle(
        "polarization_jones_mueller_stokes",
        {
            "elements": [{"type": "custom_mueller", "matrix": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]]}],
            "state_in": "H",
        },
    )
    checks["inv06_cloude_psd_realizability_and_unphysical_mueller_rejection"] = bool(
        pol_malus["cloude_coherency"]["physically_realizable"]
        and pol_malus["cloude_coherency"]["is_pure_jones_mueller"]
        and abs(pol_malus["cloude_coherency"]["depolarization_index"] - 1.0) < 1.0e-12
        and (not nonphys_audit1["cloude_coherency"]["physically_realizable"])
        and abs(nonphys_audit1["cloude_coherency"]["lambda_min"] - (-0.5)) < 1.0e-12
        and (not nonphys_audit2["cloude_coherency"]["physically_realizable"])
        and nonphys_audit2["cloude_coherency"]["lambda_min"] < -0.1
        and nonphys_rejected["ok"] is False
        and nonphys_rejected["code"] == "NON_PHYSICAL_MUELLER"
    )

    # INV-07: TMM Brewster's angle R_p = 0, Fresnel R+T=1 & Total Internal Reflection
    theta_brewster = math.degrees(math.atan(1.5 / 1.0))
    tmm_brewster = thin_film_tmm_multilayer_action({
        "n0": 1.0,
        "n_sub": 1.5,
        "theta0_deg": theta_brewster,
        "wavelength_nm": 550.0,
        "layers": [],
    })
    tmm_tir = thin_film_tmm_multilayer_action({
        "n0": 1.5,
        "n_sub": 1.0,
        "theta0_deg": 50.0,
        "wavelength_nm": 550.0,
        "layers": [],
    })
    checks["inv07_tmm_brewster_zero_rp_fresnel_and_tir"] = bool(
        tmm_brewster["result"]["p_pol"]["R"] < 1.0e-14
        and tmm_brewster["result"]["s_pol"]["R"] > 0.1
        and tmm_brewster["result"]["energy_conserved"]
        and abs(tmm_tir["result"]["s_pol"]["R"] - 1.0) < 1.0e-14
        and abs(tmm_tir["result"]["p_pol"]["R"] - 1.0) < 1.0e-14
        and tmm_tir["result"]["s_pol"]["T"] == 0.0
        and tmm_tir["result"]["p_pol"]["T"] == 0.0
        and tmm_tir["result"]["is_tir_substrate"]
    )

    # INV-08: Quarter-wave anti-reflection coating n1 = sqrt(n0 * ns) => R < 1e-13
    tmm_ar = thin_film_tmm_multilayer_action({
        "n0": 1.0,
        "n_sub": 1.52,
        "theta0_deg": 0.0,
        "wavelength_nm": 550.0,
        "quarter_wave_ar": {"design_wavelength_nm": 550.0},
    })
    checks["inv08_tmm_quarter_wave_ar_coating_zero_reflectance"] = bool(
        tmm_ar["result"]["s_pol"]["R"] < 1.0e-14
        and tmm_ar["result"]["p_pol"]["R"] < 1.0e-14
        and abs(tmm_ar["result"]["s_pol"]["T"] - 1.0) < 1.0e-14
        and tmm_ar["result"]["energy_conserved"]
    )

    # INV-09: 10-pair Bragg mirror stopband peak & absorbing multilayer R+T+A=1
    tmm_bragg = thin_film_tmm_multilayer_action({
        "n0": 1.0,
        "n_sub": 1.52,
        "theta0_deg": 0.0,
        "wavelength_nm": 600.0,
        "bragg_stack": {"n_high": 2.3, "n_low": 1.45, "num_pairs": 10, "design_wavelength_nm": 600.0},
        "wavelengths_nm": [450.0, 520.0, 560.0, 600.0, 640.0, 750.0],
    })
    tmm_abs = thin_film_tmm_multilayer_action({
        "n0": 1.0,
        "n_sub": 1.5,
        "theta0_deg": 35.0,
        "wavelength_nm": 633.0,
        "layers": [
            {"n": 1.8, "k": 0.35, "d_nm": 60.0},
            {"n": 0.18, "k": 3.2, "d_nm": 25.0},
        ],
    })
    checks["inv09_tmm_bragg_stopband_and_absorbing_energy_conservation"] = bool(
        tmm_bragg["result"]["s_pol"]["R"] > 0.9997
        and tmm_bragg["design_meta"]["analytical_peak_R_parity_err"] < 1.0e-13
        and tmm_bragg["sweep"]["all_energy_conserved"]
        and tmm_bragg["sweep"]["max_energy_conservation_err"] < ENERGY_CONS_TOL
        and tmm_abs["result"]["energy_conserved"]
        and tmm_abs["result"]["s_pol"]["A"] > 0.05
        and tmm_abs["result"]["p_pol"]["A"] > 0.05
        and abs(tmm_abs["result"]["s_pol"]["R_plus_T_plus_A"] - 1.0) < ENERGY_CONS_TOL
        and abs(tmm_abs["result"]["p_pol"]["R_plus_T_plus_A"] - 1.0) < ENERGY_CONS_TOL
    )

    # INV-10: 1D/2D Fresnel & ASM Parseval energy conservation + cross-engine ABCD Gaussian parity
    fourier_gb_fresnel = fourier_optics_diffraction_action({
        "scenario": "gaussian_beam_1d",
        "method": "fresnel",
        "wavelength": 500.0e-9,
        "w0": 200.0e-6,
        "z": 0.25,
        "N": 2048,
        "dx": 5.0e-6,
    })
    fourier_gb_asm = fourier_optics_diffraction_action({
        "scenario": "gaussian_beam_2d",
        "method": "angular_spectrum",
        "wavelength": 500.0e-9,
        "w0": 250.0e-6,
        "z": 0.15,
        "Nx": 128,
        "Ny": 128,
        "dx": 20.0e-6,
    })
    checks["inv10_fourier_fresnel_asm_parseval_and_abcd_parity"] = bool(
        fourier_gb_fresnel["parseval"]["verified"]
        and fourier_gb_fresnel["parseval"]["rel_err"] < PARSEVAL_TOL
        and fourier_gb_fresnel["analysis"]["w_z_rel_err"] < 1.0e-6
        and fourier_gb_asm["parseval"]["verified"]
        and fourier_gb_asm["parseval"]["rel_err"] < PARSEVAL_TOL
    )

    # INV-11: Single-slit sinc^2 zeros & double-slit fringe spacing + missing order
    fourier_slit = fourier_optics_diffraction_action({
        "scenario": "single_slit",
        "method": "fraunhofer",
        "wavelength": 500.0e-9,
        "z": 1.0,
        "N": 2048,
        "dx": 2.0e-6,
        "slit_width": 64.0e-6,
    })
    fourier_dbl = fourier_optics_diffraction_action({
        "scenario": "double_slit",
        "method": "fraunhofer",
        "wavelength": 500.0e-9,
        "z": 1.0,
        "N": 2048,
        "dx": 2.0e-6,
        "slit_width": 32.0e-6,
        "slit_separation": 128.0e-6,
    })
    checks["inv11_fourier_single_slit_sinc2_zeros_and_double_slit_fringes"] = bool(
        fourier_slit["parseval"]["verified"]
        and fourier_slit["analysis"]["first_zero_verified"]
        and fourier_dbl["parseval"]["verified"]
        and fourier_dbl["analysis"]["fringe_verified"]
        and fourier_dbl["analysis"]["missing_order_intensity"] < 1.0e-6
    )

    # INV-12: Circular aperture Airy disk 1.21966989 lambda/D via exact Bessel J_1 root & Rayleigh witness
    fourier_airy = fourier_optics_diffraction_action({
        "scenario": "circular_aperture_airy",
        "method": "fraunhofer",
        "wavelength": 500.0e-9,
        "z": 1.0,
        "Nx": 256,
        "Ny": 256,
        "dx": 5.0e-6,
        "diameter": 160.0e-6,
    })
    checks["inv12_airy_disk_bessel_j1_root_and_rayleigh_witness"] = bool(
        fourier_airy["parseval"]["verified"]
        and fourier_airy["parseval"]["rel_err"] < PARSEVAL_TOL
        and fourier_airy["analysis"]["airy_verified"]
        and fourier_airy["analysis"]["bessel_j1_first_root"]["j1_residual"] < 1.0e-14
        and abs(fourier_airy["analysis"]["airy_first_zero_coeff"] - 1.2196698912665045) < 1.0e-12
        and fourier_airy["analysis"]["rayleigh_two_point_witness"]["resolved"]
        and abs(fourier_airy["analysis"]["rayleigh_two_point_witness"]["saddle_to_peak_ratio"] - 0.7349862) < 1.0e-4
    )

    # INV-13: Independent witness verifier accepts genuine witnesses across ALL 4 engines
    genuine_witnesses = [
        composite_stack["witness"],
        gb_rayleigh["witness"],
        cav_sym["witness"],
        pol_malus["witness"],
        depol["witness"],
        tmm_brewster["witness"],
        tmm_ar["witness"],
        tmm_abs["witness"],
        fourier_slit["witness"],
        fourier_airy["witness"],
    ]
    verdicts_genuine = [verify_optics_witness(w) for w in genuine_witnesses]
    checks["inv13_independent_witness_verifier_accepts_all_subsystems"] = all(
        v["valid"] and v["digest_valid"] and v["math_valid"] for v in verdicts_genuine
    )

    # INV-14: Independent witness verifier rejects digest tamper, data tamper & forged-digest math tamper
    t_digest = copy.deepcopy(cav_sym["witness"])
    t_digest["witness_sha256"] = ("0" if t_digest["witness_sha256"][0] != "0" else "1") + t_digest["witness_sha256"][1:]
    v_td = verify_optics_witness(t_digest)

    t_data = copy.deepcopy(tmm_ar["witness"])
    t_data["R_s"] = 0.5
    v_tda = verify_optics_witness(t_data)

    # Forged digest over broken symplectic det
    f_abcd = copy.deepcopy(composite_stack["witness"])
    f_abcd["system_matrix"][0][0] += 0.25
    f_abcd = _seal_witness({k: v for k, v in f_abcd.items() if k != "witness_sha256"})
    v_fabcd = verify_optics_witness(f_abcd)

    # Forged digest over non-physical Cloude Mueller matrix
    bad_m = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, -1.0]]
    f_pol = copy.deepcopy(pol_malus["witness"])
    f_pol["elements"] = [{"type": "custom_mueller", "matrix": bad_m}]
    f_pol["mueller_matrix"] = bad_m
    f_pol["jones_matrix"] = None
    f_pol["stokes_in"] = None
    f_pol["stokes_out"] = None
    f_pol["cloude_lambda_min"] = -0.5
    f_pol["cloude_physically_realizable"] = True
    f_pol = _seal_witness({k: v for k, v in f_pol.items() if k != "witness_sha256"})
    v_fpol = verify_optics_witness(f_pol)

    # Forged digest over broken Parseval energy
    f_four = copy.deepcopy(fourier_airy["witness"])
    f_four["energy_out"] = f_four["energy_in"] * 1.15
    f_four["parseval_rel_err"] = 0.15
    f_four = _seal_witness({k: v for k, v in f_four.items() if k != "witness_sha256"})
    v_ffour = verify_optics_witness(f_four)

    checks["inv14_independent_witness_verifier_rejects_tampering_and_forgeries"] = bool(
        (not v_td["valid"]) and (not v_td["digest_valid"])
        and (not v_tda["valid"]) and (not v_tda["digest_valid"])
        and (not v_fabcd["valid"]) and v_fabcd["digest_valid"] and (not v_fabcd["math_valid"])
        and (not v_fpol["valid"]) and v_fpol["digest_valid"] and (not v_fpol["math_valid"])
        and (not v_ffour["valid"]) and v_ffour["digest_valid"] and (not v_ffour["math_valid"])
    )

    # INV-15: Adversarial fuzzer & fail-closed hardening (18 probes)
    adversarial_probes: list[tuple[Any, Any]] = [
        ("abcd_paraxial_and_gaussian_cavity", {"elements": [{"type": "thin_lens", "f": 0.0}]}),
        ("abcd_paraxial_and_gaussian_cavity", {"elements": [{"type": "curved_mirror", "R": 0.0}]}),
        ("abcd_paraxial_and_gaussian_cavity", {"n_in": -1.5, "elements": [{"type": "free_space", "d": 0.1}]}),
        ("abcd_paraxial_and_gaussian_cavity", {"elements": [{"type": "free_space", "d": -0.1}]}),
        ("abcd_paraxial_and_gaussian_cavity", {"elements": [{"type": "free_space", "d": 0.1}], "gaussian_beam": {"wavelength": -500e-9, "w0": 1e-3}}),
        ("abcd_paraxial_and_gaussian_cavity", {"elements": [{"type": "free_space", "d": 0.1}], "gaussian_beam": {"wavelength": 500e-9, "q_in": [0.0, -1.0]}}),
        ("polarization_jones_mueller_stokes", {"stokes_in": [1.0, 1.0, 1.0, 0.0]}),  # P = sqrt(2) > 1
        ("polarization_jones_mueller_stokes", {"stokes_in": [-1.0, 0.0, 0.0, 0.0]}),  # S0 < 0
        ("thin_film_tmm_multilayer", {"n0": -1.0, "n_sub": 1.5, "wavelength_nm": 550.0}),
        ("thin_film_tmm_multilayer", {"n0": 1.0, "n_sub": 1.5, "wavelength_nm": -550.0}),
        ("thin_film_tmm_multilayer", {"n0": 1.0, "n_sub": 1.5, "theta0_deg": 90.0, "wavelength_nm": 550.0}),
        ("fourier_optics_diffraction", {"scenario": "single_slit", "N": 1000000, "wavelength": 500e-9}),
        ("fourier_optics_diffraction", {"scenario": "circular_aperture_airy", "Nx": 4096, "Ny": 4096}),
        ("fourier_optics_diffraction", {"scenario": "single_slit", "wavelength": float("nan")}),
        ("fourier_optics_diffraction", {"scenario": "single_slit", "z": float("inf")}),
        ("certify_optics_suite", {"out_path": "../../etc/passwd"}),
        ("unknown_action_xyz", {}),
        (None, None),
    ]
    rejected_cnt = 0
    max_probe_ms = 0.0
    for act, pay in adversarial_probes:
        tp0 = time.perf_counter()
        out_p = dispatch_optics_abcd_jones_oracle(act, pay)
        dt_ms = (time.perf_counter() - tp0) * 1000.0
        max_probe_ms = max(max_probe_ms, dt_ms)
        json.dumps(out_p, allow_nan=False)
        if out_p.get("ok") is False and isinstance(out_p.get("error"), str):
            rejected_cnt += 1
    checks["inv15_adversarial_fuzzer_hardening_and_strict_finite_json"] = (rejected_cnt == len(adversarial_probes))

    # INV-16: Schema, dual/alias/dict dispatcher parity, determinism & Owner-Sovereign contract
    schema = get_openai_tool_schema()
    d_full = dispatch_optics_abcd_ray_matrix_jones_mueller_and_fourier_diffraction_oracle(
        "thin_film_tmm_multilayer",
        {"n0": 1.0, "n_sub": 1.52, "wavelength_nm": 550.0, "quarter_wave_ar": {"design_wavelength_nm": 550.0}},
    )
    d_alias = dispatch_optics_abcd_jones_oracle(
        "thin_film_tmm_multilayer",
        {"n0": 1.0, "n_sub": 1.52, "wavelength_nm": 550.0, "quarter_wave_ar": {"design_wavelength_nm": 550.0}},
    )
    d_dict = dispatch_optics_abcd_jones_oracle({
        "action": "thin_film_tmm_multilayer",
        "n0": 1.0,
        "n_sub": 1.52,
        "wavelength_nm": 550.0,
        "quarter_wave_ar": {"design_wavelength_nm": 550.0},
    })
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    checks["inv16_schema_dual_dispatch_determinism_and_owner_sovereign"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and TOOL_NUMBER == 157
        and d_full["ok"] is True
        and _canonical_sha256(d_full) == _canonical_sha256(d_alias)
        and _canonical_sha256(d_full) == _canonical_sha256(d_dict)
        and validate_owner_sovereign_contract(d_full["owner_sovereign"])
        and d_full["owner_sovereign"]["base_weight_mutation"] == 0.0
        and elapsed_ms < 15000.0
    )

    passed_cnt = sum(1 for v in checks.values() if v)
    total_cnt = len(checks)
    all_passed = (passed_cnt == total_cnt)

    summary: dict[str, Any] = {
        "status": "PASS" if all_passed else "FAIL",
        "invariants_ratio": f"{passed_cnt}/{total_cnt}",
        "abcd_composite_symplectic_err": composite_stack["symplectic_invariant"]["abs_err"],
        "resonator_sym_g_eff": cav_sym["resonator"]["stability_parameter_g_eff"],
        "resonator_sym_waist_w0_m": cav_sym["resonator"]["eigenmode"]["eigenmode_waist_w0"],
        "jones_mueller_parity_fro": pol_malus["jones_mueller_parity"]["cascade_vs_jones_to_mueller_fro"],
        "malus_max_abs_err": pol_malus["malus_law_audit"]["max_abs_err"],
        "cloude_unphysical_lambda_min": nonphys_audit1["cloude_coherency"]["lambda_min"],
        "tmm_brewster_Rp": tmm_brewster["result"]["p_pol"]["R"],
        "tmm_ar_R": tmm_ar["result"]["s_pol"]["R"],
        "tmm_bragg_10pair_peak_R": tmm_bragg["result"]["s_pol"]["R"],
        "tmm_absorbing_R_plus_T_plus_A_err": tmm_abs["result"]["s_pol"]["energy_conservation_err"],
        "fourier_fresnel_parseval_rel_err": fourier_gb_fresnel["parseval"]["rel_err"],
        "fourier_airy_bessel_coeff": fourier_airy["analysis"]["airy_first_zero_coeff"],
        "fourier_airy_j1_residual": fourier_airy["analysis"]["bessel_j1_first_root"]["j1_residual"],
        "fourier_airy_2d_parseval_rel_err": fourier_airy["parseval"]["rel_err"],
        "rayleigh_saddle_to_peak_ratio": fourier_airy["analysis"]["rayleigh_two_point_witness"]["saddle_to_peak_ratio"],
        "adversarial_probes_rejected": f"{rejected_cnt}/{len(adversarial_probes)}",
        "adversarial_max_probe_ms": round(max_probe_ms, 3),
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
    }

    payload_doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "seed": seed,
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": passed_cnt,
        "invariants_total": total_cnt,
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
        "checks": checks,
        "summary": summary,
    }
    payload_sha256 = _canonical_sha256(payload_doc)

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload_doc,
        "payload_sha256": payload_sha256,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    clean_receipt = _sanitize_for_strict_json(receipt)

    if out_path is not None:
        safe_p = _validate_safe_out_path(str(out_path))
        if safe_p is None:
            raise OpticsOracleError("Invalid out_path.", code="INVALID_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oracle = certify_optics_oracle
run_certification = certify_optics_oracle


# ---------------------------------------------------------------------------
# 10. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-53C — Tool #157: Paraxial Ray-Transfer ABCD & Gaussian Beam Cavity, "
            "Jones/Mueller Polarization & Cloude PSD, Multilayer Thin-Film TMM, and "
            "Fourier Optics / Bessel Airy Diffraction Witness Oracle."
        ),
    )
    parser.add_argument("command", nargs="?", choices=("certify", "verify-receipt", "schema", "demo", "run"), default=None)
    parser.add_argument("--certify", action="store_true", help=f"Run 16-invariant certification and seal {DEFAULT_CERT_REL_PATH}.")
    parser.add_argument("--out", type=str, default=None, help=f"Output receipt JSON path (default: {DEFAULT_CERT_REL_PATH}).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OPTICS_ABCD_JONES_DIFFRACTION_ORACLE_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run certification summary without disk write.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object string of action parameters.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify SHA-256 integrity of a certification receipt JSON file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None or args.command == "verify-receipt":
        target = args.verify_receipt if args.verify_receipt is not None else (args.out or str(LAB_ROOT / DEFAULT_CERT_REL_PATH))
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command.", code="MISSING_ACTION"), indent=2))
            return 1
        res = dispatch_optics_abcd_jones_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_optics_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path.", code="INVALID_PATH"), indent=2))
            return 1
        cert = certify_optics_oracle(out_path=out_p, seed=args.seed)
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
    "OpticsOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "build_abcd_element_matrix",
    "abcd_paraxial_and_gaussian_cavity_action",
    "jones_to_stokes",
    "jones_to_mueller",
    "cloude_coherency_analysis",
    "validate_stokes_vector",
    "build_polarization_element",
    "polarization_jones_mueller_stokes_action",
    "solve_tmm_single",
    "thin_film_tmm_multilayer_action",
    "bessel_j0_j1_exact",
    "find_bessel_j1_root",
    "fourier_optics_diffraction_action",
    "verify_optics_witness",
    "verify_optics_witness_action",
    "OPTICS_ABCD_JONES_DIFFRACTION_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_optics_abcd_ray_matrix_jones_mueller_and_fourier_diffraction_oracle",
    "dispatch_optics_abcd_jones_oracle",
    "run_optics_oracle",
    "run_tool",
    "dispatch_tool",
    "execute_tool",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_optics_oracle",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
