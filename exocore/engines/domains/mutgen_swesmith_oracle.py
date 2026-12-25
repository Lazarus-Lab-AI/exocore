#!/usr/bin/env python3
"""Wave 18 Tool #65: MutGen + Meta ACH + SWE-smith AST Mutation-Testing,
Equivalent-Mutant Filtering & Self-Play Bug-Synthesis Oracle.

100% pure Python stdlib ONLY (using ``ast``, ``difflib``, ``hashlib``, ``hmac``,
``fractions``, ``json``, ``math``, ``re`` — zero third-party dependencies, zero
``eval`` / ``exec`` / ``compile`` / ``__import__`` / ``subprocess`` / ``shell=True``,
zero network or untrusted dynamic code execution, fail-closed strictly finite JSON).

Unifies three foundational software-engineering verification & self-play frameworks:
  1. **MutGen** (arXiv:2506.02954 — *Mutation-Guided Test Generation with LLMs*):
     - Targeted AST mutation generation across 7 canonical mutation families
       (``AOR``, ``ROR``, ``LCR``, ``BCR``, ``CBR``, ``SBR``, ``RVR``) and
       branch/dataflow-driven killing test synthesis for surviving mutants.
  2. **Meta ACH** (arXiv:2501.12862 — *Mutation-Guided LLM-based Test Generation at Meta*):
     - Static equivalent-mutant filtering (canonical AST deduplication, algebraic
       identities, constant-fold equivalence, reflexive comparison equivalence,
       clamped Python slice upper-bound equivalence, dead-store & unreachable-code
       elimination, and path-sensitive guarded-branch subsumption), exact Mutation
       Score computation (MS = |M_killed| / |M_non_equiv|), and weak-assertion /
       line-coverage-illusion detection.
  3. **SWE-smith** (arXiv:2504.21798 — *Scaling Data for Software Engineering Agents*):
     - Deterministic procedural bug-task synthesis forging self-contained bug-repair
       instances (buggy mutated source + exact unified diff + non-leaky bug symptom
       spec + FAIL_TO_PASS killing test spec + held-out ground-truth reverse patch
       SHA-256) ready for self-play SWE benchmarking and benign RSI training.

4 Deep Software-Engineering Modes:
  - ``generate_ast_mutants``
  - ``score_mutation_coverage``
  - ``synthesize_killing_test_spec``
  - ``swesmith_bug_task_forge``
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import copy
from dataclasses import dataclass, field
import difflib
from fractions import Fraction
import hashlib
import hmac
import json
import math
import operator
import random
import re
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Protocol Metadata & Strict Resource Caps
# ---------------------------------------------------------------------------
TOOL_NUMBER = 65
TOOL_NAME = "mutgen_swesmith_oracle"
MODULE_NAME = "mutgen_swesmith_oracle"
MODULE_VERSION = "1.0.0"
SCHEMA_VERSION = "exocore.mutgen_swesmith_oracle.v1"

PAPER_REFERENCES: tuple[str, ...] = (
    "arXiv:2506.02954 (MutGen: Mutation-Guided Test Generation with LLMs)",
    "arXiv:2501.12862 (Meta ACH: Mutation-Guided LLM-based Test Generation at Meta)",
    "arXiv:2504.21798 (SWE-smith: Scaling Data for Software Engineering Agents)",
)

SUPPORTED_MODES: tuple[str, ...] = (
    "generate_ast_mutants",
    "score_mutation_coverage",
    "synthesize_killing_test_spec",
    "swesmith_bug_task_forge",
)

MUTATION_FAMILIES: tuple[str, ...] = (
    "AOR",  # Arithmetic Operator Replacement (+ <-> -, * <-> //, * -> +, / <-> //, % -> //, ** -> *)
    "ROR",  # Relational Operator Replacement (< <-> <=, > <-> >=, == <-> !=, in <-> not in, is <-> is not)
    "LCR",  # Logical Connector Replacement (and <-> or)
    "BCR",  # Boolean / Constant Replacement (True <-> False, numeric boundary constant shifts)
    "CBR",  # Condition Branch Negation (cond -> not (cond), not x -> x)
    "SBR",  # Slice & Off-By-One Boundary Replacement (seq[i:j], range(n), idx +/- 1)
    "RVR",  # Return-Value Perturbation (return expr -> return None / 0 / negated / empty)
)
VALID_MUTATION_FAMILIES: frozenset[str] = frozenset(MUTATION_FAMILIES)

VALID_OUTCOME_STATUSES: frozenset[str] = frozenset(
    {"killed", "survived", "equivalent", "timeout", "error"}
)

# Fail-closed adversarial bounds
MAX_INPUT_NESTING_DEPTH = 32
MAX_INPUT_NODES = 12_000
MAX_JSON_PAYLOAD_BYTES = 262_144
MAX_STRING_BYTES = 65_536
MAX_SOURCE_BYTES = 49_152  # 48 KiB: accommodates ~1300 LOC, rejects 50KB+ adversarial payloads
MAX_LINE_LENGTH = 4_096
MAX_AST_NODES = 6_000
MAX_AST_DEPTH = 64

DEFAULT_MAX_MUTANTS = 128
HARD_MAX_MUTANTS = 512
DEFAULT_MAX_TASKS = 12
HARD_MAX_TASKS = 64
MAX_MUTATIONS_PER_TASK = 3

# Pure bounded AST evaluator caps (zero eval/exec/compile)
MAX_EVAL_STEPS = 500
MAX_CALL_DEPTH = 16
MAX_INT_BITS = 256
MAX_EXPONENT = 64
MAX_SHIFT = 64
MAX_COLLECTION_LEN = 512
MAX_SYNTH_CANDIDATES = 48

_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9_./-]{1,160}$")
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SENSITIVE_IDENT_RE = re.compile(
    r"(?:auth|perm|allow|deny|limit|max|min|bound|quota|rate|price|balance|tax|discount|check|valid|guard|idx|index|len|size|cap|threshold)",
    re.IGNORECASE,
)

# Base risk weights by mutation family
_FAMILY_BASE_RISK: dict[str, float] = {
    "ROR": 0.90,
    "CBR": 0.88,
    "LCR": 0.84,
    "SBR": 0.82,
    "AOR": 0.78,
    "RVR": 0.76,
    "BCR": 0.68,
}


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_MUTGEN_SWESMITH_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Wave 18 Tool #65: Pure-stdlib MutGen + Meta ACH + SWE-smith AST Mutation-Testing, "
            "Equivalent-Mutant Filtering & Self-Play Bug-Synthesis Oracle (arXiv:2506.02954, "
            "2501.12862, 2504.21798; zero eval/exec/compile/subprocess, fail-closed finite JSON). "
            "Modes: "
            "`generate_ast_mutants` (pure ast.NodeTransformer mutant generator across all 7 "
            "mutation families AOR/ROR/LCR/BCR/CBR/SBR/RVR with exact unified diffs, line numbers, "
            "syntax verification, syntactic deduplication, and 7-rule static equivalent-mutant filtering), "
            "`score_mutation_coverage` (computes exact Mutation Score MS = |M_killed| / |M_non_equiv| "
            "from explicit execution outcomes or static AST + bounded pure-interpreter evaluation, "
            "flags weak assertions and line-coverage illusions, and ranks surviving high-risk mutants), "
            "`synthesize_killing_test_spec` (analyzes branch conditions, path constraints, and AST "
            "dataflow of surviving mutant diffs to generate verified boundary mutant-killing test "
            "specifications, e.g. x == limit for < -> <= and a=0, b=1 for * -> +), "
            "`swesmith_bug_task_forge` (forges deterministic self-contained SWE-smith bug-repair "
            "tasks with buggy mutated source, exact unified diff, non-leaky bug symptom spec, "
            "FAIL_TO_PASS killing test spec, and held-out ground-truth reverse patch SHA-256)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_MODES),
                    "description": "Mutation-testing, coverage, killing-test synthesis, or SWE-smith forge mode.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific structured parameters. "
                        "For `generate_ast_mutants`: {source, filename?, families?, target_functions?, "
                        "max_mutants?, filter_equivalent?, include_equivalent?, include_mutated_source?}. "
                        "For `score_mutation_coverage`: {target_source (or source), test_source?, "
                        "mutants?, execution_outcomes?, families?, max_mutants?, count_timeout_as_killed?, "
                        "filename?}. "
                        "For `synthesize_killing_test_spec`: {target_source (or source), surviving_mutants? "
                        "| mutant_diff? | mutated_source? | test_source?, filename?, families?, "
                        "max_mutants?, max_specs?}. "
                        "For `swesmith_bug_task_forge`: {source (or target_source), filename?, repo_name?, "
                        "families?, target_functions?, max_tasks?, mutations_per_task?, "
                        "require_verified_witness?, include_gold_patch?, seed?, shuffle?}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

MUTGEN_SWESMITH_ORACLE_TOOL_SCHEMA = OPENAI_MUTGEN_SWESMITH_ORACLE_TOOL_SCHEMA
OPENAI_TOOL_SCHEMA = OPENAI_MUTGEN_SWESMITH_ORACLE_TOOL_SCHEMA


# ---------------------------------------------------------------------------
# Fail-Closed Validation, JSON Safety & Cryptographic Helpers
# ---------------------------------------------------------------------------
def _validate_input_tree(
    obj: Any,
    *,
    max_depth: int = MAX_INPUT_NESTING_DEPTH,
    max_nodes: int = MAX_INPUT_NODES,
) -> None:
    """Iteratively validate nesting depth, node count, finite floats, and string bounds."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if depth > max_depth:
            raise ValueError(f"Input nesting depth exceeds maximum allowed ({max_depth})")
        if nodes > max_nodes:
            raise ValueError(f"Input structure exceeds maximum node count ({max_nodes})")
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise ValueError(f"Non-finite floating-point value ({cur!r}) is not allowed")
        elif isinstance(cur, str):
            if len(cur.encode("utf-8", errors="replace")) > MAX_STRING_BYTES:
                raise ValueError(f"String input exceeds maximum allowed size ({MAX_STRING_BYTES} bytes)")
        elif isinstance(cur, dict):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ValueError(f"Dictionary keys must be strings, got {type(k).__name__}")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))


def _as_strict_int(
    value: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"'{name}' must be an integer (bool not allowed), got {type(value).__name__}")
    if min_val is not None and value < min_val:
        raise ValueError(f"'{name}' ({value}) must be >= {min_val}")
    if max_val is not None and value > max_val:
        raise ValueError(f"'{name}' ({value}) must be <= {max_val}")
    return int(value)


def _as_strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"'{name}' must be a boolean, got {type(value).__name__}")
    return value


def _as_strict_str(
    value: Any,
    name: str,
    *,
    allow_empty: bool = False,
    max_bytes: int = MAX_SOURCE_BYTES,
) -> str:
    if not isinstance(value, str):
        raise ValueError(f"'{name}' must be a string, got {type(value).__name__}")
    if "\x00" in value:
        raise ValueError(f"'{name}' must not contain null bytes")
    if not allow_empty and not value.strip():
        raise ValueError(f"'{name}' must be a non-empty string")
    encoded_len = len(value.encode("utf-8", errors="replace"))
    if encoded_len > max_bytes:
        raise ValueError(f"'{name}' ({encoded_len} bytes) exceeds maximum allowed size ({max_bytes} bytes)")
    return value


def _sanitize_filename(value: Any, default: str = "target.py") -> str:
    if value is None:
        return default
    raw = _as_strict_str(value, "filename", allow_empty=False, max_bytes=256).strip()
    if raw.startswith("/") or raw.startswith("\\") or ".." in raw.split("/") or ".." in raw.split("\\"):
        raise ValueError(f"Unsafe path traversal or absolute filename rejected: '{raw}'")
    if ":" in raw:
        raise ValueError(f"Unsafe drive/scheme prefix in filename rejected: '{raw}'")
    if not _SAFE_FILENAME_RE.match(raw):
        raise ValueError(f"Invalid filename '{raw}': allowed chars [A-Za-z0-9_./-]")
    return raw


def _parse_families(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return MUTATION_FAMILIES
    if not isinstance(raw, list) or not raw:
        raise ValueError("'families' must be a non-empty list of mutation family codes")
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            raise ValueError(f"Mutation family code must be string, got {type(item).__name__}")
        code = item.strip().upper()
        if code not in VALID_MUTATION_FAMILIES:
            raise ValueError(
                f"Unknown mutation family '{item}'; expected subset of {list(MUTATION_FAMILIES)}"
            )
        if code not in seen:
            seen.add(code)
            out.append(code)
    return tuple(out)


def _parse_optional_str_list(raw: Any, name: str, *, max_items: int = 128) -> set[str] | None:
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ValueError(f"'{name}' must be a list of strings, got {type(raw).__name__}")
    if len(raw) > max_items:
        raise ValueError(f"'{name}' exceeds max items ({max_items})")
    out: set[str] = set()
    for item in raw:
        s = _as_strict_str(item, f"{name}[]", allow_empty=False, max_bytes=256).strip()
        out.add(s)
    return out


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_swesmith_patch_sha256(candidate_patch: str, expected_sha256: str) -> bool:
    """Constant-time cryptographic verifier comparing a candidate repair diff against a held-out SHA-256."""
    if not isinstance(candidate_patch, str) or not isinstance(expected_sha256, str):
        return False
    normalized_patch = candidate_patch.replace("\r\n", "\n")
    digest = _sha256_text(normalized_patch)
    return hmac.compare_digest(digest, expected_sha256.strip().lower())


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert structures to strictly finite JSON-safe Python primitives."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Refusing to emit non-finite float: {obj!r}")
        return float(obj)
    if isinstance(obj, Fraction):
        return str(obj.numerator) if obj.denominator == 1 else f"{obj.numerator}/{obj.denominator}"
    if isinstance(obj, Mapping):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [_to_json_safe(v) for v in sorted(obj, key=lambda x: str(x))]
    raise TypeError(f"Unsupported non-JSON type in output: {type(obj).__name__}")


def _attach_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    safe = _to_json_safe(payload)
    canonical = json.dumps(safe, sort_keys=True, separators=(",", ":"), allow_nan=False)
    safe["receipt_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return safe


def _safe_repr_value(val: Any, *, max_len: int = 120) -> str:
    if isinstance(val, float) and not math.isfinite(val):
        return "NonFiniteFloat"
    s = repr(val)
    if len(s) > max_len:
        return s[: max_len - 3] + "..."
    return s


def _to_json_value(val: Any, *, depth: int = 0) -> Any:
    """Convert an evaluated runtime value to a finite JSON representation."""
    if depth > 12:
        return repr(val)[:64]
    if val is None or isinstance(val, (bool, str)):
        return val
    if isinstance(val, int):
        if val.bit_length() > MAX_INT_BITS:
            return str(val)
        return int(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            return str(val)
        return round(val, 10)
    if isinstance(val, (list, tuple)):
        return [_to_json_value(x, depth=depth + 1) for x in val[:64]]
    if isinstance(val, set):
        return sorted((_to_json_value(x, depth=depth + 1) for x in list(val)[:64]), key=str)
    if isinstance(val, dict):
        out: dict[str, Any] = {}
        for idx, (k, v) in enumerate(val.items()):
            if idx >= 64:
                break
            out[str(k)] = _to_json_value(v, depth=depth + 1)
        return out
    return _safe_repr_value(val)


# ---------------------------------------------------------------------------
# Safe AST Parsing, Preorder Node Indexing & Source-Preserving Unified Diff
# ---------------------------------------------------------------------------
def _parse_python_safe(
    source: str,
    *,
    label: str = "source",
    filename: str = "<memory>",
    max_bytes: int = MAX_SOURCE_BYTES,
    max_ast_nodes: int = MAX_AST_NODES,
) -> tuple[ast.Module, str, int]:
    """Parse Python source with strict byte, line-length, AST node, and depth caps."""
    src = _as_strict_str(source, label, allow_empty=False, max_bytes=max_bytes)
    normalized = src.replace("\r\n", "\n").replace("\r", "\n")
    for line_idx, line in enumerate(normalized.splitlines(), start=1):
        if len(line) > MAX_LINE_LENGTH:
            raise ValueError(
                f"'{label}' line {line_idx} exceeds maximum line length ({MAX_LINE_LENGTH} chars)"
            )
    try:
        tree = ast.parse(normalized, filename=filename)
    except (SyntaxError, RecursionError, MemoryError, ValueError) as exc:
        raise ValueError(f"Invalid Python syntax in '{label}': {exc}") from exc

    # Iterative AST node count and depth cap (zero recursion bomb)
    stack: list[tuple[ast.AST, int]] = [(tree, 0)]
    node_count = 0
    while stack:
        cur, depth = stack.pop()
        node_count += 1
        if depth > MAX_AST_DEPTH:
            raise ValueError(f"'{label}' AST nesting depth exceeds maximum allowed ({MAX_AST_DEPTH})")
        if node_count > max_ast_nodes:
            raise ValueError(f"'{label}' AST node count exceeds maximum allowed ({max_ast_nodes})")
        for child in ast.iter_child_nodes(cur):
            stack.append((child, depth + 1))

    return tree, normalized, node_count


@dataclass
class _AstIndex:
    preorder_nodes: list[ast.AST]
    node_to_id: dict[int, int]
    parent_map: dict[int, ast.AST | None]
    enclosing_func_map: dict[int, str]
    enclosing_func_node_map: dict[int, ast.FunctionDef | ast.AsyncFunctionDef | None]
    docstring_node_ids: set[int]
    main_guard_node_ids: set[int]
    annotation_node_ids: set[int]


def _is_main_guard_if(node: ast.If) -> bool:
    """Detect `if __name__ == '__main__':` boilerplate so we never generate noise mutants there."""
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return False
    if not isinstance(test.ops[0], ast.Eq):
        return False
    pair = (test.left, test.comparators[0])
    has_name = any(isinstance(x, ast.Name) and x.id == "__name__" for x in pair)
    has_main = any(isinstance(x, ast.Constant) and x.value == "__main__" for x in pair)
    return has_name and has_main


def _is_type_checking_if(node: ast.If) -> bool:
    test = node.test
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
        return True
    return False


def _collect_subtree_ids(root: ast.AST) -> set[int]:
    ids: set[int] = set()
    stack = [root]
    while stack:
        n = stack.pop()
        ids.add(id(n))
        for ch in ast.iter_child_nodes(n):
            stack.append(ch)
    return ids


def _build_ast_index(tree: ast.Module) -> _AstIndex:
    preorder_nodes: list[ast.AST] = []
    node_to_id: dict[int, int] = {}
    parent_map: dict[int, ast.AST | None] = {id(tree): None}
    enclosing_func_map: dict[int, str] = {}
    enclosing_func_node_map: dict[int, ast.FunctionDef | ast.AsyncFunctionDef | None] = {}
    docstring_node_ids: set[int] = set()
    main_guard_node_ids: set[int] = set()
    annotation_node_ids: set[int] = set()

    def _mark_docstring(body: list[ast.stmt]) -> None:
        if body and isinstance(body[0], ast.Expr):
            val = body[0].value
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                docstring_node_ids.add(id(body[0]))
                docstring_node_ids.add(id(val))

    # Iterative preorder walk tracking class/function scope stack
    stack: list[tuple[ast.AST, str, ast.FunctionDef | ast.AsyncFunctionDef | None, str]] = [
        (tree, "<module>", None, "")
    ]
    while stack:
        node, func_qual, func_node, class_prefix = stack.pop()
        idx = len(preorder_nodes)
        preorder_nodes.append(node)
        node_to_id[id(node)] = idx
        enclosing_func_map[id(node)] = func_qual
        enclosing_func_node_map[id(node)] = func_node

        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            _mark_docstring(node.body)

        if isinstance(node, ast.If) and (_is_main_guard_if(node) or _is_type_checking_if(node)):
            main_guard_node_ids.update(_collect_subtree_ids(node))

        # Track type annotation subtrees so we don't mutate type hints as runtime code
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.returns is not None:
                annotation_node_ids.update(_collect_subtree_ids(node.returns))
            for arg in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
                + ([node.args.vararg] if node.args.vararg else [])
                + ([node.args.kwarg] if node.args.kwarg else [])
            ):
                if arg.annotation is not None:
                    annotation_node_ids.update(_collect_subtree_ids(arg.annotation))
        elif isinstance(node, ast.AnnAssign) and node.annotation is not None:
            annotation_node_ids.update(_collect_subtree_ids(node.annotation))

        next_func_qual = func_qual
        next_func_node = func_node
        next_class_prefix = class_prefix
        if isinstance(node, ast.ClassDef):
            next_class_prefix = f"{class_prefix}.{node.name}" if class_prefix else node.name
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            next_func_qual = f"{class_prefix}.{node.name}" if class_prefix else node.name
            next_func_node = node

        children = list(ast.iter_child_nodes(node))
        for ch in children:
            parent_map[id(ch)] = node
        for ch in reversed(children):
            stack.append((ch, next_func_qual, next_func_node, next_class_prefix))

    return _AstIndex(
        preorder_nodes=preorder_nodes,
        node_to_id=node_to_id,
        parent_map=parent_map,
        enclosing_func_map=enclosing_func_map,
        enclosing_func_node_map=enclosing_func_node_map,
        docstring_node_ids=docstring_node_ids,
        main_guard_node_ids=main_guard_node_ids,
        annotation_node_ids=annotation_node_ids,
    )


def _utf8_col_to_char_offset(line: str, utf8_col: int) -> int:
    raw = line.encode("utf-8")
    clamped = max(0, min(utf8_col, len(raw)))
    return len(raw[:clamped].decode("utf-8", errors="ignore"))


def _node_char_span(source: str, node: ast.AST) -> tuple[int, int] | None:
    lineno = getattr(node, "lineno", None)
    col_offset = getattr(node, "col_offset", None)
    end_lineno = getattr(node, "end_lineno", None)
    end_col_offset = getattr(node, "end_col_offset", None)
    if None in (lineno, col_offset, end_lineno, end_col_offset):
        return None
    lines = source.splitlines(keepends=True)
    if lineno < 1 or end_lineno < 1 or lineno > len(lines) or end_lineno > len(lines):
        return None
    line_starts: list[int] = []
    pos = 0
    for ln in lines:
        line_starts.append(pos)
        pos += len(ln)
    start_char = line_starts[lineno - 1] + _utf8_col_to_char_offset(lines[lineno - 1], col_offset)
    end_char = line_starts[end_lineno - 1] + _utf8_col_to_char_offset(lines[end_lineno - 1], end_col_offset)
    if start_char < 0 or end_char < start_char or end_char > len(source):
        return None
    return start_char, end_char


def _make_unified_diff(
    before_source: str,
    after_source: str,
    *,
    filename: str = "target.py",
    context_lines: int = 3,
) -> str:
    before_lines = before_source.splitlines(keepends=True)
    after_lines = after_source.splitlines(keepends=True)
    if before_lines and not before_lines[-1].endswith("\n"):
        before_lines[-1] = before_lines[-1] + "\n"
    if after_lines and not after_lines[-1].endswith("\n"):
        after_lines[-1] = after_lines[-1] + "\n"
    diff_iter = difflib.unified_diff(
        before_lines,
        after_lines,
        fromfile=f"a/{filename}",
        tofile=f"b/{filename}",
        n=context_lines,
    )
    return "".join(diff_iter)


_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _apply_unified_diff(original_source: str, diff_text: str) -> str:
    """Pure-Python strict unified diff applier for single-file mutant/patch diffs."""
    orig_lines = original_source.replace("\r\n", "\n").splitlines(keepends=True)
    had_trailing_nl = original_source.endswith("\n")
    if orig_lines and not orig_lines[-1].endswith("\n"):
        orig_lines[-1] += "\n"

    diff_lines = diff_text.replace("\r\n", "\n").splitlines(keepends=True)
    hunks: list[tuple[int, int, list[str]]] = []
    idx = 0
    while idx < len(diff_lines):
        line = diff_lines[idx]
        m = _HUNK_HEADER_RE.match(line)
        if m:
            old_start = int(m.group(1))
            old_count = int(m.group(2)) if m.group(2) is not None else 1
            idx += 1
            body: list[str] = []
            while idx < len(diff_lines):
                dl = diff_lines[idx]
                if dl.startswith("@@ ") or dl.startswith("--- ") or dl.startswith("+++ "):
                    break
                if dl.startswith("\\ No newline"):
                    idx += 1
                    continue
                if dl.startswith((" ", "+", "-")):
                    body.append(dl)
                idx += 1
            hunks.append((old_start, old_count, body))
        else:
            idx += 1

    if not hunks:
        raise ValueError("Unified diff contains no valid @@ hunk headers")

    out_lines: list[str] = []
    cursor = 0  # 0-based index into orig_lines
    for old_start, _old_count, body in hunks:
        target_idx = max(0, old_start - 1)
        if target_idx < cursor or target_idx > len(orig_lines):
            raise ValueError(f"Hunk start line {old_start} out of bounds for source")
        out_lines.extend(orig_lines[cursor:target_idx])
        cursor = target_idx
        for dl in body:
            tag = dl[0]
            content = dl[1:]
            if not content.endswith("\n"):
                content += "\n"
            if tag == " ":
                if cursor >= len(orig_lines) or orig_lines[cursor] != content:
                    raise ValueError(
                        f"Unified diff context mismatch at line {cursor + 1}: "
                        f"expected {content!r}"
                    )
                out_lines.append(orig_lines[cursor])
                cursor += 1
            elif tag == "-":
                if cursor >= len(orig_lines) or orig_lines[cursor] != content:
                    raise ValueError(
                        f"Unified diff removal mismatch at line {cursor + 1}: "
                        f"expected {content!r}"
                    )
                cursor += 1
            elif tag == "+":
                out_lines.append(content)
    out_lines.extend(orig_lines[cursor:])
    result = "".join(out_lines)
    if not had_trailing_nl and result.endswith("\n"):
        result = result[:-1]
    return result


# ---------------------------------------------------------------------------
# Pure Targeted AST NodeTransformer & Source-Preserving Mutant Renderer
# ---------------------------------------------------------------------------
class _TargetedAstMutator(ast.NodeTransformer):
    """Pure ast.NodeTransformer applying a single surgical mutation at target preorder index."""

    def __init__(self, target_preorder_idx: int, transform_fn: Any) -> None:
        self._target_idx = target_preorder_idx
        self._transform_fn = transform_fn
        self._counter = 0
        self.applied = False
        self.mutated_node: ast.AST | None = None

    def visit(self, node: ast.AST) -> Any:
        my_idx = self._counter
        self._counter += 1
        if my_idx == self._target_idx:
            replacement = self._transform_fn(node)
            ast.copy_location(replacement, node)
            ast.fix_missing_locations(replacement)
            self.applied = True
            self.mutated_node = replacement
            return replacement
        return self.generic_visit(node)


def _render_mutant_source(
    original_source: str,
    original_tree: ast.Module,
    target_node: ast.AST,
    mutated_tree: ast.Module,
    mutated_subtree: ast.AST,
    parent_node: ast.AST | None,
    filename: str,
) -> tuple[str, str, bool]:
    """Produce source-preserving mutated code & exact unified diff, falling back to canonical unparse.

    Returns (mutated_source, unified_diff, used_source_preserving_splice).
    Every returned mutated_source is guaranteed to pass ``ast.parse``.
    """
    expected_dump = ast.dump(mutated_tree, include_attributes=False)
    span = _node_char_span(original_source, target_node)

    if span is not None:
        start_c, end_c = span
        try:
            replacement_text = ast.unparse(mutated_subtree)
        except Exception:
            replacement_text = ""

        if replacement_text:
            candidates = [replacement_text]
            # Parenthesize when mutating an expression inside a compound expression to preserve precedence
            if isinstance(mutated_subtree, ast.expr) and isinstance(
                parent_node,
                (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Attribute, ast.Subscript, ast.IfExp),
            ):
                candidates.append(f"({replacement_text})")

            for cand in candidates:
                spliced = original_source[:start_c] + cand + original_source[end_c:]
                try:
                    parsed = ast.parse(spliced)
                except SyntaxError:
                    continue
                if ast.dump(parsed, include_attributes=False) == expected_dump:
                    diff = _make_unified_diff(original_source, spliced, filename=filename)
                    return spliced, diff, True

    # Fallback: canonical AST unparse (guaranteed valid & minimal diff against canonical original)
    baseline_unparsed = ast.unparse(original_tree) + "\n"
    mutated_unparsed = ast.unparse(mutated_tree) + "\n"
    ast.parse(mutated_unparsed)  # strict syntax verification
    diff = _make_unified_diff(baseline_unparsed, mutated_unparsed, filename=filename)
    return mutated_unparsed, diff, False


# ---------------------------------------------------------------------------
# Pure Static Constant Folding & 7-Rule Equivalent-Mutant Analyzer (Meta ACH)
# ---------------------------------------------------------------------------
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
    ast.Invert: operator.invert,
}

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
}

_CMP_OPS = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


def _fold_pure_constant_expr(node: ast.AST, *, depth: int = 0) -> tuple[bool, Any]:
    """Pure AST constant folder (zero eval/exec). Returns (folded_ok, value)."""
    if depth > 24:
        return False, None
    if isinstance(node, ast.Constant):
        return True, node.value
    if isinstance(node, ast.UnaryOp):
        ok, v = _fold_pure_constant_expr(node.operand, depth=depth + 1)
        if not ok:
            return False, None
        fn = _UNARY_OPS.get(type(node.op))
        if fn is None:
            return False, None
        try:
            res = fn(v)
            if isinstance(res, float) and not math.isfinite(res):
                return False, None
            return True, res
        except Exception:
            return False, None
    if isinstance(node, ast.BinOp):
        ok_l, vl = _fold_pure_constant_expr(node.left, depth=depth + 1)
        ok_r, vr = _fold_pure_constant_expr(node.right, depth=depth + 1)
        if not (ok_l and ok_r):
            return False, None
        if isinstance(node.op, ast.Pow):
            if isinstance(vr, (int, float)) and abs(vr) > MAX_EXPONENT:
                return False, None
            try:
                res = vl ** vr
                if isinstance(res, int) and res.bit_length() > MAX_INT_BITS:
                    return False, None
                if isinstance(res, float) and not math.isfinite(res):
                    return False, None
                return True, res
            except Exception:
                return False, None
        fn = _BIN_OPS.get(type(node.op))
        if fn is None:
            return False, None
        try:
            res = fn(vl, vr)
            if isinstance(res, int) and res.bit_length() > MAX_INT_BITS:
                return False, None
            if isinstance(res, float) and not math.isfinite(res):
                return False, None
            return True, res
        except Exception:
            return False, None
    if isinstance(node, ast.BoolOp):
        vals: list[Any] = []
        for v_node in node.values:
            ok, v = _fold_pure_constant_expr(v_node, depth=depth + 1)
            if not ok:
                return False, None
            vals.append(v)
        if isinstance(node.op, ast.And):
            cur = vals[0]
            for nxt in vals[1:]:
                if not cur:
                    return True, cur
                cur = nxt
            return True, cur
        if isinstance(node.op, ast.Or):
            cur = vals[0]
            for nxt in vals[1:]:
                if cur:
                    return True, cur
                cur = nxt
            return True, cur
    if isinstance(node, ast.Compare):
        ok_l, left = _fold_pure_constant_expr(node.left, depth=depth + 1)
        if not ok_l:
            return False, None
        cur = left
        for op, comp in zip(node.ops, node.comparators):
            ok_r, right = _fold_pure_constant_expr(comp, depth=depth + 1)
            if not ok_r:
                return False, None
            fn = _CMP_OPS.get(type(op))
            if fn is None:
                return False, None
            try:
                if not fn(cur, right):
                    return True, False
            except Exception:
                return False, None
            cur = right
        return True, True
    return False, None


def _is_pure_expr(node: ast.AST) -> bool:
    """Return True if AST expression has no calls/yield/await/walrus side effects."""
    for sub in ast.walk(node):
        if isinstance(sub, (ast.Call, ast.Await, ast.Yield, ast.YieldFrom, ast.NamedExpr)):
            return False
    return True


def _is_int_literal(node: ast.AST, value: int) -> bool:
    return (
        isinstance(node, ast.Constant)
        and not isinstance(node.value, bool)
        and isinstance(node.value, int)
        and node.value == value
    )


def _is_zero_literal(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and not isinstance(node.value, bool)
        and isinstance(node.value, (int, float))
        and node.value == 0
    )


def _is_str_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _is_statically_int_expr(node: ast.AST, int_vars: set[str]) -> bool:
    if isinstance(node, ast.Constant) and not isinstance(node.value, bool) and isinstance(node.value, int):
        return True
    if isinstance(node, ast.Name) and node.id in int_vars:
        return True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("len", "int"):
        return True
    return False


def _collect_func_int_vars(func_node: ast.FunctionDef | ast.AsyncFunctionDef | None) -> set[str]:
    int_vars: set[str] = set()
    if func_node is None:
        return int_vars
    for arg in list(func_node.args.posonlyargs) + list(func_node.args.args) + list(func_node.args.kwonlyargs):
        if isinstance(arg.annotation, ast.Name) and arg.annotation.id == "int":
            int_vars.add(arg.arg)
    for node in ast.walk(func_node):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if isinstance(node.annotation, ast.Name) and node.annotation.id == "int":
                int_vars.add(node.target.id)
    return int_vars


def _find_unreachable_node_ids(tree: ast.Module) -> dict[int, str]:
    """Identify AST nodes strictly unreachable after terminators or inside `if False:` / `while False:`."""
    unreachable: dict[int, str] = {}

    def _scan_block(stmts: list[ast.stmt]) -> None:
        terminated = False
        for stmt in stmts:
            if terminated:
                for nid in _collect_subtree_ids(stmt):
                    unreachable[nid] = "UNREACHABLE_AFTER_TERMINATOR"
                continue
            if isinstance(stmt, ast.If):
                ok, val = _fold_pure_constant_expr(stmt.test)
                if ok and not val:
                    for s in stmt.body:
                        for nid in _collect_subtree_ids(s):
                            unreachable[nid] = "UNREACHABLE_CONST_FALSE_BRANCH"
                    _scan_block(stmt.orelse)
                elif ok and val:
                    _scan_block(stmt.body)
                    for s in stmt.orelse:
                        for nid in _collect_subtree_ids(s):
                            unreachable[nid] = "UNREACHABLE_CONST_TRUE_ELSE"
                else:
                    _scan_block(stmt.body)
                    _scan_block(stmt.orelse)
            elif isinstance(stmt, ast.While):
                ok, val = _fold_pure_constant_expr(stmt.test)
                if ok and not val:
                    for s in stmt.body:
                        for nid in _collect_subtree_ids(s):
                            unreachable[nid] = "UNREACHABLE_CONST_FALSE_BRANCH"
                    _scan_block(stmt.orelse)
                else:
                    _scan_block(stmt.body)
                    _scan_block(stmt.orelse)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                _scan_block(stmt.body)
                _scan_block(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                _scan_block(stmt.body)
            elif isinstance(stmt, ast.Try):
                _scan_block(stmt.body)
                for h in stmt.handlers:
                    _scan_block(h.body)
                _scan_block(stmt.orelse)
                _scan_block(stmt.finalbody)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _scan_block(stmt.body)
            elif isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                terminated = True

    _scan_block(tree.body)
    return unreachable


def _find_dead_local_store_node_ids(tree: ast.Module) -> set[int]:
    """Find RHS subtrees of pure assignments to local variables that are never read in the function."""
    dead_ids: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        # Skip functions using globals/nonlocals or nested closures where local visibility escapes
        has_closure_or_global = any(
            isinstance(sub, (ast.Global, ast.Nonlocal, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda))
            for sub in ast.walk(node)
            if sub is not node
        )
        if has_closure_or_global:
            continue
        loaded_names: set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                loaded_names.add(sub.id)
        for stmt in node.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                var_name = stmt.targets[0].id
                if var_name not in loaded_names and _is_pure_expr(stmt.value):
                    dead_ids.update(_collect_subtree_ids(stmt.value))
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                var_name = stmt.target.id
                if var_name not in loaded_names and _is_pure_expr(stmt.value):
                    dead_ids.update(_collect_subtree_ids(stmt.value))
    return dead_ids


def _stmt_always_exits(stmts: list[ast.stmt]) -> bool:
    if not stmts:
        return False
    last = stmts[-1]
    if isinstance(last, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
        return True
    if isinstance(last, ast.If) and last.orelse:
        return _stmt_always_exits(last.body) and _stmt_always_exits(last.orelse)
    return False


def _stmt_mutates_vars(stmt: ast.stmt) -> set[str]:
    mutated: set[str] = set()
    for sub in ast.walk(stmt):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
            mutated.add(sub.id)
    return mutated


def _expr_names(node: ast.AST) -> set[str]:
    return {sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name)}


def _canonical_pair(a: ast.AST, b: ast.AST) -> frozenset[str]:
    return frozenset({ast.dump(a, include_attributes=False), ast.dump(b, include_attributes=False)})


def _find_guarded_equality_exclusions(tree: ast.Module) -> dict[int, set[frozenset[str]]]:
    """For each Compare node, return pairs `(lhs, rhs)` already excluded as unequal by a prior early-exit `if lhs == rhs: return/raise`."""
    exclusions: dict[int, set[frozenset[str]]] = defaultdict(set)

    def _walk_stmts(stmts: list[ast.stmt], known_neq: set[frozenset[str]]) -> None:
        cur_neq = set(known_neq)
        for stmt in stmts:
            # Record current known_neq for any Compare inside this statement's test/expression
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Compare):
                    exclusions[id(sub)].update(cur_neq)
            if isinstance(stmt, ast.If):
                # Inside `else` of `if a == b:`, `a != b` holds!
                test = stmt.test
                eq_pair: frozenset[str] | None = None
                if (
                    isinstance(test, ast.Compare)
                    and len(test.ops) == 1
                    and len(test.comparators) == 1
                    and isinstance(test.ops[0], ast.Eq)
                    and _is_pure_expr(test.left)
                    and _is_pure_expr(test.comparators[0])
                ):
                    eq_pair = _canonical_pair(test.left, test.comparators[0])
                _walk_stmts(stmt.body, cur_neq)
                else_neq = set(cur_neq)
                if eq_pair is not None:
                    else_neq.add(eq_pair)
                _walk_stmts(stmt.orelse, else_neq)
                # If then-branch unconditionally exits, `a != b` persists to following statements!
                if eq_pair is not None and _stmt_always_exits(stmt.body):
                    cur_neq.add(eq_pair)
                # Invalidate any pairs referencing variables mutated inside the `if`
                mutated = _stmt_mutates_vars(stmt)
                if mutated:
                    # Conservative invalidation: drop pairs mentioning mutated vars
                    cur_neq = {
                        pair
                        for pair in cur_neq
                        if not any(f"id='{m}'" in s for m in mutated for s in pair)
                    }
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _walk_stmts(stmt.body, set())
            elif isinstance(stmt, ast.ClassDef):
                _walk_stmts(stmt.body, set())
            else:
                mutated = _stmt_mutates_vars(stmt)
                if mutated:
                    cur_neq = {
                        pair
                        for pair in cur_neq
                        if not any(f"id='{m}'" in s for m in mutated for s in pair)
                    }

    _walk_stmts(tree.body, set())
    return exclusions


def _is_len_of_same_seq(upper: ast.AST, seq_node: ast.AST) -> bool:
    """Check whether `upper` is `len(seq)` matching the sliced object `seq`."""
    if not isinstance(upper, ast.Call):
        return False
    if not (isinstance(upper.func, ast.Name) and upper.func.id == "len" and len(upper.args) == 1):
        return False
    return ast.dump(upper.args[0], include_attributes=False) == ast.dump(seq_node, include_attributes=False)


def _classify_equivalent_mutant(
    family: str,
    op_label: str,
    orig_node: ast.AST,
    mut_node: ast.AST,
    *,
    func_node: ast.FunctionDef | ast.AsyncFunctionDef | None,
    unreachable_map: dict[int, str],
    dead_store_ids: set[int],
    guarded_neq_map: dict[int, set[frozenset[str]]],
) -> str | None:
    """Apply 7 sound static Meta-ACH equivalence rules. Returns reason code or None."""
    # EQ-5a: Unreachable code after terminator or inside constant-False branch
    unreach_reason = unreachable_map.get(id(orig_node))
    if unreach_reason is not None:
        return unreach_reason

    # EQ-6: Pure constant-folding equivalence (e.g. `2 * 2 -> 2 + 2`, `2 ** 2 -> 2 * 2`, `0 + 0 -> 0 - 0`)
    if isinstance(orig_node, ast.expr) and isinstance(mut_node, ast.expr):
        ok1, v1 = _fold_pure_constant_expr(orig_node)
        ok2, v2 = _fold_pure_constant_expr(mut_node)
        if ok1 and ok2 and type(v1) is type(v2) and v1 == v2:
            return "CONSTANT_FOLD_EQUIVALENT"

    # EQ-2: Algebraic identity (`x + 0 <-> x - 0`, `x += 0 <-> x -= 0`, `x * 1 <-> x // 1` for int x, `x ** 1 <-> x * 1`)
    if family == "AOR":
        int_vars = _collect_func_int_vars(func_node)
        if isinstance(orig_node, ast.BinOp) and isinstance(mut_node, ast.BinOp):
            if isinstance(orig_node.op, (ast.Add, ast.Sub)) and isinstance(mut_node.op, (ast.Add, ast.Sub)):
                if _is_zero_literal(orig_node.right):
                    return "ALGEBRAIC_IDENTITY_ADD_SUB_ZERO"
            if isinstance(orig_node.op, (ast.Mult, ast.FloorDiv)) and isinstance(mut_node.op, (ast.Mult, ast.FloorDiv)):
                if _is_int_literal(orig_node.right, 1) and _is_statically_int_expr(orig_node.left, int_vars):
                    return "ALGEBRAIC_IDENTITY_INT_MUL_FLOORDIV_ONE"
            if isinstance(orig_node.op, ast.Pow) and isinstance(mut_node.op, ast.Mult):
                if _is_int_literal(orig_node.right, 1):
                    return "ALGEBRAIC_IDENTITY_POW_MUL_ONE"
        elif isinstance(orig_node, ast.AugAssign) and isinstance(mut_node, ast.AugAssign):
            if isinstance(orig_node.op, (ast.Add, ast.Sub)) and isinstance(mut_node.op, (ast.Add, ast.Sub)):
                if _is_zero_literal(orig_node.value):
                    return "ALGEBRAIC_IDENTITY_ADD_SUB_ZERO"

    # EQ-3: Reflexive comparison & idempotent logical operands (`x and x <-> x or x`, `x <= x <-> x >= x`)
    if family == "LCR" and isinstance(orig_node, ast.BoolOp) and len(orig_node.values) == 2:
        v0, v1 = orig_node.values[0], orig_node.values[1]
        if _is_pure_expr(v0) and ast.dump(v0, include_attributes=False) == ast.dump(v1, include_attributes=False):
            return "IDEMPOTENT_LOGICAL_IDENTICAL_OPERANDS"

    if family == "ROR" and isinstance(orig_node, ast.Compare) and isinstance(mut_node, ast.Compare):
        if len(orig_node.ops) == 1 and len(orig_node.comparators) == 1:
            l_dump = ast.dump(orig_node.left, include_attributes=False)
            r_dump = ast.dump(orig_node.comparators[0], include_attributes=False)
            op0, mop0 = type(orig_node.ops[0]), type(mut_node.ops[0])
            if _is_pure_expr(orig_node.left) and l_dump == r_dump:
                if {op0, mop0} in ({ast.LtE, ast.GtE}, {ast.Lt, ast.Gt}):
                    return "REFLEXIVE_COMPARE_EQUIVALENT"
            # EQ-7: Guarded-branch subsumption (`if x == y: return` dominates `if x < y:` -> `x <= y`)
            if {op0, mop0} in ({ast.Lt, ast.LtE}, {ast.Gt, ast.GtE}):
                pair = _canonical_pair(orig_node.left, orig_node.comparators[0])
                if pair in guarded_neq_map.get(id(orig_node), set()):
                    return "GUARDED_BRANCH_SUBSUMPTION"

    # EQ-4: Clamped Python slice upper bound (`seq[:len(seq)]` -> `seq[:len(seq) + 1]`)
    if family == "SBR" and isinstance(orig_node, ast.Subscript) and isinstance(mut_node, ast.Subscript):
        if isinstance(orig_node.slice, ast.Slice) and isinstance(mut_node.slice, ast.Slice):
            orig_sl = orig_node.slice
            mut_sl = mut_node.slice
            if (
                op_label == "SliceUpper+1"
                and orig_sl.upper is not None
                and orig_sl.step is None
                and _is_len_of_same_seq(orig_sl.upper, orig_node.value)
            ):
                return "CLAMPED_SLICE_UPPER_BOUND"
            if (
                orig_sl.lower is None
                and mut_sl.lower is not None
                and _is_int_literal(mut_sl.lower, 0)
                and orig_sl.step is None
            ):
                return "REDUNDANT_ZERO_SLICE_LOWER"

    # EQ-5b: Dead local store equivalence (only when mutated expression cannot introduce div/mod by zero)
    if id(orig_node) in dead_store_ids and _is_pure_expr(mut_node):
        introduces_div = isinstance(mut_node, ast.BinOp) and isinstance(
            mut_node.op, (ast.Div, ast.FloorDiv, ast.Mod)
        )
        if not introduces_div:
            return "DEAD_STORE_EQUIVALENT"

    return None


# ---------------------------------------------------------------------------
# Mode 1: AST Mutant Generation Across All 7 Classic Families
# ---------------------------------------------------------------------------
@dataclass
class _MutationSpec:
    preorder_idx: int
    orig_node: ast.AST
    family: str
    operator_label: str
    transform_fn: Any


def _make_binop_mutator(new_op_cls: type[ast.operator]) -> Any:
    def _fn(node: ast.AST) -> ast.AST:
        assert isinstance(node, ast.BinOp)
        return ast.BinOp(left=copy.deepcopy(node.left), op=new_op_cls(), right=copy.deepcopy(node.right))
    return _fn


def _make_augassign_mutator(new_op_cls: type[ast.operator]) -> Any:
    def _fn(node: ast.AST) -> ast.AST:
        assert isinstance(node, ast.AugAssign)
        return ast.AugAssign(target=copy.deepcopy(node.target), op=new_op_cls(), value=copy.deepcopy(node.value))
    return _fn


def _make_compare_mutator(op_pos: int, new_cmp_cls: type[ast.cmpop]) -> Any:
    def _fn(node: ast.AST) -> ast.AST:
        assert isinstance(node, ast.Compare)
        new_ops = [copy.deepcopy(o) for o in node.ops]
        new_ops[op_pos] = new_cmp_cls()
        return ast.Compare(
            left=copy.deepcopy(node.left),
            ops=new_ops,
            comparators=[copy.deepcopy(c) for c in node.comparators],
        )
    return _fn


def _make_boolop_mutator(new_op_cls: type[ast.boolop]) -> Any:
    def _fn(node: ast.AST) -> ast.AST:
        assert isinstance(node, ast.BoolOp)
        return ast.BoolOp(op=new_op_cls(), values=[copy.deepcopy(v) for v in node.values])
    return _fn


def _make_const_mutator(new_val: Any) -> Any:
    def _fn(_node: ast.AST) -> ast.AST:
        return ast.Constant(value=new_val)
    return _fn


def _make_cond_neg_mutator() -> Any:
    def _fn(node: ast.AST) -> ast.AST:
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return copy.deepcopy(node.operand)
        return ast.UnaryOp(op=ast.Not(), operand=copy.deepcopy(node))
    return _fn


def _offset_expr(expr: ast.expr, delta: int) -> ast.expr:
    """Shift an AST expression by +1 or -1 cleanly (folding integer constants directly)."""
    if isinstance(expr, ast.Constant) and not isinstance(expr.value, bool) and isinstance(expr.value, int):
        return ast.Constant(value=expr.value + delta)
    if isinstance(expr, ast.BinOp) and isinstance(expr.right, ast.Constant) and not isinstance(expr.right.value, bool) and isinstance(expr.right.value, int):
        if isinstance(expr.op, ast.Add) and expr.right.value + delta == 0:
            return copy.deepcopy(expr.left)
        if isinstance(expr.op, ast.Sub) and -expr.right.value + delta == 0:
            return copy.deepcopy(expr.left)
    op: ast.operator = ast.Add() if delta > 0 else ast.Sub()
    return ast.BinOp(left=copy.deepcopy(expr), op=op, right=ast.Constant(value=abs(delta)))


def _make_slice_mutator(part: str, delta: int, set_const: int | None = None) -> Any:
    def _fn(node: ast.AST) -> ast.AST:
        assert isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice)
        sl = copy.deepcopy(node.slice)
        if part == "lower":
            sl.lower = ast.Constant(value=set_const) if set_const is not None else _offset_expr(sl.lower, delta)  # type: ignore[arg-type]
        elif part == "upper":
            sl.upper = ast.Constant(value=set_const) if set_const is not None else _offset_expr(sl.upper, delta)  # type: ignore[arg-type]
        elif part == "step":
            sl.step = ast.Constant(value=set_const) if set_const is not None else _offset_expr(sl.step, delta)  # type: ignore[arg-type]
        return ast.Subscript(value=copy.deepcopy(node.value), slice=sl, ctx=copy.deepcopy(node.ctx))
    return _fn


def _make_subscript_idx_mutator(delta: int) -> Any:
    def _fn(node: ast.AST) -> ast.AST:
        assert isinstance(node, ast.Subscript)
        return ast.Subscript(
            value=copy.deepcopy(node.value),
            slice=_offset_expr(node.slice, delta),
            ctx=copy.deepcopy(node.ctx),
        )
    return _fn


def _make_range_arg_mutator(arg_idx: int, delta: int) -> Any:
    def _fn(node: ast.AST) -> ast.AST:
        assert isinstance(node, ast.Call)
        new_args = [copy.deepcopy(a) for a in node.args]
        new_args[arg_idx] = _offset_expr(new_args[arg_idx], delta)
        return ast.Call(
            func=copy.deepcopy(node.func),
            args=new_args,
            keywords=[copy.deepcopy(k) for k in node.keywords],
        )
    return _fn


def _make_return_mutator(kind: str) -> Any:
    def _fn(node: ast.AST) -> ast.AST:
        assert isinstance(node, ast.Return)
        if kind == "none":
            return ast.Return(value=ast.Constant(value=None))
        if kind == "zero":
            return ast.Return(value=ast.Constant(value=0))
        if kind == "one":
            return ast.Return(value=ast.Constant(value=1))
        if kind == "false":
            return ast.Return(value=ast.Constant(value=False))
        if kind == "true":
            return ast.Return(value=ast.Constant(value=True))
        if kind == "empty_str":
            return ast.Return(value=ast.Constant(value=""))
        if kind == "negate" and node.value is not None:
            return ast.Return(value=ast.UnaryOp(op=ast.USub(), operand=copy.deepcopy(node.value)))
        if kind == "not" and node.value is not None:
            return ast.Return(value=ast.UnaryOp(op=ast.Not(), operand=copy.deepcopy(node.value)))
        if kind == "plus_one" and node.value is not None:
            return ast.Return(value=_offset_expr(node.value, 1))
        return ast.Return(value=ast.Constant(value=None))
    return _fn


def _compute_static_risk_score(
    family: str,
    node: ast.AST,
    parent: ast.AST | None,
    func_name: str,
    covered_and_survived: bool = False,
) -> float:
    score = _FAMILY_BASE_RISK.get(family, 0.72)
    if isinstance(parent, (ast.If, ast.While, ast.Return, ast.IfExp, ast.Assert)):
        score += 0.06
    if _SENSITIVE_IDENT_RE.search(func_name):
        score += 0.04
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and _SENSITIVE_IDENT_RE.search(sub.id):
            score += 0.03
            break
    if covered_and_survived:
        score += 0.12
    return round(min(1.0, max(0.05, score)), 4)


def _enumerate_mutation_specs(
    tree: ast.Module,
    index: _AstIndex,
    *,
    families: tuple[str, ...],
    target_functions: set[str] | None = None,
) -> list[_MutationSpec]:
    """Deterministically collect all candidate AST mutation specifications across selected families."""
    fam_set = set(families)
    specs: list[_MutationSpec] = []

    # Track condition expression node IDs for CBR so we only negate genuine branch tests
    cbr_test_ids: set[int] = set()
    for n in index.preorder_nodes:
        if id(n) in index.main_guard_node_ids:
            continue
        if isinstance(n, (ast.If, ast.While, ast.IfExp, ast.Assert)):
            cbr_test_ids.add(id(n.test))
        elif isinstance(n, ast.comprehension):
            for cond in n.ifs:
                cbr_test_ids.add(id(cond))

    for preorder_idx, node in enumerate(index.preorder_nodes):
        nid = id(node)
        if nid in index.docstring_node_ids or nid in index.main_guard_node_ids or nid in index.annotation_node_ids:
            continue
        func_qual = index.enclosing_func_map.get(nid, "<module>")
        func_short = func_qual.split(".")[-1]
        if target_functions is not None and func_qual not in target_functions and func_short not in target_functions:
            continue
        parent = index.parent_map.get(nid)

        # 1. AOR — Arithmetic Operator Replacement
        if "AOR" in fam_set:
            if isinstance(node, ast.BinOp):
                op_t = type(node.op)
                both_str = _is_str_literal(node.left) and _is_str_literal(node.right)
                aor_map: dict[type[ast.operator], list[tuple[str, type[ast.operator]]]] = {
                    ast.Add: [("Add->Sub", ast.Sub), ("Add->Mult", ast.Mult)],
                    ast.Sub: [("Sub->Add", ast.Add), ("Sub->FloorDiv", ast.FloorDiv)],
                    ast.Mult: [("Mult->FloorDiv", ast.FloorDiv), ("Mult->Add", ast.Add)],
                    ast.FloorDiv: [("FloorDiv->Mult", ast.Mult), ("FloorDiv->Div", ast.Div)],
                    ast.Div: [("Div->FloorDiv", ast.FloorDiv), ("Div->Mult", ast.Mult)],
                    ast.Mod: [("Mod->FloorDiv", ast.FloorDiv), ("Mod->Mult", ast.Mult)],
                    ast.Pow: [("Pow->Mult", ast.Mult)],
                }
                if op_t in aor_map and not (op_t is ast.Add and both_str):
                    for label, new_cls in aor_map[op_t]:
                        specs.append(_MutationSpec(preorder_idx, node, "AOR", label, _make_binop_mutator(new_cls)))
            elif isinstance(node, ast.AugAssign):
                op_t = type(node.op)
                aug_map: dict[type[ast.operator], list[tuple[str, type[ast.operator]]]] = {
                    ast.Add: [("AugAdd->Sub", ast.Sub)],
                    ast.Sub: [("AugSub->Add", ast.Add)],
                    ast.Mult: [("AugMult->FloorDiv", ast.FloorDiv)],
                    ast.FloorDiv: [("AugFloorDiv->Mult", ast.Mult)],
                    ast.Div: [("AugDiv->FloorDiv", ast.FloorDiv)],
                    ast.Mod: [("AugMod->FloorDiv", ast.FloorDiv)],
                }
                if op_t in aug_map and not (op_t is ast.Add and _is_str_literal(node.value)):
                    for label, new_cls in aug_map[op_t]:
                        specs.append(_MutationSpec(preorder_idx, node, "AOR", label, _make_augassign_mutator(new_cls)))

        # 2. ROR — Relational Operator Replacement
        if "ROR" in fam_set and isinstance(node, ast.Compare):
            ror_map: dict[type[ast.cmpop], list[tuple[str, type[ast.cmpop]]]] = {
                ast.Lt: [("Lt->LtE", ast.LtE), ("Lt->Gt", ast.Gt)],
                ast.LtE: [("LtE->Lt", ast.Lt), ("LtE->GtE", ast.GtE)],
                ast.Gt: [("Gt->GtE", ast.GtE), ("Gt->Lt", ast.Lt)],
                ast.GtE: [("GtE->Gt", ast.Gt), ("GtE->LtE", ast.LtE)],
                ast.Eq: [("Eq->NotEq", ast.NotEq)],
                ast.NotEq: [("NotEq->Eq", ast.Eq)],
                ast.In: [("In->NotIn", ast.NotIn)],
                ast.NotIn: [("NotIn->In", ast.In)],
                ast.Is: [("Is->IsNot", ast.IsNot)],
                ast.IsNot: [("IsNot->Is", ast.Is)],
            }
            for op_pos, op in enumerate(node.ops):
                op_t = type(op)
                if op_t in ror_map:
                    for label, new_cls in ror_map[op_t]:
                        specs.append(
                            _MutationSpec(preorder_idx, node, "ROR", label, _make_compare_mutator(op_pos, new_cls))
                        )

        # 3. LCR — Logical Connector Replacement
        if "LCR" in fam_set and isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                specs.append(_MutationSpec(preorder_idx, node, "LCR", "And->Or", _make_boolop_mutator(ast.Or)))
            elif isinstance(node.op, ast.Or):
                specs.append(_MutationSpec(preorder_idx, node, "LCR", "Or->And", _make_boolop_mutator(ast.And)))

        # 4. BCR — Boolean & Constant Replacement
        if "BCR" in fam_set and isinstance(node, ast.Constant):
            # Skip constants inside Slice (handled by SBR) and direct dict keys/decorators
            if isinstance(parent, ast.Slice):
                pass
            elif isinstance(node.value, bool):
                flipped = not node.value
                lbl = "True->False" if node.value else "False->True"
                specs.append(_MutationSpec(preorder_idx, node, "BCR", lbl, _make_const_mutator(flipped)))
            elif isinstance(node.value, int):
                v = node.value
                # Skip direct `range(c)` single constants if SBR covers them; still emit meaningful shift
                if v == 0:
                    specs.append(_MutationSpec(preorder_idx, node, "BCR", "ConstInt:0->1", _make_const_mutator(1)))
                elif v == 1:
                    specs.append(_MutationSpec(preorder_idx, node, "BCR", "ConstInt:1->0", _make_const_mutator(0)))
                elif abs(v) <= 1_000_000:
                    specs.append(
                        _MutationSpec(preorder_idx, node, "BCR", f"ConstInt:{v}->{v + 1}", _make_const_mutator(v + 1))
                    )
            elif isinstance(node.value, float) and math.isfinite(node.value):
                fv = node.value
                new_fv = 1.0 if fv == 0.0 else 0.0
                specs.append(
                    _MutationSpec(preorder_idx, node, "BCR", f"ConstFloat:{fv}->{new_fv}", _make_const_mutator(new_fv))
                )

        # 5. CBR — Condition Branch Negation
        if "CBR" in fam_set and nid in cbr_test_ids:
            lbl = "NotCond->Cond" if (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)) else "Cond->NotCond"
            specs.append(_MutationSpec(preorder_idx, node, "CBR", lbl, _make_cond_neg_mutator()))

        # 6. SBR — Slice & Off-By-One Boundary Replacement
        if "SBR" in fam_set:
            if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
                if isinstance(node.slice, ast.Slice):
                    sl = node.slice
                    if sl.lower is not None:
                        specs.append(_MutationSpec(preorder_idx, node, "SBR", "SliceLower+1", _make_slice_mutator("lower", 1)))
                        if not _is_int_literal(sl.lower, 0):
                            specs.append(_MutationSpec(preorder_idx, node, "SBR", "SliceLower-1", _make_slice_mutator("lower", -1)))
                    elif sl.upper is not None:
                        specs.append(_MutationSpec(preorder_idx, node, "SBR", "SliceLowerNone->1", _make_slice_mutator("lower", 0, set_const=1)))
                    if sl.upper is not None:
                        specs.append(_MutationSpec(preorder_idx, node, "SBR", "SliceUpper-1", _make_slice_mutator("upper", -1)))
                        specs.append(_MutationSpec(preorder_idx, node, "SBR", "SliceUpper+1", _make_slice_mutator("upper", 1)))
                    elif sl.lower is not None:
                        specs.append(_MutationSpec(preorder_idx, node, "SBR", "SliceUpperNone->-1", _make_slice_mutator("upper", 0, set_const=-1)))
                    if sl.step is not None and isinstance(sl.step, ast.Constant) and not isinstance(sl.step.value, bool) and isinstance(sl.step.value, int):
                        new_step = 2 if sl.step.value == 1 else (1 if sl.step.value == -1 else sl.step.value + 1)
                        specs.append(_MutationSpec(preorder_idx, node, "SBR", f"SliceStep->{new_step}", _make_slice_mutator("step", 0, set_const=new_step)))
                else:
                    # Off-by-one integer index mutation on `seq[0]`, `seq[i - 1]`, `seq[i + 1]`, `seq[-1]`
                    sl_expr = node.slice
                    if _is_int_literal(sl_expr, 0):
                        specs.append(_MutationSpec(preorder_idx, node, "SBR", "Index:0->1", _make_subscript_idx_mutator(1)))
                    elif isinstance(sl_expr, ast.UnaryOp) and isinstance(sl_expr.op, ast.USub) and _is_int_literal(sl_expr.operand, 1):
                        specs.append(_MutationSpec(preorder_idx, node, "SBR", "Index:-1->-2", _make_subscript_idx_mutator(-1)))
                    elif isinstance(sl_expr, ast.BinOp) and isinstance(sl_expr.op, ast.Sub) and _is_int_literal(sl_expr.right, 1):
                        specs.append(_MutationSpec(preorder_idx, node, "SBR", "IndexOffByOne:+1", _make_subscript_idx_mutator(1)))
                    elif isinstance(sl_expr, ast.BinOp) and isinstance(sl_expr.op, ast.Add) and _is_int_literal(sl_expr.right, 1):
                        specs.append(_MutationSpec(preorder_idx, node, "SBR", "IndexOffByOne:-1", _make_subscript_idx_mutator(-1)))
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range" and not node.keywords:
                if len(node.args) == 1:
                    specs.append(_MutationSpec(preorder_idx, node, "SBR", "RangeStop-1", _make_range_arg_mutator(0, -1)))
                    specs.append(_MutationSpec(preorder_idx, node, "SBR", "RangeStop+1", _make_range_arg_mutator(0, 1)))
                elif len(node.args) in (2, 3):
                    specs.append(_MutationSpec(preorder_idx, node, "SBR", "RangeStart+1", _make_range_arg_mutator(0, 1)))
                    specs.append(_MutationSpec(preorder_idx, node, "SBR", "RangeStop-1", _make_range_arg_mutator(1, -1)))

        # 7. RVR — Return-Value Perturbation
        if "RVR" in fam_set and isinstance(node, ast.Return) and node.value is not None:
            rv = node.value
            if isinstance(rv, ast.Constant):
                if rv.value is None:
                    specs.append(_MutationSpec(preorder_idx, node, "RVR", "ReturnNone->False", _make_return_mutator("false")))
                elif isinstance(rv.value, bool):
                    kind = "false" if rv.value else "true"
                    lbl = "ReturnTrue->False" if rv.value else "ReturnFalse->True"
                    specs.append(_MutationSpec(preorder_idx, node, "RVR", lbl, _make_return_mutator(kind)))
                elif isinstance(rv.value, (int, float)):
                    kind = "one" if rv.value == 0 else "zero"
                    lbl = "ReturnZero->One" if rv.value == 0 else "ReturnConst->Zero"
                    specs.append(_MutationSpec(preorder_idx, node, "RVR", lbl, _make_return_mutator(kind)))
                elif isinstance(rv.value, str) and rv.value != "":
                    specs.append(_MutationSpec(preorder_idx, node, "RVR", "ReturnStr->Empty", _make_return_mutator("empty_str")))
                else:
                    specs.append(_MutationSpec(preorder_idx, node, "RVR", "Return->None", _make_return_mutator("none")))
            else:
                specs.append(_MutationSpec(preorder_idx, node, "RVR", "Return->None", _make_return_mutator("none")))
                # If returning arithmetic/call/variable expression, also emit numeric perturbation when safe
                func_node = index.enclosing_func_node_map.get(nid)
                ret_ann = func_node.returns if func_node is not None else None
                if isinstance(ret_ann, ast.Name) and ret_ann.id == "bool":
                    specs.append(_MutationSpec(preorder_idx, node, "RVR", "ReturnBool->Not", _make_return_mutator("not")))
                elif isinstance(ret_ann, ast.Name) and ret_ann.id in ("int", "float"):
                    specs.append(_MutationSpec(preorder_idx, node, "RVR", "ReturnNum->PlusOne", _make_return_mutator("plus_one")))

    return specs


def solve_generate_ast_mutants(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 1: Pure ast.NodeTransformer mutant generator across 7 families with equivalent-mutant filtering."""
    raw_source = params.get("source") if "source" in params else params.get("target_source")
    filename = _sanitize_filename(params.get("filename"), default="target.py")
    families = _parse_families(params.get("families"))
    target_functions = _parse_optional_str_list(params.get("target_functions"), "target_functions")
    max_mutants = _as_strict_int(
        params.get("max_mutants", DEFAULT_MAX_MUTANTS),
        "max_mutants",
        min_val=1,
        max_val=HARD_MAX_MUTANTS,
    )
    filter_equivalent = _as_strict_bool(params.get("filter_equivalent", True), "filter_equivalent")
    include_equivalent = _as_strict_bool(params.get("include_equivalent", False), "include_equivalent")
    include_mutated_source = _as_strict_bool(params.get("include_mutated_source", True), "include_mutated_source")

    tree, normalized_source, ast_node_count = _parse_python_safe(raw_source, label="source", filename=filename)
    orig_dump = ast.dump(tree, include_attributes=False)
    index = _build_ast_index(tree)

    unreachable_map = _find_unreachable_node_ids(tree)
    dead_store_ids = _find_dead_local_store_node_ids(tree)
    guarded_neq_map = _find_guarded_equality_exclusions(tree)

    specs = _enumerate_mutation_specs(
        tree,
        index,
        families=families,
        target_functions=target_functions,
    )

    seen_ast_dumps: dict[str, str] = {orig_dump: "<original>"}
    active_mutants: list[dict[str, Any]] = []
    equivalent_mutants: list[dict[str, Any]] = []
    dedup_skipped_count = 0
    total_candidates = 0
    truncated = False
    family_counts: Counter[str] = Counter()
    equiv_family_counts: Counter[str] = Counter()
    seq_no = 0

    for spec in specs:
        total_candidates += 1
        cloned_tree = copy.deepcopy(tree)
        mutator = _TargetedAstMutator(spec.preorder_idx, spec.transform_fn)
        mutated_tree = mutator.visit(cloned_tree)
        if not mutator.applied or mutator.mutated_node is None:
            continue
        assert isinstance(mutated_tree, ast.Module)
        mut_dump = ast.dump(mutated_tree, include_attributes=False)

        # EQ-1: Syntactic identity / duplicate mutant deduplication
        if mut_dump in seen_ast_dumps:
            dedup_skipped_count += 1
            continue
        seen_ast_dumps[mut_dump] = f"cand_{total_candidates}"

        orig_node = spec.orig_node
        parent_node = index.parent_map.get(id(orig_node))
        func_qual = index.enclosing_func_map.get(id(orig_node), "<module>")
        func_node = index.enclosing_func_node_map.get(id(orig_node))
        lineno = int(getattr(orig_node, "lineno", 1) or 1)
        end_lineno = int(getattr(orig_node, "end_lineno", lineno) or lineno)
        col_offset = int(getattr(orig_node, "col_offset", 0) or 0)

        equiv_reason = _classify_equivalent_mutant(
            spec.family,
            spec.operator_label,
            orig_node,
            mutator.mutated_node,
            func_node=func_node,
            unreachable_map=unreachable_map,
            dead_store_ids=dead_store_ids,
            guarded_neq_map=guarded_neq_map,
        )
        is_equiv = equiv_reason is not None

        mutated_source, unified_diff, used_splice = _render_mutant_source(
            normalized_source,
            tree,
            orig_node,
            mutated_tree,
            mutator.mutated_node,
            parent_node,
            filename,
        )
        if not unified_diff.strip():
            dedup_skipped_count += 1
            continue

        seq_no += 1
        mutant_id = f"M{seq_no:04d}_{spec.family}_L{lineno}"
        orig_snippet = ast.unparse(orig_node)
        mut_snippet = ast.unparse(mutator.mutated_node)
        risk = _compute_static_risk_score(spec.family, orig_node, parent_node, func_qual)

        entry: dict[str, Any] = {
            "mutant_id": mutant_id,
            "family": spec.family,
            "operator": spec.operator_label,
            "function": func_qual,
            "lineno": lineno,
            "end_lineno": end_lineno,
            "col_offset": col_offset,
            "original_snippet": orig_snippet,
            "mutated_snippet": mut_snippet,
            "unified_diff": unified_diff,
            "mutated_sha256": _sha256_text(mutated_source),
            "source_preserving_diff": used_splice,
            "syntax_valid": True,
            "is_equivalent": is_equiv,
            "equivalence_reason": equiv_reason,
            "risk_score": risk,
        }
        if include_mutated_source:
            entry["mutated_source"] = mutated_source

        if is_equiv:
            equiv_family_counts[spec.family] += 1
            equivalent_mutants.append(entry)
            if not filter_equivalent or include_equivalent:
                if len(active_mutants) < max_mutants:
                    active_mutants.append(entry)
                    family_counts[spec.family] += 1
                else:
                    truncated = True
        else:
            if len(active_mutants) < max_mutants:
                active_mutants.append(entry)
                family_counts[spec.family] += 1
            else:
                truncated = True
                break

    return _attach_receipt({
        "ok": True,
        "mode": "generate_ast_mutants",
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "filename": filename,
        "source_sha256": _sha256_text(normalized_source),
        "ast_node_count": ast_node_count,
        "families_requested": list(families),
        "total_candidates_explored": total_candidates,
        "deduplicated_duplicates": dedup_skipped_count,
        "equivalent_filtered_count": len(equivalent_mutants),
        "non_equivalent_count": sum(1 for m in active_mutants if not m["is_equivalent"]),
        "mutant_count": len(active_mutants),
        "truncated": truncated,
        "by_family": {fam: family_counts.get(fam, 0) for fam in families},
        "equivalent_by_family": {fam: equiv_family_counts.get(fam, 0) for fam in families},
        "mutants": active_mutants,
        "equivalent_mutants": equivalent_mutants,
    })


# ---------------------------------------------------------------------------
# Pure Bounded AST Interpreter (Zero eval/exec/compile — For Exact Divergence)
# ---------------------------------------------------------------------------
class _EvalUnsupported(Exception):
    pass


class _EvalBudgetExceeded(Exception):
    pass


class _EvalReturn(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


class _EvalBreak(Exception):
    pass


class _EvalContinue(Exception):
    pass


class _SimulatedException(Exception):
    def __init__(self, exc_type: str, message: str = "") -> None:
        super().__init__(f"{exc_type}: {message}")
        self.exc_type = exc_type
        self.message = message


@dataclass
class _EvalOutcome:
    status: str  # "ok" | "exception" | "unsupported" | "budget_exceeded"
    value: Any = None
    exc_type: str | None = None
    exc_message: str | None = None
    steps_used: int = 0


def _bounded_range(*args: Any) -> list[int]:
    if not (1 <= len(args) <= 3):
        raise _SimulatedException("TypeError", "range expected 1 to 3 arguments")
    if any(isinstance(a, bool) or not isinstance(a, int) for a in args):
        raise _SimulatedException("TypeError", "range arguments must be int")
    r = range(*args)
    if len(r) > MAX_COLLECTION_LEN:
        raise _EvalBudgetExceeded("range exceeds bounded collection length")
    return list(r)


def _safe_sorted(iterable: Any, reverse: bool = False) -> list[Any]:
    items = list(iterable)
    if len(items) > MAX_COLLECTION_LEN:
        raise _EvalBudgetExceeded("sorted exceeds bounded collection length")
    return sorted(items, reverse=bool(reverse))


_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": lambda seq, start=0: list(enumerate(seq, start=start)),
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": _bounded_range,
    "reversed": lambda seq: list(reversed(seq)),
    "round": round,
    "set": set,
    "sorted": _safe_sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": lambda *seqs: list(zip(*seqs)),
}

_SAFE_EXCEPTION_NAMES: frozenset[str] = frozenset({
    "Exception", "ValueError", "TypeError", "KeyError", "IndexError",
    "ZeroDivisionError", "AssertionError", "RuntimeError", "OverflowError",
    "AttributeError", "LookupError", "ArithmeticError",
})


class _SafeAstPureEvaluator:
    """Bounded, pure-Python AST tree-walking evaluator (ZERO eval/exec/compile/I/O)."""

    def __init__(self, module_tree: ast.Module, *, max_steps: int = MAX_EVAL_STEPS) -> None:
        self._module = module_tree
        self._max_steps = max_steps
        self._steps = 0
        self._call_depth = 0
        self._functions: dict[str, ast.FunctionDef] = {}
        self._globals: dict[str, Any] = {}
        self._index_module()

    def _index_module(self) -> None:
        for stmt in self._module.body:
            if isinstance(stmt, ast.FunctionDef):
                self._functions[stmt.name] = stmt
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                ok, val = _fold_pure_constant_expr(stmt.value)
                if ok:
                    self._globals[stmt.targets[0].id] = val
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                ok, val = _fold_pure_constant_expr(stmt.value)
                if ok:
                    self._globals[stmt.target.id] = val

    def _tick(self) -> None:
        self._steps += 1
        if self._steps > self._max_steps:
            raise _EvalBudgetExceeded(f"Exceeded step cap ({self._max_steps})")

    def _check_value_bounds(self, val: Any) -> Any:
        if isinstance(val, int) and not isinstance(val, bool) and val.bit_length() > MAX_INT_BITS:
            raise _EvalBudgetExceeded("Integer bit length exceeded")
        if isinstance(val, float) and not math.isfinite(val):
            raise _SimulatedException("OverflowError", "Non-finite float result")
        if isinstance(val, (list, tuple, dict, set, str)) and len(val) > MAX_COLLECTION_LEN:
            raise _EvalBudgetExceeded("Collection length exceeded")
        return val

    def call_function(
        self,
        func_name: str,
        pos_args: Sequence[Any] = (),
        kw_args: Mapping[str, Any] | None = None,
    ) -> _EvalOutcome:
        self._steps = 0
        self._call_depth = 0
        if func_name not in self._functions:
            return _EvalOutcome(status="unsupported", exc_message=f"Function '{func_name}' not found")
        try:
            res = self._invoke_def(
                self._functions[func_name],
                [copy.deepcopy(a) for a in pos_args],
                {k: copy.deepcopy(v) for k, v in (kw_args or {}).items()},
            )
            return _EvalOutcome(status="ok", value=res, steps_used=self._steps)
        except _SimulatedException as exc:
            return _EvalOutcome(
                status="exception",
                exc_type=exc.exc_type,
                exc_message=exc.message,
                steps_used=self._steps,
            )
        except _EvalBudgetExceeded as exc:
            return _EvalOutcome(status="budget_exceeded", exc_message=str(exc), steps_used=self._steps)
        except _EvalUnsupported as exc:
            return _EvalOutcome(status="unsupported", exc_message=str(exc), steps_used=self._steps)
        except Exception as exc:
            return _EvalOutcome(
                status="exception",
                exc_type=type(exc).__name__,
                exc_message=str(exc),
                steps_used=self._steps,
            )

    def _invoke_def(
        self,
        fn_node: ast.FunctionDef,
        pos_args: list[Any],
        kw_args: dict[str, Any],
    ) -> Any:
        self._tick()
        self._call_depth += 1
        if self._call_depth > MAX_CALL_DEPTH:
            raise _EvalBudgetExceeded("Max recursion depth exceeded")
        try:
            env: dict[str, Any] = {}
            args_spec = fn_node.args
            all_pos = list(args_spec.posonlyargs) + list(args_spec.args)
            defaults = list(args_spec.defaults)
            num_no_default = len(all_pos) - len(defaults)

            # Bind positional args
            if len(pos_args) > len(all_pos) and args_spec.vararg is None:
                raise _SimulatedException("TypeError", f"{fn_node.name}() takes at most {len(all_pos)} positional args")
            for idx, arg_node in enumerate(all_pos):
                if idx < len(pos_args):
                    env[arg_node.arg] = pos_args[idx]
                elif arg_node.arg in kw_args:
                    env[arg_node.arg] = kw_args.pop(arg_node.arg)
                elif idx >= num_no_default:
                    env[arg_node.arg] = self._eval_expr(defaults[idx - num_no_default], {})
                else:
                    raise _SimulatedException("TypeError", f"Missing required argument '{arg_node.arg}'")
            if args_spec.vararg is not None:
                env[args_spec.vararg.arg] = tuple(pos_args[len(all_pos):])

            # Bind keyword-only args
            for kw_arg, kw_def in zip(args_spec.kwonlyargs, args_spec.kw_defaults):
                if kw_arg.arg in kw_args:
                    env[kw_arg.arg] = kw_args.pop(kw_arg.arg)
                elif kw_def is not None:
                    env[kw_arg.arg] = self._eval_expr(kw_def, {})
                else:
                    raise _SimulatedException("TypeError", f"Missing required kw-only argument '{kw_arg.arg}'")

            if args_spec.kwarg is not None:
                env[args_spec.kwarg.arg] = dict(kw_args)
                kw_args.clear()
            elif kw_args:
                extra = next(iter(kw_args))
                raise _SimulatedException("TypeError", f"Unexpected keyword argument '{extra}'")

            try:
                self._exec_block(fn_node.body, env)
            except _EvalReturn as ret:
                return self._check_value_bounds(ret.value)
            return None
        finally:
            self._call_depth -= 1

    def _exec_block(self, stmts: Sequence[ast.stmt], env: dict[str, Any]) -> None:
        for stmt in stmts:
            self._exec_stmt(stmt, env)

    def _assign_target(self, target: ast.AST, value: Any, env: dict[str, Any]) -> None:
        if isinstance(target, ast.Name):
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            seq = list(value)
            if len(seq) != len(target.elts):
                raise _SimulatedException("ValueError", "Unpacking length mismatch")
            for elt, v in zip(target.elts, seq):
                self._assign_target(elt, v, env)
        elif isinstance(target, ast.Subscript):
            container = self._eval_expr(target.value, env)
            key = self._eval_expr(target.slice, env)
            if not isinstance(container, (list, dict)):
                raise _EvalUnsupported("Unsupported subscript assignment target")
            container[key] = value
        else:
            raise _EvalUnsupported(f"Unsupported assignment target {type(target).__name__}")

    def _exec_stmt(self, stmt: ast.stmt, env: dict[str, Any]) -> None:
        self._tick()
        if isinstance(stmt, ast.Pass):
            return
        if isinstance(stmt, ast.Return):
            val = None if stmt.value is None else self._eval_expr(stmt.value, env)
            raise _EvalReturn(val)
        if isinstance(stmt, ast.Break):
            raise _EvalBreak()
        if isinstance(stmt, ast.Continue):
            raise _EvalContinue()
        if isinstance(stmt, ast.Expr):
            # Ignore docstring literals
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                return
            self._eval_expr(stmt.value, env)
            return
        if isinstance(stmt, ast.Assign):
            val = self._eval_expr(stmt.value, env)
            for tgt in stmt.targets:
                self._assign_target(tgt, val, env)
            return
        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                val = self._eval_expr(stmt.value, env)
                self._assign_target(stmt.target, val, env)
            return
        if isinstance(stmt, ast.AugAssign):
            cur = self._eval_expr(stmt.target, env)
            rhs = self._eval_expr(stmt.value, env)
            new_val = self._apply_binop(stmt.op, cur, rhs)
            self._assign_target(stmt.target, new_val, env)
            return
        if isinstance(stmt, ast.If):
            cond = self._eval_expr(stmt.test, env)
            if cond:
                self._exec_block(stmt.body, env)
            else:
                self._exec_block(stmt.orelse, env)
            return
        if isinstance(stmt, ast.For):
            iterable = self._eval_expr(stmt.iter, env)
            items = list(iterable)
            if len(items) > MAX_COLLECTION_LEN:
                raise _EvalBudgetExceeded("Loop iterable exceeds cap")
            broke = False
            for item in items:
                self._tick()
                self._assign_target(stmt.target, item, env)
                try:
                    self._exec_block(stmt.body, env)
                except _EvalContinue:
                    continue
                except _EvalBreak:
                    broke = True
                    break
            if not broke and stmt.orelse:
                self._exec_block(stmt.orelse, env)
            return
        if isinstance(stmt, ast.While):
            broke = False
            while self._eval_expr(stmt.test, env):
                self._tick()
                try:
                    self._exec_block(stmt.body, env)
                except _EvalContinue:
                    continue
                except _EvalBreak:
                    broke = True
                    break
            if not broke and stmt.orelse:
                self._exec_block(stmt.orelse, env)
            return
        if isinstance(stmt, ast.Assert):
            cond = self._eval_expr(stmt.test, env)
            if not cond:
                msg = str(self._eval_expr(stmt.msg, env)) if stmt.msg is not None else ""
                raise _SimulatedException("AssertionError", msg)
            return
        if isinstance(stmt, ast.Raise):
            exc_type = "RuntimeError"
            msg = ""
            if isinstance(stmt.exc, ast.Call) and isinstance(stmt.exc.func, ast.Name):
                exc_type = stmt.exc.func.id
                if stmt.exc.args:
                    msg = str(self._eval_expr(stmt.exc.args[0], env))
            elif isinstance(stmt.exc, ast.Name):
                exc_type = stmt.exc.id
            raise _SimulatedException(exc_type, msg)
        raise _EvalUnsupported(f"Unsupported statement {type(stmt).__name__}")

    def _apply_binop(self, op: ast.operator, left: Any, right: Any) -> Any:
        if isinstance(op, ast.Pow):
            if isinstance(right, (int, float)) and abs(right) > MAX_EXPONENT:
                raise _EvalBudgetExceeded("Exponent exceeds cap")
            if isinstance(left, (int, float)) and abs(left) > 1e6 and isinstance(right, (int, float)) and right > 10:
                raise _EvalBudgetExceeded("Power magnitude exceeds cap")
            return self._check_value_bounds(left ** right)
        if isinstance(op, (ast.LShift, ast.RShift)):
            if not isinstance(right, int) or right < 0 or right > MAX_SHIFT:
                raise _EvalBudgetExceeded("Bit shift out of safe bounds")
            res = (left << right) if isinstance(op, ast.LShift) else (left >> right)
            return self._check_value_bounds(res)
        if isinstance(op, ast.Mult):
            if isinstance(left, (str, list, tuple)) and isinstance(right, int) and len(left) * max(0, right) > MAX_COLLECTION_LEN:
                raise _EvalBudgetExceeded("Sequence repetition exceeds cap")
            if isinstance(right, (str, list, tuple)) and isinstance(left, int) and len(right) * max(0, left) > MAX_COLLECTION_LEN:
                raise _EvalBudgetExceeded("Sequence repetition exceeds cap")
        fn = _BIN_OPS.get(type(op))
        if fn is None:
            raise _EvalUnsupported(f"Unsupported BinOp {type(op).__name__}")
        try:
            return self._check_value_bounds(fn(left, right))
        except ZeroDivisionError as exc:
            raise _SimulatedException("ZeroDivisionError", str(exc)) from exc
        except TypeError as exc:
            raise _SimulatedException("TypeError", str(exc)) from exc

    def _eval_expr(self, expr: ast.AST, env: dict[str, Any]) -> Any:
        self._tick()
        if isinstance(expr, ast.Constant):
            return expr.value
        if isinstance(expr, ast.Name):
            if expr.id.startswith("__"):
                raise _EvalUnsupported(f"Blocked dunder identifier '{expr.id}'")
            if expr.id in env:
                return env[expr.id]
            if expr.id in self._globals:
                return self._globals[expr.id]
            if expr.id in _SAFE_BUILTINS:
                return _SAFE_BUILTINS[expr.id]
            raise _EvalUnsupported(f"Unresolved identifier '{expr.id}'")
        if isinstance(expr, ast.UnaryOp):
            val = self._eval_expr(expr.operand, env)
            fn = _UNARY_OPS.get(type(expr.op))
            if fn is None:
                raise _EvalUnsupported(f"Unsupported UnaryOp {type(expr.op).__name__}")
            return self._check_value_bounds(fn(val))
        if isinstance(expr, ast.BinOp):
            left = self._eval_expr(expr.left, env)
            right = self._eval_expr(expr.right, env)
            return self._apply_binop(expr.op, left, right)
        if isinstance(expr, ast.BoolOp):
            if isinstance(expr.op, ast.And):
                cur: Any = True
                for v_node in expr.values:
                    cur = self._eval_expr(v_node, env)
                    if not cur:
                        return cur
                return cur
            if isinstance(expr.op, ast.Or):
                cur = False
                for v_node in expr.values:
                    cur = self._eval_expr(v_node, env)
                    if cur:
                        return cur
                return cur
            raise _EvalUnsupported("Unsupported BoolOp")
        if isinstance(expr, ast.Compare):
            left = self._eval_expr(expr.left, env)
            for op, comp in zip(expr.ops, expr.comparators):
                right = self._eval_expr(comp, env)
                fn = _CMP_OPS.get(type(op))
                if fn is None:
                    raise _EvalUnsupported(f"Unsupported Compare op {type(op).__name__}")
                try:
                    if not fn(left, right):
                        return False
                except TypeError as exc:
                    raise _SimulatedException("TypeError", str(exc)) from exc
                left = right
            return True
        if isinstance(expr, ast.IfExp):
            cond = self._eval_expr(expr.test, env)
            return self._eval_expr(expr.body if cond else expr.orelse, env)
        if isinstance(expr, ast.List):
            if len(expr.elts) > MAX_COLLECTION_LEN:
                raise _EvalBudgetExceeded("List literal exceeds cap")
            return [self._eval_expr(e, env) for e in expr.elts]
        if isinstance(expr, ast.Tuple):
            if len(expr.elts) > MAX_COLLECTION_LEN:
                raise _EvalBudgetExceeded("Tuple literal exceeds cap")
            return tuple(self._eval_expr(e, env) for e in expr.elts)
        if isinstance(expr, ast.Set):
            if len(expr.elts) > MAX_COLLECTION_LEN:
                raise _EvalBudgetExceeded("Set literal exceeds cap")
            return {self._eval_expr(e, env) for e in expr.elts}
        if isinstance(expr, ast.Dict):
            if len(expr.keys) > MAX_COLLECTION_LEN:
                raise _EvalBudgetExceeded("Dict literal exceeds cap")
            out: dict[Any, Any] = {}
            for k, v in zip(expr.keys, expr.values):
                if k is None:
                    raise _EvalUnsupported("Dict unpacking unsupported")
                out[self._eval_expr(k, env)] = self._eval_expr(v, env)
            return out
        if isinstance(expr, ast.Subscript):
            container = self._eval_expr(expr.value, env)
            if isinstance(expr.slice, ast.Slice):
                lo = None if expr.slice.lower is None else self._eval_expr(expr.slice.lower, env)
                hi = None if expr.slice.upper is None else self._eval_expr(expr.slice.upper, env)
                st = None if expr.slice.step is None else self._eval_expr(expr.slice.step, env)
                try:
                    return container[slice(lo, hi, st)]
                except (TypeError, ValueError, IndexError) as exc:
                    raise _SimulatedException(type(exc).__name__, str(exc)) from exc
            idx = self._eval_expr(expr.slice, env)
            try:
                return container[idx]
            except (IndexError, KeyError, TypeError) as exc:
                raise _SimulatedException(type(exc).__name__, str(exc)) from exc
        if isinstance(expr, ast.ListComp):
            return self._eval_comprehension(expr.elt, expr.generators, env)
        if isinstance(expr, ast.JoinedStr):
            parts: list[str] = []
            for v in expr.values:
                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                    parts.append(v.value)
                elif isinstance(v, ast.FormattedValue):
                    parts.append(str(self._eval_expr(v.value, env)))
                else:
                    raise _EvalUnsupported("Unsupported f-string node")
            return self._check_value_bounds("".join(parts))
        if isinstance(expr, ast.Call):
            return self._eval_call(expr, env)
        raise _EvalUnsupported(f"Unsupported expression {type(expr).__name__}")

    def _eval_comprehension(
        self,
        elt: ast.expr,
        generators: Sequence[ast.comprehension],
        env: dict[str, Any],
    ) -> list[Any]:
        if len(generators) != 1:
            raise _EvalUnsupported("Multi-generator comprehension unsupported")
        gen = generators[0]
        iterable = list(self._eval_expr(gen.iter, env))
        if len(iterable) > MAX_COLLECTION_LEN:
            raise _EvalBudgetExceeded("Comprehension exceeds cap")
        local_env = dict(env)
        result: list[Any] = []
        for item in iterable:
            self._tick()
            self._assign_target(gen.target, item, local_env)
            if all(self._eval_expr(cond, local_env) for cond in gen.ifs):
                result.append(self._eval_expr(elt, local_env))
        return result

    def _eval_call(self, call: ast.Call, env: dict[str, Any]) -> Any:
        pos_args = [self._eval_expr(a, env) for a in call.args]
        kw_args = {}
        for kw in call.keywords:
            if kw.arg is None:
                raise _EvalUnsupported("Kwargs unpacking unsupported")
            kw_args[kw.arg] = self._eval_expr(kw.value, env)

        if isinstance(call.func, ast.Name):
            fn_name = call.func.id
            if fn_name in self._functions:
                return self._invoke_def(self._functions[fn_name], pos_args, kw_args)
            if fn_name in _SAFE_BUILTINS:
                fn = _SAFE_BUILTINS[fn_name]
                try:
                    return self._check_value_bounds(fn(*pos_args, **kw_args))
                except _SimulatedException:
                    raise
                except _EvalBudgetExceeded:
                    raise
                except Exception as exc:
                    raise _SimulatedException(type(exc).__name__, str(exc)) from exc
            raise _EvalUnsupported(f"Disallowed or external call '{fn_name}'")

        if isinstance(call.func, ast.Attribute):
            attr = call.func.attr
            if attr.startswith("_"):
                raise _EvalUnsupported(f"Blocked private/dunder method '{attr}'")
            recv = self._eval_expr(call.func.value, env)
            return self._eval_safe_method(recv, attr, pos_args, kw_args)

        raise _EvalUnsupported("Unsupported dynamic callable")

    def _eval_safe_method(self, recv: Any, attr: str, pos_args: list[Any], kw_args: dict[str, Any]) -> Any:
        if isinstance(recv, list):
            if attr == "append" and len(pos_args) == 1 and not kw_args:
                if len(recv) >= MAX_COLLECTION_LEN:
                    raise _EvalBudgetExceeded("List append exceeds cap")
                recv.append(pos_args[0])
                return None
            if attr == "extend" and len(pos_args) == 1 and not kw_args:
                add_items = list(pos_args[0])
                if len(recv) + len(add_items) > MAX_COLLECTION_LEN:
                    raise _EvalBudgetExceeded("List extend exceeds cap")
                recv.extend(add_items)
                return None
            if attr == "pop" and len(pos_args) <= 1 and not kw_args:
                try:
                    return recv.pop(*pos_args)
                except IndexError as exc:
                    raise _SimulatedException("IndexError", str(exc)) from exc
            if attr == "copy" and not pos_args and not kw_args:
                return recv.copy()
            if attr == "count" and len(pos_args) == 1 and not kw_args:
                return recv.count(pos_args[0])
            if attr == "index" and 1 <= len(pos_args) <= 3 and not kw_args:
                try:
                    return recv.index(*pos_args)
                except ValueError as exc:
                    raise _SimulatedException("ValueError", str(exc)) from exc
        elif isinstance(recv, dict):
            if attr == "get" and 1 <= len(pos_args) <= 2 and not kw_args:
                return recv.get(*pos_args)
            if attr == "keys" and not pos_args and not kw_args:
                return list(recv.keys())
            if attr == "values" and not pos_args and not kw_args:
                return list(recv.values())
            if attr == "items" and not pos_args and not kw_args:
                return list(recv.items())
            if attr == "copy" and not pos_args and not kw_args:
                return recv.copy()
        elif isinstance(recv, str):
            safe_str_methods = {
                "lower", "upper", "strip", "lstrip", "rstrip",
                "startswith", "endswith", "split", "join", "replace",
                "count", "find", "isdigit", "isalpha", "isalnum",
            }
            if attr in safe_str_methods and not kw_args:
                try:
                    res = getattr(recv, attr)(*pos_args)
                    return self._check_value_bounds(res)
                except Exception as exc:
                    raise _SimulatedException(type(exc).__name__, str(exc)) from exc
        raise _EvalUnsupported(f"Unsupported method '{type(recv).__name__}.{attr}'")


def _outcomes_strictly_diverge(orig: _EvalOutcome, mut: _EvalOutcome) -> bool:
    """Return True iff both outcomes are conclusive and semantically distinguishable."""
    if orig.status == "unsupported" or mut.status == "unsupported":
        return False
    if orig.status != mut.status:
        return True
    if orig.status == "exception":
        return orig.exc_type != mut.exc_type
    if orig.status == "budget_exceeded":
        return False
    # Both "ok": distinguish bool vs int AND value inequality
    v1, v2 = orig.value, mut.value
    if isinstance(v1, bool) != isinstance(v2, bool):
        return True
    try:
        return bool(v1 != v2)
    except Exception:
        return repr(v1) != repr(v2)


# ---------------------------------------------------------------------------
# Mode 2: Mutation Coverage Scoring & Weak-Assertion / Coverage-Illusion Audit
# ---------------------------------------------------------------------------
@dataclass
class _ExtractedTestCall:
    test_name: str
    lineno: int
    target_func: str
    pos_args: list[Any]
    kw_args: dict[str, Any]
    concrete_args_ok: bool
    assert_kind: str  # "strong_value" | "raises" | "truthiness" | "existence_only" | "unasserted"
    assert_expr: ast.expr | None = None
    bound_var: str | None = None
    expected_exc: str | None = None
    local_const_env: dict[str, Any] = field(default_factory=dict)


def _eval_simple_test_literal(node: ast.AST, const_env: Mapping[str, Any]) -> tuple[bool, Any]:
    if isinstance(node, ast.Constant):
        return True, node.value
    if isinstance(node, ast.Name) and node.id in const_env:
        return True, copy.deepcopy(const_env[node.id])
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Not)):
        ok, v = _eval_simple_test_literal(node.operand, const_env)
        if not ok:
            return False, None
        fn = _UNARY_OPS[type(node.op)]
        try:
            return True, fn(v)
        except Exception:
            return False, None
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        vals: list[Any] = []
        for e in node.elts:
            ok, v = _eval_simple_test_literal(e, const_env)
            if not ok:
                return False, None
            vals.append(v)
        if isinstance(node, ast.Tuple):
            return True, tuple(vals)
        if isinstance(node, ast.Set):
            return True, set(vals)
        return True, vals
    if isinstance(node, ast.Dict):
        out: dict[Any, Any] = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                return False, None
            ok_k, kv = _eval_simple_test_literal(k, const_env)
            ok_v, vv = _eval_simple_test_literal(v, const_env)
            if not (ok_k and ok_v):
                return False, None
            out[kv] = vv
        return True, out
    return _fold_pure_constant_expr(node)


def _extract_call_target_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _classify_assert_expr_strength(test_expr: ast.expr, target_var_or_call_id: str | int) -> str:
    """Classify an assert predicate as strong_value, truthiness, or existence_only."""
    # `assert True` / `assert 1`
    if isinstance(test_expr, ast.Constant):
        return "existence_only"
    # `assert isinstance(x, ...)`
    if isinstance(test_expr, ast.Call) and isinstance(test_expr.func, ast.Name) and test_expr.func.id == "isinstance":
        return "existence_only"
    # `assert x is not None`
    if isinstance(test_expr, ast.Compare) and len(test_expr.ops) == 1:
        op = test_expr.ops[0]
        comp = test_expr.comparators[0]
        if isinstance(op, ast.IsNot) and isinstance(comp, ast.Constant) and comp.value is None:
            return "existence_only"
        if isinstance(op, ast.NotEq) and isinstance(comp, ast.Constant) and comp.value is None:
            return "existence_only"
        # `assert len(x) >= 0` (always true for every Python sequence!)
        if (
            isinstance(op, ast.GtE)
            and isinstance(test_expr.left, ast.Call)
            and isinstance(test_expr.left.func, ast.Name)
            and test_expr.left.func.id == "len"
            and _is_int_literal(comp, 0)
        ):
            return "existence_only"
        return "strong_value"
    # `assert x` or `assert not x`
    if isinstance(test_expr, ast.Name) or (
        isinstance(test_expr, ast.UnaryOp) and isinstance(test_expr.op, ast.Not)
    ):
        return "truthiness"
    if isinstance(test_expr, ast.Call):
        return "truthiness"
    return "strong_value"


def _evaluate_assertion_predicate_on_result(
    assert_expr: ast.expr,
    bound_var: str | None,
    call_target_func: str,
    result_val: Any,
    const_env: Mapping[str, Any],
) -> tuple[bool, bool]:
    """Evaluate a test's assert predicate substituting the function call/var with `result_val`.

    Returns (evaluated_ok, predicate_passed).
    """
    class _Subst(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if bound_var is not None and node.id == bound_var:
                return ast.Name(id="mut_eval_res_slot", ctx=ast.Load())
            return node

        def visit_Call(self, node: ast.Call) -> ast.AST:
            tname = _extract_call_target_name(node)
            if bound_var is None and tname == call_target_func:
                return ast.Name(id="mut_eval_res_slot", ctx=ast.Load())
            return self.generic_visit(node)

    cloned = _Subst().visit(copy.deepcopy(assert_expr))
    ast.fix_missing_locations(cloned)
    # Build tiny synthetic module with one function `mut_eval_pred(mut_eval_res_slot)`
    fn_def = ast.FunctionDef(
        name="mut_eval_pred",
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg="mut_eval_res_slot")],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=[ast.Return(value=ast.Call(func=ast.Name(id="bool", ctx=ast.Load()), args=[cloned], keywords=[]))],
        decorator_list=[],
    )
    # Inject literal constants from test environment
    mod_stmts: list[ast.stmt] = []
    for k, v in const_env.items():
        if k == "mut_eval_res_slot" or k.startswith("__"):
            continue
        if isinstance(v, (int, float, str, bool)) or v is None:
            mod_stmts.append(ast.Assign(targets=[ast.Name(id=k, ctx=ast.Store())], value=ast.Constant(value=v)))
        elif isinstance(v, (list, tuple)) and all(isinstance(x, (int, float, str, bool)) or x is None for x in v):
            elts = [ast.Constant(value=x) for x in v]
            val_node: ast.expr = ast.List(elts=elts, ctx=ast.Load()) if isinstance(v, list) else ast.Tuple(elts=elts, ctx=ast.Load())
            mod_stmts.append(ast.Assign(targets=[ast.Name(id=k, ctx=ast.Store())], value=val_node))
    mod_stmts.append(fn_def)
    mod = ast.Module(body=mod_stmts, type_ignores=[])
    ast.fix_missing_locations(mod)
    ev = _SafeAstPureEvaluator(mod, max_steps=120)
    out = ev.call_function("mut_eval_pred", [result_val])
    if out.status == "ok":
        return True, bool(out.value)
    return False, False


def _build_internal_call_graph(tree: ast.Module) -> dict[str, set[str]]:
    """Map each target function to the set of internal target functions it transitively calls."""
    defined: set[str] = set()
    direct: dict[str, set[str]] = defaultdict(set)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defined.add(node.name)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    callee = _extract_call_target_name(sub)
                    if callee and callee in defined and callee != node.name:
                        direct[node.name].add(callee)
    # Transitive closure
    closure: dict[str, set[str]] = {}
    for fn in defined:
        visited: set[str] = {fn}
        stack = [fn]
        while stack:
            cur = stack.pop()
            for nxt in direct.get(cur, set()):
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        closure[fn] = visited
    return closure


def _analyze_test_suite_ast(
    test_tree: ast.Module,
    target_functions: set[str],
    target_tree: ast.Module,
) -> tuple[list[_ExtractedTestCall], list[dict[str, Any]], dict[str, set[str]]]:
    """Extract test calls, classify assertion strength, and flag weak assertions / coverage illusions."""
    extracted_calls: list[_ExtractedTestCall] = []
    weak_assertions: list[dict[str, Any]] = []
    func_covered_by_tests: dict[str, set[str]] = defaultdict(set)
    call_closure = _build_internal_call_graph(target_tree)

    # Collect target branch threshold constants per function for missing-boundary weak-assertion check
    func_branch_thresholds: dict[str, list[int]] = defaultdict(list)
    for node in ast.walk(target_tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Compare) and len(sub.ops) == 1 and isinstance(sub.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                    for side in (sub.left, sub.comparators[0]):
                        if isinstance(side, ast.Constant) and not isinstance(side.value, bool) and isinstance(side.value, int):
                            func_branch_thresholds[node.name].append(side.value)

    test_funcs: list[ast.FunctionDef] = []
    for node in ast.walk(test_tree):
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test"):
            test_funcs.append(node)

    seen_weak_keys: set[tuple[str, int, str]] = set()

    def _add_weak(test_name: str, lineno: int, target_fn: str, kind: str, severity: str, detail: str) -> None:
        key = (test_name, lineno, kind)
        if key in seen_weak_keys:
            return
        seen_weak_keys.add(key)
        weak_assertions.append({
            "test_name": test_name,
            "lineno": lineno,
            "target_function": target_fn,
            "weakness_kind": kind,
            "severity": severity,
            "line_coverage_illusion": True,
            "detail": detail,
        })

    for tf in test_funcs:
        const_env: dict[str, Any] = {}
        assigned_from_target: dict[str, tuple[str, int, list[Any], dict[str, Any], bool]] = {}
        asserted_vars: set[str] = set()
        total_asserts = 0
        called_targets_in_test: list[tuple[str, int]] = []
        observed_int_args_by_func: dict[str, set[int]] = defaultdict(set)

        def _parse_call_args(call: ast.Call) -> tuple[list[Any], dict[str, Any], bool]:
            p_args: list[Any] = []
            k_args: dict[str, Any] = {}
            all_ok = True
            for a in call.args:
                ok, val = _eval_simple_test_literal(a, const_env)
                if ok:
                    p_args.append(val)
                else:
                    all_ok = False
            for kw in call.keywords:
                if kw.arg is None:
                    all_ok = False
                    continue
                ok, val = _eval_simple_test_literal(kw.value, const_env)
                if ok:
                    k_args[kw.arg] = val
                else:
                    all_ok = False
            return p_args, k_args, all_ok

        def _record_coverage(tname: str, p_args: list[Any], k_args: dict[str, Any]) -> None:
            for reached in call_closure.get(tname, {tname}):
                func_covered_by_tests[reached].add(tf.name)
            for v in list(p_args) + list(k_args.values()):
                if not isinstance(v, bool) and isinstance(v, int):
                    observed_int_args_by_func[tname].add(v)

        for stmt in tf.body:
            lineno = int(getattr(stmt, "lineno", tf.lineno) or tf.lineno)
            # 1. Assignment `x = target_fn(...)` or literal `x = 10`
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                var_name = stmt.targets[0].id
                if isinstance(stmt.value, ast.Call):
                    tname = _extract_call_target_name(stmt.value)
                    if tname in target_functions:
                        p_args, k_args, ok_args = _parse_call_args(stmt.value)
                        assigned_from_target[var_name] = (tname, lineno, p_args, k_args, ok_args)
                        called_targets_in_test.append((tname, lineno))
                        _record_coverage(tname, p_args, k_args)
                        continue
                ok_lit, lit_val = _eval_simple_test_literal(stmt.value, const_env)
                if ok_lit:
                    const_env[var_name] = lit_val

            # 2. Bare call `target_fn(...)` or unittest `self.assertEqual(...)`
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                call = stmt.value
                tname = _extract_call_target_name(call)
                # unittest assertion methods
                if isinstance(call.func, ast.Attribute) and call.func.attr.startswith("assert"):
                    total_asserts += 1
                    method = call.func.attr
                    names_in_call = _expr_names(call)
                    asserted_vars.update(names_in_call)
                    weak_unit = method in ("assertIsNotNone", "assertIsInstance")
                    for arg_expr in call.args:
                        if isinstance(arg_expr, ast.Call):
                            inner_t = _extract_call_target_name(arg_expr)
                            if inner_t in target_functions:
                                p_args, k_args, ok_args = _parse_call_args(arg_expr)
                                called_targets_in_test.append((inner_t, lineno))
                                _record_coverage(inner_t, p_args, k_args)
                                akind = "existence_only" if weak_unit else "strong_value"
                                syn_expr: ast.expr | None = None
                                if method == "assertEqual" and len(call.args) >= 2:
                                    syn_expr = ast.Compare(left=call.args[0], ops=[ast.Eq()], comparators=[call.args[1]])
                                elif method == "assertNotEqual" and len(call.args) >= 2:
                                    syn_expr = ast.Compare(left=call.args[0], ops=[ast.NotEq()], comparators=[call.args[1]])
                                elif method == "assertTrue" and len(call.args) >= 1:
                                    syn_expr = call.args[0]
                                    akind = "truthiness"
                                elif method == "assertFalse" and len(call.args) >= 1:
                                    syn_expr = ast.UnaryOp(op=ast.Not(), operand=call.args[0])
                                    akind = "truthiness"
                                extracted_calls.append(_ExtractedTestCall(
                                    test_name=tf.name, lineno=lineno, target_func=inner_t,
                                    pos_args=p_args, kw_args=k_args, concrete_args_ok=ok_args,
                                    assert_kind=akind, assert_expr=syn_expr,
                                    local_const_env=dict(const_env),
                                ))
                                if weak_unit:
                                    _add_weak(
                                        tf.name, lineno, inner_t,
                                        "TAUTOLOGICAL_OR_EXISTENCE_ONLY_ASSERT", "HIGH",
                                        f"Test `{tf.name}` uses weak `{method}` on `{inner_t}(...)`, checking existence/type instead of exact computed value.",
                                    )
                    for vn in names_in_call:
                        if vn in assigned_from_target:
                            bt_fn, bt_ln, p_args, k_args, ok_args = assigned_from_target[vn]
                            akind = "existence_only" if weak_unit else "strong_value"
                            syn_expr = None
                            if method == "assertEqual" and len(call.args) >= 2:
                                syn_expr = ast.Compare(left=call.args[0], ops=[ast.Eq()], comparators=[call.args[1]])
                            elif method == "assertTrue" and len(call.args) >= 1:
                                syn_expr = call.args[0]
                                akind = "truthiness"
                            elif method == "assertFalse" and len(call.args) >= 1:
                                syn_expr = ast.UnaryOp(op=ast.Not(), operand=call.args[0])
                                akind = "truthiness"
                            extracted_calls.append(_ExtractedTestCall(
                                test_name=tf.name, lineno=lineno, target_func=bt_fn,
                                pos_args=p_args, kw_args=k_args, concrete_args_ok=ok_args,
                                assert_kind=akind, assert_expr=syn_expr, bound_var=vn,
                                local_const_env=dict(const_env),
                            ))
                            if weak_unit:
                                _add_weak(
                                    tf.name, lineno, bt_fn,
                                    "TAUTOLOGICAL_OR_EXISTENCE_ONLY_ASSERT", "HIGH",
                                    f"Test `{tf.name}` checks `{vn}` from `{bt_fn}(...)` only with `{method}`.",
                                )
                elif tname in target_functions:
                    # Bare call discarding return value!
                    p_args, k_args, ok_args = _parse_call_args(call)
                    called_targets_in_test.append((tname, lineno))
                    _record_coverage(tname, p_args, k_args)
                    extracted_calls.append(_ExtractedTestCall(
                        test_name=tf.name, lineno=lineno, target_func=tname,
                        pos_args=p_args, kw_args=k_args, concrete_args_ok=ok_args,
                        assert_kind="unasserted",
                    ))
                    _add_weak(
                        tf.name, lineno, tname,
                        "UNASSERTED_RETURN_VALUE", "HIGH",
                        f"Test `{tf.name}` calls `{tname}(...)` as a bare statement and discards its return value (line-coverage illusion).",
                    )

            # 3. `assert <expr>`
            elif isinstance(stmt, ast.Assert):
                total_asserts += 1
                names_in_assert = _expr_names(stmt.test)
                asserted_vars.update(names_in_assert)
                strength = _classify_assert_expr_strength(stmt.test, "")

                # Direct calls inside assert: `assert foo(1, 2) == 3`
                found_direct = False
                for sub in ast.walk(stmt.test):
                    if isinstance(sub, ast.Call):
                        tname = _extract_call_target_name(sub)
                        if tname in target_functions:
                            found_direct = True
                            p_args, k_args, ok_args = _parse_call_args(sub)
                            called_targets_in_test.append((tname, lineno))
                            _record_coverage(tname, p_args, k_args)
                            extracted_calls.append(_ExtractedTestCall(
                                test_name=tf.name, lineno=lineno, target_func=tname,
                                pos_args=p_args, kw_args=k_args, concrete_args_ok=ok_args,
                                assert_kind=strength, assert_expr=stmt.test,
                                local_const_env=dict(const_env),
                            ))
                            if strength == "existence_only":
                                _add_weak(
                                    tf.name, lineno, tname,
                                    "TAUTOLOGICAL_OR_EXISTENCE_ONLY_ASSERT", "HIGH",
                                    f"Test `{tf.name}` asserts `{ast.unparse(stmt.test)}` — verifies only existence/type, not semantic output.",
                                )
                # Linked variables inside assert: `res = foo(...); assert res == ...`
                for vn in names_in_assert:
                    if vn in assigned_from_target:
                        bt_fn, _bt_ln, p_args, k_args, ok_args = assigned_from_target[vn]
                        extracted_calls.append(_ExtractedTestCall(
                            test_name=tf.name, lineno=lineno, target_func=bt_fn,
                            pos_args=p_args, kw_args=k_args, concrete_args_ok=ok_args,
                            assert_kind=strength, assert_expr=stmt.test, bound_var=vn,
                            local_const_env=dict(const_env),
                        ))
                        if strength == "existence_only":
                            _add_weak(
                                tf.name, lineno, bt_fn,
                                "TAUTOLOGICAL_OR_EXISTENCE_ONLY_ASSERT", "HIGH",
                                f"Test `{tf.name}` checks `{vn}` from `{bt_fn}(...)` using weak predicate `{ast.unparse(stmt.test)}`.",
                            )
                if not found_direct and not (names_in_assert & set(assigned_from_target)) and strength == "existence_only":
                    target_ref = called_targets_in_test[-1][0] if called_targets_in_test else "<module>"
                    _add_weak(
                        tf.name, lineno, target_ref,
                        "TAUTOLOGICAL_OR_EXISTENCE_ONLY_ASSERT", "MEDIUM",
                        f"Test `{tf.name}` contains tautological assertion `{ast.unparse(stmt.test)}`.",
                    )

            # 4. `with pytest.raises(ExcType): target_fn(...)`
            elif isinstance(stmt, ast.With):
                expected_exc: str | None = None
                for item in stmt.items:
                    ctx = item.context_expr
                    if isinstance(ctx, ast.Call):
                        cname = _extract_call_target_name(ctx)
                        if cname in ("raises", "assertRaises"):
                            total_asserts += 1
                            if ctx.args and isinstance(ctx.args[0], ast.Name):
                                expected_exc = ctx.args[0].id
                            else:
                                expected_exc = "Exception"
                if expected_exc is not None:
                    for sub in ast.walk(stmt):
                        if isinstance(sub, ast.Call):
                            tname = _extract_call_target_name(sub)
                            if tname in target_functions:
                                p_args, k_args, ok_args = _parse_call_args(sub)
                                called_targets_in_test.append((tname, lineno))
                                _record_coverage(tname, p_args, k_args)
                                extracted_calls.append(_ExtractedTestCall(
                                    test_name=tf.name, lineno=lineno, target_func=tname,
                                    pos_args=p_args, kw_args=k_args, concrete_args_ok=ok_args,
                                    assert_kind="raises", expected_exc=expected_exc,
                                ))

        # Post-test checks: unasserted assigned return values & assertion-free tests
        for var_name, (bt_fn, bt_ln, p_args, k_args, ok_args) in assigned_from_target.items():
            if var_name not in asserted_vars:
                extracted_calls.append(_ExtractedTestCall(
                    test_name=tf.name, lineno=bt_ln, target_func=bt_fn,
                    pos_args=p_args, kw_args=k_args, concrete_args_ok=ok_args,
                    assert_kind="unasserted", bound_var=var_name,
                ))
                _add_weak(
                    tf.name, bt_ln, bt_fn,
                    "UNASSERTED_RETURN_VALUE", "HIGH",
                    f"Test `{tf.name}` stores return value of `{bt_fn}(...)` in `{var_name}` but never asserts on `{var_name}`.",
                )

        if called_targets_in_test and total_asserts == 0:
            _add_weak(
                tf.name, tf.lineno, called_targets_in_test[0][0],
                "NO_ASSERTIONS", "HIGH",
                f"Test `{tf.name}` executes `{called_targets_in_test[0][0]}` with ZERO assertions (pure line-coverage illusion).",
            )

        # Missing boundary check for relational threshold constants
        for tfn, seen_ints in observed_int_args_by_func.items():
            thresholds = func_branch_thresholds.get(tfn, [])
            for th in thresholds:
                if seen_ints and th not in seen_ints and len(seen_ints) >= 1:
                    # Only flag if test clearly probes interior values without hitting exact boundary `th`
                    if any(abs(v - th) >= 2 for v in seen_ints):
                        _add_weak(
                            tf.name, tf.lineno, tfn,
                            "MISSING_BOUNDARY_ASSERTION", "MEDIUM",
                            f"Test `{tf.name}` calls `{tfn}` with {sorted(seen_ints)} but omits exact boundary threshold `{th}` (leaves `< <-> <=` / `> <-> >=` mutants alive).",
                        )

    return extracted_calls, weak_assertions, func_covered_by_tests


def _evaluate_mutant_against_test_calls(
    orig_evaluator: _SafeAstPureEvaluator,
    mut_source: str,
    mutant_func: str,
    test_calls: Sequence[_ExtractedTestCall],
    call_closure: Mapping[str, set[str]],
    test_const_env: Mapping[str, Any],
) -> tuple[str, list[str], bool, str]:
    """Statically evaluate whether extracted test calls kill a mutant via pure bounded AST evaluation.

    Returns (status: 'killed'|'survived', killing_tests, line_covered, eval_method).
    """
    short_func = mutant_func.split(".")[-1]
    relevant_calls = [
        tc for tc in test_calls
        if short_func in call_closure.get(tc.target_func, {tc.target_func})
    ]
    if not relevant_calls:
        return "survived", [], False, "static_unreachable_by_tests"

    try:
        mut_tree, _, _ = _parse_python_safe(mut_source, label="mutated_source")
    except ValueError:
        return "killed", [relevant_calls[0].test_name], True, "syntax_error_kill"

    mut_evaluator = _SafeAstPureEvaluator(mut_tree, max_steps=MAX_EVAL_STEPS)
    killing_tests: list[str] = []
    any_concrete_evaluated = False
    diverged_but_weakly_asserted = False

    for tc in relevant_calls:
        if not tc.concrete_args_ok:
            continue
        orig_out = orig_evaluator.call_function(tc.target_func, tc.pos_args, tc.kw_args)
        mut_out = mut_evaluator.call_function(tc.target_func, tc.pos_args, tc.kw_args)
        if orig_out.status == "unsupported" or mut_out.status == "unsupported":
            continue
        any_concrete_evaluated = True

        # Unasserted call: only kills if mutant crashes with an unhandled exception while original succeeds!
        if tc.assert_kind == "unasserted":
            if orig_out.status == "ok" and mut_out.status in ("exception", "budget_exceeded"):
                if tc.test_name not in killing_tests:
                    killing_tests.append(tc.test_name)
            elif _outcomes_strictly_diverge(orig_out, mut_out):
                diverged_but_weakly_asserted = True
            continue

        # `pytest.raises(ExcType)` test
        if tc.assert_kind == "raises":
            expected_exc = tc.expected_exc or "Exception"
            orig_raised = orig_out.status == "exception" and (
                expected_exc == "Exception" or orig_out.exc_type == expected_exc
            )
            mut_raised = mut_out.status == "exception" and (
                expected_exc == "Exception" or mut_out.exc_type == expected_exc
            )
            if orig_raised and not mut_raised:
                if tc.test_name not in killing_tests:
                    killing_tests.append(tc.test_name)
            continue

        # Standard assert predicate (`strong_value`, `truthiness`, `existence_only`)
        if orig_out.status == "ok" and mut_out.status in ("exception", "budget_exceeded"):
            if tc.test_name not in killing_tests:
                killing_tests.append(tc.test_name)
            continue

        if orig_out.status == "ok" and mut_out.status == "ok":
            if tc.assert_expr is not None:
                merged_env = {**test_const_env, **tc.local_const_env}
                ok_o, pass_o = _evaluate_assertion_predicate_on_result(
                    tc.assert_expr, tc.bound_var, tc.target_func, orig_out.value, merged_env
                )
                ok_m, pass_m = _evaluate_assertion_predicate_on_result(
                    tc.assert_expr, tc.bound_var, tc.target_func, mut_out.value, merged_env
                )
                if ok_o and ok_m:
                    if pass_o and not pass_m:
                        if tc.test_name not in killing_tests:
                            killing_tests.append(tc.test_name)
                    elif _outcomes_strictly_diverge(orig_out, mut_out):
                        diverged_but_weakly_asserted = True
                    continue

            # Fallback if assertion expression couldn't be evaluated directly
            if tc.assert_kind == "strong_value" and _outcomes_strictly_diverge(orig_out, mut_out):
                if tc.test_name not in killing_tests:
                    killing_tests.append(tc.test_name)
            elif tc.assert_kind == "truthiness" and bool(orig_out.value) != bool(mut_out.value):
                if tc.test_name not in killing_tests:
                    killing_tests.append(tc.test_name)
            elif _outcomes_strictly_diverge(orig_out, mut_out):
                diverged_but_weakly_asserted = True

    method = "bounded_ast_interpreter" if any_concrete_evaluated else "static_symbolic_coverage"
    if diverged_but_weakly_asserted and not killing_tests:
        method = "bounded_ast_interpreter_weak_assert_slip"
    return ("killed" if killing_tests else "survived"), killing_tests, True, method


def solve_score_mutation_coverage(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 2: Compute exact Mutation Score, detect weak assertions / coverage illusions, rank survivors."""
    raw_target = params.get("target_source") if "target_source" in params else params.get("source")
    filename = _sanitize_filename(params.get("filename"), default="target.py")
    families = _parse_families(params.get("families"))
    max_mutants = _as_strict_int(
        params.get("max_mutants", DEFAULT_MAX_MUTANTS),
        "max_mutants",
        min_val=1,
        max_val=HARD_MAX_MUTANTS,
    )
    count_timeout_as_killed = _as_strict_bool(
        params.get("count_timeout_as_killed", True), "count_timeout_as_killed"
    )

    target_tree, normalized_target, _ = _parse_python_safe(
        raw_target, label="target_source", filename=filename
    )
    target_functions = {
        n.name for n in ast.walk(target_tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    call_closure = _build_internal_call_graph(target_tree)

    # Parse optional test suite AST
    raw_test = params.get("test_source")
    test_calls: list[_ExtractedTestCall] = []
    weak_assertions: list[dict[str, Any]] = []
    func_covered_by_tests: dict[str, set[str]] = defaultdict(set)
    test_const_env: dict[str, Any] = {}
    has_test_source = False
    if raw_test is not None:
        test_tree, _, _ = _parse_python_safe(raw_test, label="test_source", filename="test_target.py")
        has_test_source = True
        for st in test_tree.body:
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                ok_c, val_c = _fold_pure_constant_expr(st.value)
                if ok_c:
                    test_const_env[st.targets[0].id] = val_c
        test_calls, weak_assertions, func_covered_by_tests = _analyze_test_suite_ast(
            test_tree, target_functions, target_tree
        )

    # Load provided mutant catalog OR generate via Mode 1
    raw_mutants = params.get("mutants")
    if raw_mutants is None:
        gen_res = solve_generate_ast_mutants({
            "source": normalized_target,
            "filename": filename,
            "families": list(families),
            "max_mutants": max_mutants,
            "filter_equivalent": True,
            "include_equivalent": True,
            "include_mutated_source": True,
        })
        catalog = list(gen_res["mutants"])
    else:
        if not isinstance(raw_mutants, list):
            raise ValueError("'mutants' must be a list of mutant objects")
        if len(raw_mutants) > HARD_MAX_MUTANTS:
            raise ValueError(f"'mutants' exceeds maximum allowed ({HARD_MAX_MUTANTS})")
        catalog = []
        for idx, m in enumerate(raw_mutants):
            if not isinstance(m, dict):
                raise ValueError(f"mutants[{idx}] must be an object")
            mid = _as_strict_str(m.get("mutant_id", f"M{idx + 1:04d}"), f"mutants[{idx}].mutant_id", max_bytes=128)
            fam = str(m.get("family", "AOR")).strip().upper()
            if fam not in VALID_MUTATION_FAMILIES:
                raise ValueError(f"mutants[{idx}].family '{fam}' invalid")
            catalog.append({
                "mutant_id": mid,
                "family": fam,
                "operator": str(m.get("operator", "unknown")),
                "function": str(m.get("function", "<module>")),
                "lineno": _as_strict_int(m.get("lineno", 1), f"mutants[{idx}].lineno", min_val=1, max_val=100_000),
                "original_snippet": str(m.get("original_snippet", "")),
                "mutated_snippet": str(m.get("mutated_snippet", "")),
                "unified_diff": str(m.get("unified_diff", "")),
                "mutated_source": m.get("mutated_source"),
                "is_equivalent": _as_strict_bool(m.get("is_equivalent", False), f"mutants[{idx}].is_equivalent"),
                "equivalence_reason": m.get("equivalence_reason"),
                "risk_score": float(m.get("risk_score", _FAMILY_BASE_RISK.get(fam, 0.75))),
            })

    # Parse optional explicit execution_outcomes (dict[mutant_id -> status|dict] or list[dict])
    raw_outcomes = params.get("execution_outcomes")
    explicit_outcomes: dict[str, dict[str, Any]] = {}
    if raw_outcomes is not None:
        if isinstance(raw_outcomes, dict):
            for mid, val in raw_outcomes.items():
                if isinstance(val, str):
                    st = val.strip().lower()
                    if st not in VALID_OUTCOME_STATUSES:
                        raise ValueError(f"Invalid execution outcome status '{val}' for '{mid}'")
                    explicit_outcomes[mid] = {"status": st, "killing_tests": []}
                elif isinstance(val, dict):
                    st = _as_strict_str(val.get("status"), f"execution_outcomes[{mid}].status", max_bytes=32).strip().lower()
                    if st not in VALID_OUTCOME_STATUSES:
                        raise ValueError(f"Invalid execution outcome status '{st}' for '{mid}'")
                    kt = val.get("killing_tests", [])
                    if not isinstance(kt, list) or not all(isinstance(x, str) for x in kt):
                        raise ValueError(f"execution_outcomes[{mid}].killing_tests must be list[str]")
                    explicit_outcomes[mid] = {"status": st, "killing_tests": list(kt)}
                else:
                    raise ValueError(f"execution_outcomes[{mid}] must be status string or object")
        elif isinstance(raw_outcomes, list):
            for idx, item in enumerate(raw_outcomes):
                if not isinstance(item, dict):
                    raise ValueError(f"execution_outcomes[{idx}] must be an object")
                mid = _as_strict_str(item.get("mutant_id"), f"execution_outcomes[{idx}].mutant_id", max_bytes=128)
                st = _as_strict_str(item.get("status"), f"execution_outcomes[{idx}].status", max_bytes=32).strip().lower()
                if st not in VALID_OUTCOME_STATUSES:
                    raise ValueError(f"Invalid execution outcome status '{st}' for '{mid}'")
                kt = item.get("killing_tests", [])
                if not isinstance(kt, list) or not all(isinstance(x, str) for x in kt):
                    raise ValueError(f"execution_outcomes[{idx}].killing_tests must be list[str]")
                explicit_outcomes[mid] = {"status": st, "killing_tests": list(kt)}
        else:
            raise ValueError("'execution_outcomes' must be a dict or list")

    orig_evaluator = _SafeAstPureEvaluator(target_tree, max_steps=MAX_EVAL_STEPS)

    killed_count = 0
    survived_count = 0
    equivalent_count = 0
    timeout_count = 0
    error_count = 0
    covered_non_equiv_count = 0

    by_family_stats: dict[str, dict[str, int]] = {
        fam: {"killed": 0, "survived": 0, "equivalent": 0, "non_equivalent": 0}
        for fam in MUTATION_FAMILIES
    }
    by_func_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"killed": 0, "survived": 0, "equivalent": 0, "non_equivalent": 0}
    )

    mutant_reports: list[dict[str, Any]] = []
    surviving_mutants: list[dict[str, Any]] = []
    slipped_through_weak_assert_ids: list[str] = []

    for m in catalog:
        mid = m["mutant_id"]
        fam = m["family"]
        fn_name = m["function"]
        short_fn = fn_name.split(".")[-1]
        is_equiv = bool(m.get("is_equivalent", False))
        killing_tests: list[str] = []
        covered_by = sorted(func_covered_by_tests.get(short_fn, set()))
        line_covered = bool(covered_by)

        if mid in explicit_outcomes:
            raw_st = explicit_outcomes[mid]["status"]
            killing_tests = list(explicit_outcomes[mid]["killing_tests"])
            eval_method = "explicit_execution_outcomes"
            if raw_st == "equivalent":
                status = "equivalent"
                is_equiv = True
            elif raw_st == "timeout":
                timeout_count += 1
                status = "killed" if count_timeout_as_killed else "survived"
            elif raw_st == "error":
                error_count += 1
                status = "killed"
            else:
                status = raw_st
        elif is_equiv:
            status = "equivalent"
            eval_method = "static_equivalent_filter"
        elif has_test_source:
            mut_src = m.get("mutated_source")
            if not mut_src and m.get("unified_diff"):
                try:
                    mut_src = _apply_unified_diff(normalized_target, m["unified_diff"])
                except ValueError:
                    mut_src = None
            if mut_src:
                status, killing_tests, cov, eval_method = _evaluate_mutant_against_test_calls(
                    orig_evaluator, mut_src, fn_name, test_calls, call_closure, test_const_env
                )
                line_covered = line_covered or cov
                if eval_method == "bounded_ast_interpreter_weak_assert_slip":
                    slipped_through_weak_assert_ids.append(mid)
            else:
                status = "survived"
                eval_method = "static_no_mutated_source"
        else:
            status = "survived"
            eval_method = "no_test_suite_or_outcomes"

        if status == "equivalent":
            equivalent_count += 1
            by_family_stats[fam]["equivalent"] += 1
            by_func_stats[fn_name]["equivalent"] += 1
        elif status == "killed":
            killed_count += 1
            by_family_stats[fam]["killed"] += 1
            by_family_stats[fam]["non_equivalent"] += 1
            by_func_stats[fn_name]["killed"] += 1
            by_func_stats[fn_name]["non_equivalent"] += 1
            if line_covered:
                covered_non_equiv_count += 1
        else:
            survived_count += 1
            by_family_stats[fam]["survived"] += 1
            by_family_stats[fam]["non_equivalent"] += 1
            by_func_stats[fn_name]["survived"] += 1
            by_func_stats[fn_name]["non_equivalent"] += 1
            if line_covered:
                covered_non_equiv_count += 1

        base_risk = float(m.get("risk_score", _FAMILY_BASE_RISK.get(fam, 0.75)))
        adj_risk = round(min(1.0, base_risk + (0.12 if (status == "survived" and line_covered) else 0.0)), 4)

        rep = {
            "mutant_id": mid,
            "family": fam,
            "operator": m["operator"],
            "function": fn_name,
            "lineno": m["lineno"],
            "status": status,
            "killing_tests": killing_tests,
            "covered_by_tests": covered_by,
            "line_covered": line_covered,
            "line_coverage_illusion": bool(status == "survived" and line_covered),
            "evaluation_method": eval_method,
            "risk_score": adj_risk,
            "original_snippet": m.get("original_snippet", ""),
            "mutated_snippet": m.get("mutated_snippet", ""),
            "unified_diff": m.get("unified_diff", ""),
        }
        mutant_reports.append(rep)
        if status == "survived":
            surviving_mutants.append(rep)

    # Exact Mutation Score: MS = |M_killed| / |M_non_equiv|
    non_equiv_count = killed_count + survived_count
    if non_equiv_count > 0:
        ms_frac = Fraction(killed_count, non_equiv_count)
        ms_float = round(killed_count / non_equiv_count, 6)
        ms_pct = round((killed_count / non_equiv_count) * 100.0, 2)
        ms_status = "COMPUTED"
    else:
        ms_frac = Fraction(1, 1)
        ms_float = 1.0
        ms_pct = 100.0
        ms_status = "VACUOUS_NO_NON_EQUIVALENT_MUTANTS"

    est_line_cov_pct = (
        round((covered_non_equiv_count / non_equiv_count) * 100.0, 2)
        if non_equiv_count > 0 and has_test_source
        else 0.0
    )
    coverage_illusion_gap_pct = round(max(0.0, est_line_cov_pct - ms_pct), 2) if has_test_source else 0.0

    # Rank surviving mutants deterministically by descending risk_score, then line_coverage_illusion, lineno, id
    ranked_survivors = sorted(
        surviving_mutants,
        key=lambda r: (-r["risk_score"], not r["line_coverage_illusion"], r["lineno"], r["mutant_id"]),
    )

    family_scores: dict[str, Any] = {}
    for fam, st in by_family_stats.items():
        ne = st["non_equivalent"]
        if ne > 0 or st["equivalent"] > 0:
            family_scores[fam] = {
                **st,
                "mutation_score": round(st["killed"] / ne, 6) if ne > 0 else 1.0,
            }

    func_scores: dict[str, Any] = {}
    for fn_name, st in sorted(by_func_stats.items()):
        ne = st["non_equivalent"]
        func_scores[fn_name] = {
            **st,
            "mutation_score": round(st["killed"] / ne, 6) if ne > 0 else 1.0,
        }

    return _attach_receipt({
        "ok": True,
        "mode": "score_mutation_coverage",
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "filename": filename,
        "counts": {
            "total_mutants": len(catalog),
            "non_equivalent": non_equiv_count,
            "killed": killed_count,
            "survived": survived_count,
            "equivalent": equivalent_count,
            "timeout": timeout_count,
            "error": error_count,
        },
        "mutation_score": ms_float,
        "mutation_score_pct": ms_pct,
        "mutation_score_exact": f"{ms_frac.numerator}/{ms_frac.denominator}",
        "mutation_score_status": ms_status,
        "estimated_line_coverage_pct": est_line_cov_pct,
        "coverage_illusion_gap_pct": coverage_illusion_gap_pct,
        "weak_assertion_count": len(weak_assertions),
        "weak_assertions": weak_assertions,
        "slipped_through_weak_assertions": slipped_through_weak_assert_ids,
        "by_family": family_scores,
        "by_function": func_scores,
        "ranked_surviving_mutants": ranked_survivors,
        "mutant_reports": mutant_reports,
    })


# ---------------------------------------------------------------------------
# Mode 3: Branch/Dataflow Mutant-Killing Test Specification Synthesizer
# ---------------------------------------------------------------------------
def _infer_mutation_from_two_asts(
    orig_tree: ast.Module,
    mut_tree: ast.Module,
    orig_index: _AstIndex,
) -> tuple[ast.AST, ast.AST, str, str, str] | None:
    """Walk two ASTs in lockstep to locate the single mutated node and infer (family, operator, function)."""
    def _find_diff(n1: ast.AST, n2: ast.AST) -> tuple[ast.AST, ast.AST] | None:
        if ast.dump(n1, include_attributes=False) == ast.dump(n2, include_attributes=False):
            return None
        if type(n1) is not type(n2):
            return (n1, n2)
        c1 = list(ast.iter_child_nodes(n1))
        c2 = list(ast.iter_child_nodes(n2))
        if len(c1) != len(c2):
            return (n1, n2)
        diffs: list[tuple[ast.AST, ast.AST]] = []
        for a, b in zip(c1, c2):
            if ast.dump(a, include_attributes=False) != ast.dump(b, include_attributes=False):
                diffs.append((a, b))
        if len(diffs) == 1:
            # Stop at operator-bearing parent expressions (`BinOp`, `Compare`, `BoolOp`, `Subscript`, `Return`, `AugAssign`)
            if isinstance(diffs[0][0], (ast.operator, ast.cmpop, ast.boolop, ast.unaryop, ast.Slice)):
                return (n1, n2)
            deeper = _find_diff(diffs[0][0], diffs[0][1])
            return deeper if deeper is not None else (n1, n2)
        return (n1, n2)

    found = _find_diff(orig_tree, mut_tree)
    if found is None:
        return None
    n1, n2 = found
    func_qual = orig_index.enclosing_func_map.get(id(n1), "<module>")

    # Infer family & operator label
    if isinstance(n1, ast.BinOp) and isinstance(n2, ast.BinOp) and type(n1.op) is not type(n2.op):
        return n1, n2, "AOR", f"{type(n1.op).__name__}->{type(n2.op).__name__}", func_qual
    if isinstance(n1, ast.AugAssign) and isinstance(n2, ast.AugAssign) and type(n1.op) is not type(n2.op):
        return n1, n2, "AOR", f"Aug{type(n1.op).__name__}->{type(n2.op).__name__}", func_qual
    if isinstance(n1, ast.Compare) and isinstance(n2, ast.Compare):
        for o1, o2 in zip(n1.ops, n2.ops):
            if type(o1) is not type(o2):
                return n1, n2, "ROR", f"{type(o1).__name__}->{type(o2).__name__}", func_qual
    if isinstance(n1, ast.BoolOp) and isinstance(n2, ast.BoolOp) and type(n1.op) is not type(n2.op):
        return n1, n2, "LCR", f"{type(n1.op).__name__}->{type(n2.op).__name__}", func_qual
    if isinstance(n1, ast.Return) and isinstance(n2, ast.Return):
        return n1, n2, "RVR", f"Return->{ast.unparse(n2.value) if n2.value else 'None'}", func_qual
    if isinstance(n1, ast.Subscript) and isinstance(n2, ast.Subscript):
        return n1, n2, "SBR", "SubscriptBoundary", func_qual
    if isinstance(n1, ast.Call) and isinstance(n1.func, ast.Name) and n1.func.id == "range":
        return n1, n2, "SBR", "RangeBoundary", func_qual
    if (isinstance(n2, ast.UnaryOp) and isinstance(n2.op, ast.Not)) or (
        isinstance(n1, ast.UnaryOp) and isinstance(n1.op, ast.Not)
    ):
        return n1, n2, "CBR", "Cond->NotCond", func_qual
    if isinstance(n1, ast.Constant) and isinstance(n2, ast.Constant):
        return n1, n2, "BCR", f"Const:{n1.value!r}->{n2.value!r}", func_qual
    return n1, n2, "BCR", "ASTChange", func_qual


def _collect_linear_defs(func_node: ast.FunctionDef, before_lineno: int) -> dict[str, ast.expr]:
    """Collect simple preceding local variable definitions `v = expr` before `before_lineno` for backward substitution."""
    defs: dict[str, ast.expr] = {}
    for stmt in func_node.body:
        ln = int(getattr(stmt, "lineno", 0) or 0)
        if ln >= before_lineno:
            break
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            if _is_pure_expr(stmt.value):
                defs[stmt.targets[0].id] = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            if _is_pure_expr(stmt.value):
                defs[stmt.target.id] = stmt.value
    return defs


def _substitute_defs(expr: ast.expr, defs: Mapping[str, ast.expr], depth: int = 0) -> ast.expr:
    if depth > 4:
        return expr
    if isinstance(expr, ast.Name) and expr.id in defs:
        return _substitute_defs(copy.deepcopy(defs[expr.id]), defs, depth + 1)
    cloned = copy.deepcopy(expr)
    for field_name, val in ast.iter_fields(cloned):
        if isinstance(val, ast.expr):
            setattr(cloned, field_name, _substitute_defs(val, defs, depth + 1))
        elif isinstance(val, list):
            setattr(
                cloned,
                field_name,
                [_substitute_defs(x, defs, depth + 1) if isinstance(x, ast.expr) else x for x in val],
            )
    return cloned


def _collect_path_conditions(func_node: ast.FunctionDef, target_lineno: int) -> list[dict[str, Any]]:
    """Trace enclosing `if`/`else` conditions and dominating early-exit guards leading to `target_lineno`."""
    conds: list[dict[str, Any]] = []

    def _span_contains(stmt: ast.AST, ln: int) -> bool:
        s = int(getattr(stmt, "lineno", 0) or 0)
        e = int(getattr(stmt, "end_lineno", s) or s)
        return s <= ln <= e

    def _walk(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            s_ln = int(getattr(stmt, "lineno", 0) or 0)
            if s_ln > target_lineno:
                break
            if isinstance(stmt, ast.If):
                if _span_contains(stmt, target_lineno):
                    if any(_span_contains(b, target_lineno) for b in stmt.body):
                        conds.append({"expr": ast.unparse(stmt.test), "required_truth": True, "node": stmt.test})
                        _walk(stmt.body)
                    elif any(_span_contains(b, target_lineno) for b in stmt.orelse):
                        conds.append({"expr": ast.unparse(stmt.test), "required_truth": False, "node": stmt.test})
                        _walk(stmt.orelse)
                    return
                elif _stmt_always_exits(stmt.body):
                    conds.append({"expr": ast.unparse(stmt.test), "required_truth": False, "node": stmt.test})

    _walk(func_node.body)
    return conds


def _infer_param_types(func_node: ast.FunctionDef) -> dict[str, str]:
    """Infer coarse parameter types (int/float/bool/str/list/dict) from annotations, defaults, and usage."""
    param_names = [a.arg for a in list(func_node.args.posonlyargs) + list(func_node.args.args) + list(func_node.args.kwonlyargs)]
    ptypes: dict[str, str] = {p: "int" for p in param_names}

    # 1. Annotations
    all_args = list(func_node.args.posonlyargs) + list(func_node.args.args) + list(func_node.args.kwonlyargs)
    for a in all_args:
        ann = a.annotation
        if isinstance(ann, ast.Name):
            if ann.id in ("int", "float", "bool", "str", "list", "dict", "tuple", "set"):
                ptypes[a.arg] = ann.id
        elif isinstance(ann, ast.Subscript) and isinstance(ann.value, ast.Name):
            base = ann.value.id.lower()
            if base in ("list", "sequence", "iterable"):
                ptypes[a.arg] = "list"
            elif base in ("dict", "mapping"):
                ptypes[a.arg] = "dict"
            elif base == "tuple":
                ptypes[a.arg] = "tuple"
            elif base == "set":
                ptypes[a.arg] = "set"

    # 2. Defaults
    pos_args = list(func_node.args.posonlyargs) + list(func_node.args.args)
    defaults = list(func_node.args.defaults)
    for a, d in zip(pos_args[len(pos_args) - len(defaults):], defaults):
        ok, val = _fold_pure_constant_expr(d)
        if ok:
            if isinstance(val, bool):
                ptypes[a.arg] = "bool"
            elif isinstance(val, int):
                ptypes[a.arg] = "int"
            elif isinstance(val, float):
                ptypes[a.arg] = "float"
            elif isinstance(val, str):
                ptypes[a.arg] = "str"

    # 3. Usage heuristics if unannotated
    for sub in ast.walk(func_node):
        if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name) and sub.value.id in ptypes:
            if ptypes[sub.value.id] == "int":
                ptypes[sub.value.id] = "list"
        elif isinstance(sub, ast.For) and isinstance(sub.iter, ast.Name) and sub.iter.id in ptypes:
            if ptypes[sub.iter.id] == "int":
                ptypes[sub.iter.id] = "list"
        elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "len" and len(sub.args) == 1:
            if isinstance(sub.args[0], ast.Name) and sub.args[0].id in ptypes and ptypes[sub.args[0].id] == "int":
                ptypes[sub.args[0].id] = "list"
        elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and isinstance(sub.func.value, ast.Name):
            vn = sub.func.value.id
            if vn in ptypes and ptypes[vn] == "int":
                if sub.func.attr in ("lower", "upper", "strip", "split", "startswith", "endswith"):
                    ptypes[vn] = "str"
                elif sub.func.attr in ("get", "keys", "values", "items"):
                    ptypes[vn] = "dict"
        elif isinstance(sub, ast.BoolOp):
            for v in sub.values:
                if isinstance(v, ast.Name) and v.id in ptypes and ptypes[v.id] == "int":
                    ptypes[v.id] = "bool"
        elif isinstance(sub, ast.UnaryOp) and isinstance(sub.op, ast.Not) and isinstance(sub.operand, ast.Name):
            if sub.operand.id in ptypes and ptypes[sub.operand.id] == "int":
                ptypes[sub.operand.id] = "bool"

    return ptypes


def _default_value_for_type(ptype: str, seed_idx: int = 0) -> Any:
    if ptype == "bool":
        return [True, False][seed_idx % 2]
    if ptype == "float":
        return [2.5, 0.5, 1.0, 10.0, -1.5][seed_idx % 5]
    if ptype == "str":
        return ["abcde", "hello", "x", ""][seed_idx % 4]
    if ptype == "list":
        return [[10, 20, 30, 40, 50], [1, 2, 3], [7], []][seed_idx % 4]
    if ptype == "tuple":
        return [(10, 20, 30, 40), (1, 2), (7,), ()][seed_idx % 4]
    if ptype == "dict":
        return [{"a": 1, "b": 2}, {"k": 10}, {}][seed_idx % 3]
    if ptype == "set":
        return [{1, 2, 3}, {1}, set()][seed_idx % 3]
    return [5, 2, 10, 1, 0, -2][seed_idx % 6]


def _extract_linear_1var(expr: ast.expr) -> tuple[str, int, int] | None:
    """Parse simple linear expression `a * var + b` into `(var_name, a, b)`."""
    if isinstance(expr, ast.Name):
        return (expr.id, 1, 0)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
        inner = _extract_linear_1var(expr.operand)
        if inner is not None:
            return (inner[0], -inner[1], -inner[2])
    if isinstance(expr, ast.BinOp):
        ok_l, vl = _fold_pure_constant_expr(expr.left)
        ok_r, vr = _fold_pure_constant_expr(expr.right)
        if isinstance(expr.op, ast.Add):
            if ok_r and not isinstance(vr, bool) and isinstance(vr, int):
                lin = _extract_linear_1var(expr.left)
                if lin:
                    return (lin[0], lin[1], lin[2] + vr)
            if ok_l and not isinstance(vl, bool) and isinstance(vl, int):
                lin = _extract_linear_1var(expr.right)
                if lin:
                    return (lin[0], lin[1], lin[2] + vl)
        elif isinstance(expr.op, ast.Sub):
            if ok_r and not isinstance(vr, bool) and isinstance(vr, int):
                lin = _extract_linear_1var(expr.left)
                if lin:
                    return (lin[0], lin[1], lin[2] - vr)
            if ok_l and not isinstance(vl, bool) and isinstance(vl, int):
                lin = _extract_linear_1var(expr.right)
                if lin:
                    return (lin[0], -lin[1], vl - lin[2])
        elif isinstance(expr.op, ast.Mult):
            if ok_r and not isinstance(vr, bool) and isinstance(vr, int):
                lin = _extract_linear_1var(expr.left)
                if lin:
                    return (lin[0], lin[1] * vr, lin[2] * vr)
            if ok_l and not isinstance(vl, bool) and isinstance(vl, int):
                lin = _extract_linear_1var(expr.right)
                if lin:
                    return (lin[0], lin[1] * vl, lin[2] * vl)
    return None


def _solve_equality_binding(
    lhs: ast.expr,
    rhs: ast.expr,
    ptypes: Mapping[str, str],
) -> tuple[dict[str, Any], str]:
    """Solve `lhs == rhs` into concrete parameter bindings + human-readable constraint string."""
    cond_str = f"{ast.unparse(lhs)} == {ast.unparse(rhs)}"
    ok_l, vl = _fold_pure_constant_expr(lhs)
    ok_r, vr = _fold_pure_constant_expr(rhs)

    # Case 1: `len(seq) == k` or `len(seq) == n`
    if isinstance(lhs, ast.Call) and isinstance(lhs.func, ast.Name) and lhs.func.id == "len" and len(lhs.args) == 1 and isinstance(lhs.args[0], ast.Name):
        seq_var = lhs.args[0].id
        if ok_r and isinstance(vr, int) and 0 <= vr <= 20:
            seq_val: Any = "a" * vr if ptypes.get(seq_var) == "str" else list(range(1, vr + 1))
            return {seq_var: seq_val}, cond_str
        if isinstance(rhs, ast.Name) and rhs.id in ptypes:
            k = 3
            seq_val = "a" * k if ptypes.get(seq_var) == "str" else list(range(1, k + 1))
            return {seq_var: seq_val, rhs.id: k}, cond_str

    # Case 2: Linear 1-var `a*x + b == c`
    if ok_r and not isinstance(vr, bool) and isinstance(vr, (int, float)):
        lin = _extract_linear_1var(lhs)
        if lin is not None:
            vname, a, b = lin
            if a != 0:
                sol = (vr - b) / a
                if ptypes.get(vname) == "int" and float(sol).is_integer():
                    return {vname: int(sol)}, cond_str
                return {vname: int(sol) if float(sol).is_integer() else round(float(sol), 4)}, cond_str
    if ok_l and not isinstance(vl, bool) and isinstance(vl, (int, float)):
        lin = _extract_linear_1var(rhs)
        if lin is not None:
            vname, a, b = lin
            if a != 0:
                sol = (vl - b) / a
                if ptypes.get(vname) == "int" and float(sol).is_integer():
                    return {vname: int(sol)}, cond_str
                return {vname: int(sol) if float(sol).is_integer() else round(float(sol), 4)}, cond_str

    # Case 3: Direct equality `var == const` or `const == var` (incl. strings, bools, None)
    if isinstance(lhs, ast.Name) and ok_r:
        return {lhs.id: vr}, cond_str
    if isinstance(rhs, ast.Name) and ok_l:
        return {rhs.id: vl}, cond_str

    # Case 4: Two variables `x == limit`
    if isinstance(lhs, ast.Name) and isinstance(rhs, ast.Name) and lhs.id != rhs.id:
        shared_type = ptypes.get(lhs.id, ptypes.get(rhs.id, "int"))
        val = 10 if shared_type == "int" else _default_value_for_type(shared_type, 0)
        return {lhs.id: val, rhs.id: val}, cond_str

    # Case 5: Linear on LHS, Name on RHS (`x + 1 == limit`)
    lin_l = _extract_linear_1var(lhs)
    if lin_l is not None and isinstance(rhs, ast.Name) and lin_l[0] != rhs.id:
        x_val = 5
        r_val = lin_l[1] * x_val + lin_l[2]
        return {lin_l[0]: x_val, rhs.id: r_val}, cond_str

    lin_r = _extract_linear_1var(rhs)
    if lin_r is not None and isinstance(lhs, ast.Name) and lin_r[0] != lhs.id:
        x_val = 5
        l_val = lin_r[1] * x_val + lin_r[2]
        return {lin_r[0]: x_val, lhs.id: l_val}, cond_str

    return {}, cond_str


def _solve_bool_clause(expr: ast.expr, desired: bool, ptypes: Mapping[str, str]) -> dict[str, Any]:
    """Produce a concrete binding making a simple boolean/comparison AST clause evaluate to `desired`."""
    if isinstance(expr, ast.Name) and expr.id in ptypes:
        pt = ptypes[expr.id]
        if pt == "bool":
            return {expr.id: desired}
        if pt == "int":
            return {expr.id: 1 if desired else 0}
        if pt == "str":
            return {expr.id: "x" if desired else ""}
        if pt == "list":
            return {expr.id: [1, 2] if desired else []}
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        return _solve_bool_clause(expr.operand, not desired, ptypes)
    if isinstance(expr, ast.Compare) and len(expr.ops) == 1 and len(expr.comparators) == 1:
        op = expr.ops[0]
        lhs, rhs = expr.left, expr.comparators[0]
        eq_b, _ = _solve_equality_binding(lhs, rhs, ptypes)
        if isinstance(op, ast.Eq):
            if desired and eq_b:
                return eq_b
            if not desired and eq_b:
                first_k = next(iter(eq_b))
                v = eq_b[first_k]
                if isinstance(v, bool):
                    return {**eq_b, first_k: not v}
                if isinstance(v, (int, float)):
                    return {**eq_b, first_k: v + 1}
                if isinstance(v, str):
                    return {**eq_b, first_k: v + "_diff"}
        elif isinstance(op, ast.NotEq):
            return _solve_bool_clause(ast.Compare(left=lhs, ops=[ast.Eq()], comparators=[rhs]), not desired, ptypes)
        elif isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
            # Adjust LHS variable relative to RHS boundary
            ok_r, vr = _fold_pure_constant_expr(rhs)
            if isinstance(lhs, ast.Name) and ok_r and not isinstance(vr, bool) and isinstance(vr, (int, float)):
                if isinstance(op, ast.Lt):
                    return {lhs.id: (vr - 1) if desired else (vr + 1)}
                if isinstance(op, ast.LtE):
                    return {lhs.id: vr if desired else (vr + 1)}
                if isinstance(op, ast.Gt):
                    return {lhs.id: (vr + 1) if desired else (vr - 1)}
                if isinstance(op, ast.GtE):
                    return {lhs.id: vr if desired else (vr - 1)}
            if isinstance(lhs, ast.Name) and isinstance(rhs, ast.Name) and lhs.id != rhs.id:
                if isinstance(op, (ast.Lt, ast.LtE)):
                    return {lhs.id: 5, rhs.id: 10} if desired else {lhs.id: 15, rhs.id: 10}
                return {lhs.id: 15, rhs.id: 10} if desired else {lhs.id: 5, rhs.id: 10}
    return {}


def _build_killing_candidates_for_mutant(
    func_node: ast.FunctionDef,
    orig_node: ast.AST,
    mut_node: ast.AST,
    family: str,
    op_label: str,
    path_conds: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Derive exact infection condition and ordered concrete candidate input dicts for a surviving mutant."""
    param_names = [a.arg for a in list(func_node.args.posonlyargs) + list(func_node.args.args) + list(func_node.args.kwonlyargs)]
    ptypes = _infer_param_types(func_node)
    lineno = int(getattr(orig_node, "lineno", func_node.lineno) or func_node.lineno)
    defs = _collect_linear_defs(func_node, lineno)

    # Base binding satisfying preceding path conditions
    base_binding: dict[str, Any] = {p: _default_value_for_type(ptypes[p], idx) for idx, p in enumerate(param_names)}
    for pc in path_conds:
        pc_node = _substitute_defs(pc["node"], defs)
        sol = _solve_bool_clause(pc_node, bool(pc["required_truth"]), ptypes)
        for k, v in sol.items():
            if k in base_binding:
                base_binding[k] = v

    candidates: list[dict[str, Any]] = []
    infection_condition = f"orig({ast.unparse(orig_node)}) != mut({ast.unparse(mut_node)})"

    def _add_cand(overrides: Mapping[str, Any]) -> None:
        merged = copy.deepcopy(base_binding)
        for k, v in overrides.items():
            if k in merged:
                merged[k] = copy.deepcopy(v)
        if merged not in candidates:
            candidates.append(merged)

    # 1. ROR: Relational Operator Boundary Solver
    if family == "ROR" and isinstance(orig_node, ast.Compare) and isinstance(mut_node, ast.Compare):
        sub_left = _substitute_defs(orig_node.left, defs)
        sub_right = _substitute_defs(orig_node.comparators[0], defs)
        op0 = type(orig_node.ops[0])
        mop0 = type(mut_node.ops[0])
        if {op0, mop0} in ({ast.Lt, ast.LtE}, {ast.Gt, ast.GtE}):
            eq_bind, eq_str = _solve_equality_binding(sub_left, sub_right, ptypes)
            infection_condition = f"Boundary equality: {eq_str}"
            if eq_bind:
                _add_cand(eq_bind)
                # Also try alternate equal boundary values (0, 1, 5, 10) for multi-var equality
                if isinstance(sub_left, ast.Name) and isinstance(sub_right, ast.Name):
                    for bv in (0, 1, 5, 10, 100):
                        _add_cand({sub_left.id: bv, sub_right.id: bv})
        elif {op0, mop0} == {ast.Eq, ast.NotEq}:
            eq_bind, eq_str = _solve_equality_binding(sub_left, sub_right, ptypes)
            infection_condition = f"Equality flip: {eq_str} (or negated)"
            if eq_bind:
                _add_cand(eq_bind)
            _add_cand(_solve_bool_clause(orig_node, False, ptypes))
        elif {op0, mop0} in ({ast.Lt, ast.Gt}, {ast.LtE, ast.GtE}):
            infection_condition = f"Strict inequality: {ast.unparse(sub_left)} != {ast.unparse(sub_right)}"
            _add_cand(_solve_bool_clause(orig_node, True, ptypes))
            _add_cand(_solve_bool_clause(orig_node, False, ptypes))
        elif {op0, mop0} == {ast.In, ast.NotIn}:
            infection_condition = f"Membership flip: {ast.unparse(sub_left)} in {ast.unparse(sub_right)}"
            if isinstance(sub_left, ast.Name) and isinstance(sub_right, ast.Name):
                _add_cand({sub_left.id: 1, sub_right.id: [1, 2, 3]})
                _add_cand({sub_left.id: 99, sub_right.id: [1, 2, 3]})
        elif {op0, mop0} == {ast.Is, ast.IsNot}:
            infection_condition = f"Identity flip: {ast.unparse(sub_left)} is None"
            if isinstance(sub_left, ast.Name):
                _add_cand({sub_left.id: None})
                _add_cand({sub_left.id: 1})

    # 2. AOR: Arithmetic Operator Divergence Solver
    elif family == "AOR" and isinstance(orig_node, (ast.BinOp, ast.AugAssign)):
        left_e = _substitute_defs(orig_node.left if isinstance(orig_node, ast.BinOp) else orig_node.target, defs)
        right_e = _substitute_defs(orig_node.right if isinstance(orig_node, ast.BinOp) else orig_node.value, defs)
        op_t = type(orig_node.op)
        mop_t = type(mut_node.op) if isinstance(mut_node, (ast.BinOp, ast.AugAssign)) else None
        lname = left_e.id if isinstance(left_e, ast.Name) else None
        rname = right_e.id if isinstance(right_e, ast.Name) else None

        if {op_t, mop_t} == {ast.Mult, ast.Add}:
            # Prompt highlight: a=0 (with b=1) cleanly kills `* <-> +` (`0 * 1 = 0 != 1 = 0 + 1`)!
            infection_condition = f"({ast.unparse(left_e)}) * ({ast.unparse(right_e)}) != ({ast.unparse(left_e)}) + ({ast.unparse(right_e)}) (e.g. lhs=0, rhs=1)"
            if lname and rname and lname != rname:
                _add_cand({lname: 0, rname: 1})
                _add_cand({lname: 1, rname: 2})
                _add_cand({lname: 3, rname: 4})
            elif lname:
                _add_cand({lname: 0})
                _add_cand({lname: 3})
            elif rname:
                _add_cand({rname: 0})
                _add_cand({rname: 3})
        elif {op_t, mop_t} == {ast.Add, ast.Sub}:
            infection_condition = f"Non-zero RHS: {ast.unparse(right_e)} != 0"
            if lname and rname and lname != rname:
                _add_cand({lname: 3, rname: 2})
                _add_cand({lname: 10, rname: 5})
            elif rname:
                _add_cand({rname: 2})
            elif lname:
                _add_cand({lname: 3})
        elif {op_t, mop_t} == {ast.Mult, ast.FloorDiv}:
            infection_condition = f"{ast.unparse(left_e)} * {ast.unparse(right_e)} != {ast.unparse(left_e)} // {ast.unparse(right_e)} (avoid rhs=0,1)"
            if lname and rname and lname != rname:
                _add_cand({lname: 4, rname: 2})
                _add_cand({lname: 6, rname: 3})
            elif lname:
                _add_cand({lname: 4})
            elif rname:
                _add_cand({rname: 2})
        elif {op_t, mop_t} == {ast.Div, ast.FloorDiv}:
            infection_condition = f"Non-divisible operands: ({ast.unparse(left_e)} % {ast.unparse(right_e)}) != 0"
            if lname and rname and lname != rname:
                _add_cand({lname: 5, rname: 2})
                _add_cand({lname: 7, rname: 4})
            elif lname:
                _add_cand({lname: 5})
            elif rname:
                _add_cand({rname: 2})
        else:
            infection_condition = f"Distinct non-degenerate arithmetic operands for {op_label}"
            if lname and rname and lname != rname:
                _add_cand({lname: 5, rname: 3})
                _add_cand({lname: 2, rname: 3})

    # 3. LCR: MC/DC Divergence Solver (`A and B` <-> `A or B` requires `bool(A) != bool(B)`)
    elif family == "LCR" and isinstance(orig_node, ast.BoolOp) and len(orig_node.values) >= 2:
        c0 = _substitute_defs(orig_node.values[0], defs)
        c1 = _substitute_defs(orig_node.values[1], defs)
        infection_condition = (
            f"MC/DC asymmetric truth: bool({ast.unparse(c0)}) != bool({ast.unparse(c1)})"
        )
        # (True, False)
        b_tf = _solve_bool_clause(c0, True, ptypes)
        b_tf.update(_solve_bool_clause(c1, False, ptypes))
        if b_tf:
            _add_cand(b_tf)
        # (False, True)
        b_ft = _solve_bool_clause(c0, False, ptypes)
        b_ft.update(_solve_bool_clause(c1, True, ptypes))
        if b_ft:
            _add_cand(b_ft)

    # 4. CBR: Branch Negation Solver
    elif family == "CBR" and isinstance(orig_node, ast.expr):
        sub_c = _substitute_defs(orig_node, defs)
        infection_condition = f"Branch flip on `{ast.unparse(sub_c)}`: exercise true & false branch"
        _add_cand(_solve_bool_clause(sub_c, True, ptypes))
        _add_cand(_solve_bool_clause(sub_c, False, ptypes))

    # 5. SBR: Slice / Range / Index Off-By-One Solver
    elif family == "SBR":
        infection_condition = f"Distinct multi-element sequence / positive range bound exposing off-by-one ({op_label})"
        seq_override: dict[str, Any] = {}
        for p, pt in ptypes.items():
            if pt == "list":
                seq_override[p] = [10, 20, 30, 40, 50]
            elif pt == "tuple":
                seq_override[p] = (10, 20, 30, 40, 50)
            elif pt == "str":
                seq_override[p] = "abcdef"
            elif pt == "int":
                seq_override[p] = 4
        _add_cand(seq_override)
        # Also try smaller positive index/size overrides
        alt_override = dict(seq_override)
        for p, pt in ptypes.items():
            if pt == "int":
                alt_override[p] = 2
        _add_cand(alt_override)

    # 6. BCR / RVR: Reachability + non-degenerate output witness
    else:
        infection_condition = f"Reach line {lineno} with non-degenerate return/state for {op_label}"
        _add_cand({})

    # Deterministic constraint-guided fallback pool (constants from function +/- 1, boundary pairs)
    func_consts: list[int] = []
    for sub in ast.walk(func_node):
        if isinstance(sub, ast.Constant) and not isinstance(sub.value, bool) and isinstance(sub.value, int):
            if abs(sub.value) <= 10_000 and sub.value not in func_consts:
                func_consts.append(sub.value)

    probe_ints: list[int] = []
    for c in func_consts[:6]:
        for delta in (0, -1, 1):
            if (c + delta) not in probe_ints:
                probe_ints.append(c + delta)
    for base_v in (0, 1, 2, -1, 5, 10):
        if base_v not in probe_ints:
            probe_ints.append(base_v)

    _add_cand({})
    if len(param_names) == 1:
        p0 = param_names[0]
        pt0 = ptypes[p0]
        if pt0 == "int":
            for v in probe_ints:
                _add_cand({p0: v})
        elif pt0 == "bool":
            _add_cand({p0: True})
            _add_cand({p0: False})
        elif pt0 == "list":
            for lst in ([10, 20, 30, 40], [1, 2], [5], [], [-1, 0, 1]):
                _add_cand({p0: lst})
        elif pt0 == "str":
            for sv in ("abcde", "ab", "x", ""):
                _add_cand({p0: sv})
    elif len(param_names) >= 2:
        # Probe single-param variations + equal-pair probes + bool combinations
        p0, p1 = param_names[0], param_names[1]
        if ptypes[p0] == "bool" and ptypes[p1] == "bool":
            for b0 in (True, False):
                for b1 in (True, False):
                    _add_cand({p0: b0, p1: b1})
        if ptypes[p0] == "int" and ptypes[p1] == "int":
            for v in probe_ints[:5]:
                _add_cand({p0: v, p1: v})
                _add_cand({p0: v, p1: v + 1})
                _add_cand({p0: v + 1, p1: v})
            _add_cand({p0: 0, p1: 1})
            _add_cand({p0: 1, p1: 0})
            _add_cand({p0: 5, p1: 2})
        for idx_p, p in enumerate(param_names[:4]):
            pt = ptypes[p]
            if pt == "int":
                for v in probe_ints[:6]:
                    _add_cand({p: v})
            elif pt == "bool":
                _add_cand({p: True})
                _add_cand({p: False})
            elif pt == "list":
                _add_cand({p: [10, 20, 30, 40]})
                _add_cand({p: [1, 2]})
                _add_cand({p: []})
            elif pt == "str":
                _add_cand({p: "abcdef"})
                _add_cand({p: ""})

    return infection_condition, candidates[:MAX_SYNTH_CANDIDATES]


def _render_pytest_killing_code(
    mutant_id: str,
    func_name: str,
    inputs: Mapping[str, Any],
    orig_out: _EvalOutcome,
) -> tuple[str, str]:
    """Emit a syntax-verified pytest function & expected assertion string for a verified witness."""
    safe_mid = re.sub(r"[^A-Za-z0-9_]", "_", mutant_id)
    arg_str = ", ".join(f"{k}={v!r}" for k, v in inputs.items())
    call_str = f"{func_name}({arg_str})"

    if orig_out.status == "exception" and orig_out.exc_type in _SAFE_EXCEPTION_NAMES:
        expected_assert = f"with pytest.raises({orig_out.exc_type}): {call_str}"
        code = (
            f"def test_kill_{safe_mid}() -> None:\n"
            f"    with pytest.raises({orig_out.exc_type}):\n"
            f"        {call_str}\n"
        )
    else:
        exp_val = orig_out.value
        if isinstance(exp_val, bool) or exp_val is None:
            expected_assert = f"assert {call_str} is {exp_val!r}"
        elif isinstance(exp_val, float):
            expected_assert = f"assert math.isclose({call_str}, {exp_val!r}, rel_tol=1e-9, abs_tol=1e-12)"
        else:
            expected_assert = f"assert {call_str} == {exp_val!r}"
        code = f"def test_kill_{safe_mid}() -> None:\n    {expected_assert}\n"

    # Strictly verify emitted pytest code is valid Python syntax
    ast.parse(code)
    return expected_assert, code


def _synthesize_single_mutant_spec(
    orig_tree: ast.Module,
    orig_source: str,
    orig_index: _AstIndex,
    orig_evaluator: _SafeAstPureEvaluator,
    mutant_entry: Mapping[str, Any],
) -> dict[str, Any]:
    """Synthesize a verified boundary mutant-killing test specification for one surviving mutant."""
    mid = str(mutant_entry.get("mutant_id", "M0001"))
    mut_source = mutant_entry.get("mutated_source")
    diff_text = str(mutant_entry.get("unified_diff") or mutant_entry.get("mutant_diff") or "")

    if not mut_source:
        if not diff_text.strip():
            raise ValueError(f"Surviving mutant '{mid}' must supply 'mutated_source' or 'unified_diff'")
        mut_source = _apply_unified_diff(orig_source, diff_text)

    mut_tree, norm_mut_source, _ = _parse_python_safe(mut_source, label=f"mutated_source({mid})")
    diff_info = _infer_mutation_from_two_asts(orig_tree, mut_tree, orig_index)

    if diff_info is not None:
        orig_node, mut_node, inferred_fam, inferred_op, inferred_func = diff_info
    else:
        return {
            "mutant_id": mid,
            "family": str(mutant_entry.get("family", "BCR")),
            "operator": str(mutant_entry.get("operator", "unknown")),
            "function": str(mutant_entry.get("function", "<module>")),
            "lineno": int(mutant_entry.get("lineno", 1)),
            "infection_condition": "No AST difference detected (syntactically identical)",
            "path_conditions": [],
            "killing_input_bindings": {},
            "divergence_verified": False,
            "suspected_equivalent": True,
            "expected_assertion": None,
            "synthesized_pytest_code": None,
            "diagnostic": "Original and mutated sources parse to identical ASTs.",
        }

    family = str(mutant_entry.get("family") or inferred_fam).strip().upper()
    op_label = str(mutant_entry.get("operator") or inferred_op)
    func_qual = str(mutant_entry.get("function") or inferred_func)
    short_func = func_qual.split(".")[-1]
    if isinstance(orig_node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef)) and mutant_entry.get("lineno"):
        lineno = int(mutant_entry["lineno"])
    else:
        lineno = int(getattr(orig_node, "lineno", mutant_entry.get("lineno", 1)) or 1)

    # Locate enclosing FunctionDef
    func_node: ast.FunctionDef | None = None
    for stmt in orig_tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == short_func:
            func_node = stmt
            break

    if func_node is None:
        return {
            "mutant_id": mid,
            "family": family,
            "operator": op_label,
            "function": func_qual,
            "lineno": lineno,
            "original_snippet": ast.unparse(orig_node),
            "mutated_snippet": ast.unparse(mut_node),
            "infection_condition": f"orig({ast.unparse(orig_node)}) != mut({ast.unparse(mut_node)})",
            "path_conditions": [],
            "killing_input_bindings": {},
            "divergence_verified": False,
            "suspected_equivalent": False,
            "expected_assertion": None,
            "synthesized_pytest_code": None,
            "diagnostic": f"Top-level function '{short_func}' not found (class method or module-level code requires explicit fixture).",
        }

    path_conds_full = _collect_path_conditions(func_node, lineno)
    path_conds_out = [
        {"expr": pc["expr"], "required_truth": bool(pc["required_truth"])}
        for pc in path_conds_full
    ]
    infection_cond, candidates = _build_killing_candidates_for_mutant(
        func_node, orig_node, mut_node, family, op_label, path_conds_full
    )

    mut_evaluator = _SafeAstPureEvaluator(mut_tree, max_steps=MAX_EVAL_STEPS)
    verified_witness: dict[str, Any] | None = None
    best_orig_out: _EvalOutcome | None = None
    best_mut_out: _EvalOutcome | None = None
    tried_count = 0

    for cand in candidates:
        tried_count += 1
        o_out = orig_evaluator.call_function(short_func, [], cand)
        m_out = mut_evaluator.call_function(short_func, [], cand)
        if _outcomes_strictly_diverge(o_out, m_out):
            verified_witness = cand
            best_orig_out = o_out
            best_mut_out = m_out
            break

    if verified_witness is not None and best_orig_out is not None and best_mut_out is not None:
        exp_assert, pytest_code = _render_pytest_killing_code(mid, short_func, verified_witness, best_orig_out)
        orig_out_desc: Any = (
            {"exception": best_orig_out.exc_type, "message": best_orig_out.exc_message}
            if best_orig_out.status != "ok"
            else _to_json_value(best_orig_out.value)
        )
        mut_out_desc: Any = (
            {"exception": best_mut_out.exc_type or best_mut_out.status, "message": best_mut_out.exc_message}
            if best_mut_out.status != "ok"
            else _to_json_value(best_mut_out.value)
        )
        return {
            "mutant_id": mid,
            "family": family,
            "operator": op_label,
            "function": func_qual,
            "lineno": lineno,
            "original_snippet": ast.unparse(orig_node),
            "mutated_snippet": ast.unparse(mut_node),
            "infection_condition": infection_cond,
            "path_conditions": path_conds_out,
            "killing_input_bindings": _to_json_value(verified_witness),
            "original_output": orig_out_desc,
            "mutated_output": mut_out_desc,
            "divergence_verified": True,
            "suspected_equivalent": False,
            "candidates_evaluated": tried_count,
            "expected_assertion": exp_assert,
            "synthesized_pytest_code": pytest_code,
            "pytest_syntax_valid": True,
        }

    # Unverified fallback (honest reporting — zero fabrication!)
    first_cand = candidates[0] if candidates else {}
    return {
        "mutant_id": mid,
        "family": family,
        "operator": op_label,
        "function": func_qual,
        "lineno": lineno,
        "original_snippet": ast.unparse(orig_node),
        "mutated_snippet": ast.unparse(mut_node),
        "infection_condition": infection_cond,
        "path_conditions": path_conds_out,
        "killing_input_bindings": _to_json_value(first_cand),
        "original_output": None,
        "mutated_output": None,
        "divergence_verified": False,
        "suspected_equivalent": True,
        "candidates_evaluated": tried_count,
        "expected_assertion": None,
        "synthesized_pytest_code": None,
        "pytest_syntax_valid": False,
        "diagnostic": (
            f"Evaluated {tried_count} boundary/dataflow candidates without observing output divergence; "
            "mutant may be semantically equivalent or guarded by an unsatisfiable path constraint."
        ),
    }


def solve_synthesize_killing_test_spec(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 3: Synthesize boundary-input mutant-killing test specs for surviving mutant diffs."""
    raw_target = params.get("target_source") if "target_source" in params else params.get("source")
    filename = _sanitize_filename(params.get("filename"), default="target.py")
    families = _parse_families(params.get("families"))
    max_mutants = _as_strict_int(
        params.get("max_mutants", DEFAULT_MAX_MUTANTS),
        "max_mutants",
        min_val=1,
        max_val=HARD_MAX_MUTANTS,
    )
    max_specs = _as_strict_int(
        params.get("max_specs", 32),
        "max_specs",
        min_val=1,
        max_val=HARD_MAX_MUTANTS,
    )

    orig_tree, normalized_target, _ = _parse_python_safe(
        raw_target, label="target_source", filename=filename
    )
    orig_index = _build_ast_index(orig_tree)
    orig_evaluator = _SafeAstPureEvaluator(orig_tree, max_steps=MAX_EVAL_STEPS)

    # Resolve list of surviving mutants from one of 4 flexible input forms
    surviving_inputs: list[dict[str, Any]] = []
    if params.get("surviving_mutants") is not None:
        raw_sm = params["surviving_mutants"]
        if not isinstance(raw_sm, list) or not raw_sm:
            raise ValueError("'surviving_mutants' must be a non-empty list of mutant objects")
        if len(raw_sm) > HARD_MAX_MUTANTS:
            raise ValueError(f"'surviving_mutants' exceeds maximum allowed ({HARD_MAX_MUTANTS})")
        for idx, item in enumerate(raw_sm):
            if not isinstance(item, dict):
                raise ValueError(f"surviving_mutants[{idx}] must be an object")
            surviving_inputs.append(item)
    elif params.get("mutant_diff") is not None or params.get("unified_diff") is not None:
        raw_diff = params.get("mutant_diff") if params.get("mutant_diff") is not None else params.get("unified_diff")
        diff_str = _as_strict_str(raw_diff, "mutant_diff", allow_empty=False, max_bytes=MAX_SOURCE_BYTES)
        surviving_inputs.append({
            "mutant_id": str(params.get("mutant_id", "M0001_DIFF")),
            "unified_diff": diff_str,
        })
    elif params.get("mutated_source") is not None:
        mut_str = _as_strict_str(params["mutated_source"], "mutated_source", allow_empty=False, max_bytes=MAX_SOURCE_BYTES)
        surviving_inputs.append({
            "mutant_id": str(params.get("mutant_id", "M0001_MUT")),
            "mutated_source": mut_str,
        })
    elif params.get("test_source") is not None:
        # Automatically discover surviving mutants via Mode 2!
        cov = solve_score_mutation_coverage({
            "target_source": normalized_target,
            "test_source": params["test_source"],
            "filename": filename,
            "families": list(families),
            "max_mutants": max_mutants,
        })
        # Map back mutated_source by diff application
        for rep in cov["ranked_surviving_mutants"]:
            surviving_inputs.append(rep)
    else:
        gen = solve_generate_ast_mutants({
            "source": normalized_target,
            "filename": filename,
            "families": list(families),
            "max_mutants": min(max_mutants, max_specs),
            "filter_equivalent": True,
            "include_equivalent": False,
            "include_mutated_source": True,
        })
        surviving_inputs = list(gen["mutants"])

    specs_out: list[dict[str, Any]] = []
    verified_count = 0
    suspected_equiv_count = 0

    for m_entry in surviving_inputs[:max_specs]:
        spec = _synthesize_single_mutant_spec(
            orig_tree, normalized_target, orig_index, orig_evaluator, m_entry
        )
        specs_out.append(spec)
        if spec["divergence_verified"]:
            verified_count += 1
        elif spec.get("suspected_equivalent"):
            suspected_equiv_count += 1

    # Assemble combined ready-to-run pytest module snippet for all verified specs
    combined_snippets = [s["synthesized_pytest_code"] for s in specs_out if s.get("synthesized_pytest_code")]
    combined_pytest_suite = "\n".join(combined_snippets) if combined_snippets else ""

    return _attach_receipt({
        "ok": True,
        "mode": "synthesize_killing_test_spec",
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "filename": filename,
        "surviving_mutants_analyzed": len(specs_out),
        "verified_killing_specs_count": verified_count,
        "suspected_equivalent_count": suspected_equiv_count,
        "verification_rate": round(verified_count / len(specs_out), 6) if specs_out else 1.0,
        "killing_test_specs": specs_out,
        "combined_pytest_suite": combined_pytest_suite,
    })


# ---------------------------------------------------------------------------
# Mode 4: SWE-smith Self-Play Bug-Repair Task Forge
# ---------------------------------------------------------------------------
_FAMILY_SYMPTOM_CATEGORY: dict[str, tuple[str, str]] = {
    "ROR": ("boundary_off_by_one", "Boundary comparison defect"),
    "AOR": ("arithmetic_logic_defect", "Incorrect arithmetic computation"),
    "LCR": ("logical_condition_defect", "Compound boolean predicate mis-evaluation"),
    "BCR": ("constant_or_flag_defect", "Incorrect boolean/constant behavior"),
    "CBR": ("branch_inversion_defect", "Inverted conditional branch execution"),
    "SBR": ("slice_or_index_off_by_one", "Sequence slice or iteration off-by-one defect"),
    "RVR": ("return_value_corruption", "Corrupted or missing return value"),
}


def _forge_non_leaky_symptom_spec(
    task_id: str,
    filename: str,
    family: str,
    func_name: str,
    witness_spec: Mapping[str, Any],
    mutation_count: int,
) -> dict[str, Any]:
    """Generate a realistic GitHub-issue-style bug report WITHOUT leaking the gold fix diff."""
    cat_code, cat_title = _FAMILY_SYMPTOM_CATEGORY.get(family, ("behavioral_regression", "Behavioral defect"))
    short_fn = func_name.split(".")[-1]
    verified = bool(witness_spec.get("divergence_verified"))
    inputs = witness_spec.get("killing_input_bindings", {})
    orig_out = witness_spec.get("original_output")
    mut_out = witness_spec.get("mutated_output")

    title = f"{cat_title} in `{short_fn}` ({filename})"
    if verified:
        issue_desc = (
            f"Calling `{short_fn}` in `{filename}` with inputs `{inputs}` produces an incorrect result.\n"
            f"- Expected behavior: `{orig_out!r}`\n"
            f"- Observed buggy behavior: `{mut_out!r}`\n"
            f"- Failure category: `{cat_code}` ({mutation_count} injected defect site(s)).\n"
            "Repair the implementation so the failing regression specification passes without breaking "
            "existing invariants."
        )
    else:
        issue_desc = (
            f"A `{cat_code}` defect has been injected into `{short_fn}` in `{filename}` "
            f"({mutation_count} defect site(s)). Investigate edge conditions matching "
            f"`{witness_spec.get('infection_condition', 'edge behavior')}` and restore correct semantics."
        )

    return {
        "task_id": task_id,
        "title": title,
        "failure_category": cat_code,
        "affected_file": filename,
        "affected_function": func_name,
        "issue_description": issue_desc,
        "reproduction_witness": {
            "function": short_fn,
            "inputs": inputs,
            "expected_output": orig_out,
            "observed_buggy_output": mut_out,
            "divergence_verified": verified,
        },
        "fail_to_pass_test_spec": witness_spec.get("synthesized_pytest_code"),
        "expected_assertion": witness_spec.get("expected_assertion"),
    }


def _compute_difficulty(family: str, mutation_count: int, path_depth: int, risk_score: float) -> tuple[str, float]:
    score = 0.30 + 0.18 * (mutation_count - 1) + 0.10 * min(path_depth, 3) + 0.25 * risk_score
    if family in ("ROR", "LCR", "SBR"):
        score += 0.10
    score = round(min(1.0, max(0.1, score)), 4)
    if score >= 0.72:
        tier = "hard"
    elif score >= 0.52:
        tier = "medium"
    else:
        tier = "easy"
    return tier, score


def _collect_pass_to_pass_invariants(
    orig_evaluator: _SafeAstPureEvaluator,
    buggy_tree: ast.Module,
    orig_tree: ast.Module,
    func_name: str,
    failing_inputs: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Find up to 3 concrete non-diverging regression inputs that pass on both original & buggy code (PASS_TO_PASS)."""
    short_fn = func_name.split(".")[-1]
    func_node = next(
        (s for s in orig_tree.body if isinstance(s, ast.FunctionDef) and s.name == short_fn),
        None,
    )
    if func_node is None:
        return []
    ptypes = _infer_param_types(func_node)
    param_names = list(ptypes.keys())
    buggy_eval = _SafeAstPureEvaluator(buggy_tree, max_steps=MAX_EVAL_STEPS)

    invariants: list[dict[str, Any]] = []
    seen_reprs: set[str] = {repr(dict(failing_inputs))}
    for seed_i in range(6):
        cand = {p: _default_value_for_type(ptypes[p], seed_i + idx) for idx, p in enumerate(param_names)}
        c_key = repr(cand)
        if c_key in seen_reprs:
            continue
        seen_reprs.add(c_key)
        o_out = orig_evaluator.call_function(short_fn, [], cand)
        b_out = buggy_eval.call_function(short_fn, [], cand)
        if o_out.status == "ok" and b_out.status == "ok" and not _outcomes_strictly_diverge(o_out, b_out):
            invariants.append({
                "function": short_fn,
                "inputs": _to_json_value(cand),
                "expected_output": _to_json_value(o_out.value),
            })
            if len(invariants) >= 3:
                break
    return invariants


def solve_swesmith_bug_task_forge(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 4: Forge deterministic SWE-smith self-play bug-repair tasks with held-out gold patch SHA-256."""
    raw_source = params.get("source") if "source" in params else params.get("target_source")
    filename = _sanitize_filename(params.get("filename"), default="target.py")
    repo_name = _as_strict_str(params.get("repo_name", "deepseek_lab_repo"), "repo_name", max_bytes=128).strip()
    if not re.match(r"^[A-Za-z0-9_.-]{1,96}$", repo_name):
        raise ValueError(f"Invalid repo_name '{repo_name}': allowed chars [A-Za-z0-9_.-]")
    families = _parse_families(params.get("families"))
    target_functions = _parse_optional_str_list(params.get("target_functions"), "target_functions")
    max_tasks = _as_strict_int(
        params.get("max_tasks", DEFAULT_MAX_TASKS),
        "max_tasks",
        min_val=1,
        max_val=HARD_MAX_TASKS,
    )
    mutations_per_task = _as_strict_int(
        params.get("mutations_per_task", 1),
        "mutations_per_task",
        min_val=1,
        max_val=MAX_MUTATIONS_PER_TASK,
    )
    require_verified_witness = _as_strict_bool(
        params.get("require_verified_witness", True), "require_verified_witness"
    )
    include_gold_patch = _as_strict_bool(
        params.get("include_gold_patch", False), "include_gold_patch"
    )
    seed = _as_strict_int(params.get("seed", 20261219), "seed", min_val=0, max_val=2_147_483_647)
    shuffle = _as_strict_bool(params.get("shuffle", False), "shuffle")

    orig_tree, normalized_source, _ = _parse_python_safe(raw_source, label="source", filename=filename)
    orig_index = _build_ast_index(orig_tree)
    orig_evaluator = _SafeAstPureEvaluator(orig_tree, max_steps=MAX_EVAL_STEPS)
    orig_sha = _sha256_text(normalized_source)

    gen = solve_generate_ast_mutants({
        "source": normalized_source,
        "filename": filename,
        "families": list(families),
        "target_functions": sorted(target_functions) if target_functions is not None else None,
        "max_mutants": min(HARD_MAX_MUTANTS, max(64, max_tasks * 6)),
        "filter_equivalent": True,
        "include_equivalent": False,
        "include_mutated_source": True,
    })
    pool = list(gen["mutants"])

    # Stratified ordering across mutation families so forged tasks cover diverse bug classes
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for m in pool:
        by_fam[m["family"]].append(m)
    for fam in by_fam:
        by_fam[fam].sort(key=lambda m: (-m["risk_score"], m["lineno"], m["mutant_id"]))

    ordered_pool: list[dict[str, Any]] = []
    fam_keys = [f for f in families if by_fam.get(f)]
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(fam_keys)
        for fk in fam_keys:
            rng.shuffle(by_fam[fk])
    while any(by_fam[fk] for fk in fam_keys):
        for fk in fam_keys:
            if by_fam[fk]:
                ordered_pool.append(by_fam[fk].pop(0))

    forged_tasks: list[dict[str, Any]] = []
    skipped_unverified = 0
    seen_buggy_hashes: set[str] = set()
    used_indices: set[int] = set()

    for idx_m, primary in enumerate(ordered_pool):
        if len(forged_tasks) >= max_tasks:
            break
        if idx_m in used_indices:
            continue

        # Build single-hunk or compound multi-hunk buggy source
        buggy_source = primary["mutated_source"]
        injected_mutants = [primary]
        used_indices.add(idx_m)

        if mutations_per_task > 1:
            used_lines = set(range(primary["lineno"], primary.get("end_lineno", primary["lineno"]) + 1))
            # Prefer composing non-overlapping mutations within the same function first
            candidate_extras = sorted(
                enumerate(ordered_pool),
                key=lambda pair: (pair[1]["function"] != primary["function"], pair[0]),
            )
            for idx_extra, extra in candidate_extras:
                if len(injected_mutants) >= mutations_per_task:
                    break
                if idx_extra in used_indices:
                    continue
                extra_lines = set(range(extra["lineno"], extra.get("end_lineno", extra["lineno"]) + 1))
                if extra_lines & used_lines:
                    continue
                # Compose non-overlapping 0-context hunk cleanly onto current buggy_source
                try:
                    zero_ctx_diff = _make_unified_diff(
                        normalized_source,
                        extra["mutated_source"],
                        filename=filename,
                        context_lines=0,
                    )
                    composed = _apply_unified_diff(buggy_source, zero_ctx_diff)
                    ast.parse(composed)
                except (ValueError, SyntaxError):
                    continue
                buggy_source = composed
                used_lines.update(extra_lines)
                injected_mutants.append(extra)
                used_indices.add(idx_extra)

        buggy_sha = _sha256_text(buggy_source)
        if buggy_sha in seen_buggy_hashes or buggy_sha == orig_sha:
            continue

        # Synthesize & verify FAIL_TO_PASS witness against the forged buggy_source
        witness_spec = _synthesize_single_mutant_spec(
            orig_tree,
            normalized_source,
            orig_index,
            orig_evaluator,
            {
                "mutant_id": primary["mutant_id"],
                "family": primary["family"],
                "operator": primary["operator"],
                "function": primary["function"],
                "lineno": primary["lineno"],
                "mutated_source": buggy_source,
            },
        )
        if require_verified_witness and not witness_spec["divergence_verified"]:
            skipped_unverified += 1
            continue

        seen_buggy_hashes.add(buggy_sha)

        # Exact unified diffs:
        #   bug_injection_diff: original -> buggy
        #   gold_patch_diff:    buggy -> original (the held-out SWE-smith repair patch!)
        bug_injection_diff = _make_unified_diff(normalized_source, buggy_source, filename=filename)
        gold_patch_diff = _make_unified_diff(buggy_source, normalized_source, filename=filename)
        gold_patch_sha256 = _sha256_text(gold_patch_diff)

        # Sanity-verify reverse gold patch reconstructs exact original source!
        reconstructed = _apply_unified_diff(buggy_source, gold_patch_diff)
        patch_roundtrip_verified = (_sha256_text(reconstructed) == orig_sha)

        task_fingerprint = _sha256_text(f"{repo_name}:{filename}:{primary['mutant_id']}:{buggy_sha}")[:12]
        task_id = f"swesmith_{repo_name}_{primary['family'].lower()}_{task_fingerprint}"

        buggy_tree, _, _ = _parse_python_safe(buggy_source, label="buggy_source")
        pass_to_pass = _collect_pass_to_pass_invariants(
            orig_evaluator,
            buggy_tree,
            orig_tree,
            primary["function"],
            witness_spec.get("killing_input_bindings", {}),
        )

        symptom = _forge_non_leaky_symptom_spec(
            task_id,
            filename,
            primary["family"],
            primary["function"],
            witness_spec,
            len(injected_mutants),
        )
        diff_tier, diff_score = _compute_difficulty(
            primary["family"],
            len(injected_mutants),
            len(witness_spec.get("path_conditions", [])),
            float(primary["risk_score"]),
        )

        task_obj: dict[str, Any] = {
            "task_id": task_id,
            "repo_name": repo_name,
            "filename": filename,
            "primary_family": primary["family"],
            "injected_families": [m["family"] for m in injected_mutants],
            "injected_operators": [m["operator"] for m in injected_mutants],
            "injected_lines": [m["lineno"] for m in injected_mutants],
            "mutation_count": len(injected_mutants),
            "difficulty_tier": diff_tier,
            "difficulty_score": diff_score,
            "buggy_source": buggy_source,
            "buggy_source_sha256": buggy_sha,
            "unified_diff": bug_injection_diff,
            "bug_symptom_spec": symptom,
            "pass_to_pass_invariants": pass_to_pass,
            "held_out_gold_patch_sha256": gold_patch_sha256,
            "held_out_verification": {
                "gold_patch_sha256": gold_patch_sha256,
                "original_source_sha256": orig_sha,
                "buggy_source_sha256": buggy_sha,
                "patch_roundtrip_verified": patch_roundtrip_verified,
                "gold_patch_redacted": not include_gold_patch,
                "fail_to_pass_verified": bool(witness_spec["divergence_verified"]),
                "pass_to_pass_count": len(pass_to_pass),
            },
            "self_play_ready": bool(patch_roundtrip_verified and witness_spec["divergence_verified"]),
        }
        if include_gold_patch:
            task_obj["gold_patch_diff"] = gold_patch_diff
        forged_tasks.append(task_obj)

    by_family_forged = Counter(t["primary_family"] for t in forged_tasks)
    by_tier = Counter(t["difficulty_tier"] for t in forged_tasks)

    return _attach_receipt({
        "ok": True,
        "mode": "swesmith_bug_task_forge",
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "repo_name": repo_name,
        "filename": filename,
        "original_source_sha256": orig_sha,
        "seed": seed,
        "mutations_per_task": mutations_per_task,
        "require_verified_witness": require_verified_witness,
        "forged_task_count": len(forged_tasks),
        "self_play_ready_count": sum(1 for t in forged_tasks if t["self_play_ready"]),
        "skipped_unverified_count": skipped_unverified,
        "equivalent_mutants_excluded": gen["equivalent_filtered_count"],
        "by_family": dict(sorted(by_family_forged.items())),
        "by_difficulty_tier": dict(sorted(by_tier.items())),
        "tasks": forged_tasks,
    })


# ---------------------------------------------------------------------------
# Fail-Closed Unified Dispatchers & CLI
# ---------------------------------------------------------------------------
_MODE_ALIASES: dict[str, str] = {
    "generate_ast_mutants": "generate_ast_mutants",
    "generate_mutants": "generate_ast_mutants",
    "mutgen": "generate_ast_mutants",
    "score_mutation_coverage": "score_mutation_coverage",
    "mutation_score": "score_mutation_coverage",
    "score_coverage": "score_mutation_coverage",
    "synthesize_killing_test_spec": "synthesize_killing_test_spec",
    "synthesize_tests": "synthesize_killing_test_spec",
    "killing_test_spec": "synthesize_killing_test_spec",
    "swesmith_bug_task_forge": "swesmith_bug_task_forge",
    "swesmith_forge": "swesmith_bug_task_forge",
    "forge_bug_tasks": "swesmith_bug_task_forge",
}


def tool_mutgen_swesmith_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed (mode, params) dispatcher guaranteeing finite JSON-safe outputs."""
    try:
        if not isinstance(mode, str) or not mode.strip():
            return {"ok": False, "error": "mode must be a non-empty string"}
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}

        _validate_input_tree(params)

        canonical_mode = _MODE_ALIASES.get(mode.strip().lower())
        if canonical_mode is None:
            return {
                "ok": False,
                "error": (
                    f"Unknown mutgen_swesmith_oracle mode '{mode}'; expected one of: "
                    + ", ".join(SUPPORTED_MODES)
                ),
            }

        if canonical_mode == "generate_ast_mutants":
            res = solve_generate_ast_mutants(params)
        elif canonical_mode == "score_mutation_coverage":
            res = solve_score_mutation_coverage(params)
        elif canonical_mode == "synthesize_killing_test_spec":
            res = solve_synthesize_killing_test_spec(params)
        else:
            res = solve_swesmith_bug_task_forge(params)

        safe = _to_json_safe(res)
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_mutgen_swesmith_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode': ..., 'params': ...}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            if len(args.encode("utf-8", errors="replace")) > MAX_JSON_PAYLOAD_BYTES:
                return {"ok": False, "error": "JSON arguments payload exceeds maximum allowed size"}
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return {"ok": False, "error": "JSON arguments must decode to an object"}
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return {"ok": False, "error": "Arguments must be a dict or JSON string"}

        _validate_input_tree(payload)

        mode = payload.get("mode")
        if not isinstance(mode, str) or not mode.strip():
            return {"ok": False, "error": "Missing or invalid required argument 'mode' (must be non-empty string)"}

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="replace")) > MAX_JSON_PAYLOAD_BYTES:
                    return {"ok": False, "error": "'params' JSON string exceeds maximum allowed size"}
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return {"ok": False, "error": "'params' must be a JSON object"}
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        result = tool_mutgen_swesmith_oracle(mode, params)
        json.dumps(result, allow_nan=False)
        return result
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


run_tool = run_mutgen_swesmith_oracle


def run_demo() -> dict[str, Any]:
    """End-to-end self-contained demo exercising all 4 modes on a realistic pricing & quota module."""
    demo_target = (
        "def is_within_quota(used: int, limit: int) -> bool:\n"
        "    if used < limit:\n"
        "        return True\n"
        "    return False\n\n"
        "def compute_total(price: int, qty: int, apply_vip: bool, is_member: bool) -> int:\n"
        "    subtotal = price * qty\n"
        "    if apply_vip and is_member:\n"
        "        return subtotal - 5\n"
        "    return subtotal + 0\n\n"
        "def trim_window(items: list[int], k: int) -> list[int]:\n"
        "    return items[0:k]\n"
    )
    demo_weak_tests = (
        "def test_quota_interior():\n"
        "    assert is_within_quota(2, 10) is True\n"
        "    assert is_within_quota(20, 10) is False\n\n"
        "def test_compute_smoke():\n"
        "    res = compute_total(10, 3, True, True)\n"
        "    assert res is not None\n"
    )
    m1 = tool_mutgen_swesmith_oracle("generate_ast_mutants", {"source": demo_target, "filename": "quota.py"})
    m2 = tool_mutgen_swesmith_oracle(
        "score_mutation_coverage",
        {"target_source": demo_target, "test_source": demo_weak_tests, "filename": "quota.py"},
    )
    m3 = tool_mutgen_swesmith_oracle(
        "synthesize_killing_test_spec",
        {"target_source": demo_target, "test_source": demo_weak_tests, "filename": "quota.py", "max_specs": 8},
    )
    m4 = tool_mutgen_swesmith_oracle(
        "swesmith_bug_task_forge",
        {"source": demo_target, "filename": "quota.py", "repo_name": "demo_quota", "max_tasks": 5},
    )
    return _attach_receipt({
        "ok": all(x.get("ok") for x in (m1, m2, m3, m4)),
        "command": "demo",
        "tool_number": TOOL_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "generate_summary": {
            "mutant_count": m1.get("mutant_count"),
            "equivalent_filtered_count": m1.get("equivalent_filtered_count"),
            "by_family": m1.get("by_family"),
        },
        "coverage_summary": {
            "mutation_score": m2.get("mutation_score"),
            "mutation_score_exact": m2.get("mutation_score_exact"),
            "weak_assertion_count": m2.get("weak_assertion_count"),
            "coverage_illusion_gap_pct": m2.get("coverage_illusion_gap_pct"),
        },
        "synthesis_summary": {
            "surviving_mutants_analyzed": m3.get("surviving_mutants_analyzed"),
            "verified_killing_specs_count": m3.get("verified_killing_specs_count"),
        },
        "forge_summary": {
            "forged_task_count": m4.get("forged_task_count"),
            "self_play_ready_count": m4.get("self_play_ready_count"),
            "by_family": m4.get("by_family"),
        },
    })


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description="Wave 18 Tool #65: MutGen + Meta ACH + SWE-smith AST Mutation & Bug-Synthesis Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("schema", help="Print OpenAI function-calling tool schema as JSON")
    sub.add_parser("demo", help="Run self-contained 4-mode end-to-end demo")
    p_run = sub.add_parser("run", help="Execute a mode with JSON params")
    p_run.add_argument("--mode", required=True, choices=list(SUPPORTED_MODES))
    p_run.add_argument("--params-json", required=True, help="JSON object of mode parameters")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)
    if ns.command == "schema":
        print(json.dumps(OPENAI_MUTGEN_SWESMITH_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0
    if ns.command == "demo":
        res = run_demo()
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1
    if ns.command == "run":
        res = run_mutgen_swesmith_oracle({"mode": ns.mode, "params": ns.params_json})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1
    return 2


__all__ = [
    "TOOL_NUMBER",
    "TOOL_NAME",
    "MODULE_NAME",
    "MODULE_VERSION",
    "SCHEMA_VERSION",
    "PAPER_REFERENCES",
    "SUPPORTED_MODES",
    "MUTATION_FAMILIES",
    "VALID_MUTATION_FAMILIES",
    "OPENAI_MUTGEN_SWESMITH_ORACLE_TOOL_SCHEMA",
    "MUTGEN_SWESMITH_ORACLE_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "verify_swesmith_patch_sha256",
    "solve_generate_ast_mutants",
    "solve_score_mutation_coverage",
    "solve_synthesize_killing_test_spec",
    "solve_swesmith_bug_task_forge",
    "tool_mutgen_swesmith_oracle",
    "run_mutgen_swesmith_oracle",
    "run_tool",
    "run_demo",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
