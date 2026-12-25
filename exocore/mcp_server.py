"""ExoCore Universal Zero-Bloat Stdio MCP Server (`exocore mcp`).

100% pure Python stdlib at import time (lazy-imports ExoCore engines, NumPy,
and SQLite modules ONLY inside tool execution) so cold startup and
`initialize` + `tools/list` complete in milliseconds without polluting agent
context windows.

Protocol & Transport:
- JSON-RPC 2.0 over stdio supporting BOTH newline-delimited JSON-RPC
  (MCP 2024-11-05 / 2025-03-26 / 2025-06-18) AND LSP `Content-Length` framing.
- Compatible with Antigravity, Claude Code, Codex CLI, Cursor, and Windsurf.
- Exposes strictly 7 ultra-compact, low-token tools (< 6,000 bytes total JSON
  schema) covering:
    1. `exocore_codegraph_explore`
    2. `exocore_compress_test_output`
    3. `exocore_vault_query`
    4. `exocore_route`
    5. `exocore_dispatch`
    6. `exocore_decide`
    7. `exocore_exonodes`
- Strict finite RFC-8259 JSON (`allow_nan=False`), fail-closed path confinement
  when `--workspace-root` is set, strictly read-only (`mode=ro`) Knowledge Vault
  queries, and stdout isolation (zero non-protocol output on stdout).
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import io
import json
import math
import numbers
import os
import re
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Mapping, Sequence

from exocore import EXOCORE_VERSION

MCP_SERVER_NAME = "exocore"
DEFAULT_PROTOCOL_VERSION = "2025-03-26"
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)
_PROTOCOL_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

MAX_MCP_MESSAGE_BYTES = 16 * 1024 * 1024
MAX_INPUT_DEPTH = 32
MAX_INPUT_NODES = 20_000
TOOL_SCHEMA_MAX_BYTES = 6000
MAX_VAULT_CACHE_ENTRIES = 8

_VAULT_MUTATING_ACTIONS: frozenset[str] = frozenset({"ingest_builtin", "ingest_pack"})
_EXACT_PATH_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "path",
        "file_path",
        "repo_root",
        "repo_dir",
        "repo",
        "root",
        "root_dir",
        "db_path",
        "out_path",
        "pack_path",
        "dir_path",
        "work_dir",
        "workspace",
        "target_path",
        "source_path",
        "input_path",
        "output_path",
        "repo_paths",
        "vault_db",
    }
)
_PATH_PARAM_SUFFIXES: tuple[str, ...] = ("_path", "_dir", "_root", "_file", "_paths", "_dirs")
_EXOCORE_PKG_ROOT = Path(__file__).resolve().parent.parent


def _is_path_param_key(key: str) -> bool:
    kl = key.strip().lower()
    return kl in _EXACT_PATH_PARAM_KEYS or kl.endswith(_PATH_PARAM_SUFFIXES)

_FORBIDDEN_OS_SYSTEM_ROOTS: tuple[str, ...] = (
    "/etc",
    "/private/etc",
    "/System",
    "/usr",
    "/bin",
    "/sbin",
    "/Library",
    "/dev",
    "/proc",
    "/sys",
    "/boot",
    "/root",
)
_ALLOWED_VAR_TMP_PREFIXES: tuple[str, ...] = (
    "/var/folders",
    "/private/var/folders",
    "/var/tmp",
    "/private/var/tmp",
)

MCP_TOOL_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "exocore_codegraph_explore",
        "description": (
            "Zero-Docker local CodeGraph: explore multi-file symbols/callers/callees/slices "
            "with SHA-256 hot-sync (40-65% fewer tokens), index, sync, census, or blinded topology."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_root": {"type": "string", "description": "Repo directory (defaults to --workspace-root)."},
                "query": {"type": "string", "description": "Symbol, concept, or question (for mode='explore')."},
                "mode": {
                    "type": "string",
                    "enum": ["explore", "index", "sync", "census", "blinded_topology"],
                    "default": "explore",
                },
                "max_tokens": {"type": "integer", "default": 3000, "minimum": 100, "maximum": 50000},
                "depth": {"type": "integer", "default": 2, "minimum": 0, "maximum": 6},
                "auto_hot_sync": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "exocore_compress_test_output",
        "description": (
            "Deduplicate and compress pytest/unittest/compiler logs by exception signature "
            "and root frame while preserving 100% of distinct root causes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "raw_output": {"type": "string", "description": "Raw test or compiler log output."},
                "max_groups": {"type": "integer", "default": 50, "minimum": 1, "maximum": 500},
                "max_chars": {"type": "integer", "default": 8000, "minimum": 200, "maximum": 200000},
            },
            "required": ["raw_output"],
        },
    },
    {
        "name": "exocore_vault_query",
        "description": (
            "Sub-6ms strictly read-only (mode=ro) offline 1,539-entry STEM Knowledge Vault "
            "hybrid BM25+vector+RRF query with optional Epistemic-ARV claim verification."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "STEM or factual reference query."},
                "top_k": {"type": "integer", "default": 5, "minimum": 1, "maximum": 20},
                "verify_claim": {"type": "string", "description": "Optional claim/draft to verify via ARV gate."},
                "vault_db": {"type": "string", "description": "Optional SQLite vault path (opened mode=ro)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "exocore_route",
        "description": (
            "0.01ms Sound-DNF router across all 265 deterministic ExoCore engines (0% casual drift). "
            "Returns ranked engine_ids, default actions, and casual_fast_path flag."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Task or technical prompt to route."},
                "top_k": {"type": "integer", "default": 5, "minimum": 1, "maximum": 20},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "exocore_dispatch",
        "description": (
            "Execute any of the 265 deterministic ExoCore STEM, math, proof, SWE, systems, "
            "security, finance, or superstack engines returning finite RFC-8259 JSON."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "engine": {"type": "string", "description": "Registered engine_id (discover via exocore_route)."},
                "action": {"type": "string", "description": "Engine action/mode (defaults to default_action)."},
                "params": {"type": "object", "description": "JSON parameter object for the action."},
            },
            "required": ["engine"],
        },
    },
    {
        "name": "exocore_decide",
        "description": (
            "Sub-5ms, 0-autoregressive-token JEV System-1 typed decision classifier, "
            "conformal abstain gate, and strict JSON schema contract verifier."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text or payload to classify/decide."},
                "labels": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional candidate labels.",
                },
                "schema": {"type": "object", "description": "Optional JSON schema contract to verify."},
            },
            "required": ["text"],
        },
    },
    {
        "name": "exocore_exonodes",
        "description": (
            "Evaluate the <0.1ms 704-ExoNode / 86-Cognitive-Bank Clifford Cl(3,1) + "
            "Stiefel cognitive mesh (0% casual drift, conformal telemetry)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Prompt to evaluate across 704 ExoNodes / 86 Banks."},
                "top_k": {"type": "integer", "default": 8, "minimum": 1, "maximum": 64},
                "casual_chat": {"type": "boolean", "default": False},
            },
            "required": ["text"],
        },
    },
)

MCP_TOOL_NAMES: tuple[str, ...] = tuple(t["name"] for t in MCP_TOOL_DEFINITIONS)


class _MCPToolError(ValueError):
    """Fail-closed structured tool error (never crashes the stdio server loop)."""

    def __init__(self, message: str, *, code: str = "TOOL_ERROR") -> None:
        super().__init__(message)
        self.code = str(code)


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token!r}")


def _decode_strict_json_object(raw: str) -> dict[str, Any]:
    parsed = json.loads(raw, parse_constant=_reject_non_finite_constant)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object, got {type(parsed).__name__}.")
    _validate_input_tree(parsed)
    return parsed


def _validate_input_tree(obj: Any) -> None:
    seen = 0
    stack: list[tuple[Any, int]] = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        seen += 1
        if seen > MAX_INPUT_NODES:
            raise ValueError("Input JSON exceeds maximum node budget.")
        if depth > MAX_INPUT_DEPTH:
            raise ValueError("Input JSON exceeds maximum nesting depth.")
        if isinstance(cur, float) and not math.isfinite(cur):
            raise ValueError(f"Non-finite float rejected: {cur!r}")
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ValueError("JSON object keys must be strings.")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))


def _sanitize_json(obj: Any, *, _depth: int = 0) -> Any:
    """Normalize arbitrary Python or duck-typed NumPy objects to strict finite JSON."""
    if _depth > 64:
        raise ValueError("Maximum JSON serialization nesting depth exceeded.")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float rejected in output: {obj!r}")
        return 0.0 if obj == 0.0 else float(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v, _depth=_depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(x, _depth=_depth + 1) for x in obj]
    if isinstance(obj, set):
        return sorted(_sanitize_json(x, _depth=_depth + 1) for x in obj)
    tolist_fn = getattr(obj, "tolist", None)
    if callable(tolist_fn):
        return _sanitize_json(tolist_fn(), _depth=_depth + 1)
    if isinstance(obj, numbers.Integral):
        return int(obj)
    if isinstance(obj, numbers.Real):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite real value rejected in output: {val!r}")
        return 0.0 if val == 0.0 else val
    raise TypeError(f"Unsupported type for strict JSON: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=sort_keys, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    return json.dumps(clean, indent=indent, sort_keys=sort_keys, allow_nan=False, ensure_ascii=False)


def _is_forbidden_os_system_path(resolved: Path) -> bool:
    s = str(resolved)
    if s == "/":
        return True
    for root in _FORBIDDEN_OS_SYSTEM_ROOTS:
        if s == root or s.startswith(root + "/"):
            return True
    if s in ("/var", "/private/var") or s.startswith("/var/") or s.startswith("/private/var/"):
        for allowed in _ALLOWED_VAR_TMP_PREFIXES:
            if s == allowed or s.startswith(allowed + "/"):
                return False
        return True
    return False


def _strict_str(val: Any, name: str, *, allow_empty: bool = False, max_len: int = 32_768) -> str:
    if not isinstance(val, str):
        raise _MCPToolError(f"Parameter '{name}' must be a string.", code="INVALID_PARAMS")
    if "\x00" in val:
        raise _MCPToolError(f"Parameter '{name}' contains NUL byte.", code="INVALID_PARAMS")
    if len(val) > max_len:
        raise _MCPToolError(f"Parameter '{name}' exceeds max length {max_len}.", code="INVALID_PARAMS")
    if not allow_empty and not val.strip():
        raise _MCPToolError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_PARAMS")
    return val


def _strict_int(val: Any, name: str, *, min_val: int, max_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise _MCPToolError(f"Parameter '{name}' must be an integer.", code="INVALID_PARAMS")
    if val < min_val or val > max_val:
        raise _MCPToolError(
            f"Parameter '{name}'={val} out of range [{min_val}, {max_val}].",
            code="INVALID_PARAMS",
        )
    return val


def _strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise _MCPToolError(f"Parameter '{name}' must be a boolean.", code="INVALID_PARAMS")
    return val


def _jsonrpc_ok(msg_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": _sanitize_json(result)}


def _jsonrpc_error(msg_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": int(code), "message": str(message)}
    if data is not None:
        err["data"] = _sanitize_json(data)
    return {"jsonrpc": "2.0", "id": msg_id, "error": err}


def _negotiate_protocol_version(client_version: Any) -> str:
    if isinstance(client_version, str):
        cand = client_version.strip()
        if cand in SUPPORTED_PROTOCOL_VERSIONS or _PROTOCOL_DATE_RE.match(cand):
            return cand
    return DEFAULT_PROTOCOL_VERSION


def get_mcp_tool_schema_bytes() -> int:
    """Return exact compact UTF-8 byte size of all 7 MCP tool definitions."""
    return len(_strict_dumps(list(MCP_TOOL_DEFINITIONS), sort_keys=False).encode("utf-8"))


class ExoCoreMCPServer:
    """Zero-bloat 7-tool stdio MCP JSON-RPC 2.0 server for ExoCore."""

    def __init__(
        self,
        vault_db: str | Path | None = None,
        workspace_root: str | Path | None = None,
        *,
        plugin_dirs: Sequence[str | Path] | None = None,
        isolate_stdout: bool = True,
        allow_unconfined_fs: bool = True,
        load_env_plugins: bool = True,
    ) -> None:
        self._isolate_stdout: bool = bool(isolate_stdout)
        self._allow_unconfined_fs: bool = bool(allow_unconfined_fs)
        self._plugin_dirs: tuple[str, ...] = tuple(str(d) for d in (plugin_dirs or ()) if str(d).strip())
        self._load_env_plugins: bool = bool(load_env_plugins)
        self._plugins_loaded: bool = False
        self._workspace_root: Path | None = None
        if workspace_root is not None and str(workspace_root).strip():
            ws = Path(str(workspace_root)).expanduser().resolve(strict=True)
            if not ws.is_dir():
                raise ValueError(f"workspace_root is not a directory: {ws}")
            if _is_forbidden_os_system_path(ws):
                raise ValueError(f"Refusing protected OS system directory as workspace_root: {ws}")
            self._workspace_root = ws

        raw_vdb = vault_db if vault_db is not None else os.environ.get("EXOCORE_VAULT_DB")
        self._vault_db: Path | None = (
            Path(str(raw_vdb)).expanduser().resolve(strict=False)
            if raw_vdb is not None and str(raw_vdb).strip()
            else None
        )

        # Strictly lazy plugin load: only imports `exocore.plugins` when explicitly enabled.
        if self._plugin_dirs or (self._load_env_plugins and os.environ.get("EXOCORE_PLUGIN_DIRS", "").strip()):
            self._ensure_plugins_loaded()

        self.initialized: bool = False
        self.protocol_version: str = DEFAULT_PROTOCOL_VERSION

        # Lazy runtime caches (populated ONLY on first call to the corresponding tool!)
        self._router: Any = None
        self._cg_mod: Any = None
        self._kva_mod: Any = None
        self._vault_lock = threading.RLock()
        self._vault_cache: collections.OrderedDict[str, Any] = collections.OrderedDict()

    def _ensure_plugins_loaded(self) -> None:
        if self._plugins_loaded:
            return
        has_env = self._load_env_plugins and bool(os.environ.get("EXOCORE_PLUGIN_DIRS", "").strip())
        if self._plugin_dirs or has_env:
            from exocore.plugins import load_plugin_directories

            load_plugin_directories(
                self._plugin_dirs or None,
                include_env=self._load_env_plugins,
                strict=True,
            )
            self._plugins_loaded = True

    @property
    def workspace_root(self) -> Path | None:
        return self._workspace_root

    @property
    def vault_db(self) -> Path | None:
        return self._vault_db

    def close(self) -> None:
        """Close any lazily opened SQLite connections cleanly."""
        with self._vault_lock:
            for vault in self._vault_cache.values():
                try:
                    vault.close()
                except Exception:
                    pass
            self._vault_cache.clear()
        if self._cg_mod is not None:
            close_fn = getattr(self._cg_mod, "close_codegraph_stores", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def get_tool_definitions(self) -> list[dict[str, Any]]:
        """Return fresh copies of the strictly 7 compact MCP tool definitions."""
        return json.loads(_strict_dumps(list(MCP_TOOL_DEFINITIONS), sort_keys=False))

    def _confine_path(
        self,
        raw_path: str | Path,
        *,
        label: str,
        must_exist: bool = True,
        expect_dir: bool | None = None,
        allow_configured_path: Path | None = None,
    ) -> Path:
        raw = str(raw_path)
        if not raw.strip() or "\x00" in raw:
            raise _MCPToolError(f"Invalid path for '{label}'.", code="PATH_CONFINEMENT_VIOLATION")
        if os.name == "posix" and len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha():
            raise _MCPToolError(f"Drive-prefixed path rejected for '{label}'.", code="PATH_CONFINEMENT_VIOLATION")

        cand = Path(raw).expanduser()
        if not cand.is_absolute():
            anchor = self._workspace_root if self._workspace_root is not None else Path.cwd()
            cand = anchor / cand

        # Boundary check FIRST (non-strict) so outside non-existent paths never act as an existence oracle
        try:
            resolved_non_strict = cand.resolve(strict=False)
        except OSError as exc:
            raise _MCPToolError(f"Could not resolve '{label}': {exc}", code="PATH_CONFINEMENT_VIOLATION") from exc

        is_allowed_configured = (
            allow_configured_path is not None
            and resolved_non_strict == allow_configured_path.resolve(strict=False)
        )
        if self._workspace_root is not None and not is_allowed_configured:
            try:
                resolved_non_strict.relative_to(self._workspace_root)
            except ValueError as exc:
                raise _MCPToolError(
                    f"Path for '{label}' escapes configured --workspace-root boundary.",
                    code="PATH_CONFINEMENT_VIOLATION",
                ) from exc
        if _is_forbidden_os_system_path(resolved_non_strict):
            raise _MCPToolError(
                f"Refusing protected OS system path for '{label}'.",
                code="PATH_CONFINEMENT_VIOLATION",
            )

        if must_exist:
            try:
                resolved = cand.resolve(strict=True)
            except OSError as exc:
                raise _MCPToolError(f"Target path for '{label}' does not exist.", code="PATH_NOT_FOUND") from exc
            if self._workspace_root is not None and not is_allowed_configured:
                try:
                    resolved.relative_to(self._workspace_root)
                except ValueError as exc:
                    raise _MCPToolError(
                        f"Symlink target for '{label}' escapes configured --workspace-root boundary.",
                        code="PATH_CONFINEMENT_VIOLATION",
                    ) from exc
            if _is_forbidden_os_system_path(resolved):
                raise _MCPToolError(
                    f"Refusing protected OS system path for '{label}'.",
                    code="PATH_CONFINEMENT_VIOLATION",
                )
        else:
            resolved = resolved_non_strict

        if expect_dir is True and not resolved.is_dir():
            raise _MCPToolError(f"Path for '{label}' is not a directory.", code="INVALID_PARAMS")
        if expect_dir is False and not resolved.is_file():
            raise _MCPToolError(f"Path for '{label}' is not a file.", code="INVALID_PARAMS")
        return resolved

    # ------------------------------------------------------------------
    # Lazy Domain Tool Implementations (7 compact tools)
    # ------------------------------------------------------------------

    def _get_codegraph_module(self) -> Any:
        if self._cg_mod is None:
            from exocore.engines.domains import lazarus_sovereign_codegraph_mcp_engine as cg_mod

            self._cg_mod = cg_mod
        return self._cg_mod

    def _matches_configured_vault_db(self, raw_path: str) -> bool:
        """Return True if `raw_path` resolves to the configured read-only `--vault-db`."""
        if self._vault_db is None:
            return False
        target = self._vault_db.resolve(strict=False)
        cand = Path(raw_path).expanduser()
        anchors: list[Path]
        if cand.is_absolute():
            anchors = [cand]
        else:
            anchors = []
            if self._workspace_root is not None:
                anchors.append(self._workspace_root / cand)
            anchors.append(Path.cwd() / cand)
            anchors.append(_EXOCORE_PKG_ROOT / cand)
        for p in anchors:
            try:
                if p.resolve(strict=False) == target:
                    return True
            except OSError:
                continue
        return False

    def _confine_params_recursive(
        self,
        obj: Any,
        *,
        prefix: str = "params",
        allow_vault_db_read: bool = False,
        _depth: int = 0,
    ) -> None:
        if _depth > MAX_INPUT_DEPTH:
            raise _MCPToolError("Parameter nesting depth exceeded.", code="INVALID_PARAMS")
        enforce_ws = self._workspace_root is not None
        block_unconfined = (self._workspace_root is None) and (not self._allow_unconfined_fs)
        if not enforce_ws and not block_unconfined:
            return

        if isinstance(obj, Mapping):
            for k, v in obj.items():
                key_str = str(k)
                label = f"{prefix}.{key_str}"
                if _is_path_param_key(key_str):
                    is_vdb_key = key_str.strip().lower() in ("db_path", "vault_db")
                    allow_cfg = self._vault_db if (allow_vault_db_read and is_vdb_key) else None
                    if isinstance(v, str) and v.strip() and v.strip() != ":memory:":
                        if enforce_ws:
                            self._confine_path(
                                v,
                                label=label,
                                must_exist=False,
                                allow_configured_path=allow_cfg,
                            )
                        elif block_unconfined and not (allow_cfg is not None and self._matches_configured_vault_db(v)):
                            raise _MCPToolError(
                                f"Filesystem parameter '{label}' is disabled on non-loopback HTTP without --workspace-root.",
                                code="PATH_CONFINEMENT_VIOLATION",
                            )
                    elif isinstance(v, (list, tuple)):
                        for idx, elem in enumerate(v):
                            elem_label = f"{label}[{idx}]"
                            if isinstance(elem, str) and elem.strip() and elem.strip() != ":memory:":
                                if enforce_ws:
                                    self._confine_path(
                                        elem,
                                        label=elem_label,
                                        must_exist=False,
                                        allow_configured_path=allow_cfg,
                                    )
                                elif block_unconfined and not (
                                    allow_cfg is not None and self._matches_configured_vault_db(elem)
                                ):
                                    raise _MCPToolError(
                                        f"Filesystem parameter '{elem_label}' is disabled on non-loopback HTTP without --workspace-root.",
                                        code="PATH_CONFINEMENT_VIOLATION",
                                    )
                if isinstance(v, (Mapping, list, tuple)):
                    self._confine_params_recursive(
                        v,
                        prefix=label,
                        allow_vault_db_read=allow_vault_db_read,
                        _depth=_depth + 1,
                    )
        elif isinstance(obj, (list, tuple)):
            for idx, elem in enumerate(obj):
                if isinstance(elem, (Mapping, list, tuple)):
                    self._confine_params_recursive(
                        elem,
                        prefix=f"{prefix}[{idx}]",
                        allow_vault_db_read=allow_vault_db_read,
                        _depth=_depth + 1,
                    )

    def _get_vault_ro(self, vault_db_arg: str | None) -> tuple[Any, Any]:
        if vault_db_arg is not None and vault_db_arg.strip():
            if (
                self._workspace_root is None
                and not self._allow_unconfined_fs
                and not self._matches_configured_vault_db(vault_db_arg)
            ):
                raise _MCPToolError(
                    "Custom 'vault_db' paths are disabled on non-loopback HTTP without --workspace-root.",
                    code="PATH_CONFINEMENT_VIOLATION",
                )
            resolved_p = self._confine_path(
                vault_db_arg,
                label="vault_db",
                must_exist=True,
                expect_dir=False,
                allow_configured_path=self._vault_db,
            )
            cache_key = str(resolved_p)
        elif self._vault_db is not None:
            if not self._vault_db.is_file():
                raise _MCPToolError(f"Configured --vault-db not found: {self._vault_db}", code="PATH_NOT_FOUND")
            cache_key = str(self._vault_db)
        else:
            cache_key = ":memory:"

        with self._vault_lock:
            if self._kva_mod is None:
                from exocore.engines import knowledge_vault_arv as kva_mod

                self._kva_mod = kva_mod
            kva_mod = self._kva_mod
            cached = self._vault_cache.get(cache_key)
            if cached is not None:
                self._vault_cache.move_to_end(cache_key)
                return cached, kva_mod
            if cache_key == ":memory:":
                vault = kva_mod.SovereignKnowledgeVault(db_path=":memory:", read_only=False)
                vault.ingest_builtin_pack()
                conn = getattr(vault, "_conn", None)
                if conn is not None:
                    conn.execute("PRAGMA query_only=ON;")
                vault.read_only = True
            else:
                vault = kva_mod.SovereignKnowledgeVault(db_path=cache_key, read_only=True)
            while len(self._vault_cache) >= MAX_VAULT_CACHE_ENTRIES:
                _, evicted = self._vault_cache.popitem(last=False)
                try:
                    evicted.close()
                except Exception:
                    pass
            self._vault_cache[cache_key] = vault
            return vault, kva_mod

    def _tool_codegraph_explore(self, args: Mapping[str, Any]) -> dict[str, Any]:
        if self._workspace_root is None and not self._allow_unconfined_fs:
            raise _MCPToolError(
                "Tool 'exocore_codegraph_explore' is disabled on non-loopback HTTP without --workspace-root.",
                code="PATH_CONFINEMENT_VIOLATION",
            )
        mode = _strict_str(args.get("mode", "explore"), "mode", max_len=64).strip().lower()
        valid_modes = ("explore", "index", "sync", "census", "blinded_topology")
        if mode not in valid_modes:
            raise _MCPToolError(
                f"Invalid mode {mode!r}; expected one of {list(valid_modes)}.",
                code="INVALID_PARAMS",
            )

        raw_root = args.get("repo_root")
        if raw_root is None or (isinstance(raw_root, str) and not raw_root.strip()):
            if self._workspace_root is not None:
                root = self._workspace_root
            else:
                raise _MCPToolError(
                    "Parameter 'repo_root' is required when --workspace-root is not set.",
                    code="INVALID_PARAMS",
                )
        else:
            raw_root_str = _strict_str(raw_root, "repo_root", max_len=4096)
            root = self._confine_path(raw_root_str, label="repo_root", must_exist=True, expect_dir=True)

        cg = self._get_codegraph_module()

        if mode == "census":
            out = cg.census_repository(root, write_config=False)
            return {"ok": True, "mode": "census", **out}

        if mode == "index":
            out = cg.index_repository(root, db_path=None)
            return {"ok": True, "mode": "index", **out}

        if mode == "sync":
            out = cg.sync_repository(root, db_path=None)
            return {"ok": True, "mode": "sync", **out}

        if mode == "blinded_topology":
            db_file = root / cg.DEFAULT_DB_FILENAME
            if not db_file.is_file():
                cg.index_repository(root, db_path=db_file)
            out = cg.export_blinded_topology(db_file)
            return {"ok": True, "mode": "blinded_topology", **out}

        # Default mode: "explore"
        query = _strict_str(args.get("query", ""), "query", allow_empty=False, max_len=2048)
        max_tokens = _strict_int(args.get("max_tokens", 3000), "max_tokens", min_val=100, max_val=50_000)
        depth = _strict_int(args.get("depth", 2), "depth", min_val=0, max_val=6)
        auto_hot_sync = _strict_bool(args.get("auto_hot_sync", True), "auto_hot_sync")
        max_chars = max(400, min(200_000, max_tokens * 4))

        out = cg.explore(
            root,
            db_path=None,
            query=query,
            depth=depth,
            max_chars=max_chars,
            auto_hot_sync=auto_hot_sync,
        )
        return {"ok": True, "mode": "explore", "max_tokens": max_tokens, **out}

    def _tool_compress_test_output(self, args: Mapping[str, Any]) -> dict[str, Any]:
        raw_output = _strict_str(args.get("raw_output"), "raw_output", allow_empty=True, max_len=2_000_000)
        max_groups = _strict_int(args.get("max_groups", 50), "max_groups", min_val=1, max_val=500)
        max_chars = _strict_int(args.get("max_chars", 8000), "max_chars", min_val=200, max_val=200_000)

        cg = self._get_codegraph_module()
        res = cg.compress_test_output(raw_log=raw_output, max_groups=max_groups)
        compact = str(res.get("compact_text", ""))
        truncated = False
        if len(compact) > max_chars:
            suffix = "\n... [truncated to max_chars]"
            keep = max(0, max_chars - len(suffix))
            compact = compact[:keep] + suffix
            truncated = True
            res = dict(res)
            res["compact_text"] = compact
            res["compressed_chars"] = len(compact)
        return {"ok": True, "truncated": truncated, "max_chars": max_chars, **res}

    def _tool_vault_query(self, args: Mapping[str, Any]) -> dict[str, Any]:
        query = _strict_str(args.get("query"), "query", allow_empty=False, max_len=2048)
        top_k = _strict_int(args.get("top_k", 5), "top_k", min_val=1, max_val=20)
        raw_claim = args.get("verify_claim")
        verify_claim = (
            _strict_str(raw_claim, "verify_claim", allow_empty=True, max_len=4096).strip()
            if raw_claim is not None
            else ""
        )
        raw_vdb = args.get("vault_db")
        vault_db_arg = (
            _strict_str(raw_vdb, "vault_db", allow_empty=True, max_len=4096).strip()
            if raw_vdb is not None
            else None
        )

        with self._vault_lock:
            vault, kva_mod = self._get_vault_ro(vault_db_arg)
            q_res = vault.query(query, top_k=top_k)
            out: dict[str, Any] = dict(q_res)
            out["read_only"] = True
            if verify_claim:
                gate = kva_mod.EpistemicARVGate(vault)
                arv_res = gate.verify_with_vault(
                    query,
                    draft_answer=verify_claim,
                    top_k=top_k,
                    force_retrieve=True,
                )
                out["arv_verification"] = arv_res
        return out

    def _tool_route(self, args: Mapping[str, Any]) -> dict[str, Any]:
        prompt = _strict_str(args.get("prompt"), "prompt", allow_empty=False, max_len=16_384)
        top_k = _strict_int(args.get("top_k", 5), "top_k", min_val=1, max_val=20)

        self._ensure_plugins_loaded()
        from exocore.engines import resolve_engine_spec

        if self._router is None:
            from exocore.router import ExoCoreRouter

            self._router = ExoCoreRouter()

        decision = self._router.route(prompt, top_k=top_k)
        matches: list[dict[str, Any]] = []
        for m in decision.ranked_matches:
            try:
                spec = resolve_engine_spec(m.engine_id)
            except KeyError:
                spec = None
            matches.append(
                {
                    "engine_id": m.engine_id,
                    "score": round(m.score, 4),
                    "matched_clauses": list(m.matched_clauses),
                    "default_action": spec.default_action if spec else "",
                    "action_key": spec.action_key if spec else "action",
                    "tier": spec.tier if spec else "unknown",
                    "workflow_group": spec.workflow_group if spec else "",
                    "requires_scipy": bool(spec.requires_scipy) if spec else False,
                }
            )
        return {
            "ok": True,
            "engine_count": self._router.engine_count,
            "always_on_rules": decision.always_on_rules,
            "casual_fast_path": decision.casual_fast_path,
            "casual_drift": decision.casual_drift,
            "top_engine": decision.top_engine,
            "selected_engines": list(decision.selected_engines),
            "matches": matches,
            "elapsed_ms": round(decision.elapsed_ms, 4),
        }

    def _tool_dispatch(self, args: Mapping[str, Any]) -> dict[str, Any]:
        engine = _strict_str(args.get("engine"), "engine", allow_empty=False, max_len=128).strip()
        if set(args) - {"engine", "action", "params"}:
            raise _MCPToolError("Use engine, action and params.", code="INVALID_PARAMS")
        action = _strict_str(args["action"], "action", max_len=128).strip() if "action" in args else None
        raw_params = args.get("params", {})
        if not isinstance(raw_params, Mapping):
            raise _MCPToolError("Parameter 'params' must be a JSON object.", code="INVALID_PARAMS")
        params: dict[str, Any] = dict(raw_params)

        self._ensure_plugins_loaded()
        from exocore.engines import dispatch_engine, is_registered_engine, resolve_engine_spec

        if not is_registered_engine(engine):
            raise _MCPToolError(f"Unknown ExoCore engine: {engine!r}.", code="UNKNOWN_ENGINE")

        spec = resolve_engine_spec(engine)
        resolved_engine_id = spec.engine_id
        eff_action = (action if action is not None else spec.default_action).strip()

        if (
            self._workspace_root is None
            and not self._allow_unconfined_fs
            and resolved_engine_id == "lazarus_sovereign_codegraph_mcp_engine"
        ):
            raise _MCPToolError(
                "CodeGraph dispatch is disabled on non-loopback HTTP without --workspace-root.",
                code="PATH_CONFINEMENT_VIOLATION",
            )

        allow_vault_db_read = False
        if resolved_engine_id == "knowledge_vault_arv":
            is_mutating = (
                eff_action in _VAULT_MUTATING_ACTIONS
                or str(params.get("mode", "")).strip() in _VAULT_MUTATING_ACTIONS
                or str(params.get("action", "")).strip() in _VAULT_MUTATING_ACTIONS
            )
            raw_db = params.get("db_path")
            db_omitted = raw_db is None or (isinstance(raw_db, str) and not raw_db.strip())
            targets_vault_db = (
                self._vault_db is not None
                and isinstance(raw_db, str)
                and raw_db.strip() != ""
                and raw_db.strip() != ":memory:"
                and self._matches_configured_vault_db(raw_db)
            )
            if is_mutating and self._vault_db is not None and (targets_vault_db or db_omitted):
                raise _MCPToolError(
                    f"Mutating vault action {eff_action!r} is forbidden on configured read-only --vault-db.",
                    code="READ_ONLY_VAULT",
                )
            if targets_vault_db and not is_mutating:
                params["read_only"] = True
                allow_vault_db_read = True

        self._confine_params_recursive(
            params,
            prefix="params",
            allow_vault_db_read=allow_vault_db_read,
        )

        return dispatch_engine(engine, action, params)

    def _tool_decide(self, args: Mapping[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        text = _strict_str(args.get("text"), "text", allow_empty=False, max_len=16_384).strip()
        params: dict[str, Any] = {"text": text}

        raw_labels = args.get("labels")
        if raw_labels is not None:
            if not isinstance(raw_labels, list) or not all(isinstance(x, str) and x.strip() for x in raw_labels):
                raise _MCPToolError(
                    "Parameter 'labels' must be a list of non-empty strings.",
                    code="INVALID_PARAMS",
                )
            params["labels"] = [x.strip() for x in raw_labels]

        raw_schema = args.get("schema")
        if raw_schema is not None:
            if not isinstance(raw_schema, Mapping):
                raise _MCPToolError("Parameter 'schema' must be a JSON object.", code="INVALID_PARAMS")
            params["schema"] = dict(raw_schema)

        from exocore.engines import dispatch_engine

        jev_res = dispatch_engine("jev_system1_decisions", "jev_parallel_typed_decision", params)
        contract_res: dict[str, Any] | None = None
        if "schema" in params:
            contract_res = dispatch_engine(
                "jev_system1_decisions",
                "jev_schema_contract_compiler_and_verifier",
                {"schema": params["schema"]},
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "ok": bool(jev_res.get("ok")),
            "engine": "jev_system1_decisions",
            "autoregressive_tokens": 0,
            "base_weight_mutation": 0.0,
            "elapsed_ms": elapsed_ms,
            "decision": jev_res,
            "contract_verification": contract_res,
        }

    def _tool_exonodes(self, args: Mapping[str, Any]) -> dict[str, Any]:
        text = _strict_str(args.get("text"), "text", allow_empty=False, max_len=16_384).strip()
        top_k = _strict_int(args.get("top_k", 8), "top_k", min_val=1, max_val=64)
        casual_chat = _strict_bool(args.get("casual_chat", False), "casual_chat")

        from exocore.exonodes.mesh_704 import get_default_exonode_mesh_704

        return get_default_exonode_mesh_704().evaluate_prompt(
            text,
            casual_chat=casual_chat,
            top_k=top_k,
        )

    def _call_tool(self, tool_name: str, arguments: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
        handlers = {
            "exocore_codegraph_explore": self._tool_codegraph_explore,
            "exocore_compress_test_output": self._tool_compress_test_output,
            "exocore_vault_query": self._tool_vault_query,
            "exocore_route": self._tool_route,
            "exocore_dispatch": self._tool_dispatch,
            "exocore_decide": self._tool_decide,
            "exocore_exonodes": self._tool_exonodes,
        }
        fn = handlers.get(tool_name)
        if fn is None:
            return (
                {
                    "ok": False,
                    "error": f"Unknown tool: {tool_name!r}. Available tools: {list(MCP_TOOL_NAMES)}",
                    "error_code": "UNKNOWN_TOOL",
                },
                True,
            )
        try:
            # Isolate stdout strictly in stdio mode so NO engine print() can corrupt JSON-RPC framing;
            # skip global sys.stdout mutation when embedded inside ThreadingHTTPServer!
            if self._isolate_stdout:
                with contextlib.redirect_stdout(sys.stderr):
                    result = fn(arguments)
            else:
                result = fn(arguments)
            sanitized = _sanitize_json(result)
            is_err = isinstance(sanitized, Mapping) and (sanitized.get("ok") is False)
            return sanitized, is_err
        except _MCPToolError as exc:
            return {"ok": False, "error": str(exc), "error_code": exc.code}, True
        except Exception as exc:
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "error_code": "TOOL_EXECUTION_ERROR",
            }, True

    # ------------------------------------------------------------------
    # JSON-RPC 2.0 Message Handling & Dual-Framed Stdio Transport
    # ------------------------------------------------------------------

    def handle_message(self, msg: Mapping[str, Any] | str) -> dict[str, Any] | None:
        """Handle a single MCP JSON-RPC 2.0 message dict or raw JSON string.

        Returns `None` for notifications (messages without an `"id"` field).
        """
        if isinstance(msg, str):
            try:
                data = _decode_strict_json_object(msg)
            except (json.JSONDecodeError, ValueError) as exc:
                return _jsonrpc_error(None, -32700, f"Parse error: {exc}")
        elif isinstance(msg, Mapping):
            try:
                _validate_input_tree(msg)
            except ValueError as exc:
                return _jsonrpc_error(msg.get("id"), -32600, f"Invalid Request: {exc}")
            data = dict(msg)
        else:
            return _jsonrpc_error(None, -32600, "Invalid Request: message must be a JSON object.")

        is_notification = "id" not in data
        msg_id = data.get("id")

        if data.get("jsonrpc") != "2.0":
            return None if is_notification else _jsonrpc_error(msg_id, -32600, "Invalid Request: 'jsonrpc' must be '2.0'.")

        method = data.get("method")
        if not isinstance(method, str) or not method.strip():
            return None if is_notification else _jsonrpc_error(msg_id, -32600, "Invalid Request: missing string 'method'.")

        params = data.get("params")
        if params is None:
            params_map: Mapping[str, Any] = {}
        elif isinstance(params, Mapping):
            params_map = params
        else:
            return None if is_notification else _jsonrpc_error(msg_id, -32602, "Invalid params: expected JSON object.")

        if method == "notifications/initialized":
            self.initialized = True
            return None

        # Any JSON-RPC notification (no "id") is silently consumed with ZERO response emitted
        if is_notification:
            return None

        if method == "initialize":
            self.protocol_version = _negotiate_protocol_version(params_map.get("protocolVersion"))
            self.initialized = True
            return _jsonrpc_ok(
                msg_id,
                {
                    "protocolVersion": self.protocol_version,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": MCP_SERVER_NAME, "version": EXOCORE_VERSION},
                },
            )

        if method == "ping":
            return _jsonrpc_ok(msg_id, {})

        if method == "resources/list":
            return _jsonrpc_ok(msg_id, {"resources": []})

        if method == "resources/templates/list":
            return _jsonrpc_ok(msg_id, {"resourceTemplates": []})

        if method == "prompts/list":
            return _jsonrpc_ok(msg_id, {"prompts": []})

        if method == "logging/setLevel":
            return _jsonrpc_ok(msg_id, {})

        if method == "tools/list":
            return _jsonrpc_ok(msg_id, {"tools": self.get_tool_definitions()})

        if method == "tools/call":
            raw_name = params_map.get("name")
            raw_args = params_map.get("arguments")
            if not isinstance(raw_name, str) or not raw_name.strip():
                err_txt = _strict_dumps(
                    {"ok": False, "error": "Field 'name' must be a non-empty string.", "error_code": "INVALID_PARAMS"}
                )
                return _jsonrpc_ok(msg_id, {"content": [{"type": "text", "text": err_txt}], "isError": True})

            if raw_args is None:
                args_map: Mapping[str, Any] = {}
            elif isinstance(raw_args, Mapping):
                args_map = raw_args
            else:
                err_txt = _strict_dumps(
                    {"ok": False, "error": "Field 'arguments' must be a JSON object.", "error_code": "INVALID_PARAMS"}
                )
                return _jsonrpc_ok(msg_id, {"content": [{"type": "text", "text": err_txt}], "isError": True})

            payload, is_err = self._call_tool(raw_name.strip(), args_map)
            try:
                text_out = _strict_dumps(payload)
            except Exception as exc:
                is_err = True
                text_out = _strict_dumps(
                    {"ok": False, "error": f"Serialization error: {exc}", "error_code": "SERIALIZATION_ERROR"}
                )
            return _jsonrpc_ok(msg_id, {"content": [{"type": "text", "text": text_out}], "isError": is_err})

        return _jsonrpc_error(msg_id, -32601, f"Method not found: {method}")

    def _write_frame(
        self,
        out_stream: Any,
        response: Mapping[str, Any],
        *,
        content_length_framed: bool,
    ) -> None:
        payload = _strict_dumps(response).encode("utf-8")
        if content_length_framed:
            frame = f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii") + payload
        else:
            frame = payload + b"\n"
        out_stream.write(frame)
        out_stream.flush()

    def serve_stdio(
        self,
        in_stream: BinaryIO | None = None,
        out_stream: BinaryIO | None = None,
        *,
        max_messages: int | None = None,
    ) -> int:
        """Serve JSON-RPC 2.0 over stdio supporting BOTH newline-delimited and Content-Length framing."""
        inp = in_stream if in_stream is not None else sys.stdin.buffer
        out = out_stream if out_stream is not None else sys.stdout.buffer
        handled = 0

        while True:
            if max_messages is not None and handled >= max_messages:
                break
            raw_line = inp.readline()
            if not raw_line:
                break
            if isinstance(raw_line, str):
                raw_line = raw_line.encode("utf-8")
            stripped = raw_line.strip()
            if not stripped:
                continue

            low = stripped.lower()
            if low.startswith(b"content-length:") or low.startswith(b"content-type:"):
                headers: dict[bytes, bytes] = {}
                cur_line = stripped
                while True:
                    if b":" in cur_line:
                        k, v = cur_line.split(b":", 1)
                        headers[k.strip().lower()] = v.strip()
                    nxt = inp.readline()
                    if isinstance(nxt, str):
                        nxt = nxt.encode("utf-8")
                    if not nxt or nxt in (b"\r\n", b"\n"):
                        break
                    cur_line = nxt.strip()

                cl_raw = headers.get(b"content-length")
                if cl_raw is None:
                    self._write_frame(
                        out,
                        _jsonrpc_error(None, -32700, "Missing Content-Length header."),
                        content_length_framed=True,
                    )
                    continue
                try:
                    content_len = int(cl_raw)
                except ValueError:
                    self._write_frame(
                        out,
                        _jsonrpc_error(None, -32700, "Invalid Content-Length header."),
                        content_length_framed=True,
                    )
                    continue
                if content_len < 0 or content_len > MAX_MCP_MESSAGE_BYTES:
                    self._write_frame(
                        out,
                        _jsonrpc_error(None, -32600, "Content-Length out of allowed bounds."),
                        content_length_framed=True,
                    )
                    continue

                buf = bytearray()
                while len(buf) < content_len:
                    chunk = inp.read(content_len - len(buf))
                    if not chunk:
                        break
                    if isinstance(chunk, str):
                        chunk = chunk.encode("utf-8")
                    buf.extend(chunk)
                if len(buf) < content_len:
                    break

                resp = self.handle_message(bytes(buf).decode("utf-8", errors="replace"))
                handled += 1
                if resp is not None:
                    self._write_frame(out, resp, content_length_framed=True)
            else:
                resp = self.handle_message(stripped.decode("utf-8", errors="replace"))
                handled += 1
                if resp is not None:
                    self._write_frame(out, resp, content_length_framed=False)

        return handled


def run_mcp_self_test(
    *,
    vault_db: str | Path | None = None,
    plugin_dirs: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """Run deterministic end-to-end MCP JSON-RPC 2.0 protocol + all-7-tool self-test."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    with tempfile.TemporaryDirectory(prefix="exocore_mcp_selftest_") as tmp_dir:
        tmp_root = Path(tmp_dir).resolve()
        demo_repo = tmp_root / "demo_repo"
        demo_repo.mkdir(parents=True, exist_ok=True)
        (demo_repo / "calc.py").write_text(
            "def compute_checksum(items):\n"
            "    return sum(items) * 3 + 7\n",
            encoding="utf-8",
        )
        (demo_repo / "service.py").write_text(
            "from calc import compute_checksum\n\n"
            "def process_batch(values):\n"
            "    return compute_checksum(values)\n",
            encoding="utf-8",
        )

        srv = ExoCoreMCPServer(vault_db=vault_db, workspace_root=tmp_root, plugin_dirs=plugin_dirs)
        try:
            # 1. Initialize + notification + ping + tools/list via newline-delimited stdio
            nd_in = io.BytesIO(
                (
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "initialize",
                            "params": {"protocolVersion": "2025-03-26", "clientInfo": {"name": "self-test"}},
                        }
                    )
                    + "\n"
                    + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
                    + "\n"
                    + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"})
                    + "\n"
                    + json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
                    + "\n"
                ).encode("utf-8")
            )
            nd_out = io.BytesIO()
            srv.serve_stdio(nd_in, nd_out)
            nd_lines = [ln for ln in nd_out.getvalue().decode("utf-8").splitlines() if ln.strip()]
            nd_resps = [json.loads(ln) for ln in nd_lines]

            checks["notification_silent"] = len(nd_resps) == 3
            init_r = nd_resps[0]["result"] if len(nd_resps) >= 1 else {}
            checks["initialize_ok"] = (
                init_r.get("protocolVersion") == "2025-03-26"
                and init_r.get("serverInfo", {}).get("name") == MCP_SERVER_NAME
                and init_r.get("serverInfo", {}).get("version") == EXOCORE_VERSION
                and init_r.get("capabilities", {}).get("tools", {}).get("listChanged") is False
            )
            checks["ping_ok"] = len(nd_resps) >= 2 and nd_resps[1].get("result") == {}

            tools = nd_resps[2]["result"]["tools"] if len(nd_resps) >= 3 else []
            tool_names = [t["name"] for t in tools]
            schema_bytes = len(_strict_dumps(tools, sort_keys=False).encode("utf-8"))
            checks["tools_list_exact_7"] = tuple(tool_names) == MCP_TOOL_NAMES
            checks["tool_schema_under_6000_bytes"] = schema_bytes < TOOL_SCHEMA_MAX_BYTES

            # 2. Content-Length LSP framing verification
            cl_req_bytes = json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping"}).encode("utf-8")
            cl_in = io.BytesIO(f"Content-Length: {len(cl_req_bytes)}\r\n\r\n".encode("ascii") + cl_req_bytes)
            cl_out = io.BytesIO()
            srv.serve_stdio(cl_in, cl_out)
            cl_raw = cl_out.getvalue()
            checks["content_length_framing_ok"] = (
                cl_raw.startswith(b"Content-Length:")
                and b"\r\n\r\n" in cl_raw
                and json.loads(cl_raw.split(b"\r\n\r\n", 1)[1].decode("utf-8")).get("result") == {}
            )

            # 3. Live tools/call across all 7 tools
            def _call(cid: int, name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
                resp = srv.handle_message(
                    {"jsonrpc": "2.0", "id": cid, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
                )
                assert resp is not None and "result" in resp
                res_obj = resp["result"]
                return json.loads(res_obj["content"][0]["text"]), bool(res_obj["isError"])

            cg_doc, cg_err = _call(
                20,
                "exocore_codegraph_explore",
                {"repo_root": str(demo_repo), "query": "compute_checksum", "mode": "explore", "depth": 2},
            )
            checks["tool_codegraph_explore_ok"] = (
                not cg_err
                and cg_doc.get("ok") is True
                and len(cg_doc.get("seeds") or []) >= 1
                and len(cg_doc.get("source_files") or []) >= 1
            )

            log_sample = (
                "___________________________ test_alpha ___________________________\n"
                "tests/test_a.py:12: in test_alpha\n"
                "    compute_checksum([1, 2])\n"
                "calc.py:42: in compute_checksum\n"
                "    raise ValueError('bad checksum')\n"
                "E   ValueError: bad checksum\n"
                "___________________________ test_beta ___________________________\n"
                "tests/test_a.py:19: in test_beta\n"
                "    compute_checksum([3, 4])\n"
                "calc.py:42: in compute_checksum\n"
                "    raise ValueError('bad checksum')\n"
                "E   ValueError: bad checksum\n"
                "=========================== short test summary info ===========================\n"
                "FAILED tests/test_a.py::test_alpha - ValueError: bad checksum\n"
                "FAILED tests/test_a.py::test_beta - ValueError: bad checksum\n"
                "========================= 2 failed, 5 passed in 0.12s =========================\n"
            )
            cmp_doc, cmp_err = _call(
                21,
                "exocore_compress_test_output",
                {"raw_output": log_sample, "max_groups": 10, "max_chars": 4000},
            )
            checks["tool_compress_test_output_ok"] = (
                not cmp_err
                and cmp_doc.get("ok") is True
                and cmp_doc.get("total_failures") == 2
                and cmp_doc.get("distinct_failure_signatures") == 1
                and cmp_doc.get("passed_count") == 5
            )

            vq_doc, vq_err = _call(
                22,
                "exocore_vault_query",
                {"query": "CODATA speed of light in vacuum", "top_k": 3},
            )
            checks["tool_vault_query_ok"] = (
                not vq_err
                and vq_doc.get("ok") is True
                and vq_doc.get("read_only") is True
                and vq_doc.get("hits_count", 0) >= 1
            )

            rt_doc, rt_err = _call(
                23,
                "exocore_route",
                {"prompt": "Inspect this GGUF v3 header and run Stiefel signal-manifold routing.", "top_k": 3},
            )
            rt_casual, rt_c_err = _call(24, "exocore_route", {"prompt": "Hey, how is your morning going?"})
            from exocore.engines import get_all_engine_specs

            checks["tool_route_ok"] = (
                not rt_err
                and not rt_c_err
                and rt_doc.get("top_engine") == "signal_manifold_bus"
                and rt_doc.get("engine_count") == len(get_all_engine_specs())
                and rt_casual.get("casual_fast_path") is True
            )

            disp_doc, disp_err = _call(
                25,
                "exocore_dispatch",
                {"engine": "tiered_nvme_moe_runtime", "action": "list_profiles", "params": {}},
            )
            checks["tool_dispatch_ok"] = not disp_err and disp_doc.get("ok") is True

            dec_doc, dec_err = _call(
                26,
                "exocore_decide",
                {"text": "Classify strict invoice contract with conformal abstain.", "labels": ["APPROVE", "REVIEW"]},
            )
            checks["tool_decide_ok"] = (
                not dec_err and dec_doc.get("ok") is True and dec_doc.get("autoregressive_tokens") == 0
            )

            exo_doc, exo_err = _call(
                27,
                "exocore_exonodes",
                {"text": "Verify Grad-Shafranov tokamak MHD equilibrium and Clifford Cl(3,1) rotor.", "top_k": 4},
            )
            checks["tool_exonodes_ok"] = (
                not exo_err
                and exo_doc.get("ok") is True
                and exo_doc.get("exonodes_count") == 704
                and exo_doc.get("cognitive_banks") == 86
                and exo_doc.get("triggered_count", 0) >= 1
            )

            # 4. Fail-closed protocol & confinement checks
            unk_doc, unk_err = _call(28, "nonexistent_mcp_tool", {})
            checks["unknown_tool_is_error"] = unk_err and unk_doc.get("error_code") == "UNKNOWN_TOOL"

            esc_doc, esc_err = _call(
                29,
                "exocore_codegraph_explore",
                {"repo_root": str(tmp_root.parent), "query": "escape", "mode": "census"},
            )
            checks["workspace_confinement_enforced"] = (
                esc_err and esc_doc.get("error_code") == "PATH_CONFINEMENT_VIOLATION"
            )

            bad_method = srv.handle_message({"jsonrpc": "2.0", "id": 30, "method": "no/such/method"})
            checks["unknown_method_32601"] = (
                bad_method is not None and bad_method.get("error", {}).get("code") == -32601
            )

            res_list = srv.handle_message({"jsonrpc": "2.0", "id": 31, "method": "resources/list"})
            checks["resources_list_ok"] = (
                res_list is not None and res_list.get("result") == {"resources": []}
            )

            res_tpl = srv.handle_message({"jsonrpc": "2.0", "id": 32, "method": "resources/templates/list"})
            checks["resource_templates_list_ok"] = (
                res_tpl is not None and res_tpl.get("result") == {"resourceTemplates": []}
            )

            prm_list = srv.handle_message({"jsonrpc": "2.0", "id": 33, "method": "prompts/list"})
            checks["prompts_list_ok"] = (
                prm_list is not None and prm_list.get("result") == {"prompts": []}
            )

            log_lvl = srv.handle_message(
                {"jsonrpc": "2.0", "id": 34, "method": "logging/setLevel", "params": {"level": "info"}}
            )
            checks["logging_set_level_ok"] = (
                log_lvl is not None and log_lvl.get("result") == {}
            )

            bad_json = srv.handle_message("{not valid json")
            checks["malformed_json_32700"] = (
                bad_json is not None and bad_json.get("error", {}).get("code") == -32700
            )
        finally:
            srv.close()

    passed_cnt = sum(1 for v in checks.values() if v)
    total_cnt = len(checks)
    all_ok = passed_cnt == total_cnt
    report: dict[str, Any] = {
        "schema_version": "exocore.mcp_self_test.v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "server_name": MCP_SERVER_NAME,
        "version": EXOCORE_VERSION,
        "ok": all_ok,
        "passed": all_ok,
        "tool_count": len(MCP_TOOL_NAMES),
        "tool_names": list(MCP_TOOL_NAMES),
        "tool_schema_bytes": get_mcp_tool_schema_bytes(),
        "schema_under_6000_bytes": get_mcp_tool_schema_bytes() < TOOL_SCHEMA_MAX_BYTES,
        "checks": checks,
        "checks_passed": passed_cnt,
        "checks_total": total_cnt,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    report["sha256"] = hashlib.sha256(_strict_dumps(report).encode("utf-8")).hexdigest()
    return report


def build_mcp_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="exocore-mcp",
        description="ExoCore zero-bloat 7-tool stdio MCP JSON-RPC 2.0 server.",
    )
    parser.add_argument(
        "--vault-db",
        default=None,
        help="Optional path to prebuilt SQLite Knowledge Vault (opened strictly mode=ro, zero writes).",
    )
    parser.add_argument(
        "--workspace-root",
        default=None,
        help="Optional strict directory confinement boundary for CodeGraph and file paths.",
    )
    parser.add_argument(
        "--plugin-dir",
        action="append",
        default=None,
        dest="plugin_dirs",
        metavar="DIR",
        help="Optional directory of drop-in ExoCore plugin engines (repeatable; or set EXOCORE_PLUGIN_DIRS).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic MCP protocol + 7-tool self-test and print JSON receipt.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_mcp_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        try:
            report = run_mcp_self_test(vault_db=args.vault_db, plugin_dirs=args.plugin_dirs)
        except (ValueError, OSError) as exc:
            sys.stderr.write(f"exocore-mcp error: {exc}\n")
            return 2
        print(_strict_dumps(report, indent=2))
        return 0 if report.get("ok") else 1

    try:
        srv = ExoCoreMCPServer(
            vault_db=args.vault_db,
            workspace_root=args.workspace_root,
            plugin_dirs=args.plugin_dirs,
        )
    except (ValueError, OSError) as exc:
        sys.stderr.write(f"exocore-mcp error: {exc}\n")
        return 2
    try:
        srv.serve_stdio()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        sys.stderr.write(f"exocore-mcp fatal error: {type(exc).__name__}: {exc}\n")
        return 1
    finally:
        srv.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
