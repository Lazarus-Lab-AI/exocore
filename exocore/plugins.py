"""ExoCore Opt-In, Zero-Drift, Fail-Closed Plugin Loader & Engine Scaffolder.

Pure Python stdlib at import time (zero NumPy/SciPy/SQLite top-level imports,
zero `sys.path` pollution, zero `eval`/`exec`/`pickle`).

Public Plugin File Contract (`.py`):
- `EXOCORE_PLUGIN` dict:
    * `engine_id`: snake_case `^[a-z][a-z0-9_]{1,62}$`
    * `tool_name`: optional, defaults to `engine_id`, `^[a-zA-Z0-9_-]{1,64}$`
    * `description`: non-empty str
    * `action_key`: optional, `"action"` (default) or `"mode"`
    * `default_action`: non-empty str
    * `group`: optional, default `"custom"`
    * `requires_scipy`: optional bool, default `False`
    * `signals`: list/tuple of `(signal_name, weight, regex_pattern)` where
      `weight > 0` and every regex compiles and yields `always_on_count == 0`
      under ExoCore's Sound-DNF AST verifier (`_SoundDNFSignalIndex`)
    * `canonical_probe`: optional str
- `OPENAI_TOOL_SCHEMA` dict (strict OpenAI function schema; `parameters.properties`
  non-empty, every `"type": "array"` recursively declares `"items"`, and
  `default_action` is included in `action_key`'s `enum` when present).
- `dispatch(action=None, params=None)` (or callable `dispatch_fn`).

Copyright (c) 2026 Lazarus Lab AI. MIT License.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import threading
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping, Sequence

_ENGINE_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,62}$")
_TOOL_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_ACTION_NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_.-]{0,63}$")
_ALLOWED_ACTION_KEYS: tuple[str, ...] = ("action", "mode")
_MAX_SCHEMA_DEPTH = 32
_MAX_PLUGIN_FILE_BYTES = 2 * 1024 * 1024

_PLUGIN_STATE_LOCK = threading.RLock()
_LOADED_PLUGIN_PATHS: dict[str, str] = {}


class PluginLoadError(ValueError):
    """Raised fail-closed when a plugin directory or plugin module violates ExoCore invariants."""


def parse_plugin_dirs(
    cli_dirs: Sequence[str | Path] | str | Path | None = None,
    env_var: str = "EXOCORE_PLUGIN_DIRS",
) -> list[Path]:
    """Parse and deduplicate plugin directories from CLI args and `EXOCORE_PLUGIN_DIRS`.

    Splits `os.pathsep`, preserves first-seen order, and returns `[]` when neither is set.
    """
    raw_entries: list[str] = []
    if cli_dirs is not None:
        if isinstance(cli_dirs, (str, Path)):
            items: Sequence[str | Path] = (cli_dirs,)
        else:
            items = cli_dirs
        for item in items:
            text = str(item).strip()
            if not text:
                continue
            for part in text.split(os.pathsep):
                clean = part.strip()
                if clean:
                    raw_entries.append(clean)

    if env_var:
        env_raw = os.environ.get(env_var, "").strip()
        if env_raw:
            for part in env_raw.split(os.pathsep):
                clean = part.strip()
                if clean:
                    raw_entries.append(clean)

    result: list[Path] = []
    seen_keys: set[str] = set()
    for entry in raw_entries:
        p = Path(entry).expanduser()
        try:
            dedup_key = str(p.resolve(strict=False))
        except OSError:
            dedup_key = os.path.normpath(str(p))
        if dedup_key not in seen_keys:
            seen_keys.add(dedup_key)
            result.append(p)
    return result


def _walk_schema_node(
    node: Any,
    path: str,
    errors: list[str],
    *,
    depth: int = 0,
) -> None:
    if depth > _MAX_SCHEMA_DEPTH:
        errors.append(f"{path}: schema nesting exceeds maximum depth {_MAX_SCHEMA_DEPTH}.")
        return
    if isinstance(node, float) and not math.isfinite(node):
        errors.append(f"{path}: non-finite float value {node!r} rejected.")
        return
    if isinstance(node, list):
        for idx, elem in enumerate(node):
            _walk_schema_node(elem, f"{path}[{idx}]", errors, depth=depth + 1)
        return
    if not isinstance(node, Mapping):
        return

    for k, v in node.items():
        if not isinstance(k, str):
            errors.append(f"{path}: non-string key {k!r} rejected.")
            continue
        if isinstance(v, float) and not math.isfinite(v):
            errors.append(f"{path}.{k}: non-finite float value {v!r} rejected.")

    node_type = node.get("type")
    is_array = node_type == "array" or (isinstance(node_type, list) and "array" in node_type)
    if is_array:
        items = node.get("items")
        if not isinstance(items, Mapping) or not items:
            errors.append(f"{path}: array schema must declare a non-empty 'items' object schema.")
        else:
            _walk_schema_node(items, f"{path}.items", errors, depth=depth + 1)
    elif "items" in node and isinstance(node.get("items"), (Mapping, list)):
        _walk_schema_node(node["items"], f"{path}.items", errors, depth=depth + 1)

    props = node.get("properties")
    if props is not None:
        if not isinstance(props, Mapping):
            errors.append(f"{path}.properties: must be an object mapping.")
        else:
            for prop_name, prop_schema in props.items():
                if not isinstance(prop_schema, Mapping):
                    errors.append(f"{path}.properties.{prop_name}: property schema must be an object.")
                else:
                    _walk_schema_node(prop_schema, f"{path}.properties.{prop_name}", errors, depth=depth + 1)

    addl = node.get("additionalProperties")
    if isinstance(addl, Mapping):
        _walk_schema_node(addl, f"{path}.additionalProperties", errors, depth=depth + 1)

    for comb_key in ("anyOf", "oneOf", "allOf", "prefixItems"):
        comb = node.get(comb_key)
        if comb is not None:
            if not isinstance(comb, list):
                errors.append(f"{path}.{comb_key}: must be a list of schemas.")
            else:
                for idx, sub in enumerate(comb):
                    _walk_schema_node(sub, f"{path}.{comb_key}[{idx}]", errors, depth=depth + 1)

    for defs_key in ("$defs", "definitions"):
        defs = node.get(defs_key)
        if isinstance(defs, Mapping):
            for def_name, def_schema in defs.items():
                _walk_schema_node(def_schema, f"{path}.{defs_key}.{def_name}", errors, depth=depth + 1)


def validate_openai_tool_schema(
    schema: dict[str, Any],
    *,
    action_key: str,
    default_action: str,
    tool_name: str,
) -> list[str]:
    """Strictly validate an OpenAI function-calling tool schema and return all errors (`[]` if valid)."""
    errors: list[str] = []
    if not isinstance(schema, dict):
        return ["OPENAI_TOOL_SCHEMA must be a dict."]
    if schema.get("type") != "function":
        errors.append("OPENAI_TOOL_SCHEMA['type'] must be 'function'.")
    fn = schema.get("function")
    if not isinstance(fn, dict):
        errors.append("OPENAI_TOOL_SCHEMA['function'] must be a dict.")
        return errors

    fn_name = fn.get("name")
    if not isinstance(fn_name, str) or not _TOOL_NAME_RE.match(fn_name):
        errors.append(f"function.name {fn_name!r} must match ^[a-zA-Z0-9_-]{{1,64}}$.")
    elif fn_name != tool_name:
        errors.append(f"function.name {fn_name!r} must match plugin tool_name {tool_name!r}.")

    fn_desc = fn.get("description")
    if not isinstance(fn_desc, str) or not fn_desc.strip():
        errors.append("function.description must be a non-empty string.")

    parameters = fn.get("parameters")
    if not isinstance(parameters, dict):
        errors.append("function.parameters must be a dict.")
        return errors
    if parameters.get("type") != "object":
        errors.append("function.parameters['type'] must be 'object'.")

    properties = parameters.get("properties")
    if not isinstance(properties, dict) or not properties:
        errors.append("function.parameters['properties'] must be a non-empty dict.")
    else:
        act_prop = properties.get(action_key)
        if not isinstance(act_prop, dict):
            errors.append(f"function.parameters.properties must declare {action_key!r} as a schema object.")
        else:
            if "type" in act_prop and act_prop["type"] != "string":
                errors.append(f"properties.{action_key}.type must be 'string'.")
            if "enum" in act_prop:
                enum_vals = act_prop["enum"]
                if (
                    not isinstance(enum_vals, list)
                    or not enum_vals
                    or not all(isinstance(v, str) and v.strip() for v in enum_vals)
                ):
                    errors.append(f"properties.{action_key}.enum must be a non-empty list of non-empty strings.")
                else:
                    if len(set(enum_vals)) != len(enum_vals):
                        errors.append(f"properties.{action_key}.enum contains duplicate entries.")
                    if default_action not in enum_vals:
                        errors.append(
                            f"default_action {default_action!r} must be included in properties.{action_key}.enum."
                        )

    _walk_schema_node(parameters, "function.parameters", errors, depth=0)

    try:
        json.dumps(schema, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        errors.append(f"OPENAI_TOOL_SCHEMA is not strict finite JSON: {exc}")

    return errors


def _validate_plugin_metadata(raw_meta: Any) -> dict[str, Any]:
    if not isinstance(raw_meta, Mapping):
        raise PluginLoadError("Plugin module must define EXOCORE_PLUGIN as a dict.")

    engine_id = raw_meta.get("engine_id")
    if not isinstance(engine_id, str) or not _ENGINE_ID_RE.match(engine_id):
        raise PluginLoadError(
            f"EXOCORE_PLUGIN['engine_id'] {engine_id!r} must match ^[a-z][a-z0-9_]{{1,62}}$."
        )

    raw_tool_name = raw_meta.get("tool_name", engine_id)
    tool_name = engine_id if raw_tool_name is None else raw_tool_name
    if not isinstance(tool_name, str) or not _TOOL_NAME_RE.match(tool_name):
        raise PluginLoadError(
            f"EXOCORE_PLUGIN['tool_name'] {tool_name!r} must match ^[a-zA-Z0-9_-]{{1,64}}$."
        )

    description = raw_meta.get("description")
    if not isinstance(description, str) or not description.strip():
        raise PluginLoadError("EXOCORE_PLUGIN['description'] must be a non-empty string.")
    description = description.strip()

    raw_title = raw_meta.get("title")
    if raw_title is None:
        title = engine_id.replace("_", " ").title()
    elif isinstance(raw_title, str) and raw_title.strip():
        title = raw_title.strip()
    else:
        raise PluginLoadError("EXOCORE_PLUGIN['title'] must be a non-empty string when provided.")

    action_key = raw_meta.get("action_key", "action")
    if not isinstance(action_key, str) or action_key not in _ALLOWED_ACTION_KEYS:
        raise PluginLoadError(
            f"EXOCORE_PLUGIN['action_key'] must be one of {list(_ALLOWED_ACTION_KEYS)}, got {action_key!r}."
        )

    default_action = raw_meta.get("default_action")
    if not isinstance(default_action, str) or not default_action.strip() or not _ACTION_NAME_RE.match(default_action.strip()):
        raise PluginLoadError(
            f"EXOCORE_PLUGIN['default_action'] {default_action!r} must be a valid non-empty action identifier."
        )
    default_action = default_action.strip()

    raw_group = raw_meta.get("group", raw_meta.get("workflow_group", "custom"))
    if not isinstance(raw_group, str) or not raw_group.strip():
        raise PluginLoadError("EXOCORE_PLUGIN['group'] must be a non-empty string.")
    group = raw_group.strip()

    raw_domain = raw_meta.get("domain", engine_id)
    if not isinstance(raw_domain, str) or not raw_domain.strip():
        raise PluginLoadError("EXOCORE_PLUGIN['domain'] must be a non-empty string when provided.")
    domain = raw_domain.strip()

    requires_scipy = raw_meta.get("requires_scipy", False)
    if not isinstance(requires_scipy, bool):
        raise PluginLoadError("EXOCORE_PLUGIN['requires_scipy'] must be a boolean.")

    raw_probe = raw_meta.get("canonical_probe", "")
    if raw_probe is None:
        canonical_probe = ""
    elif isinstance(raw_probe, str):
        canonical_probe = raw_probe.strip()
    else:
        raise PluginLoadError("EXOCORE_PLUGIN['canonical_probe'] must be a string when provided.")

    if "signals" not in raw_meta:
        raw_signals: Any = ()
    else:
        raw_signals = raw_meta["signals"]
        if not isinstance(raw_signals, (list, tuple)):
            raise PluginLoadError("EXOCORE_PLUGIN['signals'] must be a list or tuple of (name, weight, regex) tuples.")

    parsed_signals: list[tuple[str, float, re.Pattern[str]]] = []
    seen_sig_names: set[str] = set()
    for idx, entry in enumerate(raw_signals):
        if not isinstance(entry, (list, tuple)) or len(entry) not in (3, 4):
            raise PluginLoadError(
                f"EXOCORE_PLUGIN['signals'][{idx}] must be a (signal_name, weight, regex_pattern) tuple."
            )
        sig_name = entry[0]
        weight = entry[1]
        raw_pat = entry[2]
        flags = entry[3] if len(entry) == 4 else re.IGNORECASE
        if not isinstance(sig_name, str) or not sig_name.strip():
            raise PluginLoadError(f"Signal #{idx} name must be a non-empty string.")
        sig_name = sig_name.strip()
        if sig_name in seen_sig_names:
            raise PluginLoadError(f"Duplicate signal name {sig_name!r} in plugin {engine_id!r}.")
        seen_sig_names.add(sig_name)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(float(weight)) or float(weight) <= 0.0:
            raise PluginLoadError(f"Signal {sig_name!r} weight must be a finite number > 0, got {weight!r}.")
        if isinstance(flags, bool) or not isinstance(flags, int):
            raise PluginLoadError(f"Signal {sig_name!r} regex flags must be an integer.")
        if isinstance(raw_pat, re.Pattern):
            compiled = raw_pat
        elif isinstance(raw_pat, str) and raw_pat.strip():
            try:
                compiled = re.compile(raw_pat, flags)
            except re.error as exc:
                raise PluginLoadError(f"Signal {sig_name!r} has invalid regex {raw_pat!r}: {exc}") from exc
        else:
            raise PluginLoadError(f"Signal {sig_name!r} regex_pattern must be a non-empty string.")
        parsed_signals.append((sig_name, float(weight), compiled))

    return {
        "engine_id": engine_id,
        "tool_name": tool_name,
        "title": title,
        "description": description,
        "action_key": action_key,
        "default_action": default_action,
        "group": group,
        "domain": domain,
        "requires_scipy": requires_scipy,
        "canonical_probe": canonical_probe,
        "signals": tuple(parsed_signals),
    }


def _file_declares_exocore_plugin(path: Path) -> tuple[bool, str | None]:
    """Statically inspect a Python file's AST for top-level `EXOCORE_PLUGIN` assignment."""
    try:
        src = path.read_text(encoding="utf-8")
    except OSError as exc:
        return True, f"Failed to read plugin file {path}: {exc}"
    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError as exc:
        return True, f"SyntaxError in {path.name} (line {exc.lineno}): {exc.msg}"

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == "EXOCORE_PLUGIN":
                    return True, None
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name) and stmt.target.id == "EXOCORE_PLUGIN":
                return True, None
    return False, None


def _confine_plugin_file(path: Path, allowed_dir: Path | None) -> Path:
    raw_p = Path(path).expanduser()
    if allowed_dir is not None:
        raw_dir = Path(allowed_dir).expanduser()
        if not raw_dir.exists() or not raw_dir.is_dir():
            raise PluginLoadError(f"Plugin directory does not exist or is not a directory: {raw_dir}")
        base_dir = raw_dir.resolve(strict=True)
    else:
        if not raw_p.parent.exists():
            raise PluginLoadError(f"Plugin parent directory does not exist: {raw_p.parent}")
        base_dir = raw_p.parent.resolve(strict=True)

    if not raw_p.exists():
        raise PluginLoadError(f"Plugin file not found (or dangling symlink): {raw_p}")
    try:
        resolved = raw_p.resolve(strict=True)
    except OSError as exc:
        raise PluginLoadError(f"Could not resolve plugin file {raw_p}: {exc}") from exc

    try:
        resolved.relative_to(base_dir)
    except ValueError as exc:
        raise PluginLoadError(
            f"Plugin symlink escapes plugin directory {base_dir}: {raw_p} -> {resolved}"
        ) from exc

    if not resolved.is_file():
        raise PluginLoadError(f"Plugin path is not a regular file: {resolved}")
    if resolved.suffix.lower() != ".py":
        raise PluginLoadError(f"Plugin file must have .py extension: {resolved}")
    fsize = resolved.stat().st_size
    if fsize > _MAX_PLUGIN_FILE_BYTES:
        raise PluginLoadError(
            f"Plugin file {resolved.name} ({fsize} bytes) exceeds limit ({_MAX_PLUGIN_FILE_BYTES} bytes)."
        )
    return resolved


def load_plugin_file(
    path: Path | str,
    *,
    allow_overwrite: bool = False,
    allowed_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Load, strictly validate, and register a single drop-in ExoCore plugin `.py` file.

    Zero `sys.path` pollution; fail-closed against symlink escapes, built-in engine
    collisions, invalid OpenAI schemas, and always-on regex signals (`always_on_count > 0`).
    """
    resolved = _confine_plugin_file(Path(path), Path(allowed_dir) if allowed_dir is not None else None)
    try:
        raw_bytes = resolved.read_bytes()
    except OSError as exc:
        raise PluginLoadError(f"Unable to read plugin file {resolved}: {exc}") from exc
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    safe_stem = re.sub(r"[^a-zA-Z0-9_]", "_", resolved.stem) or "plugin"
    mod_name = f"exocore_plugin_{file_sha256[:12]}_{safe_stem}"
    spec = importlib.util.spec_from_file_location(mod_name, str(resolved))
    if spec is None or spec.loader is None:
        raise PluginLoadError(f"Unable to build module loader spec for {resolved}.")

    module: ModuleType = importlib.util.module_from_spec(spec)
    prev_mod = sys.modules.get(mod_name)
    sys.modules[mod_name] = module
    try:
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            raise PluginLoadError(
                f"Failed to import plugin {resolved.name}: {type(exc).__name__}: {exc}"
            ) from exc

        meta = _validate_plugin_metadata(getattr(module, "EXOCORE_PLUGIN", None))
        engine_id: str = meta["engine_id"]
        tool_name: str = meta["tool_name"]
        action_key: str = meta["action_key"]
        default_action: str = meta["default_action"]

        # Lazy imports keep `exocore.plugins` pure stdlib at module import time.
        from exocore.engines import (
            ENGINE_BY_ID,
            ENGINE_BY_TOOL_NAME,
            UnifiedEngineSpec,
            _ENGINE_ALIASES,
            get_plugin_engine_specs,
            register_plugin_engine,
        )
        from exocore.engines.domain_catalog import DomainEngineSpec, DomainSignalSpec
        from exocore.router import _SoundDNFSignalIndex

        # Never allow shadowing any built-in engine ID, alias, or tool name.
        if (
            engine_id in ENGINE_BY_ID
            or engine_id in _ENGINE_ALIASES
            or tool_name in ENGINE_BY_TOOL_NAME
            or (tool_name.startswith("exocore_") and tool_name[len("exocore_") :] in ENGINE_BY_ID)
        ):
            raise PluginLoadError(
                f"Plugin {engine_id!r} ({tool_name!r}) collides with a built-in ExoCore engine."
            )

        # Check plugin-to-plugin collisions (idempotent if reloading exact same resolved path).
        with _PLUGIN_STATE_LOCK:
            existing_plugins = {s.engine_id: s for s in get_plugin_engine_specs()}
            if not allow_overwrite:
                if engine_id in existing_plugins:
                    prev_path = _LOADED_PLUGIN_PATHS.get(engine_id)
                    if prev_path != str(resolved):
                        raise PluginLoadError(
                            f"Plugin engine_id {engine_id!r} is already registered by {prev_path or 'another plugin'}."
                        )
                for ex_spec in existing_plugins.values():
                    if ex_spec.tool_name == tool_name and ex_spec.engine_id != engine_id:
                        raise PluginLoadError(
                            f"Plugin tool_name {tool_name!r} is already registered by {ex_spec.engine_id!r}."
                        )

        # Validate OPENAI_TOOL_SCHEMA strictly.
        raw_schema = getattr(module, "OPENAI_TOOL_SCHEMA", None)
        schema_errors = validate_openai_tool_schema(
            raw_schema,
            action_key=action_key,
            default_action=default_action,
            tool_name=tool_name,
        )
        if schema_errors:
            raise PluginLoadError(
                f"Plugin {engine_id!r} has invalid OPENAI_TOOL_SCHEMA: {'; '.join(schema_errors)}"
            )

        # Validate dispatcher callable.
        disp_fn = getattr(module, "dispatch", None)
        if not callable(disp_fn):
            disp_fn = getattr(module, "dispatch_fn", None)
        if not callable(disp_fn):
            raise PluginLoadError(
                f"Plugin {engine_id!r} must export a callable `dispatch(action=None, params=None)` or `dispatch_fn`."
            )

        # Build DomainEngineSpec and verify Sound-DNF `always_on_count == 0` BEFORE registration!
        compiled_signals = tuple(
            DomainSignalSpec(label=sname, pattern=pat, weight=wt)
            for sname, wt, pat in meta["signals"]
        )
        signal_spec = DomainEngineSpec(
            catalog_number=10_000,
            engine_id=engine_id,
            module_name=mod_name,
            tool_name=tool_name,
            title=meta["title"],
            summary=meta["description"],
            domain=meta["domain"],
            workflow_group=meta["group"],
            default_action=default_action,
            action_key=action_key,
            requires_scipy=meta["requires_scipy"],
            schema_attr_candidates=("OPENAI_TOOL_SCHEMA",),
            dispatcher_attr_candidates=("dispatch", "dispatch_fn"),
            signals=compiled_signals,
            canonical_probe=meta["canonical_probe"],
        )
        sound_index = _SoundDNFSignalIndex((signal_spec,), ())
        if sound_index.always_on_count > 0:
            raise PluginLoadError(
                f"Plugin {engine_id!r} rejected: {sound_index.always_on_count} signal regex(es) are always-on "
                "(violates Sound-DNF always_on_rules == 0 invariant)."
            )

        unified_spec = UnifiedEngineSpec(
            engine_id=engine_id,
            module_name=mod_name,
            tool_name=tool_name,
            title=meta["title"],
            summary=meta["description"],
            default_action=default_action,
            action_key=action_key,
            tier="plugin",
            workflow_group=meta["group"],
            domain=meta["domain"],
            requires_scipy=meta["requires_scipy"],
            schema_attr_candidates=("OPENAI_TOOL_SCHEMA",),
            dispatcher_attr_candidates=("dispatch", "dispatch_fn"),
        )
        register_plugin_engine(unified_spec, module, signal_spec=signal_spec)
        with _PLUGIN_STATE_LOCK:
            _LOADED_PLUGIN_PATHS[engine_id] = str(resolved)

        return {
            "ok": True,
            "engine_id": engine_id,
            "tool_name": tool_name,
            "title": meta["title"],
            "tier": "plugin",
            "group": meta["group"],
            "action_key": action_key,
            "default_action": default_action,
            "signals_count": len(compiled_signals),
            "always_on_count": 0,
            "requires_scipy": meta["requires_scipy"],
            "path": str(resolved),
            "sha256": file_sha256,
        }
    except Exception:
        if prev_mod is None:
            sys.modules.pop(mod_name, None)
        else:
            sys.modules[mod_name] = prev_mod
        raise


def load_plugin_directories(
    dirs: Sequence[str | Path] | None = None,
    *,
    include_env: bool = True,
    strict: bool = True,
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Discover, validate, and register drop-in ExoCore plugins across one or more directories.

    Skips files starting with `_`, non-`.py` files, and `.py` scripts that do not declare
    `EXOCORE_PLUGIN` (such as companion test files or client scripts). Always enforces
    symlink confinement and Sound-DNF zero-drift validation fail-closed.
    """
    plugin_dirs = parse_plugin_dirs(dirs, env_var="EXOCORE_PLUGIN_DIRS" if include_env else "")
    if not plugin_dirs:
        return {
            "ok": True,
            "plugin_dirs": [],
            "loaded_count": 0,
            "loaded": [],
            "skipped_non_plugins": [],
            "error_count": 0,
            "errors": [],
        }

    loaded: list[dict[str, Any]] = []
    skipped_non_plugins: list[str] = []
    errors: list[dict[str, Any]] = []

    for d in plugin_dirs:
        if not d.exists() or not d.is_dir():
            err_msg = f"Plugin directory does not exist or is not a directory: {d}"
            errors.append({"path": str(d), "error": err_msg})
            if strict:
                raise PluginLoadError(err_msg)
            continue

        resolved_dir = d.resolve(strict=True)
        for entry in sorted(resolved_dir.iterdir(), key=lambda p: p.name):
            if entry.name.startswith("_"):
                continue
            if entry.suffix.lower() != ".py":
                continue

            # Confine symlinks BEFORE checking is_file or reading AST.
            if entry.is_symlink():
                try:
                    _confine_plugin_file(entry, resolved_dir)
                except PluginLoadError as exc:
                    errors.append({"path": str(entry), "error": str(exc)})
                    if strict:
                        raise
                    continue

            if not entry.is_file():
                continue

            declares_plugin, ast_err = _file_declares_exocore_plugin(entry)
            if ast_err is not None:
                errors.append({"path": str(entry), "error": ast_err})
                if strict:
                    raise PluginLoadError(ast_err)
                continue
            if not declares_plugin:
                skipped_non_plugins.append(str(entry))
                continue

            try:
                info = load_plugin_file(
                    entry,
                    allow_overwrite=allow_overwrite,
                    allowed_dir=resolved_dir,
                )
                loaded.append(info)
            except PluginLoadError as exc:
                errors.append({"path": str(entry), "error": str(exc)})
                if strict:
                    raise

    return {
        "ok": len(errors) == 0,
        "plugin_dirs": [str(d) for d in plugin_dirs],
        "loaded_count": len(loaded),
        "loaded": loaded,
        "skipped_non_plugins": skipped_non_plugins,
        "error_count": len(errors),
        "errors": errors,
    }


def build_plugin_fuzz_targets(
    tool_filter: Sequence[str] | None = None,
    *,
    use_raw_dispatcher: bool = False,
    start_number: int = 1001,
) -> list[Any]:
    """Build `exocore.fuzzer.FuzzTarget` objects for registered plugin engines."""
    from exocore.engines import get_engine_module, get_openai_tool_schema, get_plugin_engine_specs
    from exocore.fuzzer import (
        FuzzTarget,
        _extract_schema_metadata,
        _inspect_call_style,
        _make_exocore_dispatch_wrapper,
        _schema_declares_params_object,
    )

    filter_set = {t.strip() for t in tool_filter if t.strip()} if tool_filter else None
    targets: list[FuzzTarget] = []
    for offset, spec in enumerate(get_plugin_engine_specs()):
        aliases = {spec.engine_id, spec.tool_name, spec.module_name}
        if filter_set is not None and not (aliases & filter_set):
            continue
        mod = get_engine_module(spec.engine_id)
        schema = get_openai_tool_schema(spec.engine_id)
        mode_key, modes = _extract_schema_metadata(schema)
        if not modes and spec.default_action:
            modes = (spec.default_action,)
        has_params = _schema_declares_params_object(schema)
        raw_disp = getattr(mod, "dispatch", None) or getattr(mod, "dispatch_fn", None)
        if use_raw_dispatcher and callable(raw_disp):
            disp = raw_disp
            disp_name = getattr(raw_disp, "__name__", "dispatch")
            call_style = _inspect_call_style(disp)
        else:
            disp = _make_exocore_dispatch_wrapper(spec.engine_id, spec.action_key or mode_key)
            disp_name = "dispatch_engine"
            call_style = "single_arg"
        mod_file = str(getattr(mod, "__file__", f"{spec.engine_id}.py"))
        targets.append(
            FuzzTarget(
                tool_number=start_number + offset,
                name=spec.engine_id,
                module_name=spec.module_name,
                filename=Path(mod_file).name if mod_file.endswith(".py") else f"{spec.engine_id}.py",
                file_path=mod_file,
                dispatcher=disp,
                dispatcher_name=disp_name,
                call_style=call_style,
                mode_key=spec.action_key or mode_key,
                declared_modes=modes,
                schema_valid=bool(isinstance(schema, Mapping) and schema.get("type") == "function"),
                source="exocore_plugin",
                schema_has_params=has_params,
            )
        )
    return targets


def _keyword_to_sound_regex(keyword: str) -> str:
    clean = " ".join(keyword.strip().split())
    if len(clean) < 2:
        raise PluginLoadError(f"Signal keyword {keyword!r} must be at least 2 characters long.")
    parts = [re.escape(tok) for tok in clean.split(" ")]
    body = r"\s+".join(parts)
    prefix = r"\b" if clean[0].isalnum() or clean[0] == "_" else ""
    suffix = r"\b" if clean[-1].isalnum() or clean[-1] == "_" else ""
    return f"{prefix}{body}{suffix}"


def _render_scaffold_plugin_source(
    *,
    engine_id: str,
    title: str,
    description: str,
    group: str,
    default_action: str,
    actions: tuple[str, ...],
    signals: tuple[tuple[str, float, str], ...],
    canonical_probe: str,
) -> str:
    signals_lines = "\n".join(
        f"        ({sname!r}, {wt!r}, {pat!r})," for sname, wt, pat in signals
    )
    actions_repr = repr(list(actions))
    actions_tuple_repr = repr(actions)

    return f'''"""{title} — Drop-In ExoCore Plugin Engine (`{engine_id}`).

Pure Python stdlib, deterministic, fail-closed, strict RFC-8259 JSON, zero base-weight mutation.

Copyright (c) 2026 Lazarus Lab AI. MIT License.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping

_UNSET = object()
_MAX_DEPTH = 24
_MAX_NODES = 2048
_MAX_STR_LEN = 16_384
_MAX_VALUES = 512

ENGINE_ID = {engine_id!r}
VALID_ACTIONS: tuple[str, ...] = {actions_tuple_repr}

EXOCORE_PLUGIN: dict[str, Any] = {{
    "engine_id": ENGINE_ID,
    "tool_name": ENGINE_ID,
    "title": {title!r},
    "description": {description!r},
    "action_key": "action",
    "default_action": {default_action!r},
    "group": {group!r},
    "requires_scipy": False,
    "signals": [
{signals_lines}
    ],
    "canonical_probe": {canonical_probe!r},
}}

OPENAI_TOOL_SCHEMA: dict[str, Any] = {{
    "type": "function",
    "function": {{
        "name": ENGINE_ID,
        "description": {description!r},
        "parameters": {{
            "type": "object",
            "properties": {{
                "action": {{
                    "type": "string",
                    "enum": {actions_repr},
                    "description": "Deterministic action to execute.",
                }},
                "params": {{
                    "type": "object",
                    "description": "Action parameter payload.",
                    "properties": {{
                        "values": {{
                            "type": "array",
                            "items": {{"type": "number"}},
                            "description": "Optional list of finite numbers.",
                        }},
                        "label": {{
                            "type": "string",
                            "description": "Optional short label for audit tracking.",
                        }},
                        "threshold": {{
                            "type": "number",
                            "description": "Optional finite threshold for verification.",
                        }},
                    }},
                }},
            }},
            "required": ["action"],
        }},
    }},
}}


def _fail(message: str) -> dict[str, Any]:
    return {{
        "ok": False,
        "engine": ENGINE_ID,
        "error": message,
        "base_weight_mutation": 0.0,
    }}


def _validate_finite_tree(obj: Any) -> str | None:
    """Validate bounded depth, node budget, string bounds, and strict finite numbers."""
    nodes = 0
    stack: list[tuple[Any, int]] = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if nodes > _MAX_NODES:
            return f"Input exceeds maximum node budget ({{_MAX_NODES}})."
        if depth > _MAX_DEPTH:
            return f"Input exceeds maximum nesting depth ({{_MAX_DEPTH}})."
        if isinstance(cur, float):
            if not math.isfinite(cur):
                return f"Non-finite float value rejected: {{cur!r}}"
        elif isinstance(cur, str):
            if "\\x00" in cur:
                return "NUL byte in string rejected."
            if len(cur) > _MAX_STR_LEN:
                return f"String exceeds maximum length ({{_MAX_STR_LEN}})."
        elif isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    return "Object keys must be strings."
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for elem in cur:
                stack.append((elem, depth + 1))
    return None


def _extract_finite_numbers(raw: Any, field_name: str) -> tuple[list[float] | None, str | None]:
    if raw is None:
        return [], None
    if not isinstance(raw, list):
        return None, f"Parameter '{{field_name}}' must be a list of finite numbers."
    if len(raw) > _MAX_VALUES:
        return None, f"Parameter '{{field_name}}' exceeds maximum length ({{_MAX_VALUES}})."
    out: list[float] = []
    for idx, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None, f"Parameter '{{field_name}}[{{idx}}]' must be a finite number (not bool)."
        fval = float(item)
        if not math.isfinite(fval):
            return None, f"Parameter '{{field_name}}[{{idx}}]' must be finite."
        out.append(fval)
    return out, None


def _run_action(action: str, params: dict[str, Any]) -> dict[str, Any]:
    vals, err = _extract_finite_numbers(params.get("values"), "values")
    if err is not None:
        return _fail(err)
    assert vals is not None

    raw_label = params.get("label", "")
    if raw_label is None:
        label = ""
    elif isinstance(raw_label, str):
        label = raw_label.strip()[:256]
    else:
        return _fail("Parameter 'label' must be a string.")

    raw_threshold = params.get("threshold")
    threshold: float | None = None
    if raw_threshold is not None:
        if isinstance(raw_threshold, bool) or not isinstance(raw_threshold, (int, float)):
            return _fail("Parameter 'threshold' must be a finite number.")
        tval = float(raw_threshold)
        if not math.isfinite(tval):
            return _fail("Parameter 'threshold' must be finite.")
        threshold = tval

    count = len(vals)
    total = float(math.fsum(vals)) if count else 0.0
    if not math.isfinite(total):
        return _fail("Numeric overflow while summing values.")
    mean_val = float(total / count) if count else 0.0
    if not math.isfinite(mean_val):
        return _fail("Numeric overflow while computing mean.")
    min_val = min(vals) if count else None
    max_val = max(vals) if count else None

    result: dict[str, Any] = {{
        "action": action,
        "label": label,
        "count": count,
        "sum": total,
        "mean": mean_val,
        "min": min_val,
        "max": max_val,
    }}
    if threshold is not None:
        result["threshold"] = threshold
        result["within_threshold"] = all(v <= threshold for v in vals)

    digest = hashlib.sha256(
        json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    return {{
        "ok": True,
        "engine": ENGINE_ID,
        "action": action,
        "result": result,
        "receipt_sha256": digest,
        "base_weight_mutation": 0.0,
    }}


def dispatch(action: Any = _UNSET, params: Any = _UNSET) -> dict[str, Any]:
    """Fail-closed deterministic plugin dispatcher (accepts `(action, params)` or single dict)."""
    if action is _UNSET:
        return _fail("Missing required 'action' field.")

    # Single-dict call style: dispatch({{"action": "...", "params": {{...}}}})
    if params is _UNSET and isinstance(action, Mapping):
        if "action" not in action:
            return _fail("Missing required 'action' field.")
        raw_action = action.get("action")
        raw_params = action.get("params", _UNSET)
        if raw_params is _UNSET:
            norm_params: dict[str, Any] = {{k: v for k, v in action.items() if k != "action"}}
        elif isinstance(raw_params, Mapping):
            norm_params = dict(raw_params)
        else:
            return _fail("Field 'params' must be a JSON object.")
        return dispatch(raw_action, norm_params)

    if not isinstance(action, str) or not action.strip():
        return _fail("Field 'action' must be a non-empty string.")
    act = action.strip()
    if act not in VALID_ACTIONS:
        return _fail(f"Unknown action {{act!r}}. Valid actions: {{list(VALID_ACTIONS)}}.")

    if params is _UNSET:
        pdict: dict[str, Any] = {{}}
    elif isinstance(params, Mapping):
        pdict = dict(params)
    else:
        return _fail("Field 'params' must be a JSON object.")

    tree_err = _validate_finite_tree(pdict)
    if tree_err is not None:
        return _fail(tree_err)

    return _run_action(act, pdict)
'''


def _render_scaffold_test_source(
    *,
    engine_id: str,
    default_action: str,
    actions: tuple[str, ...],
    canonical_probe: str,
) -> str:
    return f'''"""Companion pytest verification suite for ExoCore plugin `{engine_id}`.

Copyright (c) 2026 Lazarus Lab AI. MIT License.
"""
from __future__ import annotations

import json
from pathlib import Path

from exocore.engines import clear_plugin_engines, dispatch_engine
from exocore.plugins import load_plugin_file
from exocore.router import ExoCoreRouter

PLUGIN_PATH = Path(__file__).resolve().parent / "{engine_id}.py"


def test_{engine_id}_plugin_e2e() -> None:
    try:
        loaded = load_plugin_file(PLUGIN_PATH)
        assert loaded["ok"] is True
        assert loaded["engine_id"] == {engine_id!r}
        assert loaded["always_on_count"] == 0

        router = ExoCoreRouter()
        assert router.always_on_rules == 0
        route = router.route({canonical_probe!r})
        assert route.casual_fast_path is False
        assert route.top_engine == {engine_id!r}

        casual = router.route("Hey there! How is your morning going?")
        assert casual.casual_fast_path is True
        assert casual.casual_drift == 0.0

        for act in {actions!r}:
            res = dispatch_engine({engine_id!r}, act, {{"values": [1.0, 2.5, 4.5], "threshold": 5.0}})
            assert res["ok"] is True, res
            assert res["base_weight_mutation"] == 0.0
            json.dumps(res, allow_nan=False)

        # Fail-closed validation checks
        for bad in ("", "   ", "__unknown_action__", {{}}, {{"action": ""}}, {{"action": {default_action!r}, "params": "bad"}}):
            err = dispatch_engine({engine_id!r}, bad)
            assert err["ok"] is False
            json.dumps(err, allow_nan=False)

        nan_err = dispatch_engine({engine_id!r}, {default_action!r}, {{"values": [float("nan")]}})
        assert nan_err["ok"] is False
        json.dumps(nan_err, allow_nan=False)
    finally:
        clear_plugin_engines()
'''


def scaffold_engine_file(
    engine_id: str,
    out_dir: str | Path,
    *,
    description: str | None = None,
    group: str = "custom",
    default_action: str = "analyze",
    extra_actions: Sequence[str] = ("verify",),
    signal_keywords: Sequence[str] | None = None,
    with_test: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate a clean, MIT-licensed, zero-external-dep, Sound-DNF-safe plugin engine `.py` file."""
    if not isinstance(engine_id, str) or not _ENGINE_ID_RE.match(engine_id):
        raise PluginLoadError(
            f"Invalid engine_id {engine_id!r}: must match ^[a-z][a-z0-9_]{{1,62}}$."
        )

    from exocore.engines import ENGINE_BY_ID, ENGINE_BY_TOOL_NAME, _ENGINE_ALIASES
    from exocore.engines.domain_catalog import DomainEngineSpec, DomainSignalSpec
    from exocore.router import _SoundDNFSignalIndex

    if engine_id in ENGINE_BY_ID or engine_id in _ENGINE_ALIASES or engine_id in ENGINE_BY_TOOL_NAME:
        raise PluginLoadError(f"engine_id {engine_id!r} collides with a built-in ExoCore engine.")

    if not isinstance(group, str) or not group.strip():
        raise PluginLoadError("group must be a non-empty string.")
    clean_group = group.strip()

    if not isinstance(default_action, str) or not _ACTION_NAME_RE.match(default_action.strip()):
        raise PluginLoadError(f"Invalid default_action {default_action!r}.")
    clean_default = default_action.strip()

    actions_list: list[str] = [clean_default]
    for raw_act in extra_actions:
        if not isinstance(raw_act, str) or not raw_act.strip():
            continue
        act_clean = raw_act.strip()
        if not _ACTION_NAME_RE.match(act_clean):
            raise PluginLoadError(f"Invalid action name {act_clean!r}.")
        if act_clean not in actions_list:
            actions_list.append(act_clean)
    actions_tuple = tuple(actions_list)

    title = engine_id.replace("_", " ").title()
    clean_desc = (
        description.strip()
        if isinstance(description, str) and description.strip()
        else f"Deterministic custom ExoCore plugin engine for {title}."
    )

    signals_list: list[tuple[str, float, str]] = [
        ("explicit_engine_id", 3.5, rf"\b{re.escape(engine_id)}\b"),
    ]
    spaced = engine_id.replace("_", " ")
    if " " in spaced and len(spaced) >= 6:
        signals_list.append(("engine_phrase", 3.0, _keyword_to_sound_regex(spaced)))

    if signal_keywords is not None:
        for idx, kw in enumerate(signal_keywords):
            if not isinstance(kw, str) or not kw.strip():
                continue
            pat = _keyword_to_sound_regex(kw)
            signals_list.append((f"keyword_{idx + 1}", 3.0, pat))

    # Pre-verify Sound-DNF zero-drift invariant (`always_on_count == 0`).
    compiled_check = tuple(
        DomainSignalSpec(label=sname, pattern=re.compile(pat, re.IGNORECASE), weight=wt)
        for sname, wt, pat in signals_list
    )
    probe_spec = DomainEngineSpec(
        catalog_number=10_000,
        engine_id=engine_id,
        module_name=f"scaffold_{engine_id}",
        tool_name=engine_id,
        title=title,
        summary=clean_desc,
        domain=engine_id,
        workflow_group=clean_group,
        default_action=clean_default,
        action_key="action",
        requires_scipy=False,
        schema_attr_candidates=("OPENAI_TOOL_SCHEMA",),
        dispatcher_attr_candidates=("dispatch",),
        signals=compiled_check,
        canonical_probe="",
    )
    sound_idx = _SoundDNFSignalIndex((probe_spec,), ())
    if sound_idx.always_on_count > 0:
        raise PluginLoadError(
            f"Generated signals for {engine_id!r} contain {sound_idx.always_on_count} always-on regex(es)."
        )

    kw_phrase = (
        f" for {signal_keywords[0].strip()}"
        if signal_keywords and isinstance(signal_keywords[0], str) and signal_keywords[0].strip()
        else ""
    )
    canonical_probe = f"Run {engine_id} {clean_default}{kw_phrase}."

    plugin_src = _render_scaffold_plugin_source(
        engine_id=engine_id,
        title=title,
        description=clean_desc,
        group=clean_group,
        default_action=clean_default,
        actions=actions_tuple,
        signals=tuple(signals_list),
        canonical_probe=canonical_probe,
    )
    # Self-verify generated syntax before writing any file.
    ast.parse(plugin_src, filename=f"{engine_id}.py")

    test_src: str | None = None
    if with_test:
        test_src = _render_scaffold_test_source(
            engine_id=engine_id,
            default_action=clean_default,
            actions=actions_tuple,
            canonical_probe=canonical_probe,
        )
        ast.parse(test_src, filename=f"test_{engine_id}.py")

    target_dir = Path(out_dir).expanduser().resolve()
    plugin_path = target_dir / f"{engine_id}.py"
    test_path = target_dir / f"test_{engine_id}.py"

    if not overwrite:
        if plugin_path.exists():
            raise FileExistsError(f"Plugin file already exists (pass --overwrite to replace): {plugin_path}")
        if with_test and test_path.exists():
            raise FileExistsError(f"Test file already exists (pass --overwrite to replace): {test_path}")

    target_dir.mkdir(parents=True, exist_ok=True)
    plugin_path.write_text(plugin_src, encoding="utf-8")
    if with_test and test_src is not None:
        test_path.write_text(test_src, encoding="utf-8")

    dir_display = str(target_dir)
    commands: dict[str, str] = {
        "list_engines": f"exocore list-engines --plugin-dir {dir_display} --tier plugin",
        "dispatch": (
            f"exocore dispatch --plugin-dir {dir_display} --engine {engine_id} "
            f"--action {clean_default} --params '{{\"values\": [1.0, 2.0, 3.0]}}'"
        ),
        "fuzz": f"exocore fuzz --plugin-dir {dir_display} --engines {engine_id}",
        "serve": f"exocore serve --plugin-dir {dir_display}",
    }
    if with_test:
        commands["pytest"] = f"pytest -q {test_path}"

    return {
        "ok": True,
        "engine_id": engine_id,
        "plugin_path": str(plugin_path),
        "test_path": str(test_path) if with_test else None,
        "actions": list(actions_tuple),
        "default_action": clean_default,
        "group": clean_group,
        "signals_count": len(signals_list),
        "always_on_count": 0,
        "commands": commands,
    }


__all__ = [
    "PluginLoadError",
    "build_plugin_fuzz_targets",
    "load_plugin_directories",
    "load_plugin_file",
    "parse_plugin_dirs",
    "scaffold_engine_file",
    "validate_openai_tool_schema",
]
