"""TOML configuration parser and repository-local Python plugin loader for plumb."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
import hashlib
import importlib
import importlib.util
import inspect
from pathlib import Path
import sys
import tomllib
from types import MappingProxyType, ModuleType
from typing import Any

from plumb.core.engine import PlumbConfigError, PlumbEngine
from plumb.core.types import Derived, Extractor, Rule, Suppression

_EMPTY_FACTORIES: Mapping[str, Callable[..., Rule]] = MappingProxyType({})
_VALID_TOP_LEVEL_KEYS = frozenset({"plumb", "rules", "suppressions"})
_VALID_PLUMB_KEYS = frozenset(
    {"exclude_dirs", "extra_exclude_dirs", "plugins", "strict_suppressions", "detect_sparse"}
)
_VALID_SUPPRESSION_KEYS = frozenset({"code", "path_glob", "reason"})
_RESERVED_RULE_KEYS = frozenset(
    {"id", "code", "type", "description", "rationale", "fix_hint", "params"}
)
_OPTIONAL_RULE_META = ("description", "rationale", "fix_hint")


@dataclass(frozen=True, slots=True)
class ScanConfig:
    """Scan-only settings loaded from plumb.toml without executing plugins or rules."""

    config_path: Path | None
    exclude_dirs: tuple[str, ...] | None
    extra_exclude_dirs: tuple[str, ...]
    detect_sparse: bool


@dataclass(frozen=True, slots=True)
class LoadedConfig:
    """Normalized settings loaded from plumb.toml (or defaults when absent)."""

    config_path: Path | None
    exclude_dirs: tuple[str, ...] | None
    extra_exclude_dirs: tuple[str, ...]
    strict_suppressions: bool
    detect_sparse: bool
    suppressions: tuple[Suppression, ...]
    plugins: tuple[str, ...]


def _resolve_config_path(repo_root: Path, config_path: Path | None) -> Path | None:
    if config_path is not None:
        if config_path.is_absolute():
            if not config_path.is_file():
                raise PlumbConfigError(f"Config file not found: {config_path}")
            return config_path.resolve()
        if config_path.is_file():
            return config_path.resolve()
        candidate = repo_root / config_path
        if candidate.is_file():
            return candidate.resolve()
        raise PlumbConfigError(f"Config file not found: {config_path}")

    default_path = repo_root / "plumb.toml"
    if default_path.is_file():
        return default_path.resolve()
    return None


def _parse_str_list(
    table: Mapping[str, Any],
    key: str,
    *,
    context: str,
    allow_empty_items: bool = False,
) -> tuple[str, ...]:
    value = table[key]
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise PlumbConfigError(f"{context}.{key} must be a list of strings")
    if not allow_empty_items and any(not v.strip() for v in value):
        raise PlumbConfigError(f"{context}.{key} must not contain empty strings")
    return tuple(value)


def _parse_bool(table: Mapping[str, Any], key: str, *, default: bool, context: str) -> bool:
    if key not in table:
        return default
    value = table[key]
    if not isinstance(value, bool):
        raise PlumbConfigError(f"{context}.{key} must be a boolean")
    return value


def _load_plugin_module(
    spec_str: str,
    repo_root: Path,
    *,
    config_dir: Path | None = None,
) -> ModuleType:
    repo_root_str = str(repo_root)
    added_to_path = False
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
        added_to_path = True

    try:
        is_file_spec = spec_str.endswith(".py") or "/" in spec_str or "\\" in spec_str
        if is_file_spec:
            raw_path = Path(spec_str)
            if raw_path.is_absolute():
                plugin_path = raw_path.resolve()
            else:
                plugin_path = (repo_root / raw_path).resolve()
                if config_dir is not None:
                    config_candidate = (config_dir / raw_path).resolve()
                    if config_candidate.is_file():
                        plugin_path = config_candidate
            if not plugin_path.is_file():
                raise PlumbConfigError(f"Plugin file not found: {spec_str!r} ({plugin_path})")
            digest = hashlib.sha256(str(plugin_path).encode("utf-8")).hexdigest()[:12]
            mod_name = f"_plumb_plugin_{plugin_path.stem}_{digest}"
            spec = importlib.util.spec_from_file_location(mod_name, plugin_path)
            if spec is None or spec.loader is None:
                raise PlumbConfigError(f"Unable to load plugin spec from {plugin_path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            try:
                spec.loader.exec_module(module)
            except Exception as exc:
                sys.modules.pop(mod_name, None)
                raise PlumbConfigError(f"Failed to execute plugin {spec_str!r}: {exc}") from exc
            return module

        importlib.invalidate_caches()
        try:
            return importlib.import_module(spec_str)
        except Exception as exc:
            raise PlumbConfigError(f"Failed to import plugin {spec_str!r}: {exc}") from exc
    finally:
        if added_to_path:
            try:
                sys.path.remove(repo_root_str)
            except ValueError:
                pass


def _register_plugin(
    engine: PlumbEngine,
    spec_str: str,
    repo_root: Path,
    factories: dict[str, Callable[..., Rule]],
    *,
    config_dir: Path | None = None,
) -> None:
    module = _load_plugin_module(spec_str, repo_root, config_dir=config_dir)

    extra_factories = getattr(module, "RULE_FACTORIES", None)
    if extra_factories is not None:
        if not isinstance(extra_factories, Mapping):
            raise PlumbConfigError(f"Plugin {spec_str!r}: RULE_FACTORIES must be a mapping")
        for name, fn in extra_factories.items():
            if not isinstance(name, str) or not callable(fn):
                raise PlumbConfigError(
                    f"Plugin {spec_str!r}: RULE_FACTORIES entries must map str -> callable"
                )
            factories[name] = fn

    register_fn = getattr(module, "register", None)
    if callable(register_fn):
        try:
            register_fn(engine)
        except PlumbConfigError:
            raise
        except Exception as exc:
            raise PlumbConfigError(f"Plugin {spec_str!r} register(engine) failed: {exc}") from exc
        return

    found_any = extra_factories is not None
    extractors = getattr(module, "EXTRACTORS", None)
    if extractors is not None:
        found_any = True
        for ext in extractors:
            if not isinstance(ext, Extractor):
                raise PlumbConfigError(
                    f"Plugin {spec_str!r}: EXTRACTORS entries must be Extractor instances"
                )
            engine.register_extractor(ext)

    derived_items = getattr(module, "DERIVED", None)
    if derived_items is not None:
        found_any = True
        for pred in derived_items:
            if not isinstance(pred, Derived):
                raise PlumbConfigError(
                    f"Plugin {spec_str!r}: DERIVED entries must be Derived instances"
                )
            engine.register_derived(pred)

    rules = getattr(module, "RULES", None)
    if rules is not None:
        found_any = True
        for rule in rules:
            if not isinstance(rule, Rule):
                raise PlumbConfigError(f"Plugin {spec_str!r}: RULES entries must be Rule instances")
            engine.register_rule(rule)

    if not found_any:
        raise PlumbConfigError(
            f"Plugin {spec_str!r} must define register(engine) or at least one of "
            "EXTRACTORS, DERIVED, RULES, RULE_FACTORIES"
        )


def _instantiate_rule(
    idx: int,
    item: Any,
    factories: Mapping[str, Callable[..., Rule]],
) -> Rule:
    ctx = f"rules[{idx}]"
    if not isinstance(item, dict):
        raise PlumbConfigError(f"{ctx} must be a table")

    for req_key in ("id", "code", "type"):
        val = item.get(req_key)
        if not isinstance(val, str) or not val.strip():
            raise PlumbConfigError(f"{ctx}.{req_key} is required and must be a non-empty string")

    rule_id: str = item["id"].strip()
    rule_code: str = item["code"].strip()
    rule_type: str = item["type"].strip()

    factory = factories.get(rule_type)
    if factory is None:
        available = ", ".join(sorted(factories)) or "(none)"
        raise PlumbConfigError(
            f"{ctx} ({rule_id!r}): unknown rule type {rule_type!r}; available: {available}"
        )

    meta_overrides: dict[str, str] = {}
    for meta_key in _OPTIONAL_RULE_META:
        if meta_key in item:
            meta_val = item[meta_key]
            if not isinstance(meta_val, str):
                raise PlumbConfigError(f"{ctx}.{meta_key} must be a string")
            meta_overrides[meta_key] = meta_val

    flat_params = {k: v for k, v in item.items() if k not in _RESERVED_RULE_KEYS}
    nested_params: dict[str, Any] = {}
    if "params" in item:
        raw_params = item["params"]
        if not isinstance(raw_params, dict):
            raise PlumbConfigError(f"{ctx}.params must be a table")
        overlap = set(raw_params) & set(flat_params)
        if overlap:
            names = ", ".join(sorted(overlap))
            raise PlumbConfigError(
                f"{ctx} ({rule_id!r}): parameter(s) specified both inline and in params: {names}"
            )
        nested_params = dict(raw_params)

    sig = inspect.signature(factory)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    call_kwargs: dict[str, Any] = {"id": rule_id, "code": rule_code}
    post_meta: dict[str, str] = {}
    for meta_key, meta_val in meta_overrides.items():
        if accepts_var_kw or meta_key in sig.parameters:
            call_kwargs[meta_key] = meta_val
        else:
            post_meta[meta_key] = meta_val

    call_kwargs.update(flat_params)
    call_kwargs.update(nested_params)

    try:
        rule = factory(**call_kwargs)
    except PlumbConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise PlumbConfigError(
            f"{ctx} ({rule_id!r}, type={rule_type!r}): invalid rule parameters: {exc}"
        ) from exc

    if not isinstance(rule, Rule):
        raise PlumbConfigError(
            f"{ctx} ({rule_id!r}, type={rule_type!r}): factory did not return a Rule"
        )

    if post_meta:
        rule = replace(rule, **post_meta)
    return rule


def _parse_suppressions(raw_list: Any) -> tuple[Suppression, ...]:
    if not isinstance(raw_list, list):
        raise PlumbConfigError("suppressions must be an array of tables")

    out: list[Suppression] = []
    for idx, item in enumerate(raw_list):
        ctx = f"suppressions[{idx}]"
        if not isinstance(item, dict):
            raise PlumbConfigError(f"{ctx} must be a table")
        unknown_sup = sorted(set(item) - _VALID_SUPPRESSION_KEYS)
        if unknown_sup:
            raise PlumbConfigError(f"{ctx}: unknown key(s): {', '.join(unknown_sup)}")
        code = item.get("code")
        path_glob = item.get("path_glob")
        reason = item.get("reason")
        if not isinstance(code, str) or not code.strip():
            raise PlumbConfigError(f"{ctx}.code is required and must be a non-empty string")
        if not isinstance(path_glob, str) or not path_glob.strip():
            raise PlumbConfigError(f"{ctx}.path_glob is required and must be a non-empty string")
        if not isinstance(reason, str) or not reason.strip():
            raise PlumbConfigError(f"{ctx}.reason is required and must be a non-empty string")
        out.append(
            Suppression(
                code=code.strip(),
                path_glob=path_glob.strip(),
                reason=reason.strip(),
            )
        )
    return tuple(out)


def _read_config_tables(
    resolved_root: Path,
    config_path: Path | None,
) -> tuple[Path | None, dict[str, Any], dict[str, Any]]:
    resolved_config = _resolve_config_path(resolved_root, config_path)
    if resolved_config is None:
        return None, {}, {}

    try:
        raw = tomllib.loads(resolved_config.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise PlumbConfigError(f"Failed to parse {resolved_config}: {exc}") from exc

    unknown_top = sorted(set(raw) - _VALID_TOP_LEVEL_KEYS)
    if unknown_top:
        raise PlumbConfigError(
            f"Unknown top-level key(s) in {resolved_config}: {', '.join(unknown_top)}"
        )

    plumb_tbl = raw.get("plumb", {})
    if not isinstance(plumb_tbl, dict):
        raise PlumbConfigError("[plumb] must be a table")

    unknown_plumb = sorted(set(plumb_tbl) - _VALID_PLUMB_KEYS)
    if unknown_plumb:
        raise PlumbConfigError(f"Unknown key(s) in [plumb]: {', '.join(unknown_plumb)}")

    return resolved_config, raw, plumb_tbl


def _parse_scan_config(
    resolved_config: Path | None,
    plumb_tbl: Mapping[str, Any],
) -> ScanConfig:
    exclude_dirs = (
        _parse_str_list(plumb_tbl, "exclude_dirs", context="[plumb]")
        if "exclude_dirs" in plumb_tbl
        else None
    )
    extra_exclude_dirs = (
        _parse_str_list(plumb_tbl, "extra_exclude_dirs", context="[plumb]")
        if "extra_exclude_dirs" in plumb_tbl
        else ()
    )
    detect_sparse = _parse_bool(plumb_tbl, "detect_sparse", default=False, context="[plumb]")
    return ScanConfig(
        config_path=resolved_config,
        exclude_dirs=exclude_dirs,
        extra_exclude_dirs=extra_exclude_dirs,
        detect_sparse=detect_sparse,
    )


def load_scan_config(
    repo_root: Path,
    *,
    config_path: Path | None = None,
) -> ScanConfig:
    """Load [plumb] scan settings without importing plugins or instantiating rules."""
    resolved_root = repo_root.resolve()
    resolved_config, _raw, plumb_tbl = _read_config_tables(resolved_root, config_path)
    if resolved_config is None:
        return ScanConfig(
            config_path=None,
            exclude_dirs=None,
            extra_exclude_dirs=(),
            detect_sparse=False,
        )
    return _parse_scan_config(resolved_config, plumb_tbl)


def load_config_into_engine(
    engine: PlumbEngine,
    repo_root: Path,
    *,
    config_path: Path | None = None,
    rule_factories: Mapping[str, Callable[..., Rule]] = _EMPTY_FACTORIES,
) -> LoadedConfig:
    """Load plumb.toml settings, plugins, declarative rules, and suppressions into engine."""
    resolved_root = repo_root.resolve()
    resolved_config, raw, plumb_tbl = _read_config_tables(resolved_root, config_path)
    if resolved_config is None:
        return LoadedConfig(
            config_path=None,
            exclude_dirs=None,
            extra_exclude_dirs=(),
            strict_suppressions=False,
            detect_sparse=False,
            suppressions=(),
            plugins=(),
        )

    scan = _parse_scan_config(resolved_config, plumb_tbl)
    plugins = (
        _parse_str_list(plumb_tbl, "plugins", context="[plumb]") if "plugins" in plumb_tbl else ()
    )
    strict_suppressions = _parse_bool(
        plumb_tbl, "strict_suppressions", default=False, context="[plumb]"
    )

    factories = dict(rule_factories)
    for plugin_spec in plugins:
        _register_plugin(
            engine,
            plugin_spec,
            resolved_root,
            factories,
            config_dir=resolved_config.parent,
        )

    rules_raw = raw.get("rules", [])
    if not isinstance(rules_raw, list):
        raise PlumbConfigError("rules must be an array of tables")
    for idx, item in enumerate(rules_raw):
        rule = _instantiate_rule(idx, item, factories)
        engine.register_rule(rule)

    suppressions = _parse_suppressions(raw.get("suppressions", []))

    return LoadedConfig(
        config_path=scan.config_path,
        exclude_dirs=scan.exclude_dirs,
        extra_exclude_dirs=scan.extra_exclude_dirs,
        strict_suppressions=strict_suppressions,
        detect_sparse=scan.detect_sparse,
        suppressions=suppressions,
        plugins=plugins,
    )
