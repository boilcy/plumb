"""Additive Python plugin loader for consumer-local extractors, queries, sources, and rules."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import importlib
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

from plumb.core.engine import PlumbEngine
from plumb.core.glob import PlumbConfigError
from plumb.core.graph import GraphSource
from plumb.core.model import Extractor, Query, Rule


def _load_plugin_module(
    spec_str: str, repo_root: Path, *, config_dir: Path | None = None
) -> ModuleType:
    repo_str = str(repo_root)
    added = False
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
        added = True
    try:
        if spec_str.endswith(".py") or "/" in spec_str or "\\" in spec_str:
            raw = Path(spec_str)
            if raw.is_absolute():
                plugin_path = raw.resolve()
            else:
                cfg_cand = (config_dir / raw).resolve() if config_dir is not None else None
                plugin_path = (
                    cfg_cand
                    if cfg_cand is not None and cfg_cand.is_file()
                    else (repo_root / raw).resolve()
                )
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
        if added:
            try:
                sys.path.remove(repo_str)
            except ValueError:
                pass


def load_plugin(
    engine: PlumbEngine,
    spec_str: str,
    repo_root: Path,
    *,
    config_dir: Path | None = None,
) -> None:
    """Load a Python plugin additively (register(engine) + declarative exports)."""
    module = _load_plugin_module(spec_str, repo_root, config_dir=config_dir)
    found = False

    register_fn = getattr(module, "register", None)
    if callable(register_fn):
        found = True
        try:
            register_fn(engine)
        except PlumbConfigError:
            raise
        except Exception as exc:
            raise PlumbConfigError(f"Plugin {spec_str!r} register(engine) failed: {exc}") from exc

    if (extractors := getattr(module, "EXTRACTORS", None)) is not None:
        found = True
        for ext in extractors:
            if not isinstance(ext, Extractor):
                raise PlumbConfigError(f"Plugin {spec_str!r}: EXTRACTORS must contain Extractor")
            engine.register_extractor(ext)

    if (queries := getattr(module, "QUERIES", None)) is not None:
        found = True
        for q in queries:
            if not isinstance(q, Query):
                raise PlumbConfigError(f"Plugin {spec_str!r}: QUERIES must contain Query")
            engine.register_query(q)

    if (sources := getattr(module, "GRAPH_SOURCES", None)) is not None:
        found = True
        for src in sources:
            if not isinstance(src, GraphSource):
                raise PlumbConfigError(
                    f"Plugin {spec_str!r}: GRAPH_SOURCES must contain GraphSource"
                )
            engine.register_graph_source(src)

    if (factories := getattr(module, "RULE_FACTORIES", None)) is not None:
        found = True
        if not isinstance(factories, Mapping):
            raise PlumbConfigError(f"Plugin {spec_str!r}: RULE_FACTORIES must be a mapping")
        for name, fn in factories.items():
            if not isinstance(name, str) or not callable(fn):
                raise PlumbConfigError(
                    f"Plugin {spec_str!r}: RULE_FACTORIES must map str -> callable"
                )
            engine.register_rule_factory(name, fn)

    if (rules := getattr(module, "RULES", None)) is not None:
        found = True
        for rule in rules:
            if not isinstance(rule, Rule):
                raise PlumbConfigError(f"Plugin {spec_str!r}: RULES must contain Rule")
            engine.register_rule(rule)

    if not found:
        raise PlumbConfigError(
            f"Plugin {spec_str!r} must define register(engine) or at least one of "
            "EXTRACTORS, QUERIES, GRAPH_SOURCES, RULE_FACTORIES, RULES"
        )
