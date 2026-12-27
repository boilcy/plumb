"""Registry of built-in extractors, queries, graph sources, and rule factories."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

from plumb.core.engine import PlumbEngine
from plumb.core.graph import GraphSource
from plumb.core.model import Extractor, Query, Rule
from plumb.facts.cpp import CPP_MODULE
from plumb.facts.graphs import (
    BUILTIN_GRAPH_SOURCES,
    CPP_GRAPH_QUERY,
    PYPROJECT_GRAPH_QUERY,
    PYTHON_GRAPH_QUERY,
)
from plumb.facts.justfile import JUSTFILE
from plumb.facts.markdown import MARKDOWN
from plumb.facts.python import PYTHON_AST, PYTHON_MODULE
from plumb.facts.structured import JSON_DOC, TOML_DOC, YAML_DOC
from plumb.rules import config_glob, cpp_bases, docs, fs, integrity, python_calls, text
from plumb.rules.graph import make_graph_rule_factories

BUILTIN_EXTRACTORS: tuple[Extractor[Any], ...] = (
    PYTHON_AST,
    CPP_MODULE,
    MARKDOWN,
    JUSTFILE,
    TOML_DOC,
    JSON_DOC,
    YAML_DOC,
)

BUILTIN_QUERIES: tuple[Query[Any, Any], ...] = (
    PYTHON_MODULE,
    PYTHON_GRAPH_QUERY,
    CPP_GRAPH_QUERY,
    PYPROJECT_GRAPH_QUERY,
)

_NON_GRAPH_FACTORIES: Mapping[str, Callable[..., Rule]] = MappingProxyType(
    {
        **text.RULE_FACTORIES,
        **python_calls.RULE_FACTORIES,
        **cpp_bases.RULE_FACTORIES,
        **docs.RULE_FACTORIES,
        **fs.RULE_FACTORIES,
        **integrity.RULE_FACTORIES,
        **config_glob.RULE_FACTORIES,
    }
)


def make_builtin_rule_factories(
    graph_sources: Mapping[str, GraphSource],
) -> Mapping[str, Callable[..., Rule]]:
    """Build the full built-in rule factory map bound to ``graph_sources``."""
    return MappingProxyType({**make_graph_rule_factories(graph_sources), **_NON_GRAPH_FACTORIES})


BUILTIN_RULE_FACTORIES: Mapping[str, Callable[..., Rule]] = make_builtin_rule_factories(
    MappingProxyType({src.name: src for src in BUILTIN_GRAPH_SOURCES})
)


def build_default_engine() -> PlumbEngine:
    """Create a PlumbEngine pre-populated with all built-in descriptors and rule factories."""
    engine = PlumbEngine()
    for ext in BUILTIN_EXTRACTORS:
        engine.register_extractor(ext)
    for q in BUILTIN_QUERIES:
        engine.register_query(q)
    for src in BUILTIN_GRAPH_SOURCES:
        engine.register_graph_source(src)
    for rule_type, factory in make_builtin_rule_factories(engine.graph_sources).items():
        engine.register_rule_factory(rule_type, factory)
    return engine
