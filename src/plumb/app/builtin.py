"""Registry of built-in extractors, derived predicates, and rule factories."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

from plumb.core.engine import PlumbEngine
from plumb.core.types import Derived, Extractor, Rule
from plumb.derived.graph import PYTHON_IMPORT_GRAPH_DERIVED
from plumb.extractors.cpp import CPP_MODULE_EXTRACTOR
from plumb.extractors.fs import FS_STAT_EXTRACTOR
from plumb.extractors.justfile import JUSTFILE_EXTRACTOR
from plumb.extractors.markdown import MARKDOWN_EXTRACTOR
from plumb.extractors.python import PYTHON_MODULE_EXTRACTOR
from plumb.extractors.structured import JSON_EXTRACTOR, TOML_EXTRACTOR, YAML_EXTRACTOR
from plumb.rules import config_policy as config_policy_rules
from plumb.rules import cpp_boundaries as cpp_boundary_rules
from plumb.rules import docs as docs_rules
from plumb.rules import fs_layout as fs_layout_rules
from plumb.rules import integrity as integrity_rules
from plumb.rules import python_imports as python_import_rules

BUILTIN_EXTRACTORS: tuple[Extractor[Any], ...] = (
    PYTHON_MODULE_EXTRACTOR,
    MARKDOWN_EXTRACTOR,
    JUSTFILE_EXTRACTOR,
    TOML_EXTRACTOR,
    JSON_EXTRACTOR,
    YAML_EXTRACTOR,
    FS_STAT_EXTRACTOR,
    CPP_MODULE_EXTRACTOR,
)

BUILTIN_DERIVED: tuple[Derived[Any], ...] = (PYTHON_IMPORT_GRAPH_DERIVED,)

BUILTIN_RULE_FACTORIES: Mapping[str, Callable[..., Rule]] = MappingProxyType(
    {
        **python_import_rules.RULE_FACTORIES,
        **docs_rules.RULE_FACTORIES,
        **fs_layout_rules.RULE_FACTORIES,
        **integrity_rules.RULE_FACTORIES,
        **config_policy_rules.RULE_FACTORIES,
        **cpp_boundary_rules.RULE_FACTORIES,
    }
)


def build_default_engine() -> PlumbEngine:
    """Create a PlumbEngine pre-populated with all built-in extractors and derived predicates."""
    engine = PlumbEngine()
    for ext in BUILTIN_EXTRACTORS:
        engine.register_extractor(ext)
    for pred in BUILTIN_DERIVED:
        engine.register_derived(pred)
    return engine
