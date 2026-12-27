"""Plumb: lightweight pure-Python architecture conformance engine (PEP 562 lazy facade)."""

from __future__ import annotations

import importlib
from typing import Any

from plumb._version import __version__

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BASELINE_SCHEMA_VERSION": ("plumb.core.baseline", "BASELINE_SCHEMA_VERSION"),
    "BUILTIN_EXTRACTORS": ("plumb.app.builtin", "BUILTIN_EXTRACTORS"),
    "BUILTIN_GRAPH_SOURCES": ("plumb.facts.graphs", "BUILTIN_GRAPH_SOURCES"),
    "BUILTIN_QUERIES": ("plumb.app.builtin", "BUILTIN_QUERIES"),
    "BUILTIN_RULE_FACTORIES": ("plumb.app.builtin", "BUILTIN_RULE_FACTORIES"),
    "DEAD_RULE_CODE": ("plumb.core.model", "DEAD_RULE_CODE"),
    "DEFAULT_EXCLUDED_DIRS": ("plumb.core.scanner", "DEFAULT_EXCLUDED_DIRS"),
    "GOVERNANCE_CODES": ("plumb.core.model", "GOVERNANCE_CODES"),
    "STALE_CONFIG_CODE": ("plumb.core.model", "STALE_CONFIG_CODE"),
    "UNUSED_SUPPRESSION_CODE": ("plumb.core.model", "UNUSED_SUPPRESSION_CODE"),
    "BaselineEntry": ("plumb.core.model", "BaselineEntry"),
    "Diagnostic": ("plumb.core.model", "Diagnostic"),
    "Edge": ("plumb.core.graph", "Edge"),
    "EmptyBehavior": ("plumb.core.model", "EmptyBehavior"),
    "Extractor": ("plumb.core.model", "Extractor"),
    "FactReader": ("plumb.core.model", "FactReader"),
    "FactStore": ("plumb.core.store", "FactStore"),
    "FileEntry": ("plumb.core.model", "FileEntry"),
    "FileScope": ("plumb.core.model", "FileScope"),
    "GraphSource": ("plumb.core.graph", "GraphSource"),
    "Inventory": ("plumb.core.model", "Inventory"),
    "LoadedConfig": ("plumb.app.config", "LoadedConfig"),
    "PlumbConfigError": ("plumb.core.glob", "PlumbConfigError"),
    "PlumbEngine": ("plumb.core.engine", "PlumbEngine"),
    "Query": ("plumb.core.model", "Query"),
    "RelationGraph": ("plumb.core.graph", "RelationGraph"),
    "Rule": ("plumb.core.model", "Rule"),
    "RuleScope": ("plumb.core.model", "RuleScope"),
    "RuleStats": ("plumb.core.model", "RuleStats"),
    "RunOptions": ("plumb.core.engine", "RunOptions"),
    "RunResult": ("plumb.core.model", "RunResult"),
    "ScanDecision": ("plumb.core.scanner", "ScanDecision"),
    "ScanOptions": ("plumb.core.scanner", "ScanOptions"),
    "Severity": ("plumb.core.model", "Severity"),
    "Suppression": ("plumb.core.model", "Suppression"),
    "ViolationBaseline": ("plumb.core.model", "ViolationBaseline"),
    "apply_baseline": ("plumb.core.baseline", "apply_baseline"),
    "baseline_from_diagnostics": ("plumb.core.baseline", "baseline_from_diagnostics"),
    "build_default_engine": ("plumb.app.builtin", "build_default_engine"),
    "detect_sparse_roots": ("plumb.core.scanner", "detect_sparse_roots"),
    "diagnostic_fingerprint": ("plumb.core.baseline", "diagnostic_fingerprint"),
    "explain_path": ("plumb.core.scanner", "explain_path"),
    "extractor": ("plumb.core.engine", "extractor"),
    "find_cycles": ("plumb.core.graph", "find_cycles"),
    "format_dot": ("plumb.app.reporters", "format_dot"),
    "format_json": ("plumb.app.reporters", "format_json"),
    "format_mermaid": ("plumb.app.reporters", "format_mermaid"),
    "format_sarif": ("plumb.app.reporters", "format_sarif"),
    "format_text": ("plumb.app.reporters", "format_text"),
    "load_baseline": ("plumb.core.baseline", "load_baseline"),
    "load_config_into_engine": ("plumb.app.config", "load_config_into_engine"),
    "load_scan_config": ("plumb.app.config", "load_scan_config"),
    "project_graph": ("plumb.core.graph", "project_graph"),
    "query": ("plumb.core.engine", "query"),
    "repo_rule": ("plumb.core.engine", "repo_rule"),
    "run_config": ("plumb.app.config", "run_config"),
    "run_rules": ("plumb.core.engine", "run_rules"),
    "save_baseline": ("plumb.core.baseline", "save_baseline"),
    "scan_files": ("plumb.core.scanner", "scan_files"),
    "scan_repo": ("plumb.core.scanner", "scan_repo"),
    "shortest_path": ("plumb.core.graph", "shortest_path"),
    "shrink_baseline": ("plumb.core.baseline", "shrink_baseline"),
    "tarjan_scc": ("plumb.core.graph", "tarjan_scc"),
}

__all__ = ["__version__", *sorted(_LAZY_EXPORTS)]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'plumb' has no attribute {name!r}")
    mod_name, attr_name = target
    val = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
