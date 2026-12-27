"""Plumb: lightweight pure-Python architecture conformance engine."""

from __future__ import annotations

from plumb._version import __version__
from plumb.app.builtin import (
    BUILTIN_DERIVED,
    BUILTIN_EXTRACTORS,
    BUILTIN_RULE_FACTORIES,
    build_default_engine,
)
from plumb.app.config import LoadedConfig, ScanConfig, load_config_into_engine, load_scan_config
from plumb.app.reporters import format_json, format_sarif, format_text
from plumb.core.baseline import (
    BASELINE_SCHEMA_VERSION,
    BaselineEntry,
    ViolationBaseline,
    apply_baseline,
    baseline_from_diagnostics,
    diagnostic_fingerprint,
    load_baseline,
    save_baseline,
)
from plumb.core.engine import (
    DEAD_RULE_CODE,
    UNUSED_SUPPRESSION_CODE,
    FactStore,
    PlumbConfigError,
    PlumbEngine,
    derived,
    extractor,
    file_rule,
    repo_rule,
    run_rules,
)
from plumb.core.scanner import detect_sparse_roots, scan_repo
from plumb.core.types import (
    DEFAULT_EXCLUDED_DIRS,
    Derived,
    Diagnostic,
    Extractor,
    FileEntry,
    Inventory,
    Rule,
    RuleStats,
    RunResult,
    Severity,
    Suppression,
)
from plumb.derived.graph import find_cycles, format_dot, format_mermaid

__all__ = [
    "BASELINE_SCHEMA_VERSION",
    "BUILTIN_DERIVED",
    "BUILTIN_EXTRACTORS",
    "BUILTIN_RULE_FACTORIES",
    "DEAD_RULE_CODE",
    "DEFAULT_EXCLUDED_DIRS",
    "UNUSED_SUPPRESSION_CODE",
    "BaselineEntry",
    "Derived",
    "Diagnostic",
    "Extractor",
    "FactStore",
    "FileEntry",
    "Inventory",
    "LoadedConfig",
    "PlumbConfigError",
    "PlumbEngine",
    "Rule",
    "RuleStats",
    "RunResult",
    "ScanConfig",
    "Severity",
    "Suppression",
    "ViolationBaseline",
    "__version__",
    "apply_baseline",
    "baseline_from_diagnostics",
    "build_default_engine",
    "derived",
    "detect_sparse_roots",
    "diagnostic_fingerprint",
    "extractor",
    "file_rule",
    "find_cycles",
    "format_dot",
    "format_mermaid",
    "format_json",
    "format_sarif",
    "format_text",
    "load_baseline",
    "load_config_into_engine",
    "load_scan_config",
    "repo_rule",
    "run_rules",
    "save_baseline",
    "scan_repo",
]
