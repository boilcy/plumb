"""CLI entry point for plumb."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import importlib
from pathlib import Path
import sys

from plumb._version import __version__
from plumb.app.config import load_config_into_engine
from plumb.app.reporters import format_json, format_sarif, format_text, result_passes
from plumb.core.engine import FactStore, PlumbConfigError, PlumbEngine
from plumb.core.scanner import scan_repo
from plumb.core.types import Rule
from plumb.derived.graph import build_python_import_graph, format_dot, format_mermaid
from plumb.extractors.python import PYTHON_MODULE_EXTRACTOR


def _default_engine_and_factories() -> tuple[PlumbEngine, Mapping[str, Callable[..., Rule]]]:
    """Return built-in engine and rule factories if plumb.builtin is installed."""
    try:
        builtin = importlib.import_module("plumb.app.builtin")
    except ModuleNotFoundError as exc:
        if exc.name == "plumb.app.builtin":
            return PlumbEngine(), {}
        raise
    return builtin.build_default_engine(), builtin.BUILTIN_RULE_FACTORIES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="plumb",
        description="Lightweight architecture conformance engine for multi-artifact repositories.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command")

    check_parser = subparsers.add_parser(
        "check",
        help="Run configured architecture conformance rules against a repository.",
    )
    check_parser.add_argument(
        "repo_root",
        nargs="?",
        default=".",
        type=Path,
        help="Repository root directory (default: current directory).",
    )
    check_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to plumb.toml configuration file.",
    )
    check_parser.add_argument(
        "--rule",
        action="append",
        dest="rules",
        default=None,
        metavar="CODE",
        help="Restrict execution to rules matching this code (repeatable).",
    )
    check_parser.add_argument(
        "--format",
        choices=("text", "json", "sarif"),
        default="text",
        dest="output_format",
        help="Report output format (default: text).",
    )
    check_parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Include rationale and per-rule coverage stats in text output.",
    )
    check_parser.add_argument(
        "--fail-on",
        choices=("error", "warning", "note"),
        default="error",
        dest="fail_on",
        help="Minimum diagnostic severity that causes a non-zero exit code (default: error).",
    )
    check_parser.add_argument(
        "--strict-suppressions",
        action="store_true",
        default=False,
        help="Emit PLUMB900 errors for unused suppressions.",
    )
    check_parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        metavar="PATH",
        help="Path to a frozen violation baseline JSON file.",
    )
    check_parser.add_argument(
        "--update-baseline",
        action="store_true",
        default=False,
        help="Shrink --baseline by removing resolved entries (never adds new violations).",
    )
    check_parser.add_argument(
        "--audit-rules",
        action="store_true",
        default=False,
        help="Emit PLUMB901 warnings for rules that inspect 0 files and emit 0 diagnostics.",
    )

    freeze_parser = subparsers.add_parser(
        "freeze",
        help="Freeze current violations into a baseline file.",
    )
    freeze_parser.add_argument(
        "repo_root",
        nargs="?",
        default=".",
        type=Path,
        help="Repository root directory (default: current directory).",
    )
    freeze_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to plumb.toml configuration file.",
    )
    freeze_parser.add_argument(
        "--output",
        type=Path,
        default=Path(".plumb-baseline.json"),
        metavar="PATH",
        help="Output path for the baseline JSON file (default: .plumb-baseline.json).",
    )
    freeze_parser.add_argument(
        "--rule",
        action="append",
        dest="rules",
        default=None,
        metavar="CODE",
        help="Restrict execution to rules matching this code (repeatable).",
    )

    graph_parser = subparsers.add_parser(
        "graph",
        help="Export the repository Python import graph as Mermaid or Graphviz DOT.",
    )
    graph_parser.add_argument(
        "repo_root",
        nargs="?",
        default=".",
        type=Path,
        help="Repository root directory (default: current directory).",
    )
    graph_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to plumb.toml configuration file.",
    )
    graph_parser.add_argument(
        "--src-root",
        default="src",
        help="Relative source root for Python modules (default: src).",
    )
    graph_parser.add_argument(
        "--package-prefix",
        default="",
        help="Optional dotted package prefix to filter modules.",
    )
    graph_parser.add_argument(
        "--format",
        choices=("mermaid", "dot"),
        default="mermaid",
        dest="output_format",
        help="Graph output format (default: mermaid).",
    )
    graph_parser.add_argument(
        "--include-isolated",
        action="store_true",
        default=False,
        help="Include modules with no incoming or outgoing internal imports.",
    )

    list_parser = subparsers.add_parser(
        "list-rules",
        help="List all registered rules for a repository.",
    )
    list_parser.add_argument(
        "repo_root",
        nargs="?",
        default=".",
        type=Path,
        help="Repository root directory (default: current directory).",
    )
    list_parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to plumb.toml configuration file.",
    )

    return parser


def _resolve_baseline_path(repo_root: Path, baseline_arg: Path) -> Path:
    if baseline_arg.is_absolute():
        if not baseline_arg.is_file():
            raise PlumbConfigError(f"Baseline file not found: {baseline_arg}")
        return baseline_arg.resolve()
    if baseline_arg.is_file():
        return baseline_arg.resolve()
    candidate = repo_root / baseline_arg
    if candidate.is_file():
        return candidate.resolve()
    raise PlumbConfigError(f"Baseline file not found: {baseline_arg}")


def _cmd_check(args: argparse.Namespace) -> int:
    repo_root: Path = args.repo_root
    if not repo_root.is_dir():
        raise PlumbConfigError(f"Repository root is not a directory: {repo_root}")

    if args.update_baseline and args.baseline is None:
        raise PlumbConfigError("--update-baseline requires --baseline PATH")

    baseline_obj = None
    resolved_baseline_path: Path | None = None
    if args.baseline is not None:
        from plumb.core.baseline import load_baseline

        resolved_baseline_path = _resolve_baseline_path(repo_root, args.baseline)
        try:
            baseline_obj = load_baseline(resolved_baseline_path)
        except PlumbConfigError:
            raise
        except (OSError, ValueError) as exc:
            raise PlumbConfigError(
                f"Failed to load baseline {resolved_baseline_path}: {exc}"
            ) from exc

    engine, factories = _default_engine_and_factories()
    loaded = load_config_into_engine(
        engine,
        repo_root,
        config_path=args.config,
        rule_factories=factories,
    )
    result = engine.run(
        repo_root,
        only_codes=args.rules,
        suppressions=loaded.suppressions,
        strict_suppressions=args.strict_suppressions or loaded.strict_suppressions,
        baseline=baseline_obj,
        audit_rules=args.audit_rules,
        exclude_dirs=loaded.exclude_dirs,
        extra_exclude_dirs=loaded.extra_exclude_dirs,
        detect_sparse=loaded.detect_sparse,
    )

    if (
        args.update_baseline
        and resolved_baseline_path is not None
        and baseline_obj is not None
        and result.resolved_baseline
    ):
        from plumb.core.baseline import (
            ViolationBaseline,
            baseline_from_diagnostics,
            save_baseline,
        )

        shrunk = baseline_from_diagnostics(result.frozen)
        if args.rules:
            selected_codes = set(args.rules)
            kept_unselected = tuple(
                entry for entry in baseline_obj.entries if entry.code not in selected_codes
            )
            if kept_unselected:
                merged = tuple(
                    sorted(
                        (*shrunk.entries, *kept_unselected),
                        key=lambda e: (e.code, e.path, e.fingerprint, e.message),
                    )
                )
                shrunk = ViolationBaseline(
                    schema_version=baseline_obj.schema_version,
                    entries=merged,
                )
        save_baseline(shrunk, resolved_baseline_path)

    if args.output_format == "json":
        output = format_json(result, fail_on=args.fail_on)
    elif args.output_format == "sarif":
        output = format_sarif(result)
    else:
        output = format_text(result, verbose=args.verbose, fail_on=args.fail_on)

    print(output)
    return 0 if result_passes(result, fail_on=args.fail_on) else 1


def _cmd_freeze(args: argparse.Namespace) -> int:
    repo_root: Path = args.repo_root
    if not repo_root.is_dir():
        raise PlumbConfigError(f"Repository root is not a directory: {repo_root}")

    engine, factories = _default_engine_and_factories()
    loaded = load_config_into_engine(
        engine,
        repo_root,
        config_path=args.config,
        rule_factories=factories,
    )
    result = engine.run(
        repo_root,
        only_codes=args.rules,
        suppressions=loaded.suppressions,
        strict_suppressions=False,
        exclude_dirs=loaded.exclude_dirs,
        extra_exclude_dirs=loaded.extra_exclude_dirs,
        detect_sparse=loaded.detect_sparse,
    )

    from plumb.core.baseline import baseline_from_diagnostics, save_baseline

    output_path: Path = args.output if args.output.is_absolute() else (repo_root / args.output)
    baseline = baseline_from_diagnostics(result.diagnostics)
    save_baseline(baseline, output_path)
    print(f"plumb: froze {len(baseline.entries)} violation(s) -> {output_path}")
    return 0


def _cmd_graph(args: argparse.Namespace) -> int:
    repo_root: Path = args.repo_root
    if not repo_root.is_dir():
        raise PlumbConfigError(f"Repository root is not a directory: {repo_root}")

    engine, factories = _default_engine_and_factories()
    loaded = load_config_into_engine(
        engine,
        repo_root,
        config_path=args.config,
        rule_factories=factories,
    )
    inventory = scan_repo(
        repo_root,
        exclude_dirs=loaded.exclude_dirs,
        extra_exclude_dirs=loaded.extra_exclude_dirs,
        detect_sparse=loaded.detect_sparse,
    )
    store = FactStore(inventory, {PYTHON_MODULE_EXTRACTOR.id: PYTHON_MODULE_EXTRACTOR}, {})
    graph = build_python_import_graph(
        store,
        src_root=args.src_root,
        package_prefix=args.package_prefix,
    )

    if args.output_format == "dot":
        output = format_dot(
            graph.edges,
            title=args.package_prefix or "plumb",
            include_isolated=args.include_isolated,
        )
    else:
        output = format_mermaid(
            graph.edges,
            title=args.package_prefix,
            include_isolated=args.include_isolated,
        )
    print(output)
    return 0


def _cmd_list_rules(args: argparse.Namespace) -> int:
    repo_root: Path = args.repo_root
    if not repo_root.is_dir():
        raise PlumbConfigError(f"Repository root is not a directory: {repo_root}")

    engine, factories = _default_engine_and_factories()
    load_config_into_engine(
        engine,
        repo_root,
        config_path=args.config,
        rule_factories=factories,
    )

    rules = sorted(engine.rules.values(), key=lambda r: (r.code, r.id))
    if not rules:
        print("No rules registered.")
        return 0

    for rule in rules:
        desc = f"  {rule.description}" if rule.description else ""
        print(f"{rule.code}\t{rule.id}\t[{rule.scope}]{desc}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    try:
        if args.command == "check":
            return _cmd_check(args)
        if args.command == "freeze":
            return _cmd_freeze(args)
        if args.command == "graph":
            return _cmd_graph(args)
        if args.command == "list-rules":
            return _cmd_list_rules(args)
    except PlumbConfigError as exc:
        print(f"plumb: config error: {exc}", file=sys.stderr)
        return 2

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
