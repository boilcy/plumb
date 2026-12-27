"""CLI entry point for plumb (`check`, `freeze`, `graph`, `list-rules`, `scan`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

from plumb._version import __version__
from plumb.app.builtin import BUILTIN_GRAPH_SOURCES, build_default_engine
from plumb.app.config import load_config_into_engine, load_plugin_specs, load_scan_config
from plumb.app.plugins import load_plugin
from plumb.app.reporters import format_dot, format_json, format_mermaid, format_sarif, format_text
from plumb.core.baseline import baseline_from_diagnostics, load_baseline, save_baseline
from plumb.core.engine import FactStore, RunOptions
from plumb.core.glob import PlumbConfigError
from plumb.core.model import ViolationBaseline
from plumb.core.scanner import explain_path, scan_repo


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="plumb", description="Architecture conformance engine.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command")

    chk = sub.add_parser("check", help="Run configured architecture conformance rules.")
    frz = sub.add_parser("freeze", help="Freeze current violations into a v2 baseline file.")
    grp = sub.add_parser("graph", help="Export a repository relation graph as Mermaid or DOT.")
    lst = sub.add_parser("list-rules", help="List all registered rules for a repository.")
    scn = sub.add_parser("scan", help="Inspect scanned files or explain path exclusions.")
    for sp in (chk, frz, grp, lst, scn):
        sp.add_argument("repo_root", nargs="?", default=".", type=Path)
        sp.add_argument("--config", type=Path, default=None)

    chk.add_argument("--rule", action="append", dest="rules", default=None, metavar="CODE")
    chk.add_argument("--files", nargs="+", type=Path, default=None, metavar="PATH")
    chk.add_argument("--no-exclude", action="store_true", default=False)
    chk.add_argument("--format", choices=("text", "json", "sarif"), default="text", dest="fmt")
    chk.add_argument("--verbose", action="store_true", default=False)
    chk.add_argument("--strict-suppressions", action=argparse.BooleanOptionalAction, default=None)
    chk.add_argument("--empty-rule-behavior", choices=("error", "warn", "allow"), default=None)
    chk.add_argument("--baseline", type=Path, default=None, metavar="PATH")
    chk.add_argument("--update-baseline", action="store_true", default=False)
    chk.add_argument("--strict-baseline", action="store_true", default=False)
    chk.add_argument("--fail-on", choices=("error", "warning", "note"), default=None)

    frz.add_argument("--output", type=Path, default=Path(".plumb-baseline.json"), metavar="PATH")
    frz.add_argument("--rule", action="append", dest="rules", default=None, metavar="CODE")

    grp.add_argument("--source", default="python")
    grp.add_argument("--src-root", action="append", dest="src_roots", default=None)
    grp.add_argument("--include-root", action="append", dest="include_roots", default=None)
    grp.add_argument("--package-prefix", default="")
    grp.add_argument("--collapse", type=int, default=None, metavar="N")
    grp.add_argument("--format", choices=("mermaid", "dot"), default="mermaid", dest="fmt")
    grp.add_argument("--include-isolated", action="store_true", default=False)

    scn.add_argument("--show-files", action="store_true", default=False)
    scn.add_argument("--explain", default=None, metavar="PATH")
    return p


def _require_dir(repo_root: Path) -> Path:
    if not repo_root.is_dir():
        raise PlumbConfigError(f"Repository root is not a directory: {repo_root}")
    return repo_root.resolve()


def _resolve_baseline(root: Path, raw: Path) -> Path:
    for cand in [raw] if raw.is_absolute() else [raw, root / raw]:
        if cand.is_file():
            return cand.resolve()
    raise PlumbConfigError(f"Baseline file not found: {raw}")


def _cmd_check(args: argparse.Namespace) -> int:
    root = _require_dir(args.repo_root)
    if (args.update_baseline or args.strict_baseline) and args.baseline is None:
        raise PlumbConfigError("--update-baseline and --strict-baseline require --baseline PATH")
    if args.update_baseline and args.files is not None:
        raise PlumbConfigError("--update-baseline cannot be used with --files (partial scan)")

    b_path = _resolve_baseline(root, args.baseline) if args.baseline is not None else None
    b_obj = load_baseline(b_path) if b_path is not None else None
    engine = build_default_engine()
    ld = load_config_into_engine(engine, root, config_path=args.config)
    fail_on = args.fail_on or ld.fail_on
    cfiles = None
    if args.files is not None:
        cfiles = tuple(
            p if p.is_absolute() else (p.resolve() if not (root / p).exists() and p.exists() else p)
            for p in args.files
        )
    ss = ld.strict_suppressions if args.strict_suppressions is None else args.strict_suppressions
    eb = ld.empty_rule_behavior if args.empty_rule_behavior is None else args.empty_rule_behavior
    opts = RunOptions(
        only_codes=tuple(args.rules) if args.rules is not None else None,
        suppressions=ld.suppressions,
        strict_suppressions=ss,
        baseline=b_obj,
        strict_baseline=args.strict_baseline,
        empty_rule_behavior=eb,
        scan=ld.scan,
        files=cfiles,
        no_exclude=args.no_exclude,
    )
    res = engine.run(root, opts)

    if args.update_baseline and b_path and b_obj and res.resolved_baseline:
        shrunk = baseline_from_diagnostics(res.frozen)
        if args.rules:
            sel = set(args.rules)
            if kept := tuple(e for e in b_obj.entries if e.code not in sel):
                merged = sorted(
                    (*shrunk.entries, *kept),
                    key=lambda e: (e.code, e.path, e.fingerprint, e.subject, e.message),
                )
                shrunk = ViolationBaseline(b_obj.schema_version, tuple(merged))
        save_baseline(shrunk, b_path)

    if args.fmt == "json":
        print(format_json(res, fail_on=fail_on))
    elif args.fmt == "sarif":
        print(format_sarif(res))
    else:
        print(format_text(res, verbose=args.verbose, fail_on=fail_on))
    return 1 if res.failed(fail_on) else 0


def _cmd_freeze(args: argparse.Namespace) -> int:
    root = _require_dir(args.repo_root)
    engine = build_default_engine()
    ld = load_config_into_engine(engine, root, config_path=args.config)
    opts = RunOptions(
        only_codes=tuple(args.rules) if args.rules is not None else None,
        suppressions=ld.suppressions,
        strict_suppressions=False,
        empty_rule_behavior="allow",
        scan=ld.scan,
    )
    res = engine.run(root, opts)
    out = args.output if args.output.is_absolute() else (root / args.output)
    base = baseline_from_diagnostics(res.diagnostics)
    save_baseline(base, out)
    print(f"plumb: froze {len(base.entries)} violation(s) -> {out}")
    return 0


def _cmd_graph(args: argparse.Namespace) -> int:
    root = _require_dir(args.repo_root)
    scan_opts = load_scan_config(root, config_path=args.config)
    engine = build_default_engine()
    if args.source not in {s.name for s in BUILTIN_GRAPH_SOURCES}:
        cfg_p, specs = load_plugin_specs(root, config_path=args.config)
        for spec in specs:
            load_plugin(engine, spec, root, config_dir=cfg_p.parent if cfg_p else None)
    if (gs := engine.graph_sources.get(args.source)) is None:
        avail = ", ".join(sorted(engine.graph_sources))
        raise PlumbConfigError(f"Unknown graph source {args.source!r}; available: {avail}")
    raw_p: dict[str, object] = {}
    if args.source == "python":
        if args.src_roots:
            raw_p["src_roots"] = args.src_roots
        if args.package_prefix:
            raw_p["package_prefix"] = args.package_prefix
    elif args.source == "cpp" and args.include_roots:
        raw_p["include_roots"] = args.include_roots
    store = FactStore(scan_repo(root, scan_opts), engine.extractors, engine.queries)
    graph = store.query(gs.query, gs.parse_params(raw_p, None))
    fmt_fn = format_dot if args.fmt == "dot" else format_mermaid
    print(
        fmt_fn(
            graph,
            title=args.package_prefix or args.source,
            include_isolated=args.include_isolated,
            collapse=args.collapse,
        )
    )
    return 0


def _cmd_list_rules(args: argparse.Namespace) -> int:
    root = _require_dir(args.repo_root)
    engine = build_default_engine()
    load_config_into_engine(engine, root, config_path=args.config)
    rules = sorted(engine.rules.values(), key=lambda r: (r.code, r.id))
    if not rules:
        print("No rules registered.")
        return 0
    for r in rules:
        desc = f"  {r.description}" if r.description else ""
        print(f"{r.code}\t{r.id}\t[{r.scope}/{r.severity}]{desc}")
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    root = _require_dir(args.repo_root)
    opts = load_scan_config(root, config_path=args.config)
    if args.explain is not None:
        dec = explain_path(root, args.explain, opts)
        print(
            f"{dec.rel_path or '.'}: {'INCLUDED' if dec.included else 'EXCLUDED'} (exists={dec.exists})"
        )
        print(f"  reason: {dec.reason}")
        if dec.matched_rule is not None:
            print(f"  rule: {dec.matched_rule!r} ({dec.matched_source})")
        for step in dec.trace:
            print(f"  trace: {step}")
        return 0
    inv = scan_repo(root, opts)
    if args.show_files:
        for e in inv.files:
            print(e.rel_path)
    else:
        print(
            f"plumb scan: {len(inv.files)} file(s), {len(inv.dirs)} dir(s) "
            f"(default_excludes={opts.default_excludes}, respect_gitignore={opts.respect_gitignore}, "
            f"exclude={len(opts.exclude)})"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    cmds = {
        "check": _cmd_check,
        "freeze": _cmd_freeze,
        "graph": _cmd_graph,
        "list-rules": _cmd_list_rules,
        "scan": _cmd_scan,
    }
    try:
        return cmds[args.command](args)
    except PlumbConfigError as exc:
        print(f"plumb: config error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
