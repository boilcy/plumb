"""Strict TOML configuration parser, [groups] expander, and programmatic run_config()."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import tomllib
from typing import Any

from plumb.app.builtin import build_default_engine
from plumb.app.plugins import load_plugin
from plumb.core.baseline import load_baseline
from plumb.core.engine import PlumbEngine, RunOptions
from plumb.core.glob import PlumbConfigError
from plumb.core.model import (
    EmptyBehavior,
    Rule,
    RunResult,
    Severity,
    Suppression,
    ViolationBaseline,
)
from plumb.core.scanner import ScanOptions
from plumb.core.validate import (
    require_bool,
    require_choice,
    require_mapping,
    require_str,
    require_str_list,
)

_TOP_KEYS = frozenset({"plumb", "groups", "rules", "suppressions"})
_PLUMB_KEYS = frozenset(
    {
        "default_excludes",
        "respect_gitignore",
        "exclude",
        "plugins",
        "strict_suppressions",
        "empty_rule_behavior",
        "detect_sparse",
        "fail_on",
    }
)
_SUP_KEYS = frozenset({"code", "path_glob", "reason"})
_VALID_EMPTY = frozenset({"error", "warn", "allow"})
_VALID_FAIL = frozenset({"error", "warning", "note"})


@dataclass(frozen=True, slots=True)
class LoadedConfig:
    config_path: Path | None
    scan: ScanOptions
    strict_suppressions: bool
    empty_rule_behavior: EmptyBehavior
    fail_on: Severity
    suppressions: tuple[Suppression, ...]
    plugins: tuple[str, ...]

    def to_run_options(
        self,
        *,
        only_codes: Sequence[str] | None = None,
        only_ids: Sequence[str] | None = None,
        strict_suppressions: bool | None = None,
        baseline: ViolationBaseline | None = None,
        strict_baseline: bool = False,
        empty_rule_behavior: EmptyBehavior | None = None,
        files: Sequence[Path | str] | None = None,
        no_exclude: bool = False,
    ) -> RunOptions:
        """Build RunOptions combining config defaults with explicit overrides."""
        return RunOptions(
            only_codes=tuple(only_codes) if only_codes is not None else None,
            only_ids=tuple(only_ids) if only_ids is not None else None,
            suppressions=self.suppressions,
            strict_suppressions=(
                self.strict_suppressions if strict_suppressions is None else strict_suppressions
            ),
            baseline=baseline,
            strict_baseline=strict_baseline,
            empty_rule_behavior=(
                self.empty_rule_behavior if empty_rule_behavior is None else empty_rule_behavior
            ),
            scan=self.scan,
            files=tuple(files) if files is not None else None,
            no_exclude=no_exclude,
        )


def resolve_input_file(repo_root: Path, raw_path: Path, *, label: str = "File") -> Path:
    """Resolve an input file path (absolute, cwd-relative, or repo_root-relative)."""
    candidates = (raw_path,) if raw_path.is_absolute() else (raw_path, repo_root / raw_path)
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise PlumbConfigError(f"{label} not found: {raw_path}")


def _resolve_config(root: Path, cfg: Path | None) -> Path | None:
    if cfg is not None:
        return resolve_input_file(root, cfg, label="Config file")
    dp = root / "plumb.toml"
    return dp.resolve() if dp.is_file() else None


def _read_tables(
    root: Path, cfg: Path | None
) -> tuple[Path | None, Mapping[str, Any], Mapping[str, Any]]:
    resolved = _resolve_config(root, cfg)
    if resolved is None:
        return None, {}, {}
    try:
        raw = tomllib.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise PlumbConfigError(f"Failed to parse {resolved}: {exc}") from exc
    require_mapping(raw, str(resolved), allowed_keys=_TOP_KEYS)
    ptbl = require_mapping(raw.get("plumb", {}), "[plumb]", allowed_keys=_PLUMB_KEYS)
    return resolved, raw, ptbl


def _scan_opts(ptbl: Mapping[str, Any]) -> ScanOptions:
    exc = (
        require_str_list(ptbl["exclude"], "[plumb].exclude", allow_blank=True)
        if "exclude" in ptbl
        else ()
    )
    return ScanOptions(
        default_excludes=require_bool(
            ptbl.get("default_excludes", True), "[plumb].default_excludes"
        ),
        respect_gitignore=require_bool(
            ptbl.get("respect_gitignore", True), "[plumb].respect_gitignore"
        ),
        exclude=exc,
        detect_sparse=require_bool(ptbl.get("detect_sparse", False), "[plumb].detect_sparse"),
    )


def load_scan_config(repo_root: Path, *, config_path: Path | None = None) -> ScanOptions:
    """Load only [plumb] scanner options without executing plugins or instantiating rules."""
    return _scan_opts(_read_tables(repo_root.resolve(), config_path)[2])


def load_plugins_from_config(
    engine: PlumbEngine, repo_root: Path, *, config_path: Path | None = None
) -> None:
    """Load [plumb].plugins into engine without instantiating rules."""
    root = repo_root.resolve()
    resolved, _, ptbl = _read_tables(root, config_path)
    specs = (
        require_str_list(ptbl["plugins"], "[plumb].plugins", allow_blank=False)
        if "plugins" in ptbl
        else ()
    )
    for spec in specs:
        load_plugin(engine, spec, root, config_dir=resolved.parent if resolved else None)


def _expand_str_list(
    items: Sequence[str], resolver: Callable[[str, str], tuple[str, ...]], ctx: str
) -> list[str]:
    out: list[str] = []
    for s in items:
        if s.startswith("@@"):
            out.append(s[1:])
        elif s.startswith("@"):
            out.extend(resolver(s[1:], ctx))
        else:
            out.append(s)
    return out


def _parse_groups(raw_groups: Any) -> dict[str, tuple[str, ...]]:
    if raw_groups is None:
        return {}
    tbl = require_mapping(raw_groups, "[groups]")
    raw_map: dict[str, tuple[str, ...]] = {}
    for k, val in tbl.items():
        require_str(k, "[groups] key")
        raw_map[k] = require_str_list(val, f"[groups].{k}", allow_blank=False)
    resolved: dict[str, tuple[str, ...]] = {}
    visiting: list[str] = []

    def resolve(name: str, ctx: str) -> tuple[str, ...]:
        if name in resolved:
            return resolved[name]
        if name not in raw_map:
            raise PlumbConfigError(f"Unknown group reference '@{name}' in {ctx}")
        if name in visiting:
            cyc = " -> ".join([*visiting[visiting.index(name) :], name])
            raise PlumbConfigError(f"Cyclic [groups] reference: {cyc}")
        visiting.append(name)
        try:
            vals = tuple(_expand_str_list(raw_map[name], resolve, f"[groups].{name}"))
        finally:
            visiting.pop()
        resolved[name] = vals
        return vals

    for k in sorted(raw_map):
        resolve(k, f"[groups].{k}")
    return resolved


def _expand(val: Any, groups: Mapping[str, tuple[str, ...]], ctx: str) -> Any:
    if isinstance(val, list):
        if all(isinstance(x, str) for x in val):

            def lookup(g: str, c: str) -> tuple[str, ...]:
                if g not in groups:
                    raise PlumbConfigError(f"Unknown group reference '@{g}' in {c}")
                return groups[g]

            return _expand_str_list(val, lookup, ctx)
        return [_expand(x, groups, f"{ctx}[{i}]") for i, x in enumerate(val)]
    return (
        {k: _expand(v, groups, f"{ctx}.{k}") for k, v in val.items()}
        if isinstance(val, dict)
        else val
    )


def _instantiate_rule(
    idx: int, item: Any, engine: PlumbEngine, groups: Mapping[str, tuple[str, ...]]
) -> Rule:
    ctx = f"rules[{idx}]"
    tbl = require_mapping(item, ctx)
    if "params" in tbl:
        raise PlumbConfigError(
            f"{ctx}: nested 'params' was removed in v0.3.0; flatten under [[rules]]"
        )
    rid = require_str(tbl.get("id"), f"{ctx}.id", strip=True)
    rcode = require_str(tbl.get("code"), f"{ctx}.code", strip=True)
    rtype = require_str(tbl.get("type"), f"{ctx}.type", strip=True)
    if (factory := engine.rule_factories.get(rtype)) is None:
        avail = ", ".join(sorted(engine.rule_factories)) or "(none)"
        raise PlumbConfigError(f"{ctx} ({rid!r}): unknown rule type {rtype!r}; available: {avail}")
    kw = {"id": rid, "code": rcode}
    for k, v in tbl.items():
        if k not in ("id", "code", "type"):
            kw[k] = _expand(v, groups, f"{ctx}.{k}")
    try:
        rule = factory(**kw)
    except PlumbConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise PlumbConfigError(f"{ctx} ({rid!r}, type={rtype!r}): {exc}") from exc
    if not isinstance(rule, Rule):
        raise PlumbConfigError(f"{ctx} ({rid!r}, type={rtype!r}): factory did not return Rule")
    return rule


def _parse_suppressions(raw: Any) -> tuple[Suppression, ...]:
    if not isinstance(raw, list):
        raise PlumbConfigError("suppressions must be an array of tables")
    out: list[Suppression] = []
    for i, item in enumerate(raw):
        ctx = f"suppressions[{i}]"
        tbl = require_mapping(item, ctx, allowed_keys=_SUP_KEYS)
        code = require_str(tbl.get("code"), f"{ctx}.code", strip=True)
        path_glob = require_str(tbl.get("path_glob"), f"{ctx}.path_glob", strip=True)
        reason = require_str(tbl.get("reason"), f"{ctx}.reason", strip=True)
        out.append(Suppression(code, path_glob, reason))
    return tuple(out)


def load_config_into_engine(
    engine: PlumbEngine, repo_root: Path, *, config_path: Path | None = None
) -> LoadedConfig:
    """Load plumb.toml settings, plugins, [groups], rules, and suppressions into engine."""
    root = repo_root.resolve()
    resolved, raw, ptbl = _read_tables(root, config_path)
    if resolved is None:
        return LoadedConfig(None, ScanOptions(), True, "error", "error", (), ())
    scan = _scan_opts(ptbl)
    plugins = (
        require_str_list(ptbl["plugins"], "[plumb].plugins", allow_blank=False)
        if "plugins" in ptbl
        else ()
    )
    strict_sup = require_bool(ptbl.get("strict_suppressions", True), "[plumb].strict_suppressions")
    empty_beh = require_choice(
        ptbl.get("empty_rule_behavior", "error"), "[plumb].empty_rule_behavior", _VALID_EMPTY
    )
    fail_on = require_choice(ptbl.get("fail_on", "error"), "[plumb].fail_on", _VALID_FAIL)
    for spec in plugins:
        load_plugin(engine, spec, root, config_dir=resolved.parent)
    groups = _parse_groups(raw.get("groups"))
    if not isinstance(rules_raw := raw.get("rules", []), list):
        raise PlumbConfigError("rules must be an array of tables")
    for i, item in enumerate(rules_raw):
        engine.register_rule(_instantiate_rule(i, item, engine, groups))
    sups = _parse_suppressions(raw.get("suppressions", []))
    return LoadedConfig(resolved, scan, strict_sup, empty_beh, fail_on, sups, plugins)  # type: ignore[arg-type]


def run_config(
    repo_root: Path,
    *,
    config_path: Path | None = None,
    only_codes: Sequence[str] | None = None,
    only_ids: Sequence[str] | None = None,
    files: Sequence[Path | str] | None = None,
    no_exclude: bool = False,
    baseline_path: Path | None = None,
    strict_suppressions: bool | None = None,
    strict_baseline: bool = False,
    empty_rule_behavior: EmptyBehavior | None = None,
) -> RunResult:
    """Programmatic entrypoint: build default engine, load plumb.toml, and run rules."""
    root = repo_root.resolve()
    if not root.is_dir():
        raise PlumbConfigError(f"Repository root is not a directory: {repo_root}")
    engine = build_default_engine()
    ld = load_config_into_engine(engine, root, config_path=config_path)
    opts = ld.to_run_options(
        only_codes=only_codes,
        only_ids=only_ids,
        strict_suppressions=strict_suppressions,
        baseline=load_baseline(baseline_path) if baseline_path is not None else None,
        strict_baseline=strict_baseline,
        empty_rule_behavior=empty_rule_behavior,
        files=files,
        no_exclude=no_exclude,
    )
    return engine.run(root, opts)
