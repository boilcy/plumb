"""Strict TOML configuration parser, [groups] expander, and programmatic run_config()."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import tomllib
from typing import Any

from plumb.app.builtin import build_default_engine
from plumb.app.plugins import load_plugin
from plumb.core.baseline import load_baseline
from plumb.core.engine import PlumbEngine, RunOptions
from plumb.core.glob import PlumbConfigError
from plumb.core.model import EmptyBehavior, Rule, RunResult, Severity, Suppression
from plumb.core.scanner import ScanOptions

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


def _resolve_config(root: Path, cfg: Path | None) -> Path | None:
    if cfg is not None:
        for cand in [cfg] if cfg.is_absolute() else [cfg, root / cfg]:
            if cand.is_file():
                return cand.resolve()
        raise PlumbConfigError(f"Config file not found: {cfg}")
    dp = root / "plumb.toml"
    return dp.resolve() if dp.is_file() else None


def _slist(
    tbl: Mapping[str, Any], key: str, ctx: str, *, allow_empty: bool = False
) -> tuple[str, ...]:
    val = tbl[key]
    if not isinstance(val, list) or not all(isinstance(v, str) for v in val):
        raise PlumbConfigError(f"{ctx}.{key} must be a list of strings")
    if not allow_empty and any(not v.strip() for v in val):
        raise PlumbConfigError(f"{ctx}.{key} must not contain empty strings")
    return tuple(val)


def _bool(tbl: Mapping[str, Any], key: str, default: bool, ctx: str) -> bool:
    if key not in tbl:
        return default
    if not isinstance(val := tbl[key], bool):
        raise PlumbConfigError(f"{ctx}.{key} must be a boolean")
    return val


def _read_tables(
    root: Path, cfg: Path | None
) -> tuple[Path | None, dict[str, Any], dict[str, Any]]:
    resolved = _resolve_config(root, cfg)
    if resolved is None:
        return None, {}, {}
    try:
        raw = tomllib.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise PlumbConfigError(f"Failed to parse {resolved}: {exc}") from exc
    if unk := sorted(set(raw) - _TOP_KEYS):
        raise PlumbConfigError(f"Unknown top-level key(s) in {resolved}: {', '.join(unk)}")
    ptbl = raw.get("plumb", {})
    if not isinstance(ptbl, dict):
        raise PlumbConfigError("[plumb] must be a table")
    if unk_p := sorted(set(ptbl) - _PLUMB_KEYS):
        raise PlumbConfigError(f"Unknown key(s) in [plumb]: {', '.join(unk_p)}")
    return resolved, raw, ptbl


def _scan_opts(ptbl: Mapping[str, Any]) -> ScanOptions:
    exc = _slist(ptbl, "exclude", "[plumb]", allow_empty=True) if "exclude" in ptbl else ()
    return ScanOptions(
        default_excludes=_bool(ptbl, "default_excludes", True, "[plumb]"),
        respect_gitignore=_bool(ptbl, "respect_gitignore", True, "[plumb]"),
        exclude=exc,
        detect_sparse=_bool(ptbl, "detect_sparse", False, "[plumb]"),
    )


def load_scan_config(repo_root: Path, *, config_path: Path | None = None) -> ScanOptions:
    """Load only [plumb] scanner options without executing plugins or instantiating rules."""
    return _scan_opts(_read_tables(repo_root.resolve(), config_path)[2])


def load_plugin_specs(
    repo_root: Path, *, config_path: Path | None = None
) -> tuple[Path | None, tuple[str, ...]]:
    """Read [plumb].plugins without executing them (for conditional plugin loading)."""
    resolved, _, ptbl = _read_tables(repo_root.resolve(), config_path)
    return resolved, (_slist(ptbl, "plugins", "[plumb]") if "plugins" in ptbl else ())


def _expand_str_list(items: Sequence[str], resolver: Any, ctx: str) -> list[str]:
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
    if not isinstance(raw_groups, dict):
        raise PlumbConfigError("[groups] must be a table")
    raw_map: dict[str, tuple[str, ...]] = {}
    for k in raw_groups:
        if not isinstance(k, str) or not k.strip():
            raise PlumbConfigError("[groups] keys must be non-empty strings")
        raw_map[k] = _slist(raw_groups, k, "[groups]")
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
    if not isinstance(item, dict):
        raise PlumbConfigError(f"{ctx} must be a table")
    if "params" in item:
        raise PlumbConfigError(
            f"{ctx}: nested 'params' was removed in v0.3.0; flatten under [[rules]]"
        )
    for req in ("id", "code", "type"):
        if not isinstance(item.get(req), str) or not item[req].strip():
            raise PlumbConfigError(f"{ctx}.{req} is required and must be a non-empty string")
    rid, rcode, rtype = item["id"].strip(), item["code"].strip(), item["type"].strip()
    if (factory := engine.rule_factories.get(rtype)) is None:
        avail = ", ".join(sorted(engine.rule_factories)) or "(none)"
        raise PlumbConfigError(f"{ctx} ({rid!r}): unknown rule type {rtype!r}; available: {avail}")
    kw = {"id": rid, "code": rcode}
    for k, v in item.items():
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
        if not isinstance(item, dict) or (set(item) - _SUP_KEYS):
            raise PlumbConfigError(f"{ctx} must be a table with keys: code, path_glob, reason")
        vals = [item.get(k) for k in ("code", "path_glob", "reason")]
        if not all(isinstance(v, str) and v.strip() for v in vals):
            raise PlumbConfigError(f"{ctx} requires non-empty strings for code, path_glob, reason")
        out.append(Suppression(vals[0].strip(), vals[1].strip(), vals[2].strip()))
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
    plugins = _slist(ptbl, "plugins", "[plumb]") if "plugins" in ptbl else ()
    strict_sup = _bool(ptbl, "strict_suppressions", True, "[plumb]")
    empty_beh = ptbl.get("empty_rule_behavior", "error")
    if not isinstance(empty_beh, str) or empty_beh not in _VALID_EMPTY:
        raise PlumbConfigError(f"[plumb].empty_rule_behavior must be one of {sorted(_VALID_EMPTY)}")
    fail_on = ptbl.get("fail_on", "error")
    if not isinstance(fail_on, str) or fail_on not in _VALID_FAIL:
        raise PlumbConfigError(f"[plumb].fail_on must be one of {sorted(_VALID_FAIL)}")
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
    opts = RunOptions(
        only_codes=tuple(only_codes) if only_codes is not None else None,
        only_ids=tuple(only_ids) if only_ids is not None else None,
        suppressions=ld.suppressions,
        strict_suppressions=ld.strict_suppressions
        if strict_suppressions is None
        else strict_suppressions,
        baseline=load_baseline(baseline_path) if baseline_path is not None else None,
        strict_baseline=strict_baseline,
        empty_rule_behavior=ld.empty_rule_behavior
        if empty_rule_behavior is None
        else empty_rule_behavior,
        scan=ld.scan,
        files=tuple(files) if files is not None else None,
        no_exclude=no_exclude,
    )
    return engine.run(root, opts)
