"""Configuration glob coverage rule (`config.glob_coverage`)."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any

from plumb.core.glob import (
    PlumbConfigError,
    has_glob_meta,
    is_under_path,
    match_posix_glob,
    normalize_rel_path,
)
from plumb.core.model import Diagnostic, FactReader, Rule
from plumb.core.validate import require_bool, require_str
from plumb.facts.structured import STRUCTURED_BY_SUFFIX, lookup_dotted
from plumb.rules._common import make_rule, pop_scope


def _globs(val: Any) -> tuple[str, ...] | None:
    if isinstance(val, str):
        return (val,)
    return tuple(val) if isinstance(val, list) and all(isinstance(x, str) for x in val) else None


def _matches(rel: str, raw: str) -> bool:
    pat = normalize_rel_path(raw)
    if not pat:
        return True
    return match_posix_glob(rel, pat) if has_glob_meta(pat) else is_under_path(rel, pat)


def make_config_glob_coverage_rule(
    id: str,
    code: str,
    *,
    config_path: str,
    include_key: str,
    exclude_key: str | None = None,
    check_stale_globs: bool = False,
    **kw: Any,
) -> Rule:
    """Verify every scoped repo file is covered by globs in config_path[include_key]."""
    scope = pop_scope(kw)
    valid_cfg = require_str(config_path, "config_path")
    valid_inc = require_str(include_key, "include_key")
    valid_exc = require_str(exclude_key, "exclude_key") if exclude_key is not None else None
    chk_stale = require_bool(check_stale_globs, "check_stale_globs")
    norm_cfg = normalize_rel_path(valid_cfg)
    if (ext := STRUCTURED_BY_SUFFIX.get(PurePosixPath(norm_cfg).suffix.lower())) is None:
        raise PlumbConfigError(
            f"Unsupported config_path suffix for {valid_cfg!r} (expected .toml/.json/.yaml/.yml)"
        )

    def check(store: FactReader) -> list[Diagnostic]:
        def fail(path: str, msg: str, sub: str) -> Diagnostic:
            return Diagnostic(code, path, msg, subject=sub)

        targets = store.iter_files(scope)
        if not targets:
            return []
        if store.inventory.get(norm_cfg) is None:
            return [
                fail(norm_cfg, f"config file not found: {norm_cfg}", f"missing_config:{norm_cfg}")
            ]
        doc = store.fact(ext, norm_cfg)
        if doc.error is not None:
            return [
                fail(
                    norm_cfg,
                    f"failed to parse {norm_cfg}: {doc.error}",
                    f"invalid_config:{norm_cfg}",
                )
            ]
        found_inc, raw_inc = lookup_dotted(doc.data, valid_inc)
        if not found_inc or (inc := _globs(raw_inc)) is None:
            return [
                fail(
                    norm_cfg,
                    f"key {valid_inc!r} in {norm_cfg} is missing or not str/list[str]",
                    f"missing_key:{norm_cfg}:{valid_inc}",
                )
            ]
        exc: tuple[str, ...] = ()
        if valid_exc is not None:
            found_exc, raw_exc = lookup_dotted(doc.data, valid_exc)
            if found_exc:
                exc = _globs(raw_exc) or ()
        matched: set[str] = set()
        diags: list[Diagnostic] = []
        for entry in targets:
            hits = [p for p in inc if _matches(entry.rel_path, p)]
            matched.update(hits)
            if not hits or any(_matches(entry.rel_path, p) for p in exc):
                diags.append(
                    fail(
                        entry.rel_path,
                        f"file {entry.rel_path!r} is not covered by {norm_cfg} [{valid_inc}]",
                        f"uncovered:{entry.rel_path}",
                    )
                )
        if chk_stale:
            for pat in inc:
                if pat not in matched:
                    diags.append(
                        fail(
                            norm_cfg,
                            f"stale glob {pat!r} in {norm_cfg} [{valid_inc}] matched 0 files",
                            f"stale_glob:{pat}",
                        )
                    )
        return diags

    return make_rule(
        id,
        code,
        f"Verify scoped files are covered by {norm_cfg} [{valid_inc}].",
        (ext.id,),
        check,
        kw,
        scope="repo",
        file_scope=scope,
    )


RULE_FACTORIES = {"config.glob_coverage": make_config_glob_coverage_rule}
