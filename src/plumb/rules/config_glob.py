"""Configuration glob coverage rule (`config.glob_coverage`)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any

from plumb.core.glob import PlumbConfigError, match_posix_glob, normalize_rel_path
from plumb.core.model import Diagnostic, Extractor, FactReader, Rule
from plumb.facts.structured import JSON_DOC, TOML_DOC, YAML_DOC, StructuredDocFact
from plumb.rules._common import make_rule, pop_scope, require_bool

_EXTS: dict[str, Extractor[StructuredDocFact]] = {
    ".toml": TOML_DOC,
    ".json": JSON_DOC,
    ".yaml": YAML_DOC,
    ".yml": YAML_DOC,
}


def _walk(data: Any, key: str) -> Any:
    for p in key.split("."):
        data = data[p] if isinstance(data, Mapping) and p in data else None
    return data


def _globs(val: Any) -> tuple[str, ...] | None:
    if isinstance(val, str):
        return (val,)
    return tuple(val) if isinstance(val, list) and all(isinstance(x, str) for x in val) else None


def _matches(rel: str, raw: str) -> bool:
    pat = normalize_rel_path(raw)
    if not pat:
        return True
    return (
        match_posix_glob(rel, pat)
        if any(c in pat for c in "*?[")
        else (rel == pat or rel.startswith(f"{pat}/"))
    )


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
    if (
        not isinstance(config_path, str)
        or not config_path.strip()
        or not isinstance(include_key, str)
        or not include_key.strip()
    ):
        raise PlumbConfigError(
            "config.glob_coverage requires non-empty 'config_path' and 'include_key'"
        )
    if exclude_key is not None and (not isinstance(exclude_key, str) or not exclude_key.strip()):
        raise PlumbConfigError("Parameter 'exclude_key' must be a non-empty string")
    chk_stale = require_bool(check_stale_globs, "check_stale_globs")
    norm_cfg = normalize_rel_path(config_path)
    if (ext := _EXTS.get(PurePosixPath(norm_cfg).suffix.lower())) is None:
        raise PlumbConfigError(
            f"Unsupported config_path suffix for {config_path!r} (expected .toml/.json/.yaml/.yml)"
        )

    def check(store: FactReader) -> list[Diagnostic]:
        if store.inventory.get(norm_cfg) is None:
            return [
                Diagnostic(
                    code,
                    norm_cfg,
                    f"config file not found: {norm_cfg}",
                    subject=f"missing_config:{norm_cfg}",
                )
            ]
        doc = store.fact(ext, norm_cfg)
        if doc.error is not None:
            return [
                Diagnostic(
                    code,
                    norm_cfg,
                    f"failed to parse {norm_cfg}: {doc.error}",
                    subject=f"invalid_config:{norm_cfg}",
                )
            ]
        if (inc := _globs(_walk(doc.data, include_key))) is None:
            return [
                Diagnostic(
                    code,
                    norm_cfg,
                    f"key {include_key!r} in {norm_cfg} is missing or not str/list[str]",
                    subject=f"missing_key:{norm_cfg}:{include_key}",
                )
            ]
        exc = (_globs(_walk(doc.data, exclude_key)) or ()) if exclude_key is not None else ()
        matched, diags = set(), []
        for e in store.iter_files(scope):
            hits = [p for p in inc if _matches(e.rel_path, p)]
            matched.update(hits)
            if not hits or any(_matches(e.rel_path, p) for p in exc):
                diags.append(
                    Diagnostic(
                        code,
                        e.rel_path,
                        f"file {e.rel_path!r} is not covered by {norm_cfg} [{include_key}]",
                        subject=f"uncovered:{e.rel_path}",
                    )
                )
        if chk_stale:
            for p in inc:
                if p not in matched:
                    diags.append(
                        Diagnostic(
                            code,
                            norm_cfg,
                            f"stale glob {p!r} in {norm_cfg} [{include_key}] matched 0 files",
                            subject=f"stale_glob:{p}",
                        )
                    )
        return diags

    return make_rule(
        id,
        code,
        f"Verify scoped files are covered by {norm_cfg} [{include_key}].",
        (ext.id,),
        check,
        kw,
        scope="repo",
        file_scope=scope,
    )


RULE_FACTORIES = {"config.glob_coverage": make_config_glob_coverage_rule}
