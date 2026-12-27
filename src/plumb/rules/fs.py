"""Filesystem layout rules: `fs.forbid_paths` and `fs.require_files`."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import PurePosixPath
from typing import Any

from plumb.core.glob import (
    PlumbConfigError,
    compile_posix_glob,
    is_under_path,
    match_posix_glob,
    normalize_rel_path,
)
from plumb.core.model import Diagnostic, FactReader, FileScope, Rule
from plumb.core.validate import require_str, require_str_list
from plumb.rules._common import make_rule, pop_scope


def make_forbid_paths_rule(
    id: str,
    code: str,
    *,
    forbidden_globs: Sequence[str] = (),
    forbidden_suffixes: Sequence[str] = (),
    forbidden_names: Sequence[str] = (),
    allow_under: Sequence[str] = (),
    message: str = "",
    **kw: Any,
) -> Rule:
    """Forbid repository paths matching configured globs, suffixes, or basenames."""
    scope = pop_scope(kw)
    globs = require_str_list(forbidden_globs, "forbidden_globs")
    for p in globs:
        compile_posix_glob(p.strip("/"))
    sfxs = tuple(s.lower() for s in require_str_list(forbidden_suffixes, "forbidden_suffixes"))
    names = frozenset(require_str_list(forbidden_names, "forbidden_names"))
    if not globs and not sfxs and not names:
        raise PlumbConfigError(
            "fs.forbid_paths requires forbidden_globs, forbidden_suffixes, or forbidden_names"
        )
    allow_pfx = tuple(normalize_rel_path(p) for p in require_str_list(allow_under, "allow_under"))
    msg_text = require_str(message, "message", non_empty=False)

    def check(store: FactReader) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        for entry in store.iter_files(scope):
            rp = entry.rel_path
            if allow_pfx and any(is_under_path(rp, p) for p in allow_pfx):
                continue
            reason: str | None = None
            if hit := next((p for p in globs if match_posix_glob(rp, p)), None):
                reason = f"matches forbidden glob {hit!r}"
            elif hit := next((s for s in sfxs if rp.lower().endswith(s)), None):
                reason = f"has forbidden suffix {hit!r}"
            elif (fn := PurePosixPath(rp).name) in names:
                reason = f"has forbidden filename {fn!r}"
            if reason is not None:
                diags.append(
                    Diagnostic(
                        code, rp, msg_text or f"forbidden path ({reason})", subject=f"path:{rp}"
                    )
                )
        return diags

    neg = scope is None or (scope.under is None and not scope.include_globs)
    return make_rule(
        id,
        code,
        "Forbid files matching restricted globs, suffixes, or names.",
        (),
        check,
        kw,
        scope="file",
        file_scope=scope,
        negative_existence=neg,
    )


def _is_ignored_dir(
    name: str, ignore_names: frozenset[str], ignore_prefixes: tuple[str, ...]
) -> bool:
    return name in ignore_names or any(name.startswith(p) for p in ignore_prefixes)


def make_require_files_rule(
    id: str,
    code: str,
    *,
    required_files: Sequence[str],
    parent_dir: str | None = None,
    parent_glob: str | None = None,
    ignore_prefixes: Sequence[str] = ("_", "."),
    ignore_dirs: Sequence[str] = (),
    **kw: Any,
) -> Rule:
    """Require listed relative files inside each checked-out matching directory."""
    if (parent_dir is None) == (parent_glob is None):
        raise PlumbConfigError(
            "fs.require_files requires exactly one of 'parent_dir' or 'parent_glob'"
        )
    req_files = tuple(
        normalize_rel_path(f)
        for f in require_str_list(required_files, "required_files", non_empty=True)
    )
    ign_pfx = tuple(p for p in require_str_list(ignore_prefixes, "ignore_prefixes") if p)
    ign_names = frozenset(require_str_list(ignore_dirs, "ignore_dirs"))
    if parent_glob is not None:
        valid_glob = require_str(parent_glob, "parent_glob")
        compile_posix_glob(valid_glob.strip("/"))
        fscope, norm_p = FileScope(include_globs=(valid_glob,)), None
    else:
        valid_dir = require_str(parent_dir, "parent_dir", non_empty=False)
        norm_p = normalize_rel_path(valid_dir)
        fscope = FileScope(under=norm_p) if norm_p else None

    def check(store: FactReader) -> list[Diagnostic]:
        inv, targets = store.inventory, []
        for rel_dir in sorted(inv.dirs):
            if not inv.is_checked_out(rel_dir):
                continue
            if parent_glob is not None:
                name = PurePosixPath(rel_dir).name
                if not _is_ignored_dir(name, ign_names, ign_pfx) and match_posix_glob(
                    rel_dir, parent_glob
                ):
                    targets.append(rel_dir)
            else:
                pfx = f"{norm_p}/" if norm_p else ""
                if pfx and not rel_dir.startswith(pfx):
                    continue
                child = rel_dir[len(pfx) :]
                if "/" not in child and not _is_ignored_dir(child, ign_names, ign_pfx):
                    targets.append(rel_dir)
        diags: list[Diagnostic] = []
        for cdir in targets:
            for req in req_files:
                target = f"{cdir}/{req}"
                store.record_inspected(target)
                if inv.get(target) is None:
                    diags.append(
                        Diagnostic(
                            code,
                            target,
                            f"missing required file {req!r} in {cdir!r}",
                            subject=f"missing:{target}",
                        )
                    )
        return diags

    return make_rule(
        id,
        code,
        f"Require files {list(req_files)!r} in matched directories.",
        (),
        check,
        kw,
        scope="repo",
        file_scope=fscope,
    )


RULE_FACTORIES = {
    "fs.forbid_paths": make_forbid_paths_rule,
    "fs.require_files": make_require_files_rule,
}
