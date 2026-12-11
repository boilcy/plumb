"""Filesystem layout and byte-budget conformance rules."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import PurePosixPath

from plumb.core.engine import FactStore
from plumb.core.types import Diagnostic, Rule, match_posix_glob


def _under_any(rel_path: str, prefixes: tuple[str, ...]) -> bool:
    for prefix in prefixes:
        if not prefix or rel_path == prefix or rel_path.startswith(f"{prefix}/"):
            return True
    return False


def make_forbid_paths_rule(
    id: str,
    code: str,
    *,
    description: str = "",
    rationale: str = "",
    fix_hint: str = "",
    forbidden_globs: Sequence[str] = (),
    forbidden_suffixes: Sequence[str] = (),
    forbidden_names: Sequence[str] = (),
    allow_under: Sequence[str] = (),
    exclude_globs: Sequence[str] = (),
    under: str | None = None,
    message: str = "",
) -> Rule:
    """Create a rule forbidding files matching configured globs, suffixes, or names."""
    globs = tuple(forbidden_globs)
    lower_suffixes = tuple(s.lower() for s in forbidden_suffixes)
    names = frozenset(forbidden_names)
    allowed_prefixes = tuple(p.strip("/") for p in allow_under)
    excludes = tuple(exclude_globs)

    def check(store: FactStore) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        for entry in store.iter_files(exclude_globs=excludes, under=under):
            if allowed_prefixes and _under_any(entry.rel_path, allowed_prefixes):
                continue

            reason: str | None = None
            matched_glob = next((p for p in globs if match_posix_glob(entry.rel_path, p)), None)
            if matched_glob is not None:
                reason = f"matches forbidden glob {matched_glob!r}"
            else:
                rel_lower = entry.rel_path.lower()
                matched_sfx = next((s for s in lower_suffixes if rel_lower.endswith(s)), None)
                if matched_sfx is not None:
                    reason = f"has forbidden suffix {matched_sfx!r}"
                else:
                    filename = PurePosixPath(entry.rel_path).name
                    if filename in names:
                        reason = f"has forbidden filename {filename!r}"

            if reason is not None:
                diags.append(
                    Diagnostic(
                        code=code,
                        path=entry.rel_path,
                        message=message or f"forbidden path ({reason})",
                    )
                )
        return diags

    return Rule(
        id=id,
        code=code,
        description=description or "Forbid files matching restricted globs, suffixes, or names.",
        requires=(),
        fn=check,
        scope="repo",
        rationale=rationale,
        fix_hint=fix_hint,
    )


def make_require_files_rule(
    id: str,
    code: str,
    *,
    description: str = "",
    rationale: str = "",
    fix_hint: str = "",
    parent_dir: str,
    required_files: Sequence[str],
    ignore_prefixes: Sequence[str] = ("_", "."),
    ignore_dirs: Sequence[str] = (),
) -> Rule:
    """Create a rule requiring listed relative files inside each direct subdirectory."""
    norm_parent = "" if parent_dir in ("", ".") else parent_dir.strip("/")
    req_files = tuple(f.strip("/") for f in required_files)
    ignored_prefixes = tuple(p for p in ignore_prefixes if p)
    ignored_names = frozenset(ignore_dirs)

    def check(store: FactStore) -> list[Diagnostic]:
        inv = store.inventory
        prefix = f"{norm_parent}/" if norm_parent else ""
        child_dirs: list[tuple[str, str]] = []

        for rel_dir in sorted(inv.dirs):
            if prefix:
                if not rel_dir.startswith(prefix):
                    continue
                child_name = rel_dir[len(prefix) :]
            else:
                child_name = rel_dir
            if "/" in child_name:
                continue
            if child_name in ignored_names:
                continue
            if any(child_name.startswith(pfx) for pfx in ignored_prefixes):
                continue
            if not inv.is_checked_out(rel_dir):
                continue
            child_dirs.append((rel_dir, child_name))

        diags: list[Diagnostic] = []
        for child_dir, _child_name in child_dirs:
            for req in req_files:
                target = f"{child_dir}/{req}"
                store.record_inspected(target)
                if inv.get(target) is None:
                    diags.append(
                        Diagnostic(
                            code=code,
                            path=target,
                            message=f"missing required file {req!r} in {child_dir!r}",
                        )
                    )
        return diags

    return Rule(
        id=id,
        code=code,
        description=description
        or f"Require files {list(req_files)!r} in each subdirectory of {parent_dir!r}.",
        requires=(),
        fn=check,
        scope="repo",
        rationale=rationale,
        fix_hint=fix_hint,
    )


def make_asset_budget_rule(
    id: str,
    code: str,
    *,
    description: str = "",
    rationale: str = "",
    fix_hint: str = "",
    under: str | None = None,
    group_parent_dir: str | None = None,
    max_file_bytes: int | None = None,
    max_dir_bytes: int | None = None,
    exclude_globs: Sequence[str] = (),
    exempt_paths: Sequence[str] = (),
) -> Rule:
    """Create a rule enforcing per-file and per-subdirectory byte budgets."""
    excludes = tuple(exclude_globs)
    exempt_set = frozenset(p.strip("/") for p in exempt_paths)
    norm_group_parent = (
        None
        if group_parent_dir is None
        else ("" if group_parent_dir in ("", ".") else group_parent_dir.strip("/"))
    )

    def check(store: FactStore) -> list[Diagnostic]:
        entries = store.iter_files(exclude_globs=excludes, under=under)
        diags: list[Diagnostic] = []

        if max_file_bytes is not None:
            for entry in entries:
                if entry.rel_path in exempt_set:
                    continue
                if entry.size > max_file_bytes:
                    diags.append(
                        Diagnostic(
                            code=code,
                            path=entry.rel_path,
                            message=(
                                f"file size {entry.size} bytes exceeds budget of "
                                f"{max_file_bytes} bytes"
                            ),
                        )
                    )

        if norm_group_parent is not None and max_dir_bytes is not None:
            dir_totals: dict[str, int] = defaultdict(int)
            prefix = f"{norm_group_parent}/" if norm_group_parent else ""
            for entry in entries:
                if prefix:
                    if not entry.rel_path.startswith(prefix):
                        continue
                    rest = entry.rel_path[len(prefix) :]
                    if "/" not in rest:
                        continue
                    child = rest.split("/", 1)[0]
                    group_dir = f"{norm_group_parent}/{child}"
                else:
                    if "/" not in entry.rel_path:
                        continue
                    group_dir = entry.rel_path.split("/", 1)[0]
                dir_totals[group_dir] += entry.size

            for group_dir, total in sorted(dir_totals.items()):
                if group_dir in exempt_set:
                    continue
                if total > max_dir_bytes:
                    diags.append(
                        Diagnostic(
                            code=code,
                            path=group_dir,
                            message=(
                                f"directory size {total} bytes exceeds budget of "
                                f"{max_dir_bytes} bytes"
                            ),
                        )
                    )

        return diags

    return Rule(
        id=id,
        code=code,
        description=description or "Enforce per-file and per-directory asset byte budgets.",
        requires=(),
        fn=check,
        scope="repo",
        rationale=rationale,
        fix_hint=fix_hint,
    )


RULE_FACTORIES: dict[str, Callable[..., Rule]] = {
    "fs.forbid_paths": make_forbid_paths_rule,
    "fs.require_files": make_require_files_rule,
    "fs.asset_budget": make_asset_budget_rule,
}
