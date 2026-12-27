"""Built-in Python import, cycle, comment, and symbol conformance rules."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fnmatch import fnmatchcase
from pathlib import PurePosixPath
import re
import sys

from plumb.derived.graph import build_python_import_graph, find_cycles
from plumb.core.engine import FactStore
from plumb.extractors.python import PythonModuleFact, resolve_import_base_and_members
from plumb.core.types import Diagnostic, PlumbConfigError, Rule

_STDLIB_MODULES: frozenset[str] = frozenset(sys.stdlib_module_names) | {"__future__"}


def _compile_regex(pattern: str, *, param_name: str) -> re.Pattern[str]:
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise PlumbConfigError(f"invalid regex for {param_name!r} ({pattern!r}): {exc}") from exc


def _matches_prefix(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(f"{prefix}.")


def _matches_any_prefix(module: str, prefixes: tuple[str, ...]) -> bool:
    return any(_matches_prefix(module, pfx) for pfx in prefixes)


def _match_path_prefix(rel_path: str, pattern: str) -> tuple[str, list[str]] | None:
    """Match a POSIX path against a directory pattern that may contain segment wildcards."""
    path_parts = [p for p in rel_path.strip("/").split("/") if p]
    pat_parts = [p for p in pattern.strip("/").split("/") if p]
    if not pat_parts or len(path_parts) <= len(pat_parts):
        return None
    for seg, pat in zip(path_parts, pat_parts, strict=False):
        if not fnmatchcase(seg, pat):
            return None
    matched_dir = "/".join(path_parts[: len(pat_parts)])
    remainder = path_parts[len(pat_parts) :]
    return matched_dir, remainder


def _resolve_concrete_src_root(rel_path: str, src_root: str | None) -> str | None:
    if src_root is None:
        return None
    norm = src_root.strip("/")
    if not norm or norm == ".":
        return ""
    if not any(ch in norm for ch in "*?["):
        return norm
    matched = _match_path_prefix(rel_path, norm)
    if matched is not None:
        return matched[0]
    return norm


def _sibling_context(
    rel_path: str,
    sibling_isolation_root: str,
    src_root: str | None,
) -> tuple[str, str, str | None, str] | None:
    """Return ``(matched_root_dir, current_sibling, effective_src_root, pkg_prefix)``."""
    matched = _match_path_prefix(rel_path, sibling_isolation_root)
    if matched is None:
        return None
    matched_root_dir, remainder = matched
    if len(remainder) == 1:
        if remainder[0] == "__init__.py":
            return None
        current_sibling = PurePosixPath(remainder[0]).stem
    else:
        current_sibling = remainder[0]

    root_parts = matched_root_dir.split("/")
    concrete_src = _resolve_concrete_src_root(rel_path, src_root)
    if concrete_src is not None:
        if concrete_src == "":
            pkg_prefix = ".".join(root_parts)
        elif matched_root_dir == concrete_src:
            pkg_prefix = ""
        elif matched_root_dir.startswith(f"{concrete_src}/"):
            sub = matched_root_dir[len(concrete_src) + 1 :]
            pkg_prefix = ".".join(sub.split("/"))
        else:
            pkg_prefix = ".".join(root_parts)
        return matched_root_dir, current_sibling, concrete_src, pkg_prefix

    if "src" in root_parts:
        src_idx = len(root_parts) - 1 - root_parts[::-1].index("src")
        effective_src = "/".join(root_parts[: src_idx + 1])
        pkg_prefix = ".".join(root_parts[src_idx + 1 :])
        return matched_root_dir, current_sibling, effective_src, pkg_prefix

    return matched_root_dir, current_sibling, None, ".".join(root_parts)


def _known_siblings_in_dir(store: FactStore, matched_root_dir: str) -> frozenset[str]:
    prefix = f"{matched_root_dir}/"
    siblings: set[str] = set()
    for entry in store.inventory.files:
        if not entry.rel_path.startswith(prefix):
            continue
        rest = entry.rel_path[len(prefix) :].split("/")
        if len(rest) == 1:
            if rest[0].endswith(".py") and rest[0] != "__init__.py":
                siblings.add(PurePosixPath(rest[0]).stem)
        else:
            siblings.add(rest[0])
    return frozenset(siblings)


def _forbidden_sibling_target(
    mod: str,
    *,
    pkg_prefix: str,
    current_sibling: str,
    allowed_siblings: frozenset[str],
    known_siblings: frozenset[str] | None,
    require_known_sibling: bool = False,
) -> str | None:
    if pkg_prefix:
        if not mod.startswith(f"{pkg_prefix}."):
            return None
        rest = mod[len(pkg_prefix) + 1 :]
        target_sibling = rest.split(".", 1)[0]
        if (
            require_known_sibling
            and known_siblings is not None
            and target_sibling not in known_siblings
        ):
            return None
    else:
        target_sibling = mod.split(".", 1)[0]
        if known_siblings is not None and target_sibling not in known_siblings:
            return None

    if target_sibling == current_sibling or target_sibling in allowed_siblings:
        return None
    return target_sibling


def make_forbid_imports_rule(
    id: str,
    code: str,
    *,
    description: str = "",
    rationale: str = "",
    fix_hint: str = "",
    under: str | None = None,
    src_root: str | None = None,
    include_globs: Sequence[str] = (),
    exclude_globs: Sequence[str] = (),
    forbidden_prefixes: Sequence[str] = (),
    allow_only_stdlib: bool = False,
    allowed_prefixes: Sequence[str] = (),
    eager_only: bool = False,
    ignore_type_checking: bool = True,
    sibling_isolation_root: str | None = None,
    allowed_siblings: Sequence[str] = (),
) -> Rule:
    """Create a rule forbidding specified imports, non-stdlib imports, or cross-sibling imports."""
    inc = tuple(include_globs)
    exc = tuple(exclude_globs)
    forbidden = tuple(forbidden_prefixes)
    allowed = tuple(allowed_prefixes)
    allowed_sibs = frozenset(allowed_siblings)

    def _is_stdlib_or_allowed(mod: str) -> bool:
        root_mod = mod.split(".", 1)[0]
        return root_mod in _STDLIB_MODULES or _matches_any_prefix(mod, allowed)

    def run(store: FactStore) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        known_siblings_cache: dict[str, frozenset[str]] = {}

        effective_under = under
        if (
            effective_under is None
            and sibling_isolation_root is not None
            and not any(ch in sibling_isolation_root for ch in "*?[")
        ):
            effective_under = sibling_isolation_root

        for entry, fact in store.facts(
            "python.module",
            under=effective_under,
            include_globs=inc,
            exclude_globs=exc,
        ):
            assert isinstance(fact, PythonModuleFact)
            sib_ctx = (
                _sibling_context(entry.rel_path, sibling_isolation_root, src_root)
                if sibling_isolation_root is not None
                else None
            )
            effective_src_root = (
                sib_ctx[2]
                if sib_ctx is not None
                else _resolve_concrete_src_root(entry.rel_path, src_root)
            )
            known_sibs: frozenset[str] | None = None
            has_root_init = False
            if sib_ctx is not None:
                matched_dir = sib_ctx[0]
                if matched_dir not in known_siblings_cache:
                    known_siblings_cache[matched_dir] = _known_siblings_in_dir(store, matched_dir)
                known_sibs = known_siblings_cache[matched_dir]
                has_root_init = f"{matched_dir}/__init__.py" in store.inventory.by_path

            for imp in fact.imports:
                if ignore_type_checking and imp.in_type_checking:
                    continue
                if eager_only and not imp.eager:
                    continue

                base, members = resolve_import_base_and_members(
                    imp,
                    entry.rel_path,
                    src_root=effective_src_root,
                )

                if forbidden:
                    if (
                        base is not None
                        and _matches_any_prefix(base, forbidden)
                        and not _matches_any_prefix(base, allowed)
                    ):
                        diags.append(
                            Diagnostic(
                                code=code,
                                path=entry.rel_path,
                                line=imp.line,
                                column=imp.col,
                                message=f"forbidden import {base!r}",
                                rule_id=id,
                                rationale=rationale,
                                fix_hint=fix_hint,
                            )
                        )
                    else:
                        for member in members:
                            if _matches_any_prefix(member, forbidden) and not _matches_any_prefix(
                                member, allowed
                            ):
                                diags.append(
                                    Diagnostic(
                                        code=code,
                                        path=entry.rel_path,
                                        line=imp.line,
                                        column=imp.col,
                                        message=f"forbidden import {member!r}",
                                        rule_id=id,
                                        rationale=rationale,
                                        fix_hint=fix_hint,
                                    )
                                )

                if allow_only_stdlib:
                    if base is not None:
                        if not _is_stdlib_or_allowed(base):
                            if members:
                                disallowed = [m for m in members if not _is_stdlib_or_allowed(m)]
                                if len(disallowed) == len(members):
                                    diags.append(
                                        Diagnostic(
                                            code=code,
                                            path=entry.rel_path,
                                            line=imp.line,
                                            column=imp.col,
                                            message=f"non-stdlib import {base!r} is not allowed",
                                            rule_id=id,
                                            rationale=rationale,
                                            fix_hint=fix_hint,
                                        )
                                    )
                                else:
                                    for m in disallowed:
                                        diags.append(
                                            Diagnostic(
                                                code=code,
                                                path=entry.rel_path,
                                                line=imp.line,
                                                column=imp.col,
                                                message=f"non-stdlib import {m!r} is not allowed",
                                                rule_id=id,
                                                rationale=rationale,
                                                fix_hint=fix_hint,
                                            )
                                        )
                            else:
                                diags.append(
                                    Diagnostic(
                                        code=code,
                                        path=entry.rel_path,
                                        line=imp.line,
                                        column=imp.col,
                                        message=f"non-stdlib import {base!r} is not allowed",
                                        rule_id=id,
                                        rationale=rationale,
                                        fix_hint=fix_hint,
                                    )
                                )
                    else:
                        for m in members:
                            if not _is_stdlib_or_allowed(m):
                                diags.append(
                                    Diagnostic(
                                        code=code,
                                        path=entry.rel_path,
                                        line=imp.line,
                                        column=imp.col,
                                        message=f"non-stdlib import {m!r} is not allowed",
                                        rule_id=id,
                                        rationale=rationale,
                                        fix_hint=fix_hint,
                                    )
                                )

                if sib_ctx is not None:
                    _, current_sibling, _, pkg_prefix = sib_ctx
                    base_bad_sib = (
                        _forbidden_sibling_target(
                            base,
                            pkg_prefix=pkg_prefix,
                            current_sibling=current_sibling,
                            allowed_siblings=allowed_sibs,
                            known_siblings=known_sibs,
                        )
                        if base is not None
                        else None
                    )
                    if base_bad_sib is not None:
                        diags.append(
                            Diagnostic(
                                code=code,
                                path=entry.rel_path,
                                line=imp.line,
                                column=imp.col,
                                message=(
                                    f"sibling {current_sibling!r} must not import "
                                    f"sibling {base_bad_sib!r} ({base!r})"
                                ),
                                rule_id=id,
                                rationale=rationale,
                                fix_hint=fix_hint,
                            )
                        )
                    else:
                        for member in members:
                            mem_bad_sib = _forbidden_sibling_target(
                                member,
                                pkg_prefix=pkg_prefix,
                                current_sibling=current_sibling,
                                allowed_siblings=allowed_sibs,
                                known_siblings=known_sibs,
                                require_known_sibling=has_root_init,
                            )
                            if mem_bad_sib is not None:
                                diags.append(
                                    Diagnostic(
                                        code=code,
                                        path=entry.rel_path,
                                        line=imp.line,
                                        column=imp.col,
                                        message=(
                                            f"sibling {current_sibling!r} must not import "
                                            f"sibling {mem_bad_sib!r} ({member!r})"
                                        ),
                                        rule_id=id,
                                        rationale=rationale,
                                        fix_hint=fix_hint,
                                    )
                                )

        return diags

    return Rule(
        id=id,
        code=code,
        description=description or "Enforce Python import boundaries",
        requires=("python.module",),
        fn=run,
        scope="file",
        rationale=rationale,
        fix_hint=fix_hint,
    )


def make_forbid_import_cycles_rule(
    id: str,
    code: str,
    *,
    description: str = "",
    rationale: str = "",
    fix_hint: str = "",
    src_root: str,
    package_prefix: str = "",
    include_type_checking: bool = False,
) -> Rule:
    """Create a rule that forbids directed import cycles under `src_root`."""

    def run(store: FactStore) -> list[Diagnostic]:
        graph = build_python_import_graph(
            store,
            src_root=src_root,
            package_prefix=package_prefix,
            include_type_checking=include_type_checking,
        )
        cycles = find_cycles(graph.edges)
        diags: list[Diagnostic] = []
        for cycle in cycles:
            path = graph.module_files.get(cycle[0], "")
            chain = " -> ".join(cycle)
            diags.append(
                Diagnostic(
                    code=code,
                    path=path,
                    message=f"import cycle detected: {chain}",
                    rule_id=id,
                    rationale=rationale,
                    fix_hint=fix_hint,
                )
            )
        return diags

    return Rule(
        id=id,
        code=code,
        description=description or "Forbid circular Python imports",
        requires=("python.module",),
        fn=run,
        scope="repo",
        rationale=rationale,
        fix_hint=fix_hint,
    )


def make_forbid_comments_rule(
    id: str,
    code: str,
    *,
    description: str = "",
    rationale: str = "",
    fix_hint: str = "",
    under: str | None = None,
    include_globs: Sequence[str] = (),
    exclude_globs: Sequence[str] = (),
    allow_patterns: Sequence[str] = (),
    allow_globs: Sequence[str] = (),
) -> Rule:
    """Create a rule that forbids inline `#` comments except line-1 shebangs and allowlists."""
    inc = tuple(include_globs)
    exc = tuple(exclude_globs) + tuple(allow_globs)
    compiled_allow = tuple(
        _compile_regex(pat, param_name="allow_patterns") for pat in allow_patterns
    )

    def run(store: FactStore) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        for entry, fact in store.facts(
            "python.module",
            under=under,
            include_globs=inc,
            exclude_globs=exc,
        ):
            assert isinstance(fact, PythonModuleFact)
            for comment in fact.comments:
                if comment.line == 1 and comment.text.startswith("#!"):
                    continue
                if any(pat.search(comment.text) for pat in compiled_allow):
                    continue
                diags.append(
                    Diagnostic(
                        code=code,
                        path=entry.rel_path,
                        line=comment.line,
                        column=comment.col,
                        message=f"forbidden comment: {comment.text}",
                        rule_id=id,
                        rationale=rationale,
                        fix_hint=fix_hint,
                    )
                )
        return diags

    return Rule(
        id=id,
        code=code,
        description=description or "Forbid inline Python comments",
        requires=("python.module",),
        fn=run,
        scope="file",
        rationale=rationale,
        fix_hint=fix_hint,
    )


def _matches_forbidden_base(base: str, forbidden_bases: tuple[str, ...]) -> str | None:
    head = base.split("[", 1)[0].strip()
    for fb in forbidden_bases:
        if base == fb or head == fb or head.endswith(f".{fb}"):
            return fb
    return None


def make_forbid_symbols_rule(
    id: str,
    code: str,
    *,
    description: str = "",
    rationale: str = "",
    fix_hint: str = "",
    under: str | None = None,
    include_globs: Sequence[str] = (),
    exclude_globs: Sequence[str] = (),
    forbidden_class_names: Sequence[str] = (),
    forbidden_class_suffixes: Sequence[str] = (),
    forbidden_bases: Sequence[str] = (),
    forbid_typing_any: bool = False,
    forbidden_string_patterns: Sequence[str] = (),
) -> Rule:
    """Create a rule forbidding specific class names, suffixes, bases, `typing.Any`, or strings."""
    inc = tuple(include_globs)
    exc = tuple(exclude_globs)
    bad_names = frozenset(forbidden_class_names)
    bad_suffixes = tuple(forbidden_class_suffixes)
    bad_bases = tuple(forbidden_bases)
    bad_string_res = tuple(
        _compile_regex(pat, param_name="forbidden_string_patterns")
        for pat in forbidden_string_patterns
    )

    def run(store: FactStore) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        for entry, fact in store.facts(
            "python.module",
            under=under,
            include_globs=inc,
            exclude_globs=exc,
        ):
            assert isinstance(fact, PythonModuleFact)

            for cls in fact.classes:
                if cls.name in bad_names:
                    diags.append(
                        Diagnostic(
                            code=code,
                            path=entry.rel_path,
                            line=cls.line,
                            message=f"forbidden class name {cls.name!r}",
                            rule_id=id,
                            rationale=rationale,
                            fix_hint=fix_hint,
                        )
                    )
                for sfx in bad_suffixes:
                    if cls.name.endswith(sfx):
                        diags.append(
                            Diagnostic(
                                code=code,
                                path=entry.rel_path,
                                line=cls.line,
                                message=f"class {cls.name!r} uses forbidden suffix {sfx!r}",
                                rule_id=id,
                                rationale=rationale,
                                fix_hint=fix_hint,
                            )
                        )
                if bad_bases:
                    for base in cls.bases:
                        matched_base = _matches_forbidden_base(base, bad_bases)
                        if matched_base is not None:
                            diags.append(
                                Diagnostic(
                                    code=code,
                                    path=entry.rel_path,
                                    line=cls.line,
                                    message=(
                                        f"class {cls.name!r} inherits from forbidden base {base!r}"
                                    ),
                                    rule_id=id,
                                    rationale=rationale,
                                    fix_hint=fix_hint,
                                )
                            )

            if forbid_typing_any:
                for imp in fact.imports:
                    if (
                        imp.level == 0
                        and imp.module in ("typing", "typing_extensions")
                        and "Any" in imp.names
                    ):
                        diags.append(
                            Diagnostic(
                                code=code,
                                path=entry.rel_path,
                                line=imp.line,
                                column=imp.col,
                                message="forbidden typing.Any import",
                                rule_id=id,
                                rationale=rationale,
                                fix_hint=fix_hint,
                            )
                        )
                for line, col, ref_name in fact.typing_any_refs:
                    diags.append(
                        Diagnostic(
                            code=code,
                            path=entry.rel_path,
                            line=line,
                            column=col,
                            message=f"forbidden typing.Any usage ({ref_name})",
                            rule_id=id,
                            rationale=rationale,
                            fix_hint=fix_hint,
                        )
                    )

            if bad_string_res:
                for lineno, value in fact.string_constants:
                    for pat in bad_string_res:
                        if pat.search(value):
                            diags.append(
                                Diagnostic(
                                    code=code,
                                    path=entry.rel_path,
                                    line=lineno,
                                    message=f"forbidden string literal matching {pat.pattern!r}",
                                    rule_id=id,
                                    rationale=rationale,
                                    fix_hint=fix_hint,
                                )
                            )

        return diags

    return Rule(
        id=id,
        code=code,
        description=description or "Forbid disallowed Python symbols and patterns",
        requires=("python.module",),
        fn=run,
        scope="file",
        rationale=rationale,
        fix_hint=fix_hint,
    )


RULE_FACTORIES: dict[str, Callable[..., Rule]] = {
    "python.forbid_imports": make_forbid_imports_rule,
    "python.forbid_import_cycles": make_forbid_import_cycles_rule,
    "python.forbid_comments": make_forbid_comments_rule,
    "python.forbid_symbols": make_forbid_symbols_rule,
}
