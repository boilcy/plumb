"""Built-in documentation integrity rules for Markdown and justfile checks."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import re

from plumb.core.engine import FactStore
from plumb.extractors.justfile import JustfileFact
from plumb.extractors.markdown import MarkdownFact, iter_markdown_lines
from plumb.core.types import Diagnostic, PlumbConfigError, Rule

_SKIP_LINK_PREFIXES = ("#", "http://", "https://", "mailto:", "file://")


def _compile_regex(pattern: str, *, param_name: str) -> re.Pattern[str]:
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise PlumbConfigError(f"invalid regex for {param_name!r} ({pattern!r}): {exc}") from exc


def make_docs_broken_links_rule(
    id: str,
    code: str = "DOC001",
    *,
    description: str = "",
    rationale: str = "",
    fix_hint: str = "",
    include_globs: Sequence[str] = (),
    exclude_globs: Sequence[str] = (),
    under: str | None = None,
) -> Rule:
    """Create a rule that verifies local relative Markdown links resolve on disk."""
    inc = tuple(include_globs)
    exc = tuple(exclude_globs)

    def check(store: FactStore) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        for entry, raw_fact in store.facts(
            "markdown.doc",
            include_globs=inc,
            exclude_globs=exc,
            under=under,
        ):
            fact: MarkdownFact = raw_fact
            for link in fact.links:
                raw_target = link.raw_target.strip()
                if not raw_target or raw_target.lower().startswith(_SKIP_LINK_PREFIXES):
                    continue
                target_path = raw_target.split("#", 1)[0]
                if not target_path:
                    continue
                resolved = (entry.abs_path.parent / target_path).resolve()
                if not resolved.exists():
                    if store.inventory.sparse_roots:
                        try:
                            rel_target = resolved.relative_to(store.inventory.root).as_posix()
                        except ValueError:
                            rel_target = None
                        if rel_target is not None and not store.inventory.is_checked_out(
                            rel_target
                        ):
                            continue
                    diags.append(
                        Diagnostic(
                            code=code,
                            path=entry.rel_path,
                            line=link.line,
                            message=f"broken local link '{raw_target}'",
                            rule_id=id,
                            rationale=rationale,
                            fix_hint=fix_hint,
                        )
                    )
        return diags

    return Rule(
        id=id,
        code=code,
        description=description
        or "Verify local relative Markdown links resolve to existing targets.",
        requires=("markdown.doc",),
        fn=check,
        scope="file",
        rationale=rationale,
        fix_hint=fix_hint,
    )


def make_docs_unknown_just_recipes_rule(
    id: str,
    code: str = "DOC002",
    *,
    description: str = "",
    rationale: str = "",
    fix_hint: str = "",
    justfile_path: str = "justfile",
    include_globs: Sequence[str] = (),
    exclude_globs: Sequence[str] = (),
    under: str | None = None,
) -> Rule:
    """Create a rule that checks ``just <recipe>`` references against a justfile."""
    inc = tuple(include_globs)
    exc = tuple(exclude_globs)

    def check(store: FactStore) -> list[Diagnostic]:
        if store.inventory.get(justfile_path) is None:
            return []
        just_fact: JustfileFact = store.fact("justfile.recipes", justfile_path)
        recipes = just_fact.recipes

        diags: list[Diagnostic] = []
        for entry, raw_fact in store.facts(
            "markdown.doc",
            include_globs=inc,
            exclude_globs=exc,
            under=under,
        ):
            fact: MarkdownFact = raw_fact
            for cmd in fact.just_commands:
                if cmd.recipe not in recipes:
                    diags.append(
                        Diagnostic(
                            code=code,
                            path=entry.rel_path,
                            line=cmd.line,
                            message=(
                                f"unknown just recipe 'just {cmd.recipe}' (not in {justfile_path})"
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
        description=description
        or f"Verify referenced 'just <recipe>' commands exist in {justfile_path}.",
        requires=("markdown.doc", "justfile.recipes"),
        fn=check,
        scope="repo",
        rationale=rationale,
        fix_hint=fix_hint,
    )


def make_docs_forbidden_patterns_rule(
    id: str,
    code: str = "DOC003",
    *,
    description: str = "",
    rationale: str = "",
    fix_hint: str = "",
    pattern: str,
    message: str = "",
    exclude_globs: Sequence[str] = (),
    include_globs: Sequence[str] = (),
    under: str | None = None,
    allow_captures: Sequence[str] = (),
    capture_group: int = 0,
    skip_fences: bool = False,
) -> Rule:
    """Create a rule that flags Markdown lines matching a forbidden regex pattern."""
    compiled = _compile_regex(pattern, param_name="pattern")
    inc = tuple(include_globs)
    exc = tuple(exclude_globs)
    allowed = frozenset(allow_captures)

    def check(store: FactStore) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        for entry, raw_fact in store.facts(
            "markdown.doc",
            include_globs=inc,
            exclude_globs=exc,
            under=under,
        ):
            fact: MarkdownFact = raw_fact
            if skip_fences:
                line_iter = (
                    (line_no, line)
                    for line_no, line, in_fence, _ in iter_markdown_lines(fact.lines)
                    if not in_fence
                )
            else:
                line_iter = enumerate(fact.lines, 1)

            for line_no, line in line_iter:
                for match in compiled.finditer(line):
                    if allowed:
                        captured = match.group(capture_group)
                        if captured in allowed:
                            continue
                        matched_text = captured
                    else:
                        matched_text = match.group(0)

                    diag_msg = (
                        f"{message}: {matched_text!r}"
                        if message
                        else f"forbidden pattern match {matched_text!r}"
                    )
                    diags.append(
                        Diagnostic(
                            code=code,
                            path=entry.rel_path,
                            line=line_no,
                            message=diag_msg,
                            rule_id=id,
                            rationale=rationale,
                            fix_hint=fix_hint,
                        )
                    )
        return diags

    return Rule(
        id=id,
        code=code,
        description=description or f"Forbid Markdown lines matching pattern {pattern!r}.",
        requires=("markdown.doc",),
        fn=check,
        scope="file",
        rationale=rationale,
        fix_hint=fix_hint,
    )


RULE_FACTORIES: dict[str, Callable[..., Rule]] = {
    "docs.broken_links": make_docs_broken_links_rule,
    "docs.unknown_just_recipes": make_docs_unknown_just_recipes_rule,
    "docs.forbidden_patterns": make_docs_forbidden_patterns_rule,
}
