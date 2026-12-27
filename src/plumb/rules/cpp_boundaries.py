"""Built-in C/C++ include and base-class boundary conformance rules."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import re

from plumb.core.engine import FactStore
from plumb.core.types import Diagnostic, PlumbConfigError, Rule
from plumb.extractors.cpp import CppModuleFact


def _compile_regex(pattern: str, *, param_name: str) -> re.Pattern[str]:
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise PlumbConfigError(f"invalid regex for {param_name!r} ({pattern!r}): {exc}") from exc


def _matches_include_prefix(header: str, prefix: str) -> bool:
    norm_pfx = prefix.rstrip("/")
    if not norm_pfx:
        return False
    return header == prefix or header == norm_pfx or header.startswith(f"{norm_pfx}/")


def _strip_leading_root_scope(type_name: str) -> str:
    stripped = type_name.strip()
    if stripped.startswith("::"):
        return stripped[2:].strip()
    return stripped


def _strip_template_args(type_name: str) -> str:
    out: list[str] = []
    depth = 0
    for ch in type_name:
        if ch == "<":
            depth += 1
        elif ch == ">":
            if depth > 0:
                depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out).strip()


def make_cpp_forbid_includes_rule(
    id: str,
    code: str,
    *,
    description: str = "",
    rationale: str = "",
    fix_hint: str = "",
    under: str | None = None,
    include_globs: Sequence[str] = (),
    exclude_globs: Sequence[str] = (),
    forbidden_prefixes: Sequence[str] = (),
    forbidden_patterns: Sequence[str] = (),
) -> Rule:
    """Create a rule forbidding C/C++ `#include` headers matching prefixes or regex patterns."""
    inc = tuple(include_globs)
    exc = tuple(exclude_globs)
    prefixes = tuple(forbidden_prefixes)
    compiled_patterns = tuple(
        _compile_regex(pat, param_name="forbidden_patterns") for pat in forbidden_patterns
    )

    def run(store: FactStore) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        for entry, fact in store.facts(
            "cpp.module",
            under=under,
            include_globs=inc,
            exclude_globs=exc,
        ):
            assert isinstance(fact, CppModuleFact)
            for item in fact.includes:
                header = item.header.strip()
                matched_reason: str | None = None
                for pfx in prefixes:
                    if _matches_include_prefix(header, pfx):
                        matched_reason = f"matches forbidden prefix {pfx!r}"
                        break
                if matched_reason is None:
                    for pat in compiled_patterns:
                        if pat.search(header):
                            matched_reason = f"matches forbidden pattern {pat.pattern!r}"
                            break
                if matched_reason is not None:
                    diags.append(
                        Diagnostic(
                            code=code,
                            path=entry.rel_path,
                            line=item.line,
                            message=f"forbidden C/C++ include {header!r} ({matched_reason})",
                            rule_id=id,
                            rationale=rationale,
                            fix_hint=fix_hint,
                        )
                    )
        return diags

    return Rule(
        id=id,
        code=code,
        description=description or "Forbid disallowed C/C++ #include directives",
        requires=("cpp.module",),
        fn=run,
        scope="file",
        rationale=rationale,
        fix_hint=fix_hint,
    )


def make_cpp_forbid_base_classes_rule(
    id: str,
    code: str,
    *,
    description: str = "",
    rationale: str = "",
    fix_hint: str = "",
    under: str | None = None,
    include_globs: Sequence[str] = (),
    exclude_globs: Sequence[str] = (),
    forbidden_bases: Sequence[str] = (),
    allow_comment_marker: str | None = None,
    allow_comment_window_lines: int = 2,
) -> Rule:
    """Create a rule forbidding C++ classes/structs from inheriting from disallowed base types."""
    inc = tuple(include_globs)
    exc = tuple(exclude_globs)
    window_lines = max(0, allow_comment_window_lines)

    exact_matchers: list[tuple[str, str, str]] = []
    regex_matchers: list[re.Pattern[str]] = []
    for spec in forbidden_bases:
        if spec.startswith("re:"):
            regex_matchers.append(_compile_regex(spec[3:], param_name="forbidden_bases"))
        else:
            raw = spec.strip()
            no_root = _strip_leading_root_scope(raw)
            no_tpl = _strip_template_args(no_root)
            exact_matchers.append((raw, no_root, no_tpl))

    def _is_forbidden_base(base: str) -> bool:
        raw = base.strip()
        no_root = _strip_leading_root_scope(raw)
        no_tpl = _strip_template_args(no_root)

        for fb_raw, fb_no_root, fb_no_tpl in exact_matchers:
            if (
                raw == fb_raw
                or no_root == fb_no_root
                or no_tpl == fb_no_tpl
                or (fb_no_tpl and no_tpl.endswith(f"::{fb_no_tpl}"))
            ):
                return True
        for pat in regex_matchers:
            if pat.search(raw) or pat.search(no_root) or pat.search(no_tpl):
                return True
        return False

    def run(store: FactStore) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        for entry, fact in store.facts(
            "cpp.module",
            under=under,
            include_globs=inc,
            exclude_globs=exc,
        ):
            assert isinstance(fact, CppModuleFact)
            for cls in fact.classes:
                if allow_comment_marker:
                    start_idx = max(0, cls.line - 1 - window_lines)
                    window = fact.lines[start_idx : cls.line]
                    if any(allow_comment_marker in line_text for line_text in window):
                        continue
                for base in cls.bases:
                    if _is_forbidden_base(base):
                        diags.append(
                            Diagnostic(
                                code=code,
                                path=entry.rel_path,
                                line=cls.line,
                                message=(
                                    f"C++ class {cls.name!r} inherits from forbidden base {base!r}"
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
        description=description or "Forbid disallowed C++ base classes",
        requires=("cpp.module",),
        fn=run,
        scope="file",
        rationale=rationale,
        fix_hint=fix_hint,
    )


RULE_FACTORIES: dict[str, Callable[..., Rule]] = {
    "cpp.forbid_includes": make_cpp_forbid_includes_rule,
    "cpp.forbid_base_classes": make_cpp_forbid_base_classes_rule,
}
