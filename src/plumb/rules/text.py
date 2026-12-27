"""Unified text, Markdown, Python comment, and sanitized C++ code pattern rule."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from plumb.core.glob import PlumbConfigError
from plumb.core.model import Diagnostic, FactReader, Rule
from plumb.facts.cpp import CPP_MODULE
from plumb.facts.markdown import MARKDOWN, iter_markdown_lines
from plumb.facts.python import PYTHON_AST, python_module_facts
from plumb.rules._common import (
    compile_regex,
    make_rule,
    pop_scope,
    require_bool,
    require_int,
    require_str_list,
)

_MODES = frozenset({"lines", "markdown", "python_comments", "cpp_code"})
_REQUIRES = {
    "lines": (),
    "markdown": ("markdown.doc",),
    "python_comments": ("python.module",),
    "cpp_code": ("cpp.module",),
}


def make_text_forbid_patterns_rule(
    id: str,
    code: str,
    *,
    mode: str = "lines",
    patterns: Sequence[str] = (),
    forbid_all: bool = False,
    allow_patterns: Sequence[str] = (),
    capture_group: int = 0,
    allow_captures: Sequence[str] = (),
    allow_marker: str | None = None,
    allow_marker_window: int = 2,
    skip_fences: bool = False,
    max_file_bytes: int = 1_048_576,
    message: str = "",
    **kw: Any,
) -> Rule:
    """Forbid regex patterns (or all items) across lines, Markdown, Python comments, or C++ code."""
    if mode not in _MODES:
        raise PlumbConfigError(f"Invalid mode {mode!r} (expected one of: {sorted(_MODES)})")
    scope = pop_scope(kw)
    f_all = require_bool(forbid_all, "forbid_all")
    pats = tuple(
        compile_regex(p, param_name="patterns") for p in require_str_list(patterns, "patterns")
    )
    if not pats and not f_all:
        raise PlumbConfigError("text.forbid_patterns requires 'patterns' or forbid_all = true")
    allow_re = tuple(
        compile_regex(p, param_name="allow_patterns")
        for p in require_str_list(allow_patterns, "allow_patterns")
    )
    cap_grp = require_int(capture_group, "capture_group", minimum=0)
    for pat in pats:
        if cap_grp > pat.groups:
            raise PlumbConfigError(
                f"capture_group={cap_grp} exceeds groups in pattern {pat.pattern!r}"
            )
    allowed_caps = frozenset(require_str_list(allow_captures, "allow_captures"))
    if allow_marker is not None and (not isinstance(allow_marker, str) or not allow_marker):
        raise PlumbConfigError("Parameter 'allow_marker' must be a non-empty string")
    window = require_int(allow_marker_window, "allow_marker_window", minimum=0)
    skip_f, max_bytes = (
        require_bool(skip_fences, "skip_fences"),
        require_int(max_file_bytes, "max_file_bytes", minimum=0),
    )
    if not isinstance(message, str):
        raise PlumbConfigError("Parameter 'message' must be a string")

    def scan_items(
        rel: str, items: Sequence[tuple[int, str]], raw_fn: Any, diags: list[Diagnostic]
    ) -> None:
        raw_lines: Sequence[str] | None = None

        def exempt(ln: int, txt: str) -> bool:
            nonlocal raw_lines
            if allow_re and any(p.search(txt) for p in allow_re):
                return True
            if allow_marker is not None:
                if raw_lines is None:
                    raw_lines = raw_fn()
                if any(allow_marker in s for s in raw_lines[max(0, ln - 1 - window) : ln]):
                    return True
            return False

        for ln, txt in items:
            if f_all:
                if not exempt(ln, txt):
                    snip = txt.strip()[:80]
                    diags.append(
                        Diagnostic(
                            code,
                            rel,
                            message or f"forbidden {mode} entry: {snip!r}",
                            ln,
                            subject=f"pattern:all:{snip}",
                        )
                    )
                continue
            for pat in pats:
                for m in pat.finditer(txt):
                    cap = m.group(cap_grp)
                    if allowed_caps and cap in allowed_caps:
                        continue
                    if exempt(ln, txt):
                        break
                    matched = cap if (allowed_caps or cap_grp) else m.group(0)
                    msg = f"{message}: {matched!r}" if message else f"forbidden match {matched!r}"
                    diags.append(
                        Diagnostic(code, rel, msg, ln, subject=f"pattern:{pat.pattern}:{matched}")
                    )

    def check(store: FactReader) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        if mode == "lines":
            for e in store.iter_files(scope):
                if max_bytes and e.size > max_bytes:
                    continue
                raw = e.read_bytes()
                if b"\x00" in raw[:8192]:
                    continue
                lines = raw.decode("utf-8", errors="replace").splitlines()
                scan_items(e.rel_path, list(enumerate(lines, 1)), lambda ls=lines: ls, diags)
        elif mode == "markdown":
            for e, f in store.facts(MARKDOWN, scope):
                items = (
                    [(ln, s) for ln, s, in_f, _ in iter_markdown_lines(f.lines) if not in_f]
                    if skip_f
                    else list(enumerate(f.lines, 1))
                )
                scan_items(e.rel_path, items, lambda fact=f: fact.lines, diags)
        elif mode == "python_comments":
            for e, f in python_module_facts(store, scope):
                items = [
                    (c.line, c.text)
                    for c in f.comments
                    if not (c.line == 1 and c.text.startswith("#!"))
                ]
                scan_items(
                    e.rel_path,
                    items,
                    lambda rp=e.rel_path: store.fact(PYTHON_AST, rp).source.splitlines(),
                    diags,
                )
        else:
            for e, f in store.facts(CPP_MODULE, scope):
                scan_items(
                    e.rel_path,
                    list(enumerate(f.sanitized.splitlines(), 1)),
                    lambda ent=e: ent.read_text(errors="replace").splitlines(),
                    diags,
                )
        return diags

    return make_rule(
        id,
        code,
        f"Forbid disallowed patterns in {mode!r} mode.",
        _REQUIRES[mode],
        check,
        kw,
        scope="file",
        file_scope=scope,
    )


RULE_FACTORIES = {"text.forbid_patterns": make_text_forbid_patterns_rule}
