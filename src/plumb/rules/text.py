"""Unified text, Markdown, Python comment, and sanitized C++ code pattern rule."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import re
from typing import Any

from plumb.core.glob import PlumbConfigError
from plumb.core.model import Diagnostic, FactReader, Rule
from plumb.core.validate import (
    compile_regex,
    require_bool,
    require_choice,
    require_int,
    require_str,
    require_str_list,
)
from plumb.facts.cpp import CPP_MODULE
from plumb.facts.markdown import MARKDOWN, iter_markdown_lines
from plumb.facts.python import PYTHON_AST, python_module_facts
from plumb.rules._common import has_allow_marker, make_rule, pop_scope

_MODES = frozenset({"lines", "markdown", "python_comments", "cpp_code"})
_REQUIRES = {
    "lines": (),
    "markdown": ("markdown.doc",),
    "python_comments": ("python.module",),
    "cpp_code": ("cpp.module",),
}


def _scan_text_items(
    rel_path: str,
    items: Sequence[tuple[int, str]],
    raw_lines_fn: Callable[[], Sequence[str]],
    *,
    code: str,
    mode: str,
    forbid_all: bool,
    patterns: Sequence[re.Pattern[str]],
    allow_re: Sequence[re.Pattern[str]],
    capture_group: int,
    allowed_caps: frozenset[str],
    allow_marker: str | None,
    window: int,
    message: str,
    out: list[Diagnostic],
) -> None:
    raw_lines: Sequence[str] | None = None

    def exempt(line_no: int, text: str) -> bool:
        nonlocal raw_lines
        if allow_re and any(p.search(text) for p in allow_re):
            return True
        if allow_marker is not None:
            if raw_lines is None:
                raw_lines = raw_lines_fn()
            if has_allow_marker(raw_lines, line_no, allow_marker, window):
                return True
        return False

    for line_no, text in items:
        if forbid_all:
            if not exempt(line_no, text):
                snip = text.strip()[:80]
                out.append(
                    Diagnostic(
                        code,
                        rel_path,
                        message or f"forbidden {mode} entry: {snip!r}",
                        line_no,
                        subject=f"pattern:all:{snip}",
                    )
                )
            continue
        for pat in patterns:
            for m in pat.finditer(text):
                cap = m.group(capture_group)
                if allowed_caps and cap in allowed_caps:
                    continue
                if exempt(line_no, text):
                    break
                matched = cap if (allowed_caps or capture_group) else m.group(0)
                msg = f"{message}: {matched!r}" if message else f"forbidden match {matched!r}"
                out.append(
                    Diagnostic(
                        code, rel_path, msg, line_no, subject=f"pattern:{pat.pattern}:{matched}"
                    )
                )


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
    valid_mode = require_choice(mode, "mode", _MODES)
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
    marker = require_str(allow_marker, "allow_marker") if allow_marker is not None else None
    window = require_int(allow_marker_window, "allow_marker_window", minimum=0)
    skip_f = require_bool(skip_fences, "skip_fences")
    max_bytes = require_int(max_file_bytes, "max_file_bytes", minimum=0)
    msg_text = require_str(message, "message", non_empty=False)

    def check(store: FactReader) -> list[Diagnostic]:
        diags: list[Diagnostic] = []

        def scan(
            rel: str, items: Sequence[tuple[int, str]], fn: Callable[[], Sequence[str]]
        ) -> None:
            _scan_text_items(
                rel,
                items,
                fn,
                code=code,
                mode=valid_mode,
                forbid_all=f_all,
                patterns=pats,
                allow_re=allow_re,
                capture_group=cap_grp,
                allowed_caps=allowed_caps,
                allow_marker=marker,
                window=window,
                message=msg_text,
                out=diags,
            )

        if valid_mode == "lines":
            for entry in store.iter_files(scope):
                if max_bytes and entry.size > max_bytes:
                    continue
                raw = entry.read_bytes()
                if b"\x00" in raw[:8192]:
                    continue
                lines = raw.decode("utf-8", errors="replace").splitlines()
                scan(entry.rel_path, list(enumerate(lines, 1)), lambda ls=lines: ls)
        elif valid_mode == "markdown":
            for entry, fact in store.facts(MARKDOWN, scope):
                items = (
                    [(ln, s) for ln, s, in_f, _ in iter_markdown_lines(fact.lines) if not in_f]
                    if skip_f
                    else list(enumerate(fact.lines, 1))
                )
                scan(entry.rel_path, items, lambda f=fact: f.lines)
        elif valid_mode == "python_comments":
            for entry, fact in python_module_facts(store, scope):
                items = [
                    (c.line, c.text)
                    for c in fact.comments
                    if not (c.line == 1 and c.text.startswith("#!"))
                ]
                scan(
                    entry.rel_path,
                    items,
                    lambda rp=entry.rel_path: store.fact(PYTHON_AST, rp).source.splitlines(),
                )
        else:
            for entry, fact in store.facts(CPP_MODULE, scope):
                scan(
                    entry.rel_path,
                    list(enumerate(fact.sanitized.splitlines(), 1)),
                    lambda ent=entry: ent.read_text(errors="replace").splitlines(),
                )
        return diags

    return make_rule(
        id,
        code,
        f"Forbid disallowed patterns in {valid_mode!r} mode.",
        _REQUIRES[valid_mode],
        check,
        kw,
        scope="file",
        file_scope=scope,
    )


RULE_FACTORIES = {"text.forbid_patterns": make_text_forbid_patterns_rule}
