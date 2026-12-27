"""C++ base-class inheritance boundary rule (`cpp.forbid_base_classes`)."""

from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any

from plumb.core.glob import PlumbConfigError
from plumb.core.model import Diagnostic, FactReader, Rule
from plumb.facts.cpp import CPP_MODULE
from plumb.rules._common import (
    compile_regex,
    make_rule,
    pop_scope,
    require_int,
    require_str_list,
)


def _strip_root(name: str) -> str:
    s = name.strip()
    return s[2:].strip() if s.startswith("::") else s


def _strip_tpl(name: str) -> str:
    out, depth = [], 0
    for ch in name:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(ch)
    return "".join(out).strip()


def make_cpp_forbid_base_classes_rule(
    id: str,
    code: str,
    *,
    forbidden_bases: Sequence[str],
    allow_marker: str | None = None,
    allow_marker_window: int = 2,
    **kw: Any,
) -> Rule:
    """Forbid C++ classes or structs from inheriting from disallowed base types."""
    scope = pop_scope(kw)
    specs = require_str_list(forbidden_bases, "forbidden_bases", non_empty=True)
    if allow_marker is not None and (not isinstance(allow_marker, str) or not allow_marker):
        raise PlumbConfigError("Parameter 'allow_marker' must be a non-empty string")
    window = require_int(allow_marker_window, "allow_marker_window", minimum=0)

    exact_m: list[tuple[str, str, str]] = []
    regex_m: list[re.Pattern[str]] = []
    for spec in specs:
        if spec.startswith("re:"):
            regex_m.append(compile_regex(spec[3:], param_name="forbidden_bases"))
        else:
            nr = _strip_root(raw := spec.strip())
            exact_m.append((raw, nr, _strip_tpl(nr)))

    def is_forb(base: str) -> bool:
        nr = _strip_root(raw := base.strip())
        nt = _strip_tpl(nr)
        if any(
            raw == r or nr == fnr or nt == fnt or (fnt and nt.endswith(f"::{fnt}"))
            for r, fnr, fnt in exact_m
        ):
            return True
        return any(p.search(raw) or p.search(nr) or p.search(nt) for p in regex_m)

    def check(store: FactReader) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        for entry, fact in store.facts(CPP_MODULE, scope):
            raw_lines: list[str] | None = None
            for cls in fact.classes:
                if not (bad := [b for b in cls.bases if is_forb(b)]):
                    continue
                if allow_marker is not None:
                    if raw_lines is None:
                        raw_lines = entry.read_text(encoding="utf-8", errors="replace").splitlines()
                    if any(
                        allow_marker in ln
                        for ln in raw_lines[max(0, cls.line - 1 - window) : cls.line]
                    ):
                        continue
                for base in bad:
                    diags.append(
                        Diagnostic(
                            code,
                            entry.rel_path,
                            f"C++ class {cls.name!r} inherits from forbidden base {base!r}",
                            cls.line,
                            subject=f"base:{cls.name}:{base}",
                        )
                    )
        return diags

    return make_rule(
        id,
        code,
        "Forbid disallowed C++ base classes.",
        ("cpp.module",),
        check,
        kw,
        scope="file",
        file_scope=scope,
    )


RULE_FACTORIES = {"cpp.forbid_base_classes": make_cpp_forbid_base_classes_rule}
