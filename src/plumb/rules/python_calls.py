"""Syntactic Python call-ban rule (`python.forbid_calls`) built on shared PYTHON_AST."""

from __future__ import annotations

import ast
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Any

from plumb.core.glob import PlumbConfigError
from plumb.core.model import Diagnostic, FactReader, Rule
from plumb.facts.python import PYTHON_AST
from plumb.rules._common import (
    compile_regex,
    make_rule,
    pop_scope,
    require_bool,
    require_int,
    require_str_list,
)


@dataclass(frozen=True, slots=True)
class _CallSite:
    line: int
    col: int
    callee: str
    resolved: str
    eager: bool
    fn_qual: str | None
    kwargs: Mapping[str, Any]


def _dotted(expr: ast.expr) -> str:
    parts: list[str] = []
    cur: ast.expr = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        return ".".join((cur.id, *reversed(parts)))
    return f".{parts[0]}" if parts else ""


def _collect_calls(
    tree: ast.Module,
) -> tuple[list[_CallSite], dict[str, set[str]], dict[str, set[str]]]:
    sites: list[_CallSite] = []
    fn_callees: dict[str, set[str]] = {}
    by_short: dict[str, set[str]] = {}
    t_als: set[str] = set()

    def is_tc(e: ast.expr) -> bool:
        return (isinstance(e, ast.Name) and e.id == "TYPE_CHECKING") or (
            isinstance(e, ast.Attribute)
            and e.attr == "TYPE_CHECKING"
            and isinstance(e.value, ast.Name)
            and e.value.id in (t_als | {"typing"})
        )

    def visit(
        n: ast.AST, eager: bool, sc: tuple[str, ...], als: dict[str, str], cur_q: str | None
    ) -> None:
        if isinstance(n, ast.Import):
            for a in n.names:
                b = a.asname or a.name.split(".", 1)[0]
                als[b] = a.name if a.asname else b
                if a.name in ("typing", "typing_extensions"):
                    t_als.add(a.asname or a.name)
            return
        if isinstance(n, ast.ImportFrom):
            for a in n.names:
                if a.name != "*":
                    als[a.asname or a.name] = f"{n.module}.{a.name}" if n.module else a.name
            return
        if isinstance(n, ast.Call) and (cal := _dotted(n.func)):
            hd, sep, tl = cal.partition(".")
            res = cal if cal.startswith(".") or hd not in als else f"{als[hd]}{sep}{tl}"
            kw_lit = {
                k.arg: k.value.value
                for k in n.keywords
                if k.arg and isinstance(k.value, ast.Constant)
            }
            sites.append(_CallSite(n.lineno, n.col_offset + 1, cal, res, eager, cur_q, kw_lit))
            if cur_q is not None:
                fn_callees.setdefault(cur_q, set()).add(cal.rsplit(".", 1)[-1])
        if isinstance(n, ast.ClassDef):
            ca, cs = dict(als), (*sc, n.name)
            for ch in ast.iter_child_nodes(n):
                visit(ch, eager, cs, ca, cur_q)
            return
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qn = ".".join((*sc, n.name))
            fn_callees.setdefault(qn, set())
            by_short.setdefault(n.name, set()).add(qn)
            a = n.args
            for e in (*n.decorator_list, *a.defaults, *a.kw_defaults, n.returns):
                if e is not None:
                    visit(e, eager, sc, als, cur_q)
            fa, fs = dict(als), (*sc, n.name)
            for s in n.body:
                visit(s, False, fs, fa, qn)
            return
        if isinstance(n, ast.Lambda):
            for ch in ast.iter_child_nodes(n):
                visit(ch, False, sc, dict(als), cur_q)
            return
        if isinstance(n, ast.If) and is_tc(n.test):
            for s in n.orelse:
                visit(s, eager, sc, als, cur_q)
            return
        for ch in ast.iter_child_nodes(n):
            visit(ch, eager, sc, als, cur_q)

    visit(tree, True, (), {}, None)
    return sites, fn_callees, by_short


def _compile_target(spec: str, name: str) -> tuple[str, str | re.Pattern[str]]:
    return (
        ("regex", compile_regex(spec[3:], param_name=name))
        if spec.startswith("re:")
        else ("exact", spec.strip())
    )


def _matches_call(s: _CallSite, sp: tuple[str, str | re.Pattern[str]]) -> bool:
    kind, val = sp
    if kind == "regex":
        assert isinstance(val, re.Pattern)
        return val.search(s.resolved) is not None or val.search(s.callee) is not None
    assert isinstance(val, str)
    if val.startswith("."):
        return s.resolved.endswith(val) or s.callee.endswith(val)
    return (
        s.resolved == val
        or s.callee == val
        or s.resolved.startswith(f"{val}.")
        or s.callee.startswith(f"{val}.")
    )


def make_python_forbid_calls_rule(
    id: str,
    code: str,
    *,
    calls: Sequence[str],
    eager_only: bool = False,
    in_functions: Sequence[str] = (),
    shallow_helper_depth: int = 0,
    allow_when_kwargs: Mapping[str, Any] | None = None,
    **kw: Any,
) -> Rule:
    """Forbid specified Python call targets using shared PYTHON_AST with alias resolution."""
    scope = pop_scope(kw)
    call_specs = tuple(
        _compile_target(s, "calls") for s in require_str_list(calls, "calls", non_empty=True)
    )
    eager_flag = require_bool(eager_only, "eager_only")
    fn_specs = tuple(
        _compile_target(s, "in_functions") for s in require_str_list(in_functions, "in_functions")
    )
    depth = require_int(shallow_helper_depth, "shallow_helper_depth", minimum=0)
    if allow_when_kwargs is not None and not isinstance(allow_when_kwargs, Mapping):
        raise PlumbConfigError("Parameter 'allow_when_kwargs' must be a table/mapping")
    req_kw = dict(allow_when_kwargs or {})

    def fn_ok(short: str, qual: str) -> bool:
        for k, v in fn_specs:
            if k == "regex":
                assert isinstance(v, re.Pattern)
                if v.search(short) or v.search(qual):
                    return True
            elif short == v or qual == v or qual.endswith(f".{v}"):
                return True
        return False

    def check(store: FactReader) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        for entry, af in store.facts(PYTHON_AST, scope):
            if af.tree is None:
                continue
            sites, fn_callees, by_short = _collect_calls(af.tree)
            active_fns: set[str] | None = None
            if fn_specs:
                seeds = {q for s, qs in by_short.items() for q in qs if fn_ok(s, q)}
                active_fns = set(seeds)
                q_bfs: deque[tuple[str, int]] = deque((s, 0) for s in sorted(seeds))
                while depth > 0 and q_bfs:
                    cur, d = q_bfs.popleft()
                    if d >= depth:
                        continue
                    for cs in sorted(fn_callees.get(cur, ())):
                        for nxt in sorted(by_short.get(cs, ())):
                            if nxt not in active_fns:
                                active_fns.add(nxt)
                                q_bfs.append((nxt, d + 1))

            for site in sites:
                if (eager_flag and not site.eager) or (
                    active_fns is not None and site.fn_qual not in active_fns
                ):
                    continue
                if not any(_matches_call(site, sp) for sp in call_specs):
                    continue
                if req_kw and all(
                    k in site.kwargs and site.kwargs[k] == v and type(site.kwargs[k]) is type(v)
                    for k, v in req_kw.items()
                ):
                    continue
                diags.append(
                    Diagnostic(
                        code,
                        entry.rel_path,
                        f"forbidden call {site.resolved!r}",
                        site.line,
                        site.col,
                        subject=f"call:{site.resolved}",
                    )
                )
        return diags

    return make_rule(
        id,
        code,
        "Forbid disallowed Python function/method calls.",
        ("python.ast",),
        check,
        kw,
        scope="file",
        file_scope=scope,
    )


RULE_FACTORIES = {"python.forbid_calls": make_python_forbid_calls_rule}
