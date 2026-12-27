"""Syntactic Python call-ban rule (`python.forbid_calls`) consuming shared PYTHON_MODULE."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
import re
from typing import Any

from plumb.core.model import Diagnostic, FactReader, Rule
from plumb.core.validate import (
    compile_regex,
    require_bool,
    require_int,
    require_mapping,
    require_str_list,
)
from plumb.facts.python import PythonCall, python_module_facts
from plumb.rules._common import make_rule, pop_scope


def _compile_target(spec: str, name: str) -> tuple[str, str | re.Pattern[str]]:
    return (
        ("regex", compile_regex(spec[3:], param_name=name))
        if spec.startswith("re:")
        else ("exact", spec.strip())
    )


def _matches_call(call: PythonCall, spec: tuple[str, str | re.Pattern[str]]) -> bool:
    kind, val = spec
    if kind == "regex":
        assert isinstance(val, re.Pattern)
        return val.search(call.resolved) is not None or val.search(call.callee) is not None
    assert isinstance(val, str)
    if val.startswith("."):
        return call.resolved.endswith(val) or call.callee.endswith(val)
    return (
        call.resolved == val
        or call.callee == val
        or call.resolved.startswith(f"{val}.")
        or call.callee.startswith(f"{val}.")
    )


def _matches_function(
    short: str, qual: str, fn_specs: Sequence[tuple[str, str | re.Pattern[str]]]
) -> bool:
    for kind, val in fn_specs:
        if kind == "regex":
            assert isinstance(val, re.Pattern)
            if val.search(short) or val.search(qual):
                return True
        elif short == val or qual == val or qual.endswith(f".{val}"):
            return True
    return False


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
    """Forbid specified Python call targets using shared PYTHON_MODULE with alias resolution."""
    scope = pop_scope(kw)
    call_specs = tuple(
        _compile_target(s, "calls")
        for s in require_str_list(calls, "calls", non_empty=True, allow_blank=False)
    )
    eager_flag = require_bool(eager_only, "eager_only")
    fn_specs = tuple(
        _compile_target(s, "in_functions")
        for s in require_str_list(in_functions, "in_functions", allow_blank=False)
    )
    depth = require_int(shallow_helper_depth, "shallow_helper_depth", minimum=0)
    req_kw = (
        dict(require_mapping(allow_when_kwargs, "Parameter 'allow_when_kwargs'"))
        if allow_when_kwargs is not None
        else {}
    )

    def check(store: FactReader) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        for entry, mod in python_module_facts(store, scope):
            if mod.syntax_error is not None:
                continue
            live_calls = [c for c in mod.calls if not c.in_type_checking]
            active_fns: set[str] | None = None
            if fn_specs:
                by_short: dict[str, set[str]] = {}
                fn_callees: dict[str, set[str]] = {}
                for fn in mod.functions:
                    by_short.setdefault(fn.name, set()).add(fn.qualname)
                    fn_callees.setdefault(fn.qualname, set())
                for call in live_calls:
                    if call.enclosing_function is not None:
                        fn_callees.setdefault(call.enclosing_function, set()).add(
                            call.callee.rsplit(".", 1)[-1]
                        )
                seeds = {
                    qual
                    for short, quals in by_short.items()
                    for qual in quals
                    if _matches_function(short, qual, fn_specs)
                }
                active_fns = set(seeds)
                q_bfs: deque[tuple[str, int]] = deque((s, 0) for s in sorted(seeds))
                while depth > 0 and q_bfs:
                    cur, dist = q_bfs.popleft()
                    if dist >= depth:
                        continue
                    for callee_short in sorted(fn_callees.get(cur, ())):
                        for nxt in sorted(by_short.get(callee_short, ())):
                            if nxt not in active_fns:
                                active_fns.add(nxt)
                                q_bfs.append((nxt, dist + 1))

            for call in live_calls:
                if (eager_flag and not call.eager) or (
                    active_fns is not None and call.enclosing_function not in active_fns
                ):
                    continue
                if not any(_matches_call(call, sp) for sp in call_specs):
                    continue
                if req_kw:
                    kw_map = dict(call.literal_kwargs)
                    if all(
                        k in kw_map and kw_map[k] == v and type(kw_map[k]) is type(v)
                        for k, v in req_kw.items()
                    ):
                        continue
                diags.append(
                    Diagnostic(
                        code,
                        entry.rel_path,
                        f"forbidden call {call.resolved!r}",
                        call.line,
                        call.col,
                        subject=f"call:{call.resolved}",
                    )
                )
        return diags

    return make_rule(
        id,
        code,
        "Forbid disallowed Python function/method calls.",
        ("python.module",),
        check,
        kw,
        scope="file",
        file_scope=scope,
    )


RULE_FACTORIES = {"python.forbid_calls": make_python_forbid_calls_rule}
