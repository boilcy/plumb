"""Graph boundary rules: `graph.forbid`, `graph.protected`, and `graph.acyclic`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any

from plumb.core.glob import PlumbConfigError
from plumb.core.graph import (
    Edge,
    GraphSource,
    RelationGraph,
    find_cycles,
    project_graph,
    shortest_path,
)
from plumb.core.model import Diagnostic, FactReader, Rule
from plumb.rules._common import (
    make_rule,
    pop_meta,
    pop_scope,
    require_bool,
    require_int,
    require_str_list,
)
from plumb.rules.graph._resolve import (
    compile_matchers,
    edge_primary_match,
    edge_symbols,
    is_internal_edge,
    match_any,
    node_primary_file,
    resolve_graph_source,
)

_GRANULARITIES = ("module", "subpackage", "package")


def make_graph_forbid_rule(
    graph_sources: Mapping[str, GraphSource],
    id: str,
    code: str,
    *,
    source: str = "python",
    from_nodes: Sequence[str] = (),
    to: Sequence[str] = (),
    allow: Sequence[str] = (),
    allow_only: Sequence[str] = (),
    allow_stdlib: bool = False,
    transitive: bool = False,
    **kw: Any,
) -> Rule:
    """Forbid (denylist and/or allowlist) direct or transitive edges in a RelationGraph."""
    scope, meta = pop_scope(kw), pop_meta(kw)
    gs, gparams = resolve_graph_source(graph_sources, source, kw, scope)
    from_m = compile_matchers(require_str_list(from_nodes, "from_nodes"), param_name="from_nodes")
    to_m = compile_matchers(require_str_list(to, "to"), param_name="to")
    allow_m = compile_matchers(require_str_list(allow, "allow"), param_name="allow")
    only_m = compile_matchers(require_str_list(allow_only, "allow_only"), param_name="allow_only")
    ok_std = require_bool(allow_stdlib, "allow_stdlib")
    is_trans = require_bool(transitive, "transitive")
    if not to_m and not only_m:
        raise PlumbConfigError("graph.forbid requires at least one of 'to' or 'allow_only'")

    def check(store: FactReader) -> list[Diagnostic]:
        graph = store.query(gs.query, gparams)
        diags: list[Diagnostic] = []
        direct_srcs: set[str] = set()
        adj: dict[str, set[str]] = {n: set() for n in graph.nodes}
        forb_ext: dict[str, str] = {}

        def err(p: str, msg: str, sub: str, ln: int | None = None, col: int | None = None) -> None:
            diags.append(Diagnostic(code, p, msg, ln, col, subject=sub))

        for e in graph.edges:
            if is_internal_edge(e, graph) and e.dst != e.src:
                adj.setdefault(e.src, set()).add(e.dst)
            hit = edge_primary_match(e, to_m) if to_m else None
            hit_ok = bool(hit and edge_primary_match(e, allow_m))
            bad_syms = (
                [s for s in edge_symbols(e) if match_any(s, to_m) and not match_any(s, allow_m)]
                if (to_m and hit is None)
                else []
            )
            if hit and not hit_ok:
                forb_ext.setdefault(e.src, hit)
            elif bad_syms:
                forb_ext.setdefault(e.src, bad_syms[0])
            if from_m and not match_any(e.src, from_m):
                continue

            flagged = False
            if hit and not hit_ok:
                flagged = True
                direct_srcs.add(e.src)
                err(
                    e.path,
                    f"forbidden dependency {e.src!r} -> {hit!r}",
                    f"{e.src}->{hit}",
                    e.line,
                    e.column,
                )
            elif bad_syms:
                flagged = True
                direct_srcs.add(e.src)
                for sym in bad_syms:
                    err(
                        e.path,
                        f"forbidden symbol dependency {e.src!r} -> {sym!r}",
                        f"{e.src}->{sym}",
                        e.line,
                        e.column,
                    )

            if only_m and not flagged:
                ok = (
                    (ok_std and e.attrs.get("stdlib") is True)
                    or edge_primary_match(e, only_m)
                    or edge_primary_match(e, allow_m)
                )
                if not ok:
                    msg = f"dependency {e.dst!r} from {e.src!r} is not in allow_only"
                    err(e.path, msg, f"{e.src}->{e.dst}", e.line, e.column)

        if is_trans and to_m:

            def is_forb(n: str) -> bool:
                return (match_any(n, to_m) and not match_any(n, allow_m)) or n in forb_ext

            for src in sorted(graph.nodes):
                if (
                    (from_m and not match_any(src, from_m))
                    or src in direct_srcs
                    or not (starts := adj.get(src))
                ):
                    continue
                if (w := shortest_path(adj, starts, is_forb)) is None:
                    continue
                end = w[-1]
                if match_any(end, to_m) and not match_any(end, allow_m):
                    tgt, chain = end, " -> ".join((src, *w))
                else:
                    tgt, chain = forb_ext[end], " -> ".join((src, *w, forb_ext[end]))
                err(
                    node_primary_file(graph, src),
                    f"transitive forbidden dependency: {chain}",
                    f"transitive:{src}->{tgt}",
                )
        return diags

    rscope = "repo" if is_trans else "file"
    desc = f"Forbid disallowed edges in {source!r} graph."
    return make_rule(
        id, code, desc, (gs.query.id,), check, meta=meta, scope=rscope, file_scope=scope
    )


def _private_owner(target: str, pfx: str) -> tuple[str, str] | None:
    sep = "/" if "/" in target else "."
    parts = target.split(sep)
    for i, part in enumerate(parts):
        stem = PurePosixPath(part).stem if sep == "/" else part
        if stem.startswith(pfx) and not (stem.startswith("__") and stem.endswith("__")):
            return sep.join(parts[:i]), sep
    return None


def make_graph_protected_rule(
    graph_sources: Mapping[str, GraphSource],
    id: str,
    code: str,
    *,
    source: str = "python",
    targets: Sequence[str] = (),
    allowed_importers: Sequence[str] = (),
    private_modules: bool = False,
    private_prefix: str = "_",
    **kw: Any,
) -> Rule:
    """Restrict incoming dependencies on protected targets or `_private` internal modules."""
    scope, meta = pop_scope(kw), pop_meta(kw)
    gs, gparams = resolve_graph_source(graph_sources, source, kw, scope)
    tgt_m = compile_matchers(require_str_list(targets, "targets"), param_name="targets")
    ok_m = compile_matchers(
        require_str_list(allowed_importers, "allowed_importers"), param_name="allowed_importers"
    )
    priv = require_bool(private_modules, "private_modules")
    if not isinstance(private_prefix, str) or not private_prefix:
        raise PlumbConfigError("Parameter 'private_prefix' must be a non-empty string")
    if not tgt_m and not priv:
        raise PlumbConfigError("graph.protected requires 'targets' or private_modules = true")

    def check(store: FactReader) -> list[Diagnostic]:
        graph = store.query(gs.query, gparams)
        diags: list[Diagnostic] = []

        def err(e: Edge, msg: str, tgt: str) -> None:
            diags.append(Diagnostic(code, e.path, msg, e.line, e.column, subject=f"{e.src}->{tgt}"))

        for e in graph.edges:
            if e.src == e.dst:
                continue
            if tgt_m:
                if (hit := edge_primary_match(e, tgt_m)) is not None:
                    if not match_any(e.src, ok_m):
                        err(
                            e,
                            f"unauthorized dependency on protected target {hit!r} from {e.src!r}",
                            hit,
                        )
                    continue
                for sym in edge_symbols(e):
                    if match_any(sym, tgt_m) and not match_any(e.src, ok_m):
                        err(
                            e,
                            f"unauthorized dependency on protected target {sym!r} from {e.src!r}",
                            sym,
                        )
            if (
                priv
                and is_internal_edge(e, graph)
                and (owner := _private_owner(e.dst, private_prefix))
            ):
                parent, sep = owner
                same_pkg = (
                    (e.src == parent or e.src.startswith(f"{parent}{sep}"))
                    if parent
                    else (sep not in e.src)
                )
                if not same_pkg and not match_any(e.src, ok_m):
                    err(e, f"external import of private module {e.dst!r} from {e.src!r}", e.dst)
        return diags

    desc = f"Guard incoming edges on protected {source!r} targets."
    return make_rule(
        id, code, desc, (gs.query.id,), check, meta=meta, scope="repo", file_scope=scope
    )


def make_graph_acyclic_rule(
    graph_sources: Mapping[str, GraphSource],
    id: str,
    code: str,
    *,
    source: str = "python",
    granularity: str = "module",
    depth: int | None = None,
    max_cycles: int = 20,
    **kw: Any,
) -> Rule:
    """Enforce acyclicity on internal edges at module, subpackage, package, or custom depth."""
    scope, meta = pop_scope(kw), pop_meta(kw)
    gs, gparams = resolve_graph_source(graph_sources, source, kw, scope)
    if granularity not in _GRANULARITIES:
        raise PlumbConfigError(f"Invalid granularity {granularity!r} (expected {_GRANULARITIES})")
    eff_d = require_int(depth, "depth", minimum=1) if depth is not None else None
    limit = require_int(max_cycles, "max_cycles", minimum=1)
    coarse = eff_d is not None or granularity != "module"
    p_depth = eff_d if eff_d is not None else (1 if granularity == "package" else 2)

    def node_map(node: str) -> str:
        sep = "/" if "/" in node else "."
        return sep.join(node.split(sep)[:p_depth])

    def check(store: FactReader) -> list[Diagnostic]:
        graph = store.query(gs.query, gparams)
        internal = tuple(e for e in graph.edges if is_internal_edge(e, graph))
        if coarse:
            sub = RelationGraph(graph.source, graph.nodes, graph.node_files, internal)
            adj, witnesses = project_graph(sub, node_map)
        else:
            adj: dict[str, set[str]] = {n: set() for n in graph.nodes}
            witnesses: dict[tuple[str, str], Edge] = {}
            for e in internal:
                adj.setdefault(e.src, set()).add(e.dst)
                witnesses.setdefault((e.src, e.dst), e)

        diags: list[Diagnostic] = []
        for cycle in find_cycles(adj, max_cycles=limit):
            w = witnesses.get((cycle[0], cycle[1]))
            path = w.path if w else node_primary_file(graph, cycle[0])
            extra = f" (e.g. {w.src} -> {w.dst})" if (coarse and w) else ""
            msg = f"dependency cycle: {' -> '.join(cycle)}{extra}"
            diags.append(
                Diagnostic(
                    code, path, msg, w.line if w else None, subject=f"cycle:{'->'.join(cycle)}"
                )
            )
        return diags

    desc = f"Forbid dependency cycles in {source!r} graph."
    return make_rule(
        id, code, desc, (gs.query.id,), check, meta=meta, scope="repo", file_scope=scope
    )
