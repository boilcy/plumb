"""Graph boundary rules: `graph.forbid`, `graph.protected`, and `graph.acyclic`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any

from plumb.core.glob import PlumbConfigError
from plumb.core.graph import (
    Edge,
    GraphSource,
    find_cycles,
    internal_adjacency,
    is_internal_edge,
    shortest_path,
)
from plumb.core.model import Diagnostic, FactReader, Rule
from plumb.core.validate import (
    require_bool,
    require_choice,
    require_int,
    require_str,
    require_str_list,
)
from plumb.rules._common import make_rule, pop_meta, pop_scope
from plumb.rules.graph._resolve import (
    compile_matchers,
    edge_matched_targets,
    edge_primary_match,
    edge_symbols,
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

        for edge in graph.edges:
            if is_internal_edge(edge, graph) and edge.dst != edge.src:
                adj.setdefault(edge.src, set()).add(edge.dst)
            is_sym_hit, hits = edge_matched_targets(edge, to_m, allow_m) if to_m else (False, [])
            if hits:
                forb_ext.setdefault(edge.src, hits[0])
            if from_m and not match_any(edge.src, from_m):
                continue

            flagged = False
            if hits:
                flagged = True
                direct_srcs.add(edge.src)
                label = "forbidden symbol dependency" if is_sym_hit else "forbidden dependency"
                for target in hits:
                    err(
                        edge.path,
                        f"{label} {edge.src!r} -> {target!r}",
                        f"{edge.src}->{target}",
                        edge.line,
                        edge.column,
                    )

            if only_m and not flagged:
                syms = edge_symbols(edge)
                primary_ok = (
                    (ok_std and edge.attrs.get("stdlib") is True)
                    or edge_primary_match(edge, only_m) is not None
                    or edge_primary_match(edge, allow_m) is not None
                )
                if not primary_ok:
                    if syms:
                        disallowed = [
                            s
                            for s in syms
                            if not match_any(s, only_m) and not match_any(s, allow_m)
                        ]
                        if not disallowed:
                            continue
                        if len(disallowed) < len(syms):
                            for sym in disallowed:
                                err(
                                    edge.path,
                                    f"dependency {sym!r} from {edge.src!r} is not in allow_only",
                                    f"{edge.src}->{sym}",
                                    edge.line,
                                    edge.column,
                                )
                            continue
                    msg = f"dependency {edge.dst!r} from {edge.src!r} is not in allow_only"
                    err(edge.path, msg, f"{edge.src}->{edge.dst}", edge.line, edge.column)

        if is_trans and to_m:

            def is_forb(node: str) -> bool:
                return (match_any(node, to_m) and not match_any(node, allow_m)) or node in forb_ext

            for src in sorted(graph.nodes):
                if (
                    (from_m and not match_any(src, from_m))
                    or src in direct_srcs
                    or not (starts := adj.get(src))
                ):
                    continue
                if (witness := shortest_path(adj, starts, is_forb)) is None:
                    continue
                end = witness[-1]
                if match_any(end, to_m) and not match_any(end, allow_m):
                    tgt, chain = end, " -> ".join((src, *witness))
                else:
                    tgt, chain = forb_ext[end], " -> ".join((src, *witness, forb_ext[end]))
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


def _private_owner(target: str, prefix: str, *, source: str) -> tuple[str, str] | None:
    sep = "." if source == "python" else "/"
    parts = target.split(sep)
    for i, part in enumerate(parts):
        stem = PurePosixPath(part).stem if sep == "/" else part
        if stem.startswith(prefix) and not (stem.startswith("__") and stem.endswith("__")):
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
    priv_pfx = require_str(private_prefix, "private_prefix")
    if not tgt_m and not priv:
        raise PlumbConfigError("graph.protected requires 'targets' or private_modules = true")

    def check(store: FactReader) -> list[Diagnostic]:
        graph = store.query(gs.query, gparams)
        diags: list[Diagnostic] = []

        def err(edge: Edge, msg: str, tgt: str) -> None:
            diags.append(
                Diagnostic(
                    code, edge.path, msg, edge.line, edge.column, subject=f"{edge.src}->{tgt}"
                )
            )

        for edge in graph.edges:
            if edge.src == edge.dst:
                continue
            if tgt_m:
                is_sym_hit, hits = edge_matched_targets(edge, tgt_m)
                if hits:
                    if not match_any(edge.src, ok_m):
                        for hit in hits:
                            err(
                                edge,
                                f"unauthorized dependency on protected target {hit!r} from {edge.src!r}",
                                hit,
                            )
                    if not is_sym_hit:
                        continue
            if (
                priv
                and is_internal_edge(edge, graph)
                and (owner := _private_owner(edge.dst, priv_pfx, source=graph.source))
            ):
                parent, sep = owner
                same_pkg = (
                    (edge.src == parent or edge.src.startswith(f"{parent}{sep}"))
                    if parent
                    else (sep not in edge.src)
                )
                if not same_pkg and not match_any(edge.src, ok_m):
                    err(
                        edge,
                        f"external import of private module {edge.dst!r} from {edge.src!r}",
                        edge.dst,
                    )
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
    gran = require_choice(granularity, "granularity", _GRANULARITIES)
    eff_d = require_int(depth, "depth", minimum=1) if depth is not None else None
    limit = require_int(max_cycles, "max_cycles", minimum=1)
    coarse = eff_d is not None or gran != "module"
    p_depth = eff_d if eff_d is not None else (1 if gran == "package" else 2)

    def check(store: FactReader) -> list[Diagnostic]:
        graph = store.query(gs.query, gparams)
        adj, witnesses = internal_adjacency(
            graph, depth=p_depth if coarse else None, drop_self=True
        )
        diags: list[Diagnostic] = []
        for cycle in find_cycles(adj, max_cycles=limit):
            witness = witnesses.get((cycle[0], cycle[1]))
            path = witness.path if witness else node_primary_file(graph, cycle[0])
            extra = f" (e.g. {witness.src} -> {witness.dst})" if (coarse and witness) else ""
            msg = f"dependency cycle: {' -> '.join(cycle)}{extra}"
            diags.append(
                Diagnostic(
                    code,
                    path,
                    msg,
                    witness.line if witness else None,
                    subject=f"cycle:{'->'.join(cycle)}",
                )
            )
        return diags

    desc = f"Forbid dependency cycles in {source!r} graph."
    return make_rule(
        id, code, desc, (gs.query.id,), check, meta=meta, scope="repo", file_scope=scope
    )
