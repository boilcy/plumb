"""Reflexion Model layering (`graph.layers`) and slice isolation (`graph.independence`) rules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from plumb.core.engine import DEAD_RULE_CODE
from plumb.core.glob import PlumbConfigError
from plumb.core.graph import GraphSource, shortest_path
from plumb.core.model import Diagnostic, FactReader, Rule
from plumb.rules._common import make_rule, pop_meta, pop_scope, require_bool, require_str_list
from plumb.rules.graph._resolve import (
    NodeMatcher,
    compile_matchers,
    is_internal_edge,
    match_any,
    match_specificity,
    node_primary_file,
    resolve_graph_source,
)

_LEAF_KEYS = frozenset({"name", "match", "may_depend_on", "allow_external", "optional"})
_SLICE_KEYS = frozenset({"name", "match"})


@dataclass(frozen=True, slots=True)
class _LayerDef:
    name: str
    rank: int
    matchers: tuple[NodeMatcher, ...]
    may_depend_on: tuple[str, ...] | None
    allow_external: tuple[NodeMatcher, ...]
    optional: bool


def _parse_leaf(item: Any, rank: int, ctx: str) -> _LayerDef:
    if not isinstance(item, Mapping):
        raise PlumbConfigError(f"{ctx} must be a table")
    if unknown := sorted(set(item) - _LEAF_KEYS):
        raise PlumbConfigError(f"{ctx}: unknown key(s): {', '.join(unknown)}")
    name = item.get("name")
    if not isinstance(name, str) or not name.strip():
        raise PlumbConfigError(f"{ctx}.name must be a non-empty string")
    raw_m = require_str_list(item.get("match"), f"{ctx}.match", non_empty=True)
    ms = compile_matchers(raw_m, param_name=f"{ctx}.match")
    may = (
        require_str_list(item["may_depend_on"], f"{ctx}.may_depend_on")
        if "may_depend_on" in item
        else None
    )
    raw_ext = require_str_list(item.get("allow_external", ()), f"{ctx}.allow_external")
    ext = compile_matchers(raw_ext, param_name=f"{ctx}.allow_external")
    opt = require_bool(item.get("optional", False), f"{ctx}.optional")
    return _LayerDef(name.strip(), rank, ms, may, ext, opt)


def _parse_layers(raw_layers: Any) -> tuple[tuple[_LayerDef, ...], dict[str, set[str]]]:
    if (
        not isinstance(raw_layers, Sequence)
        or isinstance(raw_layers, (str, bytes))
        or not raw_layers
    ):
        raise PlumbConfigError("Parameter 'layers' must be a non-empty list of layer tables")
    leafs: list[_LayerDef] = []
    groups: dict[str, set[str]] = {}
    seen: set[str] = set()

    def add_leaf(lf: _LayerDef) -> None:
        if lf.name in seen:
            raise PlumbConfigError(f"Duplicate layer name {lf.name!r}")
        seen.add(lf.name)
        leafs.append(lf)

    for rank, item in enumerate(raw_layers):
        ctx = f"layers[{rank}]"
        if not isinstance(item, Mapping):
            raise PlumbConfigError(f"{ctx} must be a table")
        if "siblings" not in item:
            add_leaf(_parse_leaf(item, rank, ctx))
            continue
        if "match" in item or (set(item) - {"name", "siblings"}):
            raise PlumbConfigError(f"{ctx}: invalid keys alongside 'siblings'")
        sibs = item["siblings"]
        if not isinstance(sibs, Sequence) or isinstance(sibs, (str, bytes)) or not sibs:
            raise PlumbConfigError(f"{ctx}.siblings must be a non-empty list")
        members: set[str] = set()
        for si, sitem in enumerate(sibs):
            lf = _parse_leaf(sitem, rank, f"{ctx}.siblings[{si}]")
            add_leaf(lf)
            members.add(lf.name)
        if "name" in item:
            gname = item["name"]
            if not isinstance(gname, str) or not gname.strip():
                raise PlumbConfigError(f"{ctx}.name must be a non-empty string")
            groups[gname.strip()] = members

    allowed: dict[str, set[str]] = {}
    for lf in leafs:
        if lf.may_depend_on is None:
            allowed[lf.name] = {o.name for o in leafs if o.rank > lf.rank}
            continue
        res: set[str] = set()
        for t in lf.may_depend_on:
            if t in seen:
                res.add(t)
            elif t in groups:
                res.update(groups[t])
            else:
                raise PlumbConfigError(f"Layer {lf.name!r} may_depend_on unknown layer {t!r}")
        allowed[lf.name] = res
    return tuple(leafs), allowed


def _best_match(node: str, cands: Sequence[tuple[Any, tuple[NodeMatcher, ...]]]) -> Any | None:
    best: tuple[tuple[int, int], Any] | None = None
    for tag, ms in cands:
        for m in ms:
            if (spec := match_specificity(node, m)) is not None and (
                best is None or spec > best[0]
            ):
                best = (spec, tag)
    return best[1] if best is not None else None


def make_graph_layers_rule(
    graph_sources: Mapping[str, GraphSource],
    id: str,
    code: str,
    *,
    source: str = "python",
    layers: Sequence[Mapping[str, Any]],
    exhaustive: bool = True,
    closed: bool = True,
    allow_stdlib: bool = False,
    allow_external: Sequence[str] = (),
    allow_same_layer: bool = True,
    ignore_nodes: Sequence[str] = (),
    check_transitive: bool = False,
    **kw: Any,
) -> Rule:
    """Enforce closed-world Reflexion Model layering with siblings, firewalls, and witnesses."""
    scope, meta = pop_scope(kw), pop_meta(kw)
    gs, gparams = resolve_graph_source(graph_sources, source, kw, scope)
    leafs, allowed_map = _parse_layers(layers)
    exh, cls_flag = require_bool(exhaustive, "exhaustive"), require_bool(closed, "closed")
    ok_std = require_bool(allow_stdlib, "allow_stdlib")
    ok_same = require_bool(allow_same_layer, "allow_same_layer")
    chk_trans = require_bool(check_transitive, "check_transitive")
    g_ext = compile_matchers(
        require_str_list(allow_external, "allow_external"), param_name="allow_external"
    )
    ign = compile_matchers(
        require_str_list(ignore_nodes, "ignore_nodes"), param_name="ignore_nodes"
    )
    for lf in leafs:
        if ok_same:
            allowed_map[lf.name].add(lf.name)
    cands, allow_empty = tuple((lf, lf.matchers) for lf in leafs), meta[4]

    def check(store: FactReader) -> list[Diagnostic]:
        graph = store.query(gs.query, gparams)
        diags: list[Diagnostic] = []
        node_layer: dict[str, _LayerDef] = {}
        counts = {lf.name: 0 for lf in leafs}

        def err(
            p: str, msg: str, sub: str, ln: int | None = None, col: int | None = None, c: str = code
        ) -> None:
            diags.append(Diagnostic(c, p, msg, ln, col, subject=sub))

        for node in sorted(graph.nodes):
            if match_any(node, ign):
                continue
            if (lf := _best_match(node, cands)) is not None:
                node_layer[node] = lf
                counts[lf.name] += 1
            elif exh:
                err(
                    node_primary_file(graph, node),
                    f"node {node!r} is not assigned to any layer",
                    f"unlayered:{node}",
                )

        if graph.nodes and not allow_empty and store.inventory.scope_intersects_sparse(scope):
            p = scope.under if scope and scope.under else ""
            for lf in leafs:
                if not lf.optional and counts[lf.name] == 0:
                    msg = f"layer {lf.name!r} in rule {id!r} matched 0 nodes; check match or set optional = true"
                    err(p, msg, f"empty_layer:{id}:{lf.name}", c=DEAD_RULE_CODE)

        adj: dict[str, set[str]] = {n: set() for n in graph.nodes}
        direct_bad: set[tuple[str, str]] = set()
        for e in graph.edges:
            is_int = is_internal_edge(e, graph)
            if is_int and e.dst != e.src:
                adj.setdefault(e.src, set()).add(e.dst)
            if (slf := node_layer.get(e.src)) is None:
                continue
            if is_int:
                dlf = node_layer.get(e.dst)
                if dlf is not None and dlf.name not in allowed_map[slf.name]:
                    direct_bad.add((e.src, e.dst))
                    msg = f"layer violation: {e.src!r} ({slf.name}) must not depend on {e.dst!r} ({dlf.name})"
                    err(e.path, msg, f"{e.src}->{e.dst}", e.line, e.column)
            elif cls_flag:
                ext_ok = (
                    (ok_std and e.attrs.get("stdlib") is True)
                    or match_any(e.dst, g_ext)
                    or match_any(e.dst, slf.allow_external)
                )
                if not ext_ok:
                    msg = (
                        f"unlisted external dependency {e.dst!r} from {e.src!r} (layer {slf.name})"
                    )
                    err(e.path, msg, f"{e.src}->{e.dst}", e.line, e.column)

        bridge_adj = {n: set(nbrs) for n, nbrs in adj.items() if n not in node_layer}
        for u in sorted(node_layer):
            slf, al = node_layer[u], allowed_map[node_layer[u].name]
            starts = [
                v
                for v in adj.get(u, ())
                if ((u, v) not in direct_bad if chk_trans else v not in node_layer)
            ]
            if not starts:
                continue

            def bad_target(n: str, _al: set[str] = al) -> bool:
                lf = node_layer.get(n)
                return lf is not None and lf.name not in _al

            if witness := shortest_path(adj if chk_trans else bridge_adj, starts, bad_target):
                tgt = witness[-1]
                chain = " -> ".join((u, *witness))
                msg = f"transitive layer violation ({slf.name} -> {node_layer[tgt].name}): {chain}"
                err(node_primary_file(graph, u), msg, f"transitive:{u}->{tgt}")
        return diags

    desc = f"Enforce layered architecture over {source!r} graph."
    return make_rule(
        id, code, desc, (gs.query.id,), check, meta=meta, scope="repo", file_scope=scope
    )


def make_graph_independence_rule(
    graph_sources: Mapping[str, GraphSource],
    id: str,
    code: str,
    *,
    source: str = "python",
    slices: Sequence[Mapping[str, Any]] = (),
    slice_root: str | None = None,
    node_prefix: str | None = None,
    allow_shared: Sequence[str] = (),
    **kw: Any,
) -> Rule:
    """Enforce symmetric isolation across sibling slices (no cross-slice imports)."""
    scope, meta = pop_scope(kw), pop_meta(kw)
    gs, gparams = resolve_graph_source(graph_sources, source, kw, scope)
    pfx_raw = slice_root if slice_root is not None else node_prefix
    if (slice_root is not None and node_prefix is not None) or (
        bool(slices) == (pfx_raw is not None)
    ):
        raise PlumbConfigError("Specify exactly one of 'slices', 'slice_root', or 'node_prefix'")

    parsed: list[tuple[str, tuple[NodeMatcher, ...]]] = []
    for i, item in enumerate(slices):
        ctx = f"slices[{i}]"
        if not isinstance(item, Mapping) or (set(item) - _SLICE_KEYS):
            raise PlumbConfigError(f"{ctx} must be a table with keys 'name' and 'match'")
        sn = item.get("name")
        if not isinstance(sn, str) or not sn.strip():
            raise PlumbConfigError(f"{ctx}.name must be a non-empty string")
        raw_m = require_str_list(item.get("match"), f"{ctx}.match", non_empty=True)
        parsed.append((sn.strip(), compile_matchers(raw_m, param_name=f"{ctx}.match")))

    shared_raw = require_str_list(allow_shared, "allow_shared")
    sh_names, sh_m = frozenset(shared_raw), compile_matchers(shared_raw, param_name="allow_shared")
    sep = "/" if (source == "cpp" or (pfx_raw and "/" in pfx_raw)) else "."
    norm_pfx = pfx_raw.strip().rstrip("./") if pfx_raw is not None else None

    def slice_of(node: str) -> str | None:
        if parsed:
            return _best_match(node, parsed)
        if not norm_pfx:
            return node.split(sep, 1)[0]
        return (
            node[len(norm_pfx) + 1 :].split(sep, 1)[0]
            if node.startswith(f"{norm_pfx}{sep}")
            else None
        )

    def check(store: FactReader) -> list[Diagnostic]:
        graph = store.query(gs.query, gparams)
        diags: list[Diagnostic] = []
        for e in graph.edges:
            if not is_internal_edge(e, graph) or e.src == e.dst:
                continue
            su, sv = slice_of(e.src), slice_of(e.dst)
            if su and sv and su != sv and sv not in sh_names and not match_any(e.dst, sh_m):
                msg = f"cross-slice dependency: {e.src!r} (slice {su!r}) must not depend on {e.dst!r} (slice {sv!r})"
                diags.append(
                    Diagnostic(code, e.path, msg, e.line, e.column, subject=f"{e.src}->{e.dst}")
                )
        return diags

    desc = f"Enforce slice independence over {source!r} graph."
    return make_rule(
        id, code, desc, (gs.query.id,), check, meta=meta, scope="repo", file_scope=scope
    )
