"""Reflexion Model layering (`graph.layers`) and slice isolation (`graph.independence`) rules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from plumb.core.glob import PlumbConfigError, normalize_rel_path
from plumb.core.graph import GraphSource, is_internal_edge, shortest_path
from plumb.core.model import DEAD_RULE_CODE, Diagnostic, FactReader, FileScope, Rule
from plumb.core.validate import require_bool, require_mapping, require_str, require_str_list
from plumb.rules._common import make_rule, pop_meta, pop_scope
from plumb.rules.graph._resolve import (
    NodeMatcher,
    best_match,
    compile_matchers,
    match_any,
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
    tbl = require_mapping(item, ctx, allowed_keys=_LEAF_KEYS)
    name = require_str(tbl.get("name"), f"{ctx}.name", strip=True)
    raw_match = require_str_list(tbl.get("match"), f"{ctx}.match", non_empty=True)
    matchers = compile_matchers(raw_match, param_name=f"{ctx}.match")
    may = (
        require_str_list(tbl["may_depend_on"], f"{ctx}.may_depend_on")
        if "may_depend_on" in tbl
        else None
    )
    raw_ext = require_str_list(tbl.get("allow_external", ()), f"{ctx}.allow_external")
    ext = compile_matchers(raw_ext, param_name=f"{ctx}.allow_external")
    opt = require_bool(tbl.get("optional", False), f"{ctx}.optional")
    return _LayerDef(name, rank, matchers, may, ext, opt)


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

    def add_leaf(layer: _LayerDef) -> None:
        if layer.name in seen or layer.name in groups:
            raise PlumbConfigError(f"Duplicate layer or sibling-group name {layer.name!r}")
        seen.add(layer.name)
        leafs.append(layer)

    for rank, item in enumerate(raw_layers):
        ctx = f"layers[{rank}]"
        tbl = require_mapping(item, ctx)
        if "siblings" not in tbl:
            add_leaf(_parse_leaf(tbl, rank, ctx))
            continue
        require_mapping(tbl, ctx, allowed_keys=("name", "siblings"))
        sibs = tbl["siblings"]
        if not isinstance(sibs, Sequence) or isinstance(sibs, (str, bytes)) or not sibs:
            raise PlumbConfigError(f"{ctx}.siblings must be a non-empty list")
        members: set[str] = set()
        for si, sitem in enumerate(sibs):
            layer = _parse_leaf(sitem, rank, f"{ctx}.siblings[{si}]")
            add_leaf(layer)
            members.add(layer.name)
        if "name" in tbl:
            gname = require_str(tbl["name"], f"{ctx}.name", strip=True)
            if gname in seen or gname in groups:
                raise PlumbConfigError(f"Duplicate layer or sibling-group name {gname!r}")
            groups[gname] = members

    allowed: dict[str, set[str]] = {}
    for layer in leafs:
        if layer.may_depend_on is None:
            allowed[layer.name] = {other.name for other in leafs if other.rank > layer.rank}
            continue
        resolved: set[str] = set()
        for target in layer.may_depend_on:
            if target in seen:
                resolved.add(target)
            elif target in groups:
                resolved.update(groups[target])
            else:
                raise PlumbConfigError(
                    f"Layer {layer.name!r} may_depend_on unknown layer {target!r}"
                )
        allowed[layer.name] = resolved
    return tuple(leafs), allowed


def _layer_intersects_sparse(
    layer: _LayerDef, store: FactReader, source: str, gparams: Any
) -> bool:
    if not store.inventory.sparse_roots:
        return True
    src_roots: tuple[str, ...] = getattr(gparams, "src_roots", ())
    for matcher in layer.matchers:
        if matcher.kind == "regex":
            return True
        if source == "python":
            mod_path = matcher.pattern.replace(".", "/")
            for sr in src_roots or ("",):
                nsr = normalize_rel_path(sr)
                cand = f"{nsr}/{mod_path}" if nsr else mod_path
                if store.inventory.scope_intersects_sparse(FileScope(include_globs=(cand,))):
                    return True
        elif store.inventory.scope_intersects_sparse(FileScope(include_globs=(matcher.pattern,))):
            return True
    return False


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
    exh = require_bool(exhaustive, "exhaustive")
    closed_flag = require_bool(closed, "closed")
    ok_std = require_bool(allow_stdlib, "allow_stdlib")
    ok_same = require_bool(allow_same_layer, "allow_same_layer")
    chk_trans = require_bool(check_transitive, "check_transitive")
    global_ext = compile_matchers(
        require_str_list(allow_external, "allow_external"), param_name="allow_external"
    )
    ignored = compile_matchers(
        require_str_list(ignore_nodes, "ignore_nodes"), param_name="ignore_nodes"
    )
    for layer in leafs:
        if ok_same:
            allowed_map[layer.name].add(layer.name)
    candidates = tuple((layer, layer.matchers) for layer in leafs)
    allow_empty = meta[4]

    def check(store: FactReader) -> list[Diagnostic]:
        graph = store.query(gs.query, gparams)
        diags: list[Diagnostic] = []
        node_layer: dict[str, _LayerDef] = {}
        counts = {layer.name: 0 for layer in leafs}

        def err(
            path: str,
            msg: str,
            subject: str,
            line: int | None = None,
            col: int | None = None,
            diag_code: str = code,
        ) -> None:
            diags.append(Diagnostic(diag_code, path, msg, line, col, subject=subject))

        for node in sorted(graph.nodes):
            if match_any(node, ignored):
                continue
            if (layer := best_match(node, candidates)) is not None:
                node_layer[node] = layer
                counts[layer.name] += 1
            elif exh:
                err(
                    node_primary_file(graph, node),
                    f"node {node!r} is not assigned to any layer",
                    f"unlayered:{node}",
                )

        if graph.nodes and not allow_empty and store.inventory.scope_intersects_sparse(scope):
            base_path = scope.under if scope and scope.under else ""
            for layer in leafs:
                if (
                    not layer.optional
                    and counts[layer.name] == 0
                    and _layer_intersects_sparse(layer, store, source, gparams)
                ):
                    msg = f"layer {layer.name!r} in rule {id!r} matched 0 nodes; check match or set optional = true"
                    err(base_path, msg, f"empty_layer:{id}:{layer.name}", diag_code=DEAD_RULE_CODE)

        adj: dict[str, set[str]] = {n: set() for n in graph.nodes}
        direct_bad: set[tuple[str, str]] = set()
        for edge in graph.edges:
            is_int = is_internal_edge(edge, graph)
            if is_int and edge.dst != edge.src:
                adj.setdefault(edge.src, set()).add(edge.dst)
            if (src_layer := node_layer.get(edge.src)) is None:
                continue
            if is_int:
                if edge.dst == edge.src:
                    continue
                dst_layer = node_layer.get(edge.dst)
                if dst_layer is not None and dst_layer.name not in allowed_map[src_layer.name]:
                    direct_bad.add((edge.src, edge.dst))
                    msg = (
                        f"layer violation: {edge.src!r} ({src_layer.name}) must not depend on "
                        f"{edge.dst!r} ({dst_layer.name})"
                    )
                    err(edge.path, msg, f"{edge.src}->{edge.dst}", edge.line, edge.column)
            elif closed_flag:
                ext_ok = (
                    (ok_std and edge.attrs.get("stdlib") is True)
                    or match_any(edge.dst, global_ext)
                    or match_any(edge.dst, src_layer.allow_external)
                )
                if not ext_ok:
                    msg = (
                        f"unlisted external dependency {edge.dst!r} from {edge.src!r} "
                        f"(layer {src_layer.name})"
                    )
                    err(edge.path, msg, f"{edge.src}->{edge.dst}", edge.line, edge.column)

        bridge_adj = {n: set(nbrs) for n, nbrs in adj.items() if n not in node_layer}
        for src_node in sorted(node_layer):
            src_layer = node_layer[src_node]
            allowed_targets = allowed_map[src_layer.name]
            starts = [
                v
                for v in adj.get(src_node, ())
                if ((src_node, v) not in direct_bad if chk_trans else v not in node_layer)
            ]
            if not starts:
                continue

            def bad_target(node: str, _allowed: set[str] = allowed_targets) -> bool:
                target_layer = node_layer.get(node)
                return target_layer is not None and target_layer.name not in _allowed

            if witness := shortest_path(adj if chk_trans else bridge_adj, starts, bad_target):
                tgt = witness[-1]
                chain = " -> ".join((src_node, *witness))
                msg = (
                    f"transitive layer violation ({src_layer.name} -> {node_layer[tgt].name}): "
                    f"{chain}"
                )
                err(node_primary_file(graph, src_node), msg, f"transitive:{src_node}->{tgt}")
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
        tbl = require_mapping(item, ctx, allowed_keys=_SLICE_KEYS)
        slice_name = require_str(tbl.get("name"), f"{ctx}.name", strip=True)
        raw_match = require_str_list(tbl.get("match"), f"{ctx}.match", non_empty=True)
        parsed.append((slice_name, compile_matchers(raw_match, param_name=f"{ctx}.match")))

    shared_raw = require_str_list(allow_shared, "allow_shared")
    shared_names = frozenset(shared_raw)
    shared_matchers = compile_matchers(shared_raw, param_name="allow_shared")
    sep = "/" if (source == "cpp" or (pfx_raw and "/" in pfx_raw)) else "."
    norm_pfx = pfx_raw.strip().rstrip("./") if pfx_raw is not None else None

    def slice_of(node: str) -> str | None:
        if parsed:
            return best_match(node, parsed)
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
        for edge in graph.edges:
            if not is_internal_edge(edge, graph) or edge.src == edge.dst:
                continue
            src_slice, dst_slice = slice_of(edge.src), slice_of(edge.dst)
            if (
                src_slice
                and dst_slice
                and src_slice != dst_slice
                and dst_slice not in shared_names
                and not match_any(edge.dst, shared_matchers)
            ):
                msg = (
                    f"cross-slice dependency: {edge.src!r} (slice {src_slice!r}) must not "
                    f"depend on {edge.dst!r} (slice {dst_slice!r})"
                )
                diags.append(
                    Diagnostic(
                        code,
                        edge.path,
                        msg,
                        edge.line,
                        edge.column,
                        subject=f"{edge.src}->{edge.dst}",
                    )
                )
        return diags

    desc = f"Enforce slice independence over {source!r} graph."
    return make_rule(
        id, code, desc, (gs.query.id,), check, meta=meta, scope="repo", file_scope=scope
    )
