"""Generic directed relation graph model, iterative Tarjan SCC, BFS witness, and projection."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from plumb.core.model import FileScope, Query

_EMPTY_ATTRS: Mapping[str, str | bool] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class Edge:
    src: str
    dst: str
    kind: str
    path: str
    line: int | None = None
    column: int | None = None
    attrs: Mapping[str, str | bool] = field(default_factory=lambda: _EMPTY_ATTRS)

    def __post_init__(self) -> None:
        if not isinstance(self.attrs, MappingProxyType):
            object.__setattr__(self, "attrs", MappingProxyType(dict(self.attrs)))


@dataclass(frozen=True, slots=True)
class RelationGraph:
    source: str
    nodes: frozenset[str]
    node_files: Mapping[str, tuple[str, ...]]
    edges: tuple[Edge, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.node_files, MappingProxyType):
            object.__setattr__(self, "node_files", MappingProxyType(dict(self.node_files)))


@dataclass(frozen=True, slots=True)
class GraphSource:
    name: str
    query: Query[Any, RelationGraph]
    parse_params: Callable[[Mapping[str, Any], FileScope | None], Hashable]


def is_internal_edge(edge: Edge, graph: RelationGraph) -> bool:
    """Return True if edge targets an internal node of graph."""
    val = edge.attrs.get("internal")
    return bool(val) if isinstance(val, bool) else (edge.dst in graph.nodes)


def collapse_node(node: str, depth: int, *, source: str | None = None) -> str:
    """Collapse a graph node identifier to at most ``depth`` hierarchy segments.

    Splits on '.' only for dotted Python module names (never on file extensions in
    'cpp', 'pyproject', or POSIX paths containing '/').
    """
    if source == "python":
        sep = "."
    elif source is not None or "/" in node:
        sep = "/"
    else:
        sep = "."
    return sep.join(node.split(sep)[:depth])


def _normalize_adj(
    adjacency: Mapping[str, Iterable[str]],
) -> tuple[list[str], dict[str, tuple[str, ...]]]:
    nodes: set[str] = set(adjacency)
    adj: dict[str, tuple[str, ...]] = {}
    for src, targets in adjacency.items():
        dedup = tuple(sorted(set(targets)))
        adj[src] = dedup
        nodes.update(dedup)
    ordered = sorted(nodes)
    for node in ordered:
        adj.setdefault(node, ())
    return ordered, adj


def tarjan_scc(adjacency: Mapping[str, Iterable[str]]) -> list[tuple[str, ...]]:
    """Compute strongly connected components via iterative Tarjan's algorithm."""
    all_nodes, adj = _normalize_adj(adjacency)
    next_id = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    sccs: list[tuple[str, ...]] = []

    for start in all_nodes:
        if start in indices:
            continue
        indices[start] = lowlink[start] = next_id
        next_id += 1
        stack.append(start)
        on_stack.add(start)
        frames: list[tuple[str, int]] = [(start, 0)]
        while frames:
            v, idx = frames[-1]
            nbrs = adj[v]
            if idx < len(nbrs):
                frames[-1] = (v, idx + 1)
                w = nbrs[idx]
                if w not in indices:
                    indices[w] = lowlink[w] = next_id
                    next_id += 1
                    stack.append(w)
                    on_stack.add(w)
                    frames.append((w, 0))
                elif w in on_stack and indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]
            else:
                frames.pop()
                if frames and lowlink[v] < lowlink[frames[-1][0]]:
                    lowlink[frames[-1][0]] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: list[str] = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(tuple(sorted(comp)))
    return sccs


def _canonicalize_cycle(nodes: list[str]) -> tuple[str, ...]:
    idx = nodes.index(min(nodes))
    rotated = [*nodes[idx:], *nodes[:idx]]
    return (*rotated, rotated[0])


def _shortest_cycle_from(
    start: str, adj: Mapping[str, tuple[str, ...]], allowed: frozenset[str]
) -> tuple[str, ...] | None:
    parent: dict[str, str] = {}
    queue: deque[str] = deque()
    for nxt in adj[start]:
        if nxt not in allowed:
            continue
        if nxt == start:
            return (start, start)
        parent[nxt] = start
        queue.append(nxt)
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if v not in allowed:
                continue
            if v == start:
                path = [u]
                while (cur := parent[path[-1]]) != start:
                    path.append(cur)
                path.append(start)
                path.reverse()
                return _canonicalize_cycle(path)
            if v not in parent:
                parent[v] = u
                queue.append(v)
    return None


def find_cycles(
    adjacency: Mapping[str, Iterable[str]], *, max_cycles: int = 20
) -> list[tuple[str, ...]]:
    """Iterative Tarjan SCC + deterministic shortest elementary cycles per non-trivial SCC."""
    if max_cycles <= 0:
        return []
    _, adj = _normalize_adj(adjacency)
    nontrivial = sorted(
        scc for scc in tarjan_scc(adj) if len(scc) > 1 or (len(scc) == 1 and scc[0] in adj[scc[0]])
    )
    found: set[tuple[str, ...]] = set()
    covered: set[str] = set()

    def record(node: str, scc_set: frozenset[str]) -> None:
        cycle = _shortest_cycle_from(node, adj, scc_set)
        if cycle is not None:
            found.add(cycle)
            covered.update(cycle[:-1])

    for scc in nontrivial:
        if len(found) >= max_cycles:
            break
        record(scc[0], frozenset(scc))
    for scc in nontrivial:
        scc_set = frozenset(scc)
        for node in scc:
            if len(found) >= max_cycles:
                break
            if node not in covered:
                record(node, scc_set)
    return sorted(found)[:max_cycles]


def shortest_path(
    adjacency: Mapping[str, Iterable[str]],
    starts: Iterable[str],
    targets: frozenset[str] | Callable[[str], bool],
) -> tuple[str, ...] | None:
    """Deterministic BFS shortest-chain witness in sorted neighbor order."""
    is_target = targets if callable(targets) else targets.__contains__
    parent: dict[str, str | None] = {}
    queue: deque[str] = deque()
    for s in sorted(set(starts)):
        if is_target(s):
            return (s,)
        parent[s] = None
        queue.append(s)
    while queue:
        u = queue.popleft()
        for v in sorted(set(adjacency.get(u, ()))):
            if v in parent:
                continue
            parent[v] = u
            if is_target(v):
                path = [v]
                cur: str | None = u
                while cur is not None:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                return tuple(path)
            queue.append(v)
    return None


def project_graph(
    graph: RelationGraph, node_map: Callable[[str], str | None]
) -> tuple[dict[str, set[str]], dict[tuple[str, str], Edge]]:
    """Project nodes to coarser granularity while preserving the first witness Edge."""
    adj: dict[str, set[str]] = {}
    for node in sorted(graph.nodes):
        if (mapped := node_map(node)) is not None:
            adj.setdefault(mapped, set())
    witnesses: dict[tuple[str, str], Edge] = {}
    for edge in graph.edges:
        psrc, pdst = node_map(edge.src), node_map(edge.dst)
        if psrc is None or pdst is None or psrc == pdst:
            continue
        adj.setdefault(psrc, set()).add(pdst)
        adj.setdefault(pdst, set())
        witnesses.setdefault((psrc, pdst), edge)
    return adj, witnesses


def internal_adjacency(
    graph: RelationGraph, *, depth: int | None = None, drop_self: bool = True
) -> tuple[dict[str, set[str]], dict[tuple[str, str], Edge]]:
    """Build internal adjacency and first-edge witnesses, optionally collapsed to ``depth``."""
    internal = tuple(
        edge
        for edge in graph.edges
        if is_internal_edge(edge, graph) and (not drop_self or edge.src != edge.dst)
    )
    if depth is not None:
        sub = RelationGraph(graph.source, graph.nodes, graph.node_files, internal)
        return project_graph(sub, lambda n: collapse_node(n, depth, source=graph.source))
    adj: dict[str, set[str]] = {n: set() for n in graph.nodes}
    witnesses: dict[tuple[str, str], Edge] = {}
    for edge in internal:
        adj.setdefault(edge.src, set()).add(edge.dst)
        adj.setdefault(edge.dst, set())
        witnesses.setdefault((edge.src, edge.dst), edge)
    return adj, witnesses
