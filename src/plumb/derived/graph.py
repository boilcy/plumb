"""Generic deterministic DFS cycle detection, Python import graph derivation, and exporters."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath

from plumb.core.engine import FactStore, derived
from plumb.extractors.python import PythonModuleFact, resolve_import_targets


@dataclass(frozen=True, slots=True)
class PythonImportGraph:
    """Directed module-to-module import graph and backing file map."""

    edges: dict[str, set[str]]
    module_files: dict[str, str]


def _canonicalize_cycle(nodes: list[str]) -> tuple[str, ...]:
    min_node = min(nodes)
    idx = nodes.index(min_node)
    rotated = [*nodes[idx:], *nodes[:idx]]
    rotated.append(rotated[0])
    return tuple(rotated)


def find_cycles(edges: Mapping[str, Iterable[str]]) -> list[list[str]]:
    """Find unique directed cycles via deterministic DFS, returning sorted `[u, ..., u]` paths."""
    node_set: set[str] = set(edges.keys())
    adj: dict[str, list[str]] = {}
    for src, targets in edges.items():
        dedup = sorted(set(targets))
        adj[src] = dedup
        node_set.update(dedup)

    all_nodes = sorted(node_set)
    for node in all_nodes:
        adj.setdefault(node, [])

    # 0 = unvisited, 1 = on stack (visiting), 2 = finished
    state: dict[str, int] = {}
    stack: list[str] = []
    stack_pos: dict[str, int] = {}
    found: set[tuple[str, ...]] = set()

    def dfs(u: str) -> None:
        state[u] = 1
        stack_pos[u] = len(stack)
        stack.append(u)

        for v in adj[u]:
            v_state = state.get(v, 0)
            if v_state == 0:
                dfs(v)
            elif v_state == 1:
                cycle_nodes = stack[stack_pos[v] :]
                found.add(_canonicalize_cycle(cycle_nodes))

        stack.pop()
        del stack_pos[u]
        state[u] = 2

    for node in all_nodes:
        if state.get(node, 0) == 0:
            dfs(node)

    return [list(cycle) for cycle in sorted(found)]


def _path_to_module_name(rel_path: str, norm_root: str) -> str | None:
    inner = rel_path[len(norm_root) + 1 :] if norm_root else rel_path
    parts = list(PurePosixPath(inner).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    if not parts:
        return None
    return ".".join(parts)


def build_python_import_graph(
    store: FactStore,
    *,
    src_root: str,
    package_prefix: str = "",
    include_type_checking: bool = False,
) -> PythonImportGraph:
    """Build an internal module-to-module import graph under `src_root`."""
    norm_root = src_root.strip("/")
    if norm_root == ".":
        norm_root = ""

    facts = store.facts("python.module", under=norm_root or None)

    module_files: dict[str, str] = {}
    module_facts: dict[str, PythonModuleFact] = {}
    for entry, fact in facts:
        mod_name = _path_to_module_name(entry.rel_path, norm_root)
        if mod_name is None:
            continue
        if package_prefix and not (
            mod_name == package_prefix or mod_name.startswith(f"{package_prefix}.")
        ):
            continue
        module_files[mod_name] = entry.rel_path
        module_facts[mod_name] = fact

    edges: dict[str, set[str]] = {mod: set() for mod in module_files}
    effective_src_root = norm_root or None

    for mod_name, fact in module_facts.items():
        for imp in fact.imports:
            if imp.in_type_checking and not include_type_checking:
                continue
            targets = resolve_import_targets(imp, fact.rel_path, src_root=effective_src_root)
            is_from_import = bool(imp.names)
            for target in targets:
                dst: str | None = None
                if target in module_files:
                    dst = target
                elif is_from_import and "." in target:
                    parent = target.rsplit(".", 1)[0]
                    if parent in module_files:
                        dst = parent
                if dst is not None and dst != mod_name:
                    edges[mod_name].add(dst)

    return PythonImportGraph(edges=edges, module_files=module_files)


PYTHON_IMPORT_GRAPH_DERIVED = derived(
    "python.import_graph",
    requires=("python.module",),
    version="1",
)(lambda store: build_python_import_graph(store, src_root=""))


def _collect_graph(
    edges: Mapping[str, Iterable[str]],
    *,
    include_isolated: bool,
) -> tuple[list[str], list[tuple[str, str]]]:
    sorted_edges: list[tuple[str, str]] = []
    connected: set[str] = set()
    all_nodes: set[str] = set(edges.keys())
    for src in sorted(edges):
        targets = sorted(set(edges[src]))
        all_nodes.update(targets)
        for dst in targets:
            sorted_edges.append((src, dst))
            connected.add(src)
            connected.add(dst)
    nodes = sorted(all_nodes if include_isolated else connected)
    return nodes, sorted_edges


def _escape_mermaid_label(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', "&quot;").replace("\r", " ").replace("\n", " ")


def _escape_dot_string(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\r", "\\r").replace("\n", "\\n")


def format_mermaid(
    edges: Mapping[str, Iterable[str]],
    *,
    title: str = "",
    direction: str = "LR",
    include_isolated: bool = False,
) -> str:
    """Render a directed adjacency mapping as a deterministic Mermaid flowchart."""
    nodes, sorted_edges = _collect_graph(edges, include_isolated=include_isolated)
    lines: list[str] = []
    if title:
        safe_title = title.replace("\r", " ").replace("\n", " ").strip()
        if safe_title:
            lines.append(f"%% {safe_title}")
    lines.append(f"flowchart {direction}")
    node_ids = {node: f"n{idx}" for idx, node in enumerate(nodes)}
    for node in nodes:
        lines.append(f'    {node_ids[node]}["{_escape_mermaid_label(node)}"]')
    for src, dst in sorted_edges:
        lines.append(f"    {node_ids[src]} --> {node_ids[dst]}")
    return "\n".join(lines)


def format_dot(
    edges: Mapping[str, Iterable[str]],
    *,
    title: str = "plumb",
    include_isolated: bool = False,
) -> str:
    """Render a directed adjacency mapping as a deterministic Graphviz DOT digraph."""
    nodes, sorted_edges = _collect_graph(edges, include_isolated=include_isolated)
    lines: list[str] = [f'digraph "{_escape_dot_string(title)}" {{']
    for node in nodes:
        lines.append(f'  "{_escape_dot_string(node)}";')
    for src, dst in sorted_edges:
        lines.append(f'  "{_escape_dot_string(src)}" -> "{_escape_dot_string(dst)}";')
    lines.append("}")
    return "\n".join(lines)
