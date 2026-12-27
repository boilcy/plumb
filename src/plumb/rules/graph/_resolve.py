"""GraphSource dispatch, node pattern matchers, and edge helper utilities."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Any, Literal

from plumb.core.glob import PlumbConfigError, compile_posix_glob, match_posix_glob
from plumb.core.graph import Edge, GraphSource, RelationGraph
from plumb.core.model import FileScope
from plumb.rules._common import compile_regex


@dataclass(frozen=True, slots=True)
class NodeMatcher:
    raw: str
    kind: Literal["exact", "prefix", "glob", "regex"]
    pattern: str
    regex: re.Pattern[str] | None = None


def compile_node_matcher(raw: str, *, param_name: str) -> NodeMatcher:
    """Compile a node/target pattern: 're:<regex>', '=<exact>', POSIX glob, or hierarchy prefix."""
    if not raw or not raw.strip():
        raise PlumbConfigError(f"Empty matcher in {param_name!r}")
    if raw.startswith("re:"):
        return NodeMatcher(raw, "regex", raw[3:], compile_regex(raw[3:], param_name=param_name))
    if raw.startswith("="):
        if not (exact := raw[1:].strip()):
            raise PlumbConfigError(f"Empty exact matcher {raw!r} in {param_name!r}")
        return NodeMatcher(raw, "exact", exact)
    cleaned = raw.strip()
    if any(ch in cleaned for ch in "*?["):
        compile_posix_glob(norm := cleaned.strip("/"))
        return NodeMatcher(raw, "glob", norm)
    return NodeMatcher(raw, "prefix", cleaned.rstrip("/"))


def compile_matchers(patterns: Sequence[str], *, param_name: str) -> tuple[NodeMatcher, ...]:
    return tuple(compile_node_matcher(p, param_name=param_name) for p in patterns)


def match_node(value: str, m: NodeMatcher) -> bool:
    if m.kind == "regex":
        return m.regex is not None and m.regex.search(value) is not None
    if m.kind == "exact":
        return value == m.pattern
    if m.kind == "glob":
        return match_posix_glob(value, m.pattern)
    return (
        value == m.pattern or value.startswith(f"{m.pattern}.") or value.startswith(f"{m.pattern}/")
    )


def match_any(value: str, matchers: Sequence[NodeMatcher]) -> bool:
    return any(match_node(value, m) for m in matchers)


def match_specificity(value: str, m: NodeMatcher) -> tuple[int, int] | None:
    """Return specificity rank if m matches value, else None (exact > prefix > glob > regex)."""
    if not match_node(value, m):
        return None
    if m.kind == "exact":
        return (3, len(m.pattern))
    if m.kind == "prefix":
        return (3 if value == m.pattern else 2, len(m.pattern))
    return (1 if m.kind == "glob" else 0, len(m.pattern))


def resolve_graph_source(
    sources: Mapping[str, GraphSource],
    source_name: str,
    raw_params: Mapping[str, Any],
    scope: FileScope | None,
) -> tuple[GraphSource, Hashable]:
    if not isinstance(source_name, str) or not source_name.strip():
        raise PlumbConfigError("Parameter 'source' must be a non-empty string")
    if (gs := sources.get(source_name)) is None:
        raise PlumbConfigError(
            f"Unknown graph source {source_name!r}; available: {', '.join(sorted(sources)) or '(none)'}"
        )
    return gs, gs.parse_params(raw_params, scope)


def edge_primary_match(edge: Edge, matchers: Sequence[NodeMatcher]) -> str | None:
    if match_any(edge.dst, matchers):
        return edge.dst
    if isinstance(raw := edge.attrs.get("raw"), str) and raw and match_any(raw, matchers):
        return raw
    return None


def edge_symbols(edge: Edge) -> tuple[str, ...]:
    raw = edge.attrs.get("symbols")
    return tuple(s for s in raw.split(",") if s) if isinstance(raw, str) and raw else ()


def is_internal_edge(edge: Edge, graph: RelationGraph) -> bool:
    val = edge.attrs.get("internal")
    return bool(val) if isinstance(val, bool) else (edge.dst in graph.nodes)


def node_primary_file(graph: RelationGraph, node: str) -> str:
    return files[0] if (files := graph.node_files.get(node)) else node
