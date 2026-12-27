"""Graph rule factories bound to an engine's live GraphSource registry."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial

from plumb.core.graph import GraphSource
from plumb.core.model import Rule
from plumb.rules.graph.boundaries import (
    make_graph_acyclic_rule,
    make_graph_forbid_rule,
    make_graph_protected_rule,
)
from plumb.rules.graph.layers import make_graph_independence_rule, make_graph_layers_rule


def make_graph_rule_factories(
    graph_sources: Mapping[str, GraphSource],
) -> dict[str, Callable[..., Rule]]:
    """Bind all 5 graph rule factories to ``graph_sources`` (live read-only view)."""
    return {
        "graph.layers": partial(make_graph_layers_rule, graph_sources),
        "graph.independence": partial(make_graph_independence_rule, graph_sources),
        "graph.forbid": partial(make_graph_forbid_rule, graph_sources),
        "graph.protected": partial(make_graph_protected_rule, graph_sources),
        "graph.acyclic": partial(make_graph_acyclic_rule, graph_sources),
    }


__all__ = [
    "make_graph_acyclic_rule",
    "make_graph_forbid_rule",
    "make_graph_independence_rule",
    "make_graph_layers_rule",
    "make_graph_protected_rule",
    "make_graph_rule_factories",
]
