"""Output formatters (text, JSON, SARIF 2.1.0, Mermaid, Graphviz DOT)."""

from __future__ import annotations

import json
from typing import Any

from plumb._version import __version__
from plumb.core.baseline import diagnostic_fingerprint
from plumb.core.glob import PlumbConfigError
from plumb.core.graph import RelationGraph, project_graph
from plumb.core.model import Diagnostic, RunResult, Severity

SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"


def format_text(result: RunResult, *, verbose: bool = False, fail_on: Severity = "error") -> str:
    """Format a RunResult as concise terminal text (showing fix_hint by default)."""
    extra_parts = [
        *(
            f"{len(v)} {lbl}"
            for v, lbl in (
                (result.suppressed, "suppressed"),
                (result.frozen, "frozen"),
                (result.skipped_rules, "skipped repo rule(s)"),
            )
            if v
        )
    ]
    extra = f", {', '.join(extra_parts)}" if extra_parts else ""
    lines: list[str] = []
    if not result.diagnostics:
        lines.append(
            f"plumb: OK ({len(result.rules_executed)} rule(s), {result.files_scanned} file(s) scanned, 0 violations{extra})"
        )
    else:
        for d in result.diagnostics:
            lines.append(d.format_text())
            if verbose and d.rule_id:
                lines.append(f"  rule: {d.rule_id} [{d.severity}]")
            if verbose and d.rationale:
                lines.append(f"  rationale: {d.rationale}")
            if d.fix_hint:
                lines.append(f"  hint: {d.fix_hint}")
        status = "FAILED" if result.failed(fail_on) else "OK"
        n_err = sum(1 for d in result.diagnostics if d.severity == "error")
        lines.append(
            f"plumb: {status} ({len(result.rules_executed)} rule(s), {result.files_scanned} file(s) scanned, {len(result.diagnostics)} violation(s), {n_err} error(s){extra})"
        )
    if result.resolved_baseline:
        lines.append(
            f"plumb: {len(result.resolved_baseline)} baseline entry/entries resolved; run 'plumb check --baseline <file> --update-baseline' to shrink baseline"
        )
    if verbose and result.rule_stats:
        lines.append("rule stats:")
        lines.extend(
            f"  {s.code} {s.rule_id}: {s.files_inspected} file(s) inspected, {s.diagnostics_emitted} diagnostic(s)"
            for s in result.rule_stats
        )
    return "\n".join(lines)


def _diag_dict(d: Diagnostic) -> dict[str, Any]:
    return {
        "code": d.code,
        "path": d.path,
        "line": d.line,
        "column": d.column,
        "severity": d.severity,
        "subject": d.subject,
        "fingerprint": diagnostic_fingerprint(d),
        "message": d.message,
        "rule_id": d.rule_id,
        "rationale": d.rationale,
        "fix_hint": d.fix_hint,
    }


def format_json(result: RunResult, *, fail_on: Severity = "error") -> str:
    """Format a RunResult as deterministic pretty-printed JSON."""
    payload = {
        "ok": not result.failed(fail_on),
        "repo_root": str(result.repo_root),
        "files_scanned": result.files_scanned,
        "rules_executed": list(result.rules_executed),
        "skipped_rules": list(result.skipped_rules),
        "diagnostics": [_diag_dict(d) for d in result.diagnostics],
        "suppressed": [_diag_dict(d) for d in result.suppressed],
        "unused_suppressions": [
            {"code": s.code, "path_glob": s.path_glob, "reason": s.reason}
            for s in result.unused_suppressions
        ],
        "frozen": [_diag_dict(d) for d in result.frozen],
        "resolved_baseline": [
            {
                "code": e.code,
                "path": e.path,
                "subject": e.subject,
                "fingerprint": e.fingerprint,
                "message": e.message,
            }
            for e in result.resolved_baseline
        ],
        "rule_stats": [
            {
                "rule_id": s.rule_id,
                "code": s.code,
                "files_inspected": s.files_inspected,
                "diagnostics_emitted": s.diagnostics_emitted,
                "stale_excludes": list(s.stale_excludes),
            }
            for s in result.rule_stats
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def format_sarif(result: RunResult, *, tool_version: str = __version__) -> str:
    """Format a RunResult as SARIF 2.1.0 JSON with plumb/v2 partialFingerprints."""
    rules_by_code: dict[str, dict[str, Any]] = {}
    sarif_results: list[dict[str, Any]] = []
    for d in result.diagnostics:
        if d.code not in rules_by_code:
            desc: dict[str, Any] = {"id": d.code}
            if d.rule_id:
                desc["name"] = d.rule_id
            if d.rationale:
                desc["fullDescription"] = {"text": d.rationale}
            if d.fix_hint:
                desc["help"] = {"text": d.fix_hint}
            rules_by_code[d.code] = desc
        phys: dict[str, Any] = {"artifactLocation": {"uri": d.path or "."}}
        if d.line is not None and d.line >= 1:
            reg: dict[str, Any] = {"startLine": d.line}
            if d.column is not None and d.column >= 1:
                reg["startColumn"] = d.column
            phys["region"] = reg
        entry: dict[str, Any] = {
            "ruleId": d.code,
            "level": d.severity,
            "message": {"text": d.message},
            "locations": [{"physicalLocation": phys}],
            "partialFingerprints": {"plumb/v2": diagnostic_fingerprint(d)},
        }
        if props := {
            k: v
            for k, v in (
                ("rule_id", d.rule_id),
                ("subject", d.subject),
                ("rationale", d.rationale),
                ("fix_hint", d.fix_hint),
            )
            if v
        }:
            entry["properties"] = props
        sarif_results.append(entry)
    doc = {
        "$schema": SARIF_SCHEMA,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "plumb",
                        "version": tool_version,
                        "rules": [rules_by_code[c] for c in sorted(rules_by_code)],
                    }
                },
                "results": sarif_results,
            }
        ],
    }
    return json.dumps(doc, indent=2, ensure_ascii=False)


def _graph_nodes_edges(
    graph: RelationGraph, *, include_isolated: bool, collapse: int | None
) -> tuple[list[str], list[tuple[str, str]]]:
    if collapse is not None and collapse < 1:
        raise PlumbConfigError(f"--collapse depth must be >= 1, got {collapse}")
    internal = tuple(
        e for e in graph.edges if e.attrs.get("internal", e.dst in graph.nodes) and e.src != e.dst
    )
    if collapse is not None:
        sub = RelationGraph(graph.source, graph.nodes, graph.node_files, internal)
        adj, _ = project_graph(
            sub,
            lambda n: ("/" if "/" in n else ".").join(n.split("/" if "/" in n else ".")[:collapse]),
        )
    else:
        adj = {n: set() for n in graph.nodes}
        for e in internal:
            adj.setdefault(e.src, set()).add(e.dst)
            adj.setdefault(e.dst, set())
    edge_pairs, connected = [], set()
    for src in sorted(adj):
        for dst in sorted(adj[src]):
            edge_pairs.append((src, dst))
            connected.update((src, dst))
    return (sorted(adj) if include_isolated else sorted(connected)), edge_pairs


def format_mermaid(
    graph: RelationGraph,
    *,
    title: str = "",
    direction: str = "LR",
    include_isolated: bool = False,
    collapse: int | None = None,
) -> str:
    """Render a RelationGraph as a deterministic Mermaid flowchart."""
    nodes, edges = _graph_nodes_edges(graph, include_isolated=include_isolated, collapse=collapse)
    lines = [f"%% {s}"] if (s := title.replace("\r", " ").replace("\n", " ").strip()) else []
    lines.append(f"flowchart {direction}")
    ids = {n: f"n{i}" for i, n in enumerate(nodes)}
    for n in nodes:
        esc = n.replace("\\", "\\\\").replace('"', "&quot;").replace("\r", " ").replace("\n", " ")
        lines.append(f'    {ids[n]}["{esc}"]')
    lines.extend(f"    {ids[s]} --> {ids[d]}" for s, d in edges)
    return "\n".join(lines)


def _dot_esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\r", "\\r").replace("\n", "\\n")


def format_dot(
    graph: RelationGraph,
    *,
    title: str = "plumb",
    include_isolated: bool = False,
    collapse: int | None = None,
) -> str:
    """Render a RelationGraph as a deterministic Graphviz DOT digraph."""
    nodes, edges = _graph_nodes_edges(graph, include_isolated=include_isolated, collapse=collapse)
    lines = [
        f'digraph "{_dot_esc(title)}" {{',
        *(f'  "{_dot_esc(n)}";' for n in nodes),
        *(f'  "{_dot_esc(s)}" -> "{_dot_esc(d)}";' for s, d in edges),
        "}",
    ]
    return "\n".join(lines)
