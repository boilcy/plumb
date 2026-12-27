"""Output formatters (text, JSON, SARIF 2.1.0) for plumb RunResult."""

from __future__ import annotations

import json
from typing import Any

from plumb._version import __version__
from plumb.core.baseline import BaselineEntry, diagnostic_fingerprint
from plumb.core.types import Diagnostic, RuleStats, RunResult, Severity, Suppression

SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"
SARIF_VERSION = "2.1.0"

_SEVERITY_RANK: dict[Severity, int] = {"note": 0, "warning": 1, "error": 2}


def result_passes(result: RunResult, *, fail_on: Severity = "error") -> bool:
    """Return True if no active diagnostic meets or exceeds ``fail_on`` severity."""
    threshold = _SEVERITY_RANK[fail_on]
    return not any(_SEVERITY_RANK[d.severity] >= threshold for d in result.diagnostics)


def format_text(
    result: RunResult,
    *,
    verbose: bool = False,
    fail_on: Severity = "error",
) -> str:
    """Format a RunResult as human-readable terminal text."""
    suppressed_part = f", {len(result.suppressed)} suppressed" if result.suppressed else ""
    frozen_part = f", {len(result.frozen)} frozen" if result.frozen else ""
    rules_count = len(result.rules_executed)
    files_count = result.files_scanned

    lines: list[str] = []
    if not result.diagnostics:
        lines.append(
            f"plumb: OK ({rules_count} rule(s), {files_count} file(s) scanned, "
            f"0 violations{suppressed_part}{frozen_part})"
        )
    else:
        for diag in result.diagnostics:
            lines.append(diag.format_text())
            if verbose and diag.rationale:
                lines.append(f"  rationale: {diag.rationale}")
            if diag.fix_hint:
                lines.append(f"  fix: {diag.fix_hint}")

        status = "OK" if result_passes(result, fail_on=fail_on) else "FAILED"
        n_diags = len(result.diagnostics)
        n_errors = sum(1 for d in result.diagnostics if d.severity == "error")
        lines.append(
            f"plumb: {status} ({rules_count} rule(s), {files_count} file(s) scanned, "
            f"{n_diags} violation(s), {n_errors} error(s){suppressed_part}{frozen_part})"
        )

    if result.resolved_baseline:
        lines.append(
            f"plumb: {len(result.resolved_baseline)} baseline entry/entries resolved; "
            "run 'plumb check --baseline <file> --update-baseline' to shrink baseline"
        )

    if verbose and result.rule_stats:
        lines.append("rule stats:")
        for stat in result.rule_stats:
            lines.append(
                f"  {stat.code} {stat.rule_id}: "
                f"{stat.files_inspected} file(s) inspected, "
                f"{stat.diagnostics_emitted} diagnostic(s)"
            )

    return "\n".join(lines)


def _diag_to_dict(diag: Diagnostic) -> dict[str, Any]:
    return {
        "code": diag.code,
        "path": diag.path,
        "line": diag.line,
        "column": diag.column,
        "severity": diag.severity,
        "message": diag.message,
        "rule_id": diag.rule_id,
        "rationale": diag.rationale,
        "fix_hint": diag.fix_hint,
    }


def _suppression_to_dict(sup: Suppression) -> dict[str, str]:
    return {
        "code": sup.code,
        "path_glob": sup.path_glob,
        "reason": sup.reason,
    }


def _baseline_entry_to_dict(entry: BaselineEntry) -> dict[str, str]:
    return {
        "code": entry.code,
        "path": entry.path,
        "fingerprint": entry.fingerprint,
        "message": entry.message,
    }


def _rule_stats_to_dict(stat: RuleStats) -> dict[str, Any]:
    return {
        "rule_id": stat.rule_id,
        "code": stat.code,
        "files_inspected": stat.files_inspected,
        "diagnostics_emitted": stat.diagnostics_emitted,
    }


def format_json(result: RunResult, *, fail_on: Severity = "error") -> str:
    """Format a RunResult as deterministic pretty-printed JSON."""
    payload: dict[str, Any] = {
        "ok": result_passes(result, fail_on=fail_on),
        "repo_root": str(result.repo_root),
        "files_scanned": result.files_scanned,
        "rules_executed": list(result.rules_executed),
        "diagnostics": [_diag_to_dict(d) for d in result.diagnostics],
        "suppressed": [_diag_to_dict(d) for d in result.suppressed],
        "unused_suppressions": [_suppression_to_dict(s) for s in result.unused_suppressions],
        "frozen": [_diag_to_dict(d) for d in result.frozen],
        "resolved_baseline": [_baseline_entry_to_dict(e) for e in result.resolved_baseline],
        "rule_stats": [_rule_stats_to_dict(s) for s in result.rule_stats],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _sarif_rule_descriptor(diag: Diagnostic) -> dict[str, Any]:
    descriptor: dict[str, Any] = {"id": diag.code}
    if diag.rule_id:
        descriptor["name"] = diag.rule_id
    if diag.rationale:
        descriptor["fullDescription"] = {"text": diag.rationale}
    if diag.fix_hint:
        descriptor["help"] = {"text": diag.fix_hint}
    return descriptor


def _sarif_result_entry(diag: Diagnostic) -> dict[str, Any]:
    physical_location: dict[str, Any] = {
        "artifactLocation": {"uri": diag.path or "."},
    }
    if diag.line is not None and diag.line >= 1:
        region: dict[str, Any] = {"startLine": diag.line}
        if diag.column is not None and diag.column >= 1:
            region["startColumn"] = diag.column
        physical_location["region"] = region

    entry: dict[str, Any] = {
        "ruleId": diag.code,
        "level": diag.severity,
        "message": {"text": diag.message},
        "locations": [{"physicalLocation": physical_location}],
        "partialFingerprints": {"plumb/v1": diagnostic_fingerprint(diag)},
    }
    props: dict[str, str] = {}
    if diag.rule_id:
        props["rule_id"] = diag.rule_id
    if diag.rationale:
        props["rationale"] = diag.rationale
    if diag.fix_hint:
        props["fix_hint"] = diag.fix_hint
    if props:
        entry["properties"] = props
    return entry


def format_sarif(result: RunResult, *, tool_version: str = __version__) -> str:
    """Format a RunResult as a valid SARIF 2.1.0 JSON document."""
    rules_by_code: dict[str, dict[str, Any]] = {}
    for diag in result.diagnostics:
        if diag.code not in rules_by_code:
            rules_by_code[diag.code] = _sarif_rule_descriptor(diag)

    sarif_rules = [rules_by_code[code] for code in sorted(rules_by_code)]
    sarif_results = [_sarif_result_entry(diag) for diag in result.diagnostics]

    document: dict[str, Any] = {
        "$schema": SARIF_SCHEMA,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "plumb",
                        "version": tool_version,
                        "rules": sarif_rules,
                    }
                },
                "results": sarif_results,
            }
        ],
    }
    return json.dumps(document, indent=2, ensure_ascii=False)
