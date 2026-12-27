"""PlumbEngine DAG runner, registration decorators, and rule governance."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeVar

from plumb.core.baseline import apply_baseline
from plumb.core.glob import PlumbConfigError
from plumb.core.graph import GraphSource, find_cycles
from plumb.core.model import (
    DEAD_RULE_CODE,
    GOVERNANCE_CODES,
    STALE_CONFIG_CODE,
    UNUSED_SUPPRESSION_CODE,
    BaselineEntry,
    Diagnostic,
    EmptyBehavior,
    Extractor,
    FactReader,
    FileEntry,
    FileScope,
    Inventory,
    Query,
    Rule,
    RuleStats,
    RunResult,
    Severity,
    Suppression,
    ViolationBaseline,
)
from plumb.core.scanner import ScanOptions, scan_files, scan_repo
from plumb.core.store import FactStore

T = TypeVar("T")
P = TypeVar("P", bound=Hashable)


@dataclass(frozen=True, slots=True)
class RunOptions:
    only_codes: tuple[str, ...] | None = None
    only_ids: tuple[str, ...] | None = None
    suppressions: tuple[Suppression, ...] = ()
    strict_suppressions: bool = True
    baseline: ViolationBaseline | None = None
    strict_baseline: bool = False
    empty_rule_behavior: EmptyBehavior = "error"
    scan: ScanOptions = ScanOptions()
    files: tuple[Path | str, ...] | None = None
    no_exclude: bool = False


def _diag_sort_key(d: Diagnostic) -> tuple[str, int, int, str, str, str]:
    return (d.path, d.line or 0, d.column or 0, d.code, d.subject, d.message)


def _gov_diag(
    code: str,
    path: str,
    message: str,
    subject: str,
    rule_id: str,
    fix_hint: str,
    severity: Severity = "error",
) -> Diagnostic:
    return Diagnostic(
        code,
        path,
        message,
        severity=severity,
        subject=subject,
        rule_id=rule_id,
        fix_hint=fix_hint,
    )


class PlumbEngine:
    """Owns extractor/query/graph-source/rule-factory/rule registries and runs checks."""

    def __init__(self) -> None:
        self._extractors: dict[str, Extractor[Any]] = {}
        self._queries: dict[str, Query[Any, Any]] = {}
        self._graph_sources: dict[str, GraphSource] = {}
        self._rule_factories: dict[str, Callable[..., Rule]] = {}
        self._rules: dict[str, Rule] = {}

    @property
    def extractors(self) -> Mapping[str, Extractor[Any]]:
        return MappingProxyType(self._extractors)

    @property
    def queries(self) -> Mapping[str, Query[Any, Any]]:
        return MappingProxyType(self._queries)

    @property
    def graph_sources(self) -> Mapping[str, GraphSource]:
        return MappingProxyType(self._graph_sources)

    @property
    def rule_factories(self) -> Mapping[str, Callable[..., Rule]]:
        return MappingProxyType(self._rule_factories)

    @property
    def rules(self) -> Mapping[str, Rule]:
        return MappingProxyType(self._rules)

    def _put(self, reg: dict[str, Any], key: str, val: Any, label: str) -> None:
        if key in reg:
            raise PlumbConfigError(f"Duplicate {label} {key!r}")
        reg[key] = val

    def register_extractor(self, ext: Extractor[Any]) -> None:
        self._put(self._extractors, ext.id, ext, "extractor id")

    def register_query(self, q: Query[Any, Any]) -> None:
        self._put(self._queries, q.id, q, "query id")

    def register_graph_source(self, source: GraphSource) -> None:
        self._put(self._graph_sources, source.name, source, "graph source")
        self._queries.setdefault(source.query.id, source.query)

    def register_rule_factory(self, rule_type: str, factory: Callable[..., Rule]) -> None:
        self._put(self._rule_factories, rule_type, factory, "rule factory")

    def register_rule(self, rule: Rule) -> None:
        self._put(self._rules, rule.id, rule, "rule id")

    def _validate_deps(self, active: Sequence[Rule]) -> None:
        known = set(self._extractors) | set(self._queries)
        adj = {q.id: [r for r in q.requires if r in self._queries] for q in self._queries.values()}
        for q in self._queries.values():
            for req in q.requires:
                if req not in known:
                    raise PlumbConfigError(f"Query {q.id!r} requires unknown dependency {req!r}")
        if cycles := find_cycles(adj, max_cycles=1):
            raise PlumbConfigError(f"Cyclic query dependency: {' -> '.join(cycles[0])}")
        for r in active:
            for req in r.requires:
                if req not in known:
                    raise PlumbConfigError(f"Rule {r.id!r} ({r.code}) requires unknown {req!r}")

    def _exec_rules(
        self, inv: Inventory, active: Sequence[Rule], opts: RunOptions
    ) -> tuple[list[Diagnostic], list[RuleStats]]:
        store = FactStore(inv, self._extractors, self._queries)
        raw: list[Diagnostic] = []
        stats: list[RuleStats] = []
        for rule in active:
            store.begin_rule()
            try:
                emitted = list(rule.fn(store))
            except PlumbConfigError:
                raise
            except Exception as exc:
                raise PlumbConfigError(f"Rule {rule.id!r} ({rule.code}) failed: {exc}") from exc
            finally:
                inspected, exc_hits = store.end_rule()
            fsc = rule.file_scope
            stale: list[str] = []
            if not inv.partial and fsc and fsc.exclude_globs and (inspected or exc_hits):
                for pat in fsc.exclude_globs:
                    if pat not in exc_hits and inv.scope_intersects_sparse(
                        FileScope(include_globs=(pat,))
                    ):
                        stale.append(pat)
            stats.append(RuleStats(rule.id, rule.code, len(inspected), len(emitted), tuple(stale)))
            for diag in emitted:
                code = diag.code or rule.code
                if code == DEAD_RULE_CODE:
                    if inv.partial or opts.empty_rule_behavior == "allow":
                        continue
                    severity: Severity = (
                        "error" if opts.empty_rule_behavior == "error" else "warning"
                    )
                else:
                    severity = rule.severity if diag.severity == "error" else diag.severity
                raw.append(
                    replace(
                        diag,
                        code=code,
                        severity=severity,
                        rule_id=diag.rule_id or rule.id,
                        rationale=diag.rationale or rule.rationale,
                        fix_hint=diag.fix_hint or rule.fix_hint,
                    )
                )
        return raw, stats

    def _apply_suppressions_and_baseline(
        self,
        raw: Sequence[Diagnostic],
        options: RunOptions,
        *,
        partial: bool,
        is_filtered: bool,
        all_ran: bool,
        covered: frozenset[str],
    ) -> tuple[
        list[Diagnostic],
        list[Diagnostic],
        tuple[Suppression, ...],
        tuple[Diagnostic, ...],
        tuple[BaselineEntry, ...],
    ]:
        rule_diags: list[Diagnostic] = []
        gov_diags: list[Diagnostic] = []
        suppressed: list[Diagnostic] = []
        used: set[int] = set()
        for diag in raw:
            hit = next((i for i, s in enumerate(options.suppressions) if s.matches(diag)), None)
            if hit is not None:
                used.add(hit)
                suppressed.append(diag)
            elif diag.code in GOVERNANCE_CODES:
                gov_diags.append(diag)
            else:
                rule_diags.append(diag)

        unused = (
            ()
            if partial
            else tuple(
                s
                for i, s in enumerate(options.suppressions)
                if i not in used and (not is_filtered or all_ran or s.code in covered)
            )
        )
        if options.strict_suppressions and not partial:
            for s in unused:
                msg = f"unused suppression for {s.code!r} (reason: {s.reason!r}); remove stale suppression"
                gov_diags.append(
                    _gov_diag(
                        UNUSED_SUPPRESSION_CODE,
                        s.path_glob,
                        msg,
                        f"suppression:{s.code}:{s.path_glob}",
                        "plumb.unused_suppression",
                        "Remove stale [[suppressions]] entry.",
                    )
                )

        frozen: tuple[Diagnostic, ...] = ()
        resolved: tuple[BaselineEntry, ...] = ()
        if options.baseline is not None:
            active_codes = (
                frozenset() if partial else (covered if is_filtered and not all_ran else None)
            )
            new_diags, frozen, resolved = apply_baseline(
                rule_diags, options.baseline, active_codes=active_codes
            )
            rule_diags = list(new_diags)
            if options.strict_baseline and not partial:
                for entry in resolved:
                    msg = f"resolved baseline entry {entry.code} ({entry.fingerprint}); shrink baseline"
                    gov_diags.append(
                        _gov_diag(
                            STALE_CONFIG_CODE,
                            entry.path,
                            msg,
                            f"baseline:{entry.code}:{entry.fingerprint}",
                            "plumb.stale_baseline",
                            "Run 'plumb check --baseline <file> --update-baseline'.",
                        )
                    )
        return [*rule_diags, *gov_diags], suppressed, unused, frozen, resolved

    def _audit_rule_health(
        self,
        active: Sequence[Rule],
        stats: Sequence[RuleStats],
        inv: Inventory,
        options: RunOptions,
    ) -> list[Diagnostic]:
        if inv.partial:
            return []
        health: list[Diagnostic] = []
        if options.empty_rule_behavior != "allow":
            sev: Severity = "error" if options.empty_rule_behavior == "error" else "warning"
            for rule, st in zip(active, stats):
                empty = st.files_inspected == 0 and st.diagnostics_emitted == 0
                if (
                    empty
                    and not rule.allow_empty
                    and not rule.negative_existence
                    and inv.scope_intersects_sparse(rule.file_scope)
                ):
                    path = (
                        rule.file_scope.under if rule.file_scope and rule.file_scope.under else ""
                    )
                    msg = f"rule {rule.id!r} ({rule.code}) inspected 0 files and emitted 0 diagnostics"
                    health.append(
                        _gov_diag(
                            DEAD_RULE_CODE,
                            path,
                            msg,
                            f"empty_rule:{rule.id}",
                            "plumb.empty_rule",
                            "Check rule scope or set allow_empty = true.",
                            sev,
                        )
                    )
        for rule, st in zip(active, stats):
            for pat in st.stale_excludes:
                msg = (
                    f"stale exclude_glob {pat!r} in rule {rule.id!r} ({rule.code}) matched 0 files"
                )
                health.append(
                    _gov_diag(
                        STALE_CONFIG_CODE,
                        pat,
                        msg,
                        f"stale_exclude:{rule.id}:{pat}",
                        "plumb.stale_exclude",
                        "Remove unused exclude_glob pattern.",
                        "warning",
                    )
                )
        return health

    def run(
        self,
        repo_root: Path,
        options: RunOptions = RunOptions(),
        *,
        inventory: Inventory | None = None,
    ) -> RunResult:
        if options.empty_rule_behavior not in ("error", "warn", "allow"):
            raise PlumbConfigError(f"Invalid empty_rule_behavior: {options.empty_rule_behavior!r}")
        if inventory is not None:
            inv = inventory
        elif options.files is not None:
            inv = scan_files(
                repo_root, options.files, options.scan, apply_excludes=not options.no_exclude
            )
        else:
            inv = scan_repo(repo_root, options.scan)
        code_filter = set(options.only_codes) if options.only_codes is not None else None
        id_filter = set(options.only_ids) if options.only_ids is not None else None
        selected = [
            r
            for r in self._rules.values()
            if (code_filter is None or r.code in code_filter)
            and (id_filter is None or r.id in id_filter)
        ]
        active = [r for r in selected if r.scope == "file"] if inv.partial else selected
        skipped = tuple(r.id for r in selected if r.scope != "file") if inv.partial else ()
        self._validate_deps(active)
        raw, stats = self._exec_rules(inv, active, options)

        is_filtered = code_filter is not None or id_filter is not None
        all_counts = Counter(r.code for r in self._rules.values())
        active_counts = Counter(r.code for r in active)
        covered = frozenset(c for c, n in active_counts.items() if n == all_counts[c])
        all_ran = len(active) == len(self._rules)

        diags, suppressed, unused, frozen, resolved = self._apply_suppressions_and_baseline(
            raw,
            options,
            partial=inv.partial,
            is_filtered=is_filtered,
            all_ran=all_ran,
            covered=covered,
        )
        diags.extend(self._audit_rule_health(active, stats, inv, options))

        return RunResult(
            inv.root,
            tuple(sorted(diags, key=_diag_sort_key)),
            tuple(sorted(suppressed, key=_diag_sort_key)),
            unused,
            tuple(r.id for r in active),
            skipped,
            len(inv.files),
            tuple(stats),
            tuple(sorted(frozen, key=_diag_sort_key)),
            resolved,
        )


def extractor(
    id: str, *, suffixes: tuple[str, ...] = ()
) -> Callable[[Callable[[FileEntry, Inventory], T]], Extractor[T]]:
    return lambda fn: Extractor(id, fn, suffixes)


def query(
    id: str, *, requires: tuple[str, ...] = ()
) -> Callable[[Callable[[FactReader, P], T]], Query[P, T]]:
    return lambda fn: Query(id, fn, requires)


def repo_rule(
    id: str,
    *,
    code: str,
    description: str = "",
    requires: tuple[str, ...] = (),
    severity: Severity = "error",
    allow_empty: bool = False,
    rationale: str = "",
    fix_hint: str = "",
) -> Callable[[Callable[[FactReader], Sequence[Diagnostic]]], Rule]:
    return lambda fn: Rule(
        id,
        code,
        description or (fn.__doc__ or "").strip(),
        requires,
        fn,
        "repo",
        None,
        severity,
        allow_empty,
        False,
        rationale,
        fix_hint,
    )


def run_rules(
    repo_root: Path,
    rules: Sequence[Rule],
    *,
    extractors: Sequence[Extractor[Any]] = (),
    queries: Sequence[Query[Any, Any]] = (),
    graph_sources: Sequence[GraphSource] = (),
    options: RunOptions = RunOptions(),
) -> RunResult:
    """One-shot helper to register descriptors and run rules against repo_root."""
    engine = PlumbEngine()
    for ext in extractors:
        engine.register_extractor(ext)
    for q in queries:
        engine.register_query(q)
    for src in graph_sources:
        engine.register_graph_source(src)
    for rule in rules:
        engine.register_rule(rule)
    return engine.run(repo_root, options)
