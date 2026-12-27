"""Memoized FactStore with Query Read-Set tracking, PlumbEngine DAG runner, and governance."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeVar, overload

from plumb.core.baseline import apply_baseline
from plumb.core.glob import PlumbConfigError, normalize_rel_path
from plumb.core.graph import GraphSource, find_cycles
from plumb.core.model import (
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

T = TypeVar("T")
P = TypeVar("P", bound=Hashable)
UNUSED_SUPPRESSION_CODE = "PLUMB900"
DEAD_RULE_CODE = "PLUMB901"
STALE_CONFIG_CODE = "PLUMB902"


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


class FactStore:
    """Memoized per-file fact and parameterized Query store with Read-Set & exclude tracking."""

    def __init__(
        self,
        inventory: Inventory,
        extractors: Mapping[str, Extractor[Any]],
        queries: Mapping[str, Query[Any, Any]],
    ) -> None:
        self._inventory = inventory
        self._extractors, self._queries = dict(extractors), dict(queries)
        self._fact_cache: dict[tuple[str, str], Any] = {}
        self._query_cache: dict[
            tuple[str, Hashable], tuple[Any, frozenset[str], frozenset[str]]
        ] = {}
        self._read_stack: list[set[str]] = []
        self._exc_stack: list[set[str]] = []
        self._resolving: list[tuple[str, Hashable]] = []

    @property
    def inventory(self) -> Inventory:
        return self._inventory

    def begin_rule(self) -> None:
        self._read_stack.append(set())
        self._exc_stack.append(set())

    def end_rule(self) -> tuple[frozenset[str], frozenset[str]]:
        return frozenset(self._read_stack.pop()), frozenset(self._exc_stack.pop())

    def record_inspected(self, rel_path: str) -> None:
        if self._read_stack and (norm := normalize_rel_path(rel_path)):
            self._read_stack[-1].add(norm)

    def iter_files(
        self, scope: FileScope | None = None, *, suffixes: tuple[str, ...] = ()
    ) -> list[FileEntry]:
        hits: set[str] = set()
        entries = self._inventory.iter_files(scope, suffixes=suffixes, exclude_hits=hits)
        if self._read_stack:
            self._read_stack[-1].update(e.rel_path for e in entries)
        if self._exc_stack and hits:
            self._exc_stack[-1].update(hits)
        return entries

    def _ext(self, ext: Extractor[Any] | str) -> Extractor[Any]:
        obj = (
            self._extractors.get(ext.id, ext)
            if isinstance(ext, Extractor)
            else self._extractors.get(ext)
        )
        if obj is None:
            raise PlumbConfigError(f"Unknown extractor {ext!r}")
        return obj

    @overload
    def fact(self, ext: Extractor[T], rel_path: str) -> T: ...
    @overload
    def fact(self, ext: str, rel_path: str) -> Any: ...

    def fact(self, ext: Extractor[Any] | str, rel_path: str) -> Any:
        ext_obj, norm = self._ext(ext), normalize_rel_path(rel_path)
        self.record_inspected(norm)
        key = (ext_obj.id, norm)
        if key not in self._fact_cache:
            if (entry := self._inventory.get(norm)) is None:
                raise FileNotFoundError(f"File {norm!r} not found in inventory")
            self._fact_cache[key] = ext_obj.fn(entry, self._inventory)
        return self._fact_cache[key]

    @overload
    def facts(
        self, ext: Extractor[T], scope: FileScope | None = None, *, suffixes: tuple[str, ...] = ()
    ) -> list[tuple[FileEntry, T]]: ...
    @overload
    def facts(
        self, ext: str, scope: FileScope | None = None, *, suffixes: tuple[str, ...] = ()
    ) -> list[tuple[FileEntry, Any]]: ...

    def facts(
        self,
        ext: Extractor[Any] | str,
        scope: FileScope | None = None,
        *,
        suffixes: tuple[str, ...] = (),
    ) -> list[tuple[FileEntry, Any]]:
        ext_obj = self._ext(ext)
        return [
            (e, self.fact(ext_obj, e.rel_path))
            for e in self.iter_files(scope, suffixes=suffixes or ext_obj.suffixes)
        ]

    @overload
    def query(self, q: Query[P, T], params: P) -> T: ...
    @overload
    def query(self, q: str, params: Hashable) -> Any: ...

    def query(self, q: Query[Any, Any] | str, params: Hashable) -> Any:
        q_obj = self._queries.get(q.id, q) if isinstance(q, Query) else self._queries.get(q)
        if q_obj is None:
            raise PlumbConfigError(f"Unknown query {q!r}")
        key = (q_obj.id, params)
        if key in self._query_cache:
            val, read_set, exc_hits = self._query_cache[key]
            if self._read_stack:
                self._read_stack[-1].update(read_set)
            if self._exc_stack:
                self._exc_stack[-1].update(exc_hits)
            return val
        if key in self._resolving:
            cyc = " -> ".join(k[0] for k in (*self._resolving, key))
            raise PlumbConfigError(f"Cyclic query dependency: {cyc}")
        self._resolving.append(key)
        reads, hits = set(), set()
        self._read_stack.append(reads)
        self._exc_stack.append(hits)
        try:
            val = q_obj.fn(self, params)
        finally:
            self._read_stack.pop()
            self._exc_stack.pop()
            self._resolving.pop()
            if self._read_stack:
                self._read_stack[-1].update(reads)
            if self._exc_stack:
                self._exc_stack[-1].update(hits)
        self._query_cache[key] = (val, frozenset(reads), frozenset(hits))
        return val


def _skey(d: Diagnostic) -> tuple[str, int, int, str, str, str]:
    return (d.path, d.line or 0, d.column or 0, d.code, d.subject, d.message)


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
        store, raw, stats = FactStore(inv, self._extractors, self._queries), [], []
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
            if not inv.partial and fsc and fsc.exclude_globs and inspected:
                for p in fsc.exclude_globs:
                    if p not in exc_hits and inv.scope_intersects_sparse(
                        FileScope(include_globs=(p,))
                    ):
                        stale.append(p)
            stats.append(RuleStats(rule.id, rule.code, len(inspected), len(emitted), tuple(stale)))
            for d in emitted:
                dc = d.code or rule.code
                if dc == DEAD_RULE_CODE:
                    if inv.partial or opts.empty_rule_behavior == "allow":
                        continue
                    ds: Severity = "error" if opts.empty_rule_behavior == "error" else "warning"
                else:
                    ds = rule.severity if d.severity == "error" else d.severity
                raw.append(
                    replace(
                        d,
                        code=dc,
                        severity=ds,
                        rule_id=d.rule_id or rule.id,
                        rationale=d.rationale or rule.rationale,
                        fix_hint=d.fix_hint or rule.fix_hint,
                    )
                )
        return raw, stats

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
        cf = set(options.only_codes) if options.only_codes is not None else None
        idf = set(options.only_ids) if options.only_ids is not None else None
        sel = [
            r
            for r in self._rules.values()
            if (cf is None or r.code in cf) and (idf is None or r.id in idf)
        ]
        active = [r for r in sel if r.scope == "file"] if inv.partial else sel
        skipped = tuple(r.id for r in sel if r.scope != "file") if inv.partial else ()
        self._validate_deps(active)
        raw, stats = self._exec_rules(inv, active, options)

        is_filt = cf is not None or idf is not None
        all_c, act_c = (
            Counter(r.code for r in self._rules.values()),
            Counter(r.code for r in active),
        )
        covered = frozenset(c for c, n in act_c.items() if n == all_c[c])
        all_ran = len(active) == len(self._rules)

        diags, suppressed, used = [], [], set()
        for d in raw:
            hit = next((i for i, s in enumerate(options.suppressions) if s.matches(d)), None)
            if hit is not None:
                used.add(hit)
                suppressed.append(d)
            else:
                diags.append(d)

        def add_gov(
            code: str, path: str, msg: str, sub: str, rid: str, hint: str, sev: Severity = "error"
        ) -> None:
            diags.append(
                Diagnostic(code, path, msg, severity=sev, subject=sub, rule_id=rid, fix_hint=hint)
            )

        unused = (
            ()
            if inv.partial
            else tuple(
                s
                for i, s in enumerate(options.suppressions)
                if i not in used and (not is_filt or all_ran or s.code in covered)
            )
        )
        if options.strict_suppressions and not inv.partial:
            for s in unused:
                msg = f"unused suppression for {s.code!r} (reason: {s.reason!r}); remove stale suppression"
                add_gov(
                    UNUSED_SUPPRESSION_CODE,
                    s.path_glob,
                    msg,
                    f"suppression:{s.code}:{s.path_glob}",
                    "plumb.unused_suppression",
                    "Remove stale [[suppressions]] entry.",
                )

        frozen, resolved = (), ()
        if options.baseline is not None:
            ac = frozenset() if inv.partial else (covered if is_filt and not all_ran else None)
            new_d, frozen, resolved = apply_baseline(diags, options.baseline, active_codes=ac)
            diags = list(new_d)
            if options.strict_baseline and not inv.partial:
                for e in resolved:
                    msg = f"resolved baseline entry {e.code} ({e.fingerprint}); shrink baseline"
                    add_gov(
                        STALE_CONFIG_CODE,
                        e.path,
                        msg,
                        f"baseline:{e.code}:{e.fingerprint}",
                        "plumb.stale_baseline",
                        "Run 'plumb check --baseline <file> --update-baseline'.",
                    )

        if not inv.partial:
            if options.empty_rule_behavior != "allow":
                sev: Severity = "error" if options.empty_rule_behavior == "error" else "warning"
                for r, st in zip(active, stats):
                    empty = st.files_inspected == 0 and st.diagnostics_emitted == 0
                    if (
                        empty
                        and not r.allow_empty
                        and not r.negative_existence
                        and inv.scope_intersects_sparse(r.file_scope)
                    ):
                        p = r.file_scope.under if r.file_scope and r.file_scope.under else ""
                        msg = (
                            f"rule {r.id!r} ({r.code}) inspected 0 files and emitted 0 diagnostics"
                        )
                        add_gov(
                            DEAD_RULE_CODE,
                            p,
                            msg,
                            f"empty_rule:{r.id}",
                            "plumb.empty_rule",
                            "Check rule scope or set allow_empty = true.",
                            sev,
                        )
            for r, st in zip(active, stats):
                for pat in st.stale_excludes:
                    msg = f"stale exclude_glob {pat!r} in rule {r.id!r} ({r.code}) matched 0 files"
                    add_gov(
                        STALE_CONFIG_CODE,
                        pat,
                        msg,
                        f"stale_exclude:{r.id}:{pat}",
                        "plumb.stale_exclude",
                        "Remove unused exclude_glob pattern.",
                        "warning",
                    )

        return RunResult(
            inv.root,
            tuple(sorted(diags, key=_skey)),
            tuple(sorted(suppressed, key=_skey)),
            unused,
            tuple(r.id for r in active),
            skipped,
            len(inv.files),
            tuple(stats),
            tuple(sorted(frozen, key=_skey)),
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
