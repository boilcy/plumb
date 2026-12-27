"""Pass-dependency DAG scheduler, memoized FactStore, and rule decorators."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from plumb.core.scanner import scan_repo
from plumb.core.types import (
    Derived,
    Diagnostic,
    Extractor,
    FileEntry,
    Inventory,
    PlumbConfigError,
    Rule,
    RuleStats,
    RunResult,
    Suppression,
)

if TYPE_CHECKING:
    from plumb.core.baseline import BaselineEntry, ViolationBaseline

T = TypeVar("T")

UNUSED_SUPPRESSION_CODE = "PLUMB900"
DEAD_RULE_CODE = "PLUMB901"


class FactStore:
    """Single owner of memoized per-file facts and derived predicates for one run."""

    def __init__(
        self,
        inventory: Inventory,
        extractors: Mapping[str, Extractor[Any]],
        derived_map: Mapping[str, Derived[Any]],
    ) -> None:
        self.inventory = inventory
        self._extractors = dict(extractors)
        self._derived = dict(derived_map)
        self._fact_cache: dict[tuple[str, str], Any] = {}
        self._derived_cache: dict[str, Any] = {}
        self._derived_inspected: dict[str, frozenset[str]] = {}
        self._derived_frames: list[set[str]] = []
        self._resolving_derived: list[str] = []
        self._inspected_files: set[str] = set()

    def _track_inspected(self, rel_path: str) -> None:
        self._inspected_files.add(rel_path)
        if self._derived_frames:
            self._derived_frames[-1].add(rel_path)

    def _track_inspected_many(self, rel_paths: Iterable[str]) -> None:
        paths = tuple(rel_paths)
        if not paths:
            return
        self._inspected_files.update(paths)
        if self._derived_frames:
            self._derived_frames[-1].update(paths)

    def reset_inspected_files(self) -> None:
        """Reset per-rule inspected file tracking before executing a rule."""
        self._inspected_files = set()

    def record_inspected(self, rel_path: str) -> None:
        """Record that the active rule inspected rel_path."""
        self._track_inspected(rel_path.strip("/"))

    def inspected_file_count(self) -> int:
        """Return count of distinct files inspected by the active rule."""
        return len(self._inspected_files)

    def iter_files(
        self,
        *,
        suffixes: tuple[str, ...] = (),
        include_globs: tuple[str, ...] = (),
        exclude_globs: tuple[str, ...] = (),
        under: str | None = None,
    ) -> list[FileEntry]:
        """Iterate inventory files while recording them for rule coverage auditing."""
        entries = self.inventory.iter_files(
            suffixes=suffixes,
            include_globs=include_globs,
            exclude_globs=exclude_globs,
            under=under,
        )
        self._track_inspected_many(entry.rel_path for entry in entries)
        return entries

    def fact(self, extractor_id: str, rel_path: str) -> Any:
        norm = rel_path.strip("/")
        self._track_inspected(norm)
        key = (extractor_id, norm)
        if key in self._fact_cache:
            return self._fact_cache[key]
        ext = self._extractors.get(extractor_id)
        if ext is None:
            raise PlumbConfigError(f"Unknown extractor {extractor_id!r}")
        entry = self.inventory.get(norm)
        if entry is None:
            raise FileNotFoundError(f"File {norm!r} not found in inventory")
        value = ext.fn(entry, self.inventory)
        self._fact_cache[key] = value
        return value

    def facts(
        self,
        extractor_id: str,
        *,
        suffixes: tuple[str, ...] = (),
        include_globs: tuple[str, ...] = (),
        exclude_globs: tuple[str, ...] = (),
        under: str | None = None,
    ) -> list[tuple[FileEntry, Any]]:
        ext = self._extractors.get(extractor_id)
        if ext is None:
            raise PlumbConfigError(f"Unknown extractor {extractor_id!r}")
        effective_suffixes = suffixes or ext.suffixes
        entries = self.inventory.iter_files(
            suffixes=effective_suffixes,
            include_globs=include_globs,
            exclude_globs=exclude_globs,
            under=under,
        )
        return [(entry, self.fact(extractor_id, entry.rel_path)) for entry in entries]

    def derived(self, derived_id: str) -> Any:
        if derived_id in self._derived_cache:
            self._track_inspected_many(self._derived_inspected.get(derived_id, ()))
            return self._derived_cache[derived_id]
        desc = self._derived.get(derived_id)
        if desc is None:
            raise PlumbConfigError(f"Unknown derived predicate {derived_id!r}")
        if derived_id in self._resolving_derived:
            cycle = " -> ".join([*self._resolving_derived, derived_id])
            raise PlumbConfigError(f"Cyclic derived dependency: {cycle}")
        self._resolving_derived.append(derived_id)
        frame: set[str] = set()
        self._derived_frames.append(frame)
        try:
            value = desc.fn(self)
        finally:
            self._derived_frames.pop()
            self._resolving_derived.pop()
            if self._derived_frames:
                self._derived_frames[-1].update(frame)
        self._derived_inspected[derived_id] = frozenset(frame)
        self._derived_cache[derived_id] = value
        return value

    def fingerprint(self, extractor_id: str, rel_path: str) -> str:
        """Compute stable content + extractor version digest (reserved for incremental cache)."""
        ext = self._extractors.get(extractor_id)
        if ext is None:
            raise PlumbConfigError(f"Unknown extractor {extractor_id!r}")
        entry = self.inventory.get(rel_path)
        if entry is None:
            raise FileNotFoundError(f"File {rel_path!r} not found in inventory")
        h = hashlib.sha256()
        h.update(extractor_id.encode("utf-8"))
        h.update(b"\0")
        h.update(ext.version.encode("utf-8"))
        h.update(b"\0")
        h.update(entry.sha256().encode("ascii"))
        return h.hexdigest()


class PlumbEngine:
    """Registry and pass-dependency DAG runner for extractors, derived predicates, and rules."""

    def __init__(self) -> None:
        self._extractors: dict[str, Extractor[Any]] = {}
        self._derived: dict[str, Derived[Any]] = {}
        self._rules: dict[str, Rule] = {}

    @property
    def extractors(self) -> Mapping[str, Extractor[Any]]:
        return dict(self._extractors)

    @property
    def derived_predicates(self) -> Mapping[str, Derived[Any]]:
        return dict(self._derived)

    @property
    def rules(self) -> Mapping[str, Rule]:
        return dict(self._rules)

    def register_extractor(self, ext: Extractor[Any]) -> None:
        self._extractors[ext.id] = ext

    def register_derived(self, pred: Derived[Any]) -> None:
        self._derived[pred.id] = pred

    def register_rule(self, rule: Rule) -> None:
        if rule.id in self._rules:
            raise PlumbConfigError(f"Duplicate rule id {rule.id!r}")
        self._rules[rule.id] = rule

    def _validate_dependencies(self, active_rules: Sequence[Rule]) -> None:
        known = set(self._extractors) | set(self._derived)

        # Verify all referenced requirements exist.
        for pred in self._derived.values():
            for req in pred.requires:
                if req not in known:
                    raise PlumbConfigError(
                        f"Derived predicate {pred.id!r} requires unknown dependency {req!r}"
                    )
        for rule in active_rules:
            for req in rule.requires:
                if req not in known:
                    raise PlumbConfigError(
                        f"Rule {rule.id!r} ({rule.code}) requires unknown dependency {req!r}"
                    )

        # Detect cycles in Derived DAG.
        state: dict[str, int] = {}
        stack: list[str] = []

        def visit(node: str) -> None:
            state[node] = 1
            stack.append(node)
            pred = self._derived[node]
            for req in pred.requires:
                if req not in self._derived:
                    continue
                st = state.get(req, 0)
                if st == 0:
                    visit(req)
                elif st == 1:
                    cyc = " -> ".join([*stack[stack.index(req) :], req])
                    raise PlumbConfigError(f"Cyclic derived dependency: {cyc}")
            stack.pop()
            state[node] = 2

        for pred_id in sorted(self._derived):
            if state.get(pred_id, 0) == 0:
                visit(pred_id)

    def run(
        self,
        repo_root: Path,
        *,
        inventory: Inventory | None = None,
        only_codes: Iterable[str] | None = None,
        only_ids: Iterable[str] | None = None,
        suppressions: Sequence[Suppression] = (),
        strict_suppressions: bool = False,
        baseline: ViolationBaseline | None = None,
        audit_rules: bool = False,
        exclude_dirs: Iterable[str] | None = None,
        extra_exclude_dirs: Iterable[str] = (),
        detect_sparse: bool = False,
    ) -> RunResult:
        inv = (
            inventory
            if inventory is not None
            else scan_repo(
                repo_root,
                exclude_dirs=exclude_dirs,
                extra_exclude_dirs=extra_exclude_dirs,
                detect_sparse=detect_sparse,
            )
        )

        code_filter = set(only_codes) if only_codes is not None else None
        id_filter = set(only_ids) if only_ids is not None else None

        active_rules: list[Rule] = []
        for rule in self._rules.values():
            if code_filter is not None and rule.code not in code_filter:
                continue
            if id_filter is not None and rule.id not in id_filter:
                continue
            active_rules.append(rule)

        self._validate_dependencies(active_rules)

        store = FactStore(inv, self._extractors, self._derived)
        raw_diags: list[Diagnostic] = []
        rule_stats: list[RuleStats] = []
        for rule in active_rules:
            store.reset_inspected_files()
            try:
                emitted = list(rule.fn(store))
            except PlumbConfigError:
                raise
            except Exception as exc:
                raise PlumbConfigError(f"Rule {rule.id!r} ({rule.code}) failed: {exc}") from exc
            rule_stats.append(
                RuleStats(
                    rule_id=rule.id,
                    code=rule.code,
                    files_inspected=store.inspected_file_count(),
                    diagnostics_emitted=len(emitted),
                )
            )
            for d in emitted:
                raw_diags.append(
                    Diagnostic(
                        code=d.code or rule.code,
                        path=d.path,
                        message=d.message,
                        line=d.line,
                        column=d.column,
                        severity=d.severity,
                        rule_id=d.rule_id or rule.id,
                        rationale=d.rationale or rule.rationale,
                        fix_hint=d.fix_hint or rule.fix_hint,
                    )
                )

        is_filtered = code_filter is not None or id_filter is not None
        all_counts = Counter(rule.code for rule in self._rules.values())
        active_counts = Counter(rule.code for rule in active_rules)
        fully_covered_codes = frozenset(
            code for code, count in active_counts.items() if count == all_counts[code]
        )
        all_rules_ran = len(active_rules) == len(self._rules)

        active_diags: list[Diagnostic] = []
        suppressed_diags: list[Diagnostic] = []
        used_suppressions: set[int] = set()

        for diag in raw_diags:
            matched_idx: int | None = None
            for idx, sup in enumerate(suppressions):
                if sup.matches(diag):
                    matched_idx = idx
                    break
            if matched_idx is not None:
                used_suppressions.add(matched_idx)
                suppressed_diags.append(diag)
            else:
                active_diags.append(diag)

        unused = tuple(
            sup
            for idx, sup in enumerate(suppressions)
            if idx not in used_suppressions
            and (not is_filtered or all_rules_ran or sup.code in fully_covered_codes)
        )
        if strict_suppressions:
            for sup in unused:
                active_diags.append(
                    Diagnostic(
                        code=UNUSED_SUPPRESSION_CODE,
                        path=sup.path_glob,
                        message=(
                            f"unused suppression for {sup.code!r} "
                            f"(reason: {sup.reason!r}); remove stale suppression"
                        ),
                        rule_id="plumb.unused_suppression",
                    )
                )

        frozen_diags: tuple[Diagnostic, ...] = ()
        resolved_entries: tuple[BaselineEntry, ...] = ()
        if baseline is not None:
            from plumb.core.baseline import apply_baseline

            new_diags, frozen_diags, resolved_entries = apply_baseline(
                active_diags,
                baseline,
                active_codes=fully_covered_codes if (is_filtered and not all_rules_ran) else None,
            )
            active_diags = list(new_diags)

        if audit_rules:
            for stat in rule_stats:
                if stat.files_inspected == 0 and stat.diagnostics_emitted == 0:
                    active_diags.append(
                        Diagnostic(
                            code=DEAD_RULE_CODE,
                            path="",
                            message=(
                                f"rule {stat.rule_id!r} ({stat.code}) inspected 0 files and "
                                "emitted 0 diagnostics; check scope/globs for Reflexion Absence"
                            ),
                            severity="warning",
                            rule_id="plumb.dead_rule_audit",
                        )
                    )

        def sort_key(d: Diagnostic) -> tuple[str, int, int, str, str]:
            return (d.path, d.line or 0, d.column or 0, d.code, d.message)

        active_diags.sort(key=sort_key)
        suppressed_diags.sort(key=sort_key)
        frozen_sorted = tuple(sorted(frozen_diags, key=sort_key))

        return RunResult(
            repo_root=inv.root,
            diagnostics=tuple(active_diags),
            suppressed=tuple(suppressed_diags),
            unused_suppressions=unused,
            rules_executed=tuple(r.id for r in active_rules),
            files_scanned=len(inv.files),
            rule_stats=tuple(rule_stats),
            frozen=frozen_sorted,
            resolved_baseline=resolved_entries,
        )


def extractor(
    id: str,
    *,
    version: str = "1",
    suffixes: tuple[str, ...] = (),
) -> Callable[[Callable[[FileEntry, Inventory], T]], Extractor[T]]:
    """Decorator turning a pure per-file function into an Extractor descriptor."""

    def wrap(fn: Callable[[FileEntry, Inventory], T]) -> Extractor[T]:
        return Extractor(id=id, version=version, fn=fn, suffixes=suffixes)

    return wrap


def derived(
    id: str,
    *,
    requires: tuple[str, ...] = (),
    version: str = "1",
) -> Callable[[Callable[[FactStore], T]], Derived[T]]:
    """Decorator turning a pure FactStore reducer into a Derived descriptor."""

    def wrap(fn: Callable[[FactStore], T]) -> Derived[T]:
        return Derived(id=id, version=version, requires=requires, fn=fn)

    return wrap


def repo_rule(
    id: str,
    *,
    code: str,
    description: str = "",
    requires: tuple[str, ...] = (),
    rationale: str = "",
    fix_hint: str = "",
) -> Callable[[Callable[[FactStore], Sequence[Diagnostic]]], Rule]:
    """Decorator turning a pure FactStore check function into a repo-scoped Rule."""

    def wrap(fn: Callable[[FactStore], Sequence[Diagnostic]]) -> Rule:
        return Rule(
            id=id,
            code=code,
            description=description or (fn.__doc__ or "").strip(),
            requires=requires,
            fn=fn,
            scope="repo",
            rationale=rationale,
            fix_hint=fix_hint,
        )

    return wrap


def file_rule(
    id: str,
    *,
    code: str,
    extractor_id: str,
    description: str = "",
    suffixes: tuple[str, ...] = (),
    include_globs: tuple[str, ...] = (),
    exclude_globs: tuple[str, ...] = (),
    under: str | None = None,
    rationale: str = "",
    fix_hint: str = "",
) -> Callable[[Callable[[FileEntry, Any, FactStore], Sequence[Diagnostic]]], Rule]:
    """Decorator turning a pure per-file fact check into a file-scoped Rule."""

    def wrap(fn: Callable[[FileEntry, Any, FactStore], Sequence[Diagnostic]]) -> Rule:
        def runner(store: FactStore) -> list[Diagnostic]:
            out: list[Diagnostic] = []
            for entry, fact_val in store.facts(
                extractor_id,
                suffixes=suffixes,
                include_globs=include_globs,
                exclude_globs=exclude_globs,
                under=under,
            ):
                out.extend(fn(entry, fact_val, store))
            return out

        return Rule(
            id=id,
            code=code,
            description=description or (fn.__doc__ or "").strip(),
            requires=(extractor_id,),
            fn=runner,
            scope="file",
            rationale=rationale,
            fix_hint=fix_hint,
        )

    return wrap


def run_rules(
    repo_root: Path,
    rules: Sequence[Rule],
    *,
    extractors: Sequence[Extractor[Any]] = (),
    derived_predicates: Sequence[Derived[Any]] = (),
    suppressions: Sequence[Suppression] = (),
    strict_suppressions: bool = False,
    baseline: ViolationBaseline | None = None,
    audit_rules: bool = False,
    only_codes: Iterable[str] | None = None,
    only_ids: Iterable[str] | None = None,
    exclude_dirs: Iterable[str] | None = None,
    extra_exclude_dirs: Iterable[str] = (),
) -> RunResult:
    """One-shot helper to run a list of rules against repo_root."""
    engine = PlumbEngine()
    for ext in extractors:
        engine.register_extractor(ext)
    for pred in derived_predicates:
        engine.register_derived(pred)
    for rule in rules:
        engine.register_rule(rule)
    return engine.run(
        repo_root,
        suppressions=suppressions,
        strict_suppressions=strict_suppressions,
        baseline=baseline,
        audit_rules=audit_rules,
        only_codes=only_codes,
        only_ids=only_ids,
        exclude_dirs=exclude_dirs,
        extra_exclude_dirs=extra_exclude_dirs,
    )
