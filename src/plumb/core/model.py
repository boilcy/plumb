"""Immutable L1 domain types, governance codes, descriptors, and FactReader protocol."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
from itertools import takewhile
from pathlib import Path
from types import MappingProxyType
from typing import Any, Generic, Literal, Protocol, TypeVar, overload

from plumb.core.glob import (
    PlumbConfigError,
    has_glob_meta,
    is_under_path,
    match_posix_glob,
    normalize_rel_path,
)

Severity = Literal["error", "warning", "note"]
RuleScope = Literal["file", "repo"]
EmptyBehavior = Literal["error", "warn", "allow"]
SEVERITY_RANK: Mapping[Severity, int] = MappingProxyType({"note": 0, "warning": 1, "error": 2})

UNUSED_SUPPRESSION_CODE = "PLUMB900"
DEAD_RULE_CODE = "PLUMB901"
STALE_CONFIG_CODE = "PLUMB902"
GOVERNANCE_CODES: frozenset[str] = frozenset(
    {UNUSED_SUPPRESSION_CODE, DEAD_RULE_CODE, STALE_CONFIG_CODE}
)

T = TypeVar("T")
P = TypeVar("P", bound=Hashable)


@dataclass(frozen=True, slots=True)
class FileScope:
    under: str | None = None
    include_globs: tuple[str, ...] = ()
    exclude_globs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Diagnostic:
    code: str
    path: str
    message: str
    line: int | None = None
    column: int | None = None
    severity: Severity = "error"
    subject: str = ""
    rule_id: str = ""
    rationale: str = ""
    fix_hint: str = ""

    def format_text(self) -> str:
        loc = self.path or "<repo>"
        if self.line is not None:
            loc += f":{self.line}" + (f":{self.column}" if self.column is not None else "")
        return f"{loc}: {self.code} {self.message}"


@dataclass(frozen=True, slots=True)
class FileEntry:
    rel_path: str
    abs_path: Path
    suffix: str
    size: int

    def read_bytes(self) -> bytes:
        return self.abs_path.read_bytes()

    def read_text(self, encoding: str = "utf-8", errors: str = "strict") -> str:
        return self.abs_path.read_text(encoding=encoding, errors=errors)

    def sha256(self) -> str:
        return hashlib.sha256(self.read_bytes()).hexdigest()


_S = FileScope | None
_X = tuple[str, ...]
_FP = tuple[FileEntry, T]


def _intersects_cones(pattern: str, cones: tuple[str, ...]) -> bool:
    segs = normalize_rel_path(pattern).split("/")
    pfx = "/".join(takewhile(lambda s: s and not has_glob_meta(s), segs))
    if not pfx:
        return True
    return any(is_under_path(pfx, cone) or is_under_path(cone, pfx) for cone in cones)


@dataclass(frozen=True, slots=True)
class Inventory:
    root: Path
    files: tuple[FileEntry, ...]
    by_path: Mapping[str, FileEntry]
    dirs: frozenset[str] = frozenset()
    sparse_roots: tuple[str, ...] = ()
    partial: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.by_path, MappingProxyType):
            object.__setattr__(self, "by_path", MappingProxyType(dict(self.by_path)))

    def get(self, rel_path: str) -> FileEntry | None:
        return self.by_path.get(normalize_rel_path(rel_path))

    def has_dir(self, rel_dir: str) -> bool:
        norm = normalize_rel_path(rel_dir)
        return self.root.is_dir() if not norm else norm in self.dirs

    def is_checked_out(self, rel_path: str) -> bool:
        norm = normalize_rel_path(rel_path)
        return not self.sparse_roots or any(is_under_path(norm, cone) for cone in self.sparse_roots)

    def scope_intersects_sparse(self, scope: FileScope | None) -> bool:
        if not self.sparse_roots or scope is None:
            return True
        if scope.under and not _intersects_cones(scope.under, self.sparse_roots):
            return False
        if scope.include_globs:
            return any(_intersects_cones(p, self.sparse_roots) for p in scope.include_globs)
        return True

    def iter_files(
        self, scope: _S = None, *, suffixes: _X = (), exclude_hits: set[str] | None = None
    ) -> list[FileEntry]:
        under = normalize_rel_path(scope.under) if scope and scope.under else ""
        inc, exc = (scope.include_globs, scope.exclude_globs) if scope else ((), ())
        sfx, out = tuple(s.lower() for s in suffixes), []
        for entry in self.files:
            rel_path = entry.rel_path
            if under and not is_under_path(rel_path, under):
                continue
            if sfx and not rel_path.lower().endswith(sfx):
                continue
            if inc and not any(match_posix_glob(rel_path, p) for p in inc):
                continue
            if exc and (hits := [p for p in exc if match_posix_glob(rel_path, p)]):
                if exclude_hits is not None:
                    exclude_hits.update(hits)
                continue
            out.append(entry)
        return out


@dataclass(frozen=True, slots=True)
class Suppression:
    code: str
    path_glob: str
    reason: str

    def matches(self, diag: Diagnostic) -> bool:
        if self.code != "*" and self.code != diag.code:
            return False
        return self.path_glob in ("*", "**") or match_posix_glob(diag.path, self.path_glob)


@dataclass(frozen=True, slots=True)
class BaselineEntry:
    code: str
    path: str
    subject: str
    fingerprint: str
    message: str


@dataclass(frozen=True, slots=True)
class ViolationBaseline:
    schema_version: int = 2
    entries: tuple[BaselineEntry, ...] = ()


class FactReader(Protocol):
    @property
    def inventory(self) -> Inventory: ...
    def record_inspected(self, rel_path: str) -> None: ...
    def iter_files(self, scope: _S = None, *, suffixes: _X = ()) -> list[FileEntry]: ...
    @overload
    def fact(self, ext: Extractor[T], rel_path: str) -> T: ...
    @overload
    def fact(self, ext: str, rel_path: str) -> Any: ...
    @overload
    def facts(self, ext: Extractor[T], scope: _S = None, *, suffixes: _X = ()) -> list[_FP[T]]: ...
    @overload
    def facts(self, ext: str, scope: _S = None, *, suffixes: _X = ()) -> list[_FP[Any]]: ...
    @overload
    def query(self, q: Query[P, T], params: P) -> T: ...
    @overload
    def query(self, q: str, params: Hashable) -> Any: ...


@dataclass(frozen=True, slots=True)
class Extractor(Generic[T]):
    id: str
    fn: Callable[[FileEntry, Inventory], T]
    suffixes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Query(Generic[P, T]):
    id: str
    fn: Callable[[FactReader, P], T]
    requires: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Rule:
    id: str
    code: str
    description: str
    requires: tuple[str, ...]
    fn: Callable[[FactReader], Sequence[Diagnostic]]
    scope: RuleScope = "repo"
    file_scope: FileScope | None = None
    severity: Severity = "error"
    allow_empty: bool = False
    negative_existence: bool = False
    rationale: str = ""
    fix_hint: str = ""


@dataclass(frozen=True, slots=True)
class RuleStats:
    rule_id: str
    code: str
    files_inspected: int
    diagnostics_emitted: int
    stale_excludes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RunResult:
    repo_root: Path
    diagnostics: tuple[Diagnostic, ...]
    suppressed: tuple[Diagnostic, ...]
    unused_suppressions: tuple[Suppression, ...]
    rules_executed: tuple[str, ...]
    skipped_rules: tuple[str, ...]
    files_scanned: int
    rule_stats: tuple[RuleStats, ...] = ()
    frozen: tuple[Diagnostic, ...] = ()
    resolved_baseline: tuple[BaselineEntry, ...] = ()

    def failed(self, fail_on: Severity = "error") -> bool:
        if fail_on not in SEVERITY_RANK:
            raise PlumbConfigError(f"Invalid fail_on severity: {fail_on!r}")
        return any(SEVERITY_RANK[d.severity] >= SEVERITY_RANK[fail_on] for d in self.diagnostics)

    @property
    def ok(self) -> bool:
        return not self.failed("error")
