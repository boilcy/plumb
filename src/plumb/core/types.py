"""Core immutable data types and descriptors for plumb."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
import re
from typing import TYPE_CHECKING, Generic, Literal, TypeVar

if TYPE_CHECKING:
    from plumb.core.baseline import BaselineEntry
    from plumb.core.engine import FactStore

Severity = Literal["error", "warning", "note"]
RuleScope = Literal["file", "repo"]

T = TypeVar("T")


class PlumbConfigError(ValueError):
    """Raised when engine registrations, configs, baselines, or dependencies are invalid."""


DEFAULT_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".agents",
        ".claude",
        ".env",
        ".envs",
        ".git",
        ".hypothesis",
        ".mypy_cache",
        ".pixi",
        ".pytest_cache",
        ".robot",
        ".ruff_cache",
        ".venv",
        ".venvs",
        ".verify",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "venv",
    }
)


@lru_cache(maxsize=512)
def _compile_posix_glob(pattern: str) -> re.Pattern[str]:
    """Compile a POSIX path glob into a regex where '*' does not cross '/'."""
    out: list[str] = ["^"]
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                if i + 2 < n and pattern[i + 2] == "/":
                    out.append("(?:.+/)?")
                    i += 3
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        elif ch == "[":
            j = i + 1
            if j < n and pattern[j] in ("!", "^"):
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape(ch))
                i += 1
            else:
                inner = pattern[i + 1 : j]
                negated = inner.startswith(("!", "^"))
                body = inner[1:] if negated else inner
                body = body.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")
                if negated:
                    if body.startswith("-"):
                        body = "\\" + body
                    out.append(f"[^/{body}]")
                else:
                    out.append(f"[{body}]")
                i = j + 1
        else:
            if ch == "/" and pattern[i : i + 3] == "/**" and i + 3 == n:
                out.append("/.+")
                i += 3
            else:
                out.append(re.escape(ch))
                i += 1
    out.append("$")
    try:
        return re.compile("".join(out))
    except re.error as exc:
        raise PlumbConfigError(f"Invalid glob pattern {pattern!r}: {exc}") from exc


def match_posix_glob(rel_path: str, pattern: str) -> bool:
    """Match a POSIX relative path against a glob pattern where '*' does not cross '/'."""
    norm_path = rel_path.strip("/")
    norm_pat = pattern.strip("/")
    if not norm_pat:
        return False
    return _compile_posix_glob(norm_pat).match(norm_path) is not None


@dataclass(frozen=True, slots=True)
class Diagnostic:
    """Single architecture conformance finding, mappable to SARIF 2.1.0."""

    code: str
    path: str
    message: str
    line: int | None = None
    column: int | None = None
    severity: Severity = "error"
    rule_id: str = ""
    rationale: str = ""
    fix_hint: str = ""

    def format_text(self) -> str:
        loc = self.path or "<repo>"
        if self.line is not None:
            loc = f"{loc}:{self.line}"
            if self.column is not None:
                loc = f"{loc}:{self.column}"
        return f"{loc}: {self.code} {self.message}"


@dataclass(frozen=True, slots=True)
class FileEntry:
    """Immutable metadata handle for one scanned file in a repository."""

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


@dataclass(frozen=True, slots=True)
class Inventory:
    """Deterministic file snapshot of a repository tree."""

    root: Path
    files: tuple[FileEntry, ...]
    by_path: Mapping[str, FileEntry]
    dirs: frozenset[str] = frozenset()
    sparse_roots: tuple[str, ...] = ()

    def get(self, rel_path: str) -> FileEntry | None:
        norm = rel_path.strip("/")
        return self.by_path.get(norm)

    def has_dir(self, rel_dir: str) -> bool:
        norm = rel_dir.strip("/")
        if not norm:
            return self.root.is_dir()
        return norm in self.dirs

    def is_checked_out(self, rel_path: str) -> bool:
        if not self.sparse_roots:
            return True
        norm = rel_path.strip("/")
        for cone in self.sparse_roots:
            c = cone.strip("/")
            if not c or norm == c or norm.startswith(f"{c}/"):
                return True
        return False

    def iter_files(
        self,
        *,
        suffixes: tuple[str, ...] = (),
        include_globs: tuple[str, ...] = (),
        exclude_globs: tuple[str, ...] = (),
        under: str | None = None,
    ) -> list[FileEntry]:
        prefix = f"{under.strip('/')}/" if under and under.strip("/") else ""
        lower_suffixes = tuple(s.lower() for s in suffixes)
        out: list[FileEntry] = []
        for entry in self.files:
            if prefix and not entry.rel_path.startswith(prefix):
                continue
            if lower_suffixes and not any(
                entry.rel_path.lower().endswith(sfx) for sfx in lower_suffixes
            ):
                continue
            if include_globs and not any(
                match_posix_glob(entry.rel_path, pat) for pat in include_globs
            ):
                continue
            if exclude_globs and any(
                match_posix_glob(entry.rel_path, pat) for pat in exclude_globs
            ):
                continue
            out.append(entry)
        return out


@dataclass(frozen=True, slots=True)
class Suppression:
    """Declarative suppression entry with required justification."""

    code: str
    path_glob: str
    reason: str

    def matches(self, diag: Diagnostic) -> bool:
        if self.code != "*" and self.code != diag.code:
            return False
        if self.path_glob in ("*", "**"):
            return True
        return match_posix_glob(diag.path, self.path_glob)


@dataclass(frozen=True, slots=True)
class Extractor(Generic[T]):
    """Per-file pure fact extractor descriptor."""

    id: str
    version: str
    fn: Callable[[FileEntry, Inventory], T]
    suffixes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Derived(Generic[T]):
    """Repository-wide derived predicate / concept descriptor."""

    id: str
    version: str
    requires: tuple[str, ...]
    fn: Callable[[FactStore], T]


@dataclass(frozen=True, slots=True)
class Rule:
    """Architecture conformance rule descriptor."""

    id: str
    code: str
    description: str
    requires: tuple[str, ...]
    fn: Callable[[FactStore], Sequence[Diagnostic]]
    scope: RuleScope = "repo"
    rationale: str = ""
    fix_hint: str = ""


@dataclass(frozen=True, slots=True)
class RuleStats:
    """Execution coverage counters for one rule during a run."""

    rule_id: str
    code: str
    files_inspected: int
    diagnostics_emitted: int


@dataclass(frozen=True, slots=True)
class RunResult:
    """Immutable outcome of a PlumbEngine run."""

    repo_root: Path
    diagnostics: tuple[Diagnostic, ...]
    suppressed: tuple[Diagnostic, ...]
    unused_suppressions: tuple[Suppression, ...]
    rules_executed: tuple[str, ...]
    files_scanned: int
    rule_stats: tuple[RuleStats, ...] = ()
    frozen: tuple[Diagnostic, ...] = ()
    resolved_baseline: tuple[BaselineEntry, ...] = ()

    @property
    def ok(self) -> bool:
        return not any(d.severity == "error" for d in self.diagnostics)
