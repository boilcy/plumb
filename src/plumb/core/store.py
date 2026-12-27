"""Memoized FactStore with Query Read-Set and exclude-hit tracking."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import Any, TypeVar, overload

from plumb.core.glob import PlumbConfigError, normalize_rel_path
from plumb.core.model import Extractor, FileEntry, FileScope, Inventory, Query

T = TypeVar("T")
P = TypeVar("P", bound=Hashable)


class FactStore:
    """Memoized per-file fact and parameterized Query store with Read-Set & exclude tracking."""

    def __init__(
        self,
        inventory: Inventory,
        extractors: Mapping[str, Extractor[Any]],
        queries: Mapping[str, Query[Any, Any]],
    ) -> None:
        self._inventory = inventory
        self._extractors = dict(extractors)
        self._queries = dict(queries)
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

    def _resolve_extractor(self, ext: Extractor[Any] | str) -> Extractor[Any]:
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
        ext_obj, norm = self._resolve_extractor(ext), normalize_rel_path(rel_path)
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
        ext_obj = self._resolve_extractor(ext)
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
        reads: set[str] = set()
        hits: set[str] = set()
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
