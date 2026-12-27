"""Justfile recipe fact extractor (zero third-party dependencies)."""

from __future__ import annotations

from dataclasses import dataclass
import re

from plumb.core.types import Extractor, FileEntry, Inventory

_RECIPE_RE = re.compile(r"^@?([a-zA-Z0-9][a-zA-Z0-9_-]*)(?:\s+[^:=][^:]*)?:(?!\s*=)")
_ALIAS_RE = re.compile(r"^alias\s+([a-zA-Z0-9][a-zA-Z0-9_-]*)\s*:=")


@dataclass(frozen=True, slots=True)
class JustfileFact:
    """Top-level recipe names declared in a single justfile."""

    rel_path: str
    recipes: frozenset[str]


def extract_justfile(entry: FileEntry, _inventory: Inventory) -> JustfileFact:
    """Parse top-level recipe names and aliases from a justfile."""
    recipes: set[str] = set()
    for line in entry.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line[0].isspace() or line.startswith(("#", "[")):
            continue
        if m := _ALIAS_RE.match(line):
            recipes.add(m.group(1))
        elif m := _RECIPE_RE.match(line):
            recipes.add(m.group(1))
    return JustfileFact(rel_path=entry.rel_path, recipes=frozenset(recipes))


JUSTFILE_EXTRACTOR: Extractor[JustfileFact] = Extractor(
    id="justfile.recipes",
    version="1",
    fn=extract_justfile,
)
