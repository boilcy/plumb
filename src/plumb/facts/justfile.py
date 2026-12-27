"""Justfile recipe, alias, and body fact extractor (zero third-party dependencies)."""

from __future__ import annotations

from dataclasses import dataclass
import re

from plumb.core.model import Extractor, FileEntry, Inventory

_RECIPE_RE = re.compile(r"^@?([a-zA-Z0-9][a-zA-Z0-9_-]*)(?:\s+[^:=][^:]*)?:(?!\s*=)")
_ALIAS_RE = re.compile(r"^alias\s+([a-zA-Z0-9][a-zA-Z0-9_-]*)\s*:=\s*([a-zA-Z0-9][a-zA-Z0-9_-]*)")


@dataclass(frozen=True, slots=True)
class JustRecipe:
    """Single parsed recipe declaration with its aliases and indented body lines."""

    name: str
    line: int
    aliases: tuple[str, ...]
    body_lines: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class JustfileFact:
    """Parsed recipes and complete name set (recipes + aliases) for one justfile."""

    rel_path: str
    recipes: tuple[JustRecipe, ...]
    all_names: frozenset[str]


def extract_justfile(entry: FileEntry, _inventory: Inventory) -> JustfileFact:
    """Parse recipe headers (`recipe:`, `@recipe:`), attributes, aliases, and body lines."""
    raw_lines = entry.read_text(encoding="utf-8", errors="replace").splitlines()
    raw_recipes: list[tuple[str, int, list[str]]] = []
    alias_by_target: dict[str, list[str]] = {}
    all_aliases: set[str] = set()
    current: tuple[str, int, list[str]] | None = None

    def flush() -> None:
        nonlocal current
        if current is None:
            return
        name, lineno, body = current
        while body and not body[-1].strip():
            body.pop()
        raw_recipes.append((name, lineno, body))
        current = None

    for lineno, line in enumerate(raw_lines, 1):
        if current is not None:
            if not line.strip():
                current[2].append(line)
                continue
            if line[0].isspace():
                current[2].append(line)
                continue
            flush()

        if not line or line[0].isspace() or line.startswith(("#", "[")):
            continue
        if m := _ALIAS_RE.match(line):
            alias_name, target_name = m.group(1), m.group(2)
            all_aliases.add(alias_name)
            alias_by_target.setdefault(target_name, []).append(alias_name)
        elif m := _RECIPE_RE.match(line):
            current = (m.group(1), lineno, [])

    flush()

    recipes = tuple(
        JustRecipe(
            name=name,
            line=lineno,
            aliases=tuple(sorted(set(alias_by_target.get(name, ())))),
            body_lines=tuple(body),
        )
        for name, lineno, body in raw_recipes
    )
    all_names = frozenset({r.name for r in recipes} | all_aliases)
    return JustfileFact(rel_path=entry.rel_path, recipes=recipes, all_names=all_names)


JUSTFILE: Extractor[JustfileFact] = Extractor(
    id="justfile.doc",
    fn=extract_justfile,
)
