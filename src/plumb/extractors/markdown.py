"""Markdown document fact extractor (zero third-party dependencies)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import re

from plumb.core.types import Extractor, FileEntry, Inventory

_FENCE_RE = re.compile(r"^(`{3,}|~{3,})")
_INLINE_CODE_RE = re.compile(r"(`+)(?:(?!\1).)*?\1")
_LINK_RE = re.compile(r'(!?)\[[^\]]*\]\(([^)\s]+)(?:\s+"[^"]*")?\)')
_JUST_INLINE_RE = re.compile(r"`just\s+([a-zA-Z0-9_-]+)(?:\s|`|$)")
_JUST_FENCE_RE = re.compile(r"(?:^|[;&|])\s*just\s+([a-zA-Z0-9_-]+)\b")


@dataclass(frozen=True, slots=True)
class MarkdownLink:
    """Single Markdown link or image link extracted outside fenced code blocks."""

    line: int
    raw_target: str
    is_image: bool


@dataclass(frozen=True, slots=True)
class MarkdownJustCommand:
    """Single ``just <recipe>`` invocation referenced in a Markdown document."""

    line: int
    recipe: str
    in_fence: bool


@dataclass(frozen=True, slots=True)
class MarkdownFact:
    """Extracted links, just commands, and raw lines for one Markdown file."""

    rel_path: str
    links: tuple[MarkdownLink, ...]
    just_commands: tuple[MarkdownJustCommand, ...]
    lines: tuple[str, ...]


def iter_markdown_lines(lines: Sequence[str]) -> Iterator[tuple[int, str, bool, bool]]:
    """Yield ``(line_no, line, in_fence, is_fence_delimiter)`` with 1-based line numbers."""
    fence_char: str | None = None
    fence_len = 0
    for line_no, line in enumerate(lines, 1):
        stripped = line.lstrip()
        m = _FENCE_RE.match(stripped)
        if m is not None:
            marker = m.group(1)
            ch = marker[0]
            length = len(marker)
            rest = stripped[m.end() :]
            if fence_char is None:
                if ch != "`" or "`" not in rest:
                    fence_char = ch
                    fence_len = length
                    yield line_no, line, True, True
                    continue
            elif ch == fence_char and length >= fence_len and not rest.strip():
                fence_char = None
                fence_len = 0
                yield line_no, line, True, True
                continue
        yield line_no, line, fence_char is not None, False


def extract_markdown(entry: FileEntry, _inventory: Inventory) -> MarkdownFact:
    """Extract Markdown links, just commands, and lines from a single ``.md`` file."""
    raw_lines = tuple(entry.read_text(encoding="utf-8", errors="replace").splitlines())
    links: list[MarkdownLink] = []
    just_commands: list[MarkdownJustCommand] = []

    for line_no, line, in_fence, is_delimiter in iter_markdown_lines(raw_lines):
        if is_delimiter:
            continue
        if in_fence:
            for m in _JUST_FENCE_RE.finditer(line):
                recipe = m.group(1)
                if not recipe.startswith("-"):
                    just_commands.append(
                        MarkdownJustCommand(line=line_no, recipe=recipe, in_fence=True)
                    )
            continue

        prose_line = _INLINE_CODE_RE.sub("", line)
        for m in _LINK_RE.finditer(prose_line):
            links.append(
                MarkdownLink(
                    line=line_no,
                    raw_target=m.group(2).strip(),
                    is_image=bool(m.group(1)),
                )
            )
        for m in _JUST_INLINE_RE.finditer(line):
            recipe = m.group(1)
            if not recipe.startswith("-"):
                just_commands.append(
                    MarkdownJustCommand(line=line_no, recipe=recipe, in_fence=False)
                )

    return MarkdownFact(
        rel_path=entry.rel_path,
        links=tuple(links),
        just_commands=tuple(just_commands),
        lines=raw_lines,
    )


MARKDOWN_EXTRACTOR: Extractor[MarkdownFact] = Extractor(
    id="markdown.doc",
    version="1",
    fn=extract_markdown,
    suffixes=(".md",),
)
