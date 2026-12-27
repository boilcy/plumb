"""Markdown document fact extractor (zero third-party dependencies)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import re

from plumb.core.model import Extractor, FileEntry, Inventory

_FENCE_RE = re.compile(r"^(`{3,}|~{3,})")
_INLINE_CODE_RE = re.compile(r"(`+)((?:(?!\1).)*?)\1")
_LINK_RE = re.compile(
    r"""!?\[[^\]]*\]\(\s*(?:<([^>\n]+)>|([^)\s]+))(?:\s+(?:"[^"]*"|'[^']*'))?\s*\)"""
)


@dataclass(frozen=True, slots=True)
class MarkdownLink:
    """Single Markdown link extracted outside fenced code blocks."""

    line: int
    raw_target: str


@dataclass(frozen=True, slots=True)
class MarkdownFence:
    """Single CommonMark fenced code block (backticks or tildes)."""

    start_line: int
    end_line: int
    language: str
    lines: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MarkdownCodeSpan:
    """Single inline backtick code span outside fenced code blocks."""

    line: int
    text: str


@dataclass(frozen=True, slots=True)
class MarkdownFact:
    """Extracted links, fences, inline code spans, and raw lines for one Markdown file."""

    rel_path: str
    links: tuple[MarkdownLink, ...]
    fences: tuple[MarkdownFence, ...]
    code_spans: tuple[MarkdownCodeSpan, ...]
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
            ch, length = marker[0], len(marker)
            rest = stripped[m.end() :]
            if fence_char is None:
                if ch != "`" or "`" not in rest:
                    fence_char, fence_len = ch, length
                    yield line_no, line, True, True
                    continue
            elif ch == fence_char and length >= fence_len and not rest.strip():
                fence_char, fence_len = None, 0
                yield line_no, line, True, True
                continue
        yield line_no, line, fence_char is not None, False


def _trim_code_span(inner: str) -> str:
    if len(inner) >= 2 and inner.startswith(" ") and inner.endswith(" ") and inner.strip():
        return inner[1:-1]
    return inner


def extract_markdown(entry: FileEntry, _inventory: Inventory) -> MarkdownFact:
    """Extract links, fenced code blocks, inline code spans, and lines from a `.md` file."""
    raw_lines = tuple(entry.read_text(encoding="utf-8", errors="replace").splitlines())
    links: list[MarkdownLink] = []
    fences: list[MarkdownFence] = []
    code_spans: list[MarkdownCodeSpan] = []

    open_start: int | None = None
    open_lang = ""
    open_lines: list[str] = []

    for line_no, line, in_fence, is_delim in iter_markdown_lines(raw_lines):
        if is_delim:
            if open_start is None:
                stripped = line.lstrip()
                m = _FENCE_RE.match(stripped)
                info = stripped[m.end() :].strip() if m else ""
                open_start = line_no
                open_lang = info.split()[0] if info else ""
                open_lines = []
            else:
                fences.append(MarkdownFence(open_start, line_no, open_lang, tuple(open_lines)))
                open_start = None
            continue
        if in_fence:
            open_lines.append(line)
            continue

        for m in _INLINE_CODE_RE.finditer(line):
            code_spans.append(MarkdownCodeSpan(line=line_no, text=_trim_code_span(m.group(2))))
        prose = _INLINE_CODE_RE.sub("", line)
        for m in _LINK_RE.finditer(prose):
            raw_target = (m.group(1) or m.group(2) or "").strip()
            if raw_target:
                links.append(MarkdownLink(line=line_no, raw_target=raw_target))

    if open_start is not None:
        fences.append(MarkdownFence(open_start, len(raw_lines), open_lang, tuple(open_lines)))

    return MarkdownFact(
        rel_path=entry.rel_path,
        links=tuple(links),
        fences=tuple(fences),
        code_spans=tuple(code_spans),
        lines=raw_lines,
    )


MARKDOWN: Extractor[MarkdownFact] = Extractor(
    id="markdown.doc",
    fn=extract_markdown,
    suffixes=(".md",),
)
