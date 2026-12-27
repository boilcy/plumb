"""C/C++ source and header fact extractor with optional tree-sitter and stdlib lexical fallback."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
import re
from typing import Any, Literal

from plumb.core.engine import extractor
from plumb.core.types import FileEntry, Inventory

CPP_SUFFIXES: tuple[str, ...] = (
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".inl",
    ".ipp",
    ".tpp",
)

_RAW_STRING_PREFIXES: tuple[str, ...] = ('u8R"', 'uR"', 'UR"', 'LR"', 'R"')
_BASE_SPECIFIER_KEYWORDS: frozenset[str] = frozenset({"public", "protected", "private", "virtual"})
_ATTR_MACRO_KEYWORDS: frozenset[str] = frozenset({"__attribute__", "__declspec", "alignas"})

_INCLUDE_RE = re.compile(r'^\s*(?:#|%:)\s*include\s*(<([^>\n]+)>|"([^"\n]+)")')
_CLASS_KW_RE = re.compile(r"\b(?:class|struct)\b")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_QUALIFIED_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\s*::\s*[A-Za-z_][A-Za-z0-9_]*)*")
_ALL_CAPS_MACRO_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_LEADING_BASE_KW_RE = re.compile(r"^(?:public|protected|private|virtual)\b\s*")
_LEADING_ATTR_RE = re.compile(r"^\[\[.*?\]\]\s*", re.DOTALL)


@dataclass(frozen=True, slots=True)
class CppInclude:
    """Single parsed C/C++ `#include` directive."""

    line: int
    header: str
    is_system: bool


@dataclass(frozen=True, slots=True)
class CppClass:
    """Parsed C/C++ class or struct definition with normalized base types."""

    line: int
    name: str
    bases: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CppModuleFact:
    """Immutable per-file facts extracted from a single C/C++ source or header."""

    rel_path: str
    includes: tuple[CppInclude, ...]
    classes: tuple[CppClass, ...]
    lines: tuple[str, ...]
    parser_backend: Literal["tree-sitter", "lexical"]


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _try_match_raw_string(source: str, idx: int) -> tuple[int, str] | None:
    """If ``source[idx:]`` starts a C++11 raw string literal, return ``(body_start, closing)``."""
    if idx > 0 and _is_ident_char(source[idx - 1]):
        return None
    for prefix in _RAW_STRING_PREFIXES:
        if not source.startswith(prefix, idx):
            continue
        delim_start = idx + len(prefix)
        limit = min(len(source), delim_start + 17)
        k = delim_start
        while k < limit:
            ch = source[k]
            if ch == "(":
                delim = source[delim_start:k]
                return k + 1, f'){delim}"'
            if ch.isspace() or ch in (")", "\\"):
                return None
            k += 1
        return None
    return None


def _match_keyword_spliced(text: str, pos: int, keyword: str) -> int | None:
    """Match ``keyword`` starting at ``pos`` while allowing ``\\\\\\n`` line continuations."""
    n = len(text)
    i = pos
    for expected in keyword:
        while i + 1 < n and text[i] == "\\" and text[i + 1] == "\n":
            i += 2
        if i >= n or text[i] != expected:
            return None
        i += 1
    probe = i
    while probe + 1 < n and text[probe] == "\\" and text[probe + 1] == "\n":
        probe += 2
    if probe < n and _is_ident_char(text[probe]):
        return None
    return i


def sanitize_cpp(source: str) -> str:
    """Strip C/C++ comments and mask non-include string/char literals while preserving newlines."""
    text = source.replace("\r\n", "\n").replace("\r", "\n")
    n = len(text)
    out: list[str] = []
    i = 0
    # line_state: 0=line start, 1=saw '#'/'%:', 2=saw '#include'/'%:include', 3=code
    line_state = 0

    while i < n:
        ch = text[i]

        if ch == "\n":
            out.append("\n")
            line_state = 0
            i += 1
            continue

        # Backslash line continuation outside comments/strings preserves preprocessor line_state.
        if ch == "\\" and i + 1 < n and text[i + 1] == "\n":
            out.append("\\\n")
            i += 2
            continue

        # Line comment: // ... (respecting trailing '\' line continuation)
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            out.append("  ")
            i += 2
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n and text[i + 1] == "\n":
                    out.append(" \n")
                    i += 2
                    continue
                if c == "\n":
                    out.append("\n")
                    line_state = 0
                    i += 1
                    break
                out.append(" ")
                i += 1
            continue

        # Block comment: /* ... */
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            out.append("  ")
            i += 2
            saw_newline = False
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                if text[i] == "\n":
                    out.append("\n")
                    saw_newline = True
                else:
                    out.append(" ")
                i += 1
            if saw_newline and line_state != 2:
                line_state = 0
            continue

        # Raw string literal: R"delim(...)delim"
        raw_match = _try_match_raw_string(text, i)
        if raw_match is not None:
            body_start, closing = raw_match
            end = text.find(closing, body_start)
            stop = n if end == -1 else end + len(closing)
            for k in range(i, stop):
                out.append("\n" if text[k] == "\n" else " ")
            i = stop
            line_state = 3
            continue

        # Standard double-quoted string literal
        if ch == '"':
            preserve = line_state == 2
            out.append('"')
            i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    nxt = text[i + 1]
                    if nxt == "\n":
                        out.append("\\\n" if preserve else " \n")
                    else:
                        out.append(text[i : i + 2] if preserve else "  ")
                    i += 2
                    continue
                if c == '"':
                    out.append('"')
                    i += 1
                    break
                if c == "\n":
                    out.append("\n")
                    line_state = 0
                    i += 1
                    break
                out.append(c if preserve else " ")
                i += 1
            if line_state != 0:
                line_state = 3
            continue

        # Character literal (avoid C++14 digit separators like 1'000)
        if ch == "'" and not (i > 0 and text[i - 1].isdigit()):
            out.append(" ")
            i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    nxt = text[i + 1]
                    out.append(" \n" if nxt == "\n" else "  ")
                    i += 2
                    continue
                if c == "'":
                    out.append(" ")
                    i += 1
                    break
                if c == "\n":
                    out.append("\n")
                    line_state = 0
                    i += 1
                    break
                out.append(" ")
                i += 1
            if line_state != 0:
                line_state = 3
            continue

        # Track preprocessor #include / %:include lines so "..." headers stay intact
        if line_state == 0:
            if ch in (" ", "\t", "\v", "\f"):
                out.append(ch)
                i += 1
                continue
            if ch == "#":
                out.append(ch)
                line_state = 1
                i += 1
                continue
            if ch == "%":
                colon_idx = i + 1
                while colon_idx + 1 < n and text[colon_idx] == "\\" and text[colon_idx + 1] == "\n":
                    colon_idx += 2
                if colon_idx < n and text[colon_idx] == ":":
                    out.append(text[i : colon_idx + 1])
                    line_state = 1
                    i = colon_idx + 1
                    continue
            out.append(ch)
            line_state = 3
            i += 1
            continue

        if line_state == 1:
            if ch in (" ", "\t", "\v", "\f"):
                out.append(ch)
                i += 1
                continue
            inc_end = _match_keyword_spliced(text, i, "include")
            if inc_end is not None:
                out.append(text[i:inc_end])
                line_state = 2
                i = inc_end
                continue
            out.append(ch)
            line_state = 3
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


_sanitize_cpp = sanitize_cpp


def _splice_line_continuations(sanitized: str) -> tuple[str, list[int]]:
    """Remove ``\\\\\\n`` continuations while tracking physical line break offsets."""
    out: list[str] = []
    line_breaks: list[int] = []
    i = 0
    n = len(sanitized)
    while i < n:
        ch = sanitized[i]
        if ch == "\\" and i + 1 < n and sanitized[i + 1] == "\n":
            line_breaks.append(len(out))
            i += 2
            continue
        if ch == "\n":
            line_breaks.append(len(out))
        out.append(ch)
        i += 1
    return "".join(out), line_breaks


def _split_top_level_commas(clause: str) -> list[str]:
    """Split a C++ base-class clause by commas outside ``<>``, ``()``, and ``[]``."""
    parts: list[str] = []
    start = 0
    angle_depth = 0
    paren_depth = 0
    bracket_depth = 0

    for idx, ch in enumerate(clause):
        if ch == "(":
            paren_depth += 1
        elif ch == ")":
            if paren_depth > 0:
                paren_depth -= 1
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            if bracket_depth > 0:
                bracket_depth -= 1
        elif ch == "<" and paren_depth == 0 and bracket_depth == 0:
            angle_depth += 1
        elif ch == ">" and paren_depth == 0 and bracket_depth == 0:
            if angle_depth > 0:
                angle_depth -= 1
        elif ch == "," and angle_depth == 0 and paren_depth == 0 and bracket_depth == 0:
            parts.append(clause[start:idx])
            start = idx + 1

    parts.append(clause[start:])
    return parts


def _normalize_cpp_type(raw: str) -> str:
    """Normalize whitespace in a C++ type name while preserving template arguments."""
    collapsed = re.sub(r"\s+", " ", raw).strip()
    collapsed = re.sub(r"\s*::\s*", "::", collapsed)
    if collapsed.endswith("..."):
        collapsed = collapsed[:-3].strip()
    return collapsed


def _parse_base_clause(clause: str) -> tuple[str, ...]:
    """Parse a C++ base-class clause (after ``:``) into normalized base type names."""
    sanitized, _ = _splice_line_continuations(sanitize_cpp(clause))
    bases: list[str] = []
    for raw_part in _split_top_level_commas(sanitized):
        part = raw_part.strip()
        while part:
            m_attr = _LEADING_ATTR_RE.match(part)
            if m_attr is not None:
                part = part[m_attr.end() :].lstrip()
                continue
            m_kw = _LEADING_BASE_KW_RE.match(part)
            if m_kw is not None:
                part = part[m_kw.end() :].lstrip()
                continue
            break
        norm = _normalize_cpp_type(part)
        if norm:
            bases.append(norm)
    return tuple(bases)


def _skip_ws(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    return pos


def _skip_balanced(text: str, pos: int, open_ch: str, close_ch: str) -> int | None:
    """Advance past a balanced delimiter pair starting at ``pos``."""
    n = len(text)
    if pos >= n or text[pos] != open_ch:
        return None
    depth = 0
    while pos < n:
        ch = text[pos]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return pos + 1
        pos += 1
    return None


def _skip_cpp_attributes(text: str, pos: int) -> int:
    """Skip C++11 ``[[...]]``, ``__attribute__((...))``, ``__declspec(...)``, ``alignas(...)``."""
    n = len(text)
    while True:
        pos = _skip_ws(text, pos)
        if pos >= n:
            return pos
        if text.startswith("[[", pos):
            end = _skip_balanced(text, pos, "[", "]")
            if end is None:
                return pos
            pos = end
            continue
        m = _IDENT_RE.match(text, pos)
        if m is not None and m.group(0) in _ATTR_MACRO_KEYWORDS:
            after_kw = _skip_ws(text, m.end())
            if after_kw < n and text[after_kw] == "(":
                end = _skip_balanced(text, after_kw, "(", ")")
                if end is not None:
                    pos = end
                    continue
        return pos


def _prev_word(text: str, pos: int) -> str:
    j = pos - 1
    while j >= 0 and text[j].isspace():
        j -= 1
    end = j + 1
    while j >= 0 and _is_ident_char(text[j]):
        j -= 1
    return text[j + 1 : end]


def _extract_classes_lexical(sanitized: str, newline_offsets: list[int]) -> list[CppClass]:
    """Extract C/C++ class and struct definitions from comment-stripped source."""
    n = len(sanitized)
    classes: list[CppClass] = []

    for kw_match in _CLASS_KW_RE.finditer(sanitized):
        if _prev_word(sanitized, kw_match.start()) in ("enum", "friend"):
            continue

        decl_line = bisect_right(newline_offsets, kw_match.start()) + 1
        pos = _skip_cpp_attributes(sanitized, kw_match.end())
        if pos >= n:
            continue

        name_match = _QUALIFIED_IDENT_RE.match(sanitized, pos)
        if name_match is None:
            continue
        name = _normalize_cpp_type(name_match.group(0))
        pos = name_match.end()

        # Skip visibility/export macros like `class MY_API Foo : public Bar {`
        if "::" not in name and _ALL_CAPS_MACRO_RE.match(name):
            probe = _skip_ws(sanitized, pos)
            if probe < n and sanitized[probe] == "(":
                after_macro_args = _skip_balanced(sanitized, probe, "(", ")")
                if after_macro_args is not None:
                    probe = after_macro_args
            probe = _skip_cpp_attributes(sanitized, probe)
            next_name = _QUALIFIED_IDENT_RE.match(sanitized, probe)
            if next_name is not None and next_name.group(0) != "final":
                name = _normalize_cpp_type(next_name.group(0))
                pos = next_name.end()

        # Optional partial specialization arguments: `struct Foo<T*> : ... {`
        pos = _skip_ws(sanitized, pos)
        if pos < n and sanitized[pos] == "<":
            spec_end = _skip_balanced(sanitized, pos, "<", ">")
            if spec_end is None:
                continue
            name = f"{name}{_normalize_cpp_type(sanitized[pos:spec_end])}"
            pos = spec_end

        # Optional trailing attributes and `final` specifier
        while True:
            pos = _skip_cpp_attributes(sanitized, pos)
            m_final = _IDENT_RE.match(sanitized, pos)
            if m_final is not None and m_final.group(0) == "final":
                pos = m_final.end()
                continue
            break

        if pos >= n:
            continue

        if sanitized[pos] == "{":
            classes.append(CppClass(line=decl_line, name=name, bases=()))
            continue

        if sanitized[pos] != ":" or sanitized.startswith("::", pos):
            continue

        # Parse base-class-clause up to the opening `{` at top level
        clause_start = pos + 1
        cursor = clause_start
        angle_depth = 0
        paren_depth = 0
        bracket_depth = 0
        brace_pos: int | None = None

        while cursor < n:
            ch = sanitized[cursor]
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                if paren_depth > 0:
                    paren_depth -= 1
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]":
                if bracket_depth > 0:
                    bracket_depth -= 1
            elif ch == "<" and paren_depth == 0 and bracket_depth == 0:
                angle_depth += 1
            elif ch == ">" and paren_depth == 0 and bracket_depth == 0:
                if angle_depth > 0:
                    angle_depth -= 1
            elif angle_depth == 0 and paren_depth == 0 and bracket_depth == 0:
                if ch == "{":
                    brace_pos = cursor
                    break
                if ch in (";", "}"):
                    break
            cursor += 1

        if brace_pos is None:
            continue

        bases = _parse_base_clause(sanitized[clause_start:brace_pos])
        classes.append(CppClass(line=decl_line, name=name, bases=bases))

    classes.sort(key=lambda cls: (cls.line, cls.name))
    return classes


def extract_cpp_lexical(source: str) -> tuple[tuple[CppInclude, ...], tuple[CppClass, ...]]:
    """Extract C/C++ includes and class definitions using a comment-aware zero-dep scanner."""
    sanitized = sanitize_cpp(source)
    spliced, line_breaks = _splice_line_continuations(sanitized)

    includes: list[CppInclude] = []
    offset = 0
    for logical_line in spliced.split("\n"):
        m = _INCLUDE_RE.match(logical_line)
        if m is not None:
            lineno = bisect_right(line_breaks, offset) + 1
            if m.group(2) is not None:
                includes.append(CppInclude(line=lineno, header=m.group(2).strip(), is_system=True))
            elif m.group(3) is not None:
                includes.append(CppInclude(line=lineno, header=m.group(3).strip(), is_system=False))
        offset += len(logical_line) + 1

    classes = _extract_classes_lexical(spliced, line_breaks)
    return tuple(includes), tuple(classes)


@lru_cache(maxsize=1)
def _load_tree_sitter_parser() -> Any | None:
    """Lazily load ``tree_sitter`` and ``tree_sitter_cpp`` when the optional extra is installed."""
    try:
        import tree_sitter  # type: ignore[import-not-found]
        import tree_sitter_cpp  # type: ignore[import-not-found]
    except ImportError:
        return None
    language = tree_sitter.Language(tree_sitter_cpp.language())
    return tree_sitter.Parser(language)


def _node_text(node: Any, source_bytes: bytes) -> str:
    raw = getattr(node, "text", None)
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw).decode("utf-8", errors="replace")
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def extract_cpp_with_tree_sitter(
    source: str,
) -> tuple[tuple[CppInclude, ...], tuple[CppClass, ...]] | None:
    """Parse C/C++ includes and class bases via tree-sitter when installed, else return None."""
    parser = _load_tree_sitter_parser()
    if parser is None:
        return None

    source_bytes = source.encode("utf-8")
    tree = parser.parse(source_bytes)
    includes: list[CppInclude] = []
    classes: list[CppClass] = []

    stack: list[Any] = [tree.root_node]
    while stack:
        node = stack.pop()
        node_type = node.type

        if node_type == "preproc_include":
            path_node = node.child_by_field_name("path")
            if path_node is not None:
                raw_path = _node_text(path_node, source_bytes).strip()
                line = int(node.start_point[0]) + 1
                if path_node.type == "system_lib_string" and len(raw_path) >= 2:
                    includes.append(
                        CppInclude(line=line, header=raw_path[1:-1].strip(), is_system=True)
                    )
                elif path_node.type == "string_literal" and len(raw_path) >= 2:
                    includes.append(
                        CppInclude(line=line, header=raw_path[1:-1].strip(), is_system=False)
                    )
            continue

        if node_type in ("class_specifier", "struct_specifier"):
            body_node = node.child_by_field_name("body")
            name_node = node.child_by_field_name("name")
            if body_node is not None and name_node is not None:
                name = _normalize_cpp_type(_node_text(name_node, source_bytes))
                bases: tuple[str, ...] = ()
                for child in node.children:
                    if child.type == "base_class_clause":
                        clause_text = _node_text(child, source_bytes).lstrip()
                        if clause_text.startswith(":"):
                            clause_text = clause_text[1:]
                        bases = _parse_base_clause(clause_text)
                        break
                if name:
                    classes.append(
                        CppClass(line=int(node.start_point[0]) + 1, name=name, bases=bases)
                    )

        children = getattr(node, "children", ())
        for child in reversed(children):
            stack.append(child)

    includes.sort(key=lambda inc: (inc.line, inc.header))
    classes.sort(key=lambda cls: (cls.line, cls.name))
    return tuple(includes), tuple(classes)


def _extract_cpp_module(entry: FileEntry, _inventory: Inventory) -> CppModuleFact:
    source = entry.read_text(encoding="utf-8", errors="replace")
    lines = tuple(source.splitlines())
    ts_result = extract_cpp_with_tree_sitter(source)
    if ts_result is not None:
        includes, classes = ts_result
        return CppModuleFact(
            rel_path=entry.rel_path,
            includes=includes,
            classes=classes,
            lines=lines,
            parser_backend="tree-sitter",
        )
    includes, classes = extract_cpp_lexical(source)
    return CppModuleFact(
        rel_path=entry.rel_path,
        includes=includes,
        classes=classes,
        lines=lines,
        parser_backend="lexical",
    )


CPP_MODULE_EXTRACTOR = extractor(
    "cpp.module",
    version="1",
    suffixes=CPP_SUFFIXES,
)(_extract_cpp_module)
