"""C/C++ source and header fact extractor with optional tree-sitter and lexical fallback."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath
import posixpath
import re
from typing import Any, Literal

from plumb.core.glob import normalize_rel_path
from plumb.core.model import Extractor, FileEntry, Inventory

CPP_SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".ipp", ".inl", ".tpp")
_ATTRS = frozenset({"__attribute__", "__declspec", "alignas"})
_INC_RE = re.compile(r'^\s*(?:#|%:)\s*include\b\s*(?:<([^>\n]+)>|"([^"\n]+)"|(.+))')
_CLS_RE, _ID_RE, _WS_RE = (
    re.compile(r"\b(?:class|struct)\b"),
    re.compile(r"[A-Za-z_]\w*"),
    re.compile(r"\s*"),
)
_QUAL_RE = re.compile(r"[A-Za-z_]\w*(?:\s*::\s*[A-Za-z_]\w*)*")
_BASE_LEAD_RE = re.compile(r"^(?:\[\[.*?\]\]|(?:public|protected|private|virtual)\b)\s*", re.DOTALL)
_PREV_RE = re.compile(r"([A-Za-z_]\w*)\s*$")
_SPLICED_INC_RE = re.compile(
    r"i(?:\\\n)*n(?:\\\n)*c(?:\\\n)*l(?:\\\n)*u(?:\\\n)*d(?:\\\n)*e(?!(?:\\\n)*\w)"
)
_TOK_RE = re.compile(
    r"(?P<nl>\n)|(?P<cont>\\\n)|(?P<lcom>//(?:\\\n|[^\n])*)|(?P<bcom>/\*[\s\S]*?(?:\*/|$))"
    r'|(?P<raw>(?<!\w)(?:u8|u|U|L)?R"([^\s()\\]{0,16})\((?:[\s\S]*?\)\6"|[\s\S]*))'
    r'|(?P<dstr>"(?:\\[\s\S]|[^"\\\n])*"?)'
    r"|(?P<num>(?<!\w)(?:0[xX][0-9a-fA-F](?:'?[0-9a-fA-F])*(?:\.[0-9a-fA-F](?:'?[0-9a-fA-F])*)?|0[bB][01](?:'?[01])*|\d(?:'?\d)*))"
    r"|(?P<cstr>(?<!\w)(?:u8|[uUL])?'(?:\\[\s\S]|[^'\\\n])*')"
    r"|(?P<ws>[ \t\v\f]+)|(?P<hash>#|%(?:\\\n)*:)"
)


@dataclass(frozen=True, slots=True)
class CppInclude:
    line: int
    header: str
    is_system: bool
    is_macro: bool = False


@dataclass(frozen=True, slots=True)
class CppClass:
    line: int
    name: str
    bases: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CppModuleFact:
    rel_path: str
    includes: tuple[CppInclude, ...]
    classes: tuple[CppClass, ...]
    sanitized: str
    parser_backend: Literal["tree-sitter", "lexical"]


def sanitize_cpp(source: str) -> str:
    """Strip C/C++ comments and mask non-include literals while preserving physical line numbers."""
    text = source.replace("\r\n", "\n").replace("\r", "\n")
    out: list[str] = []
    pos, n, state = 0, len(text), 0  # 0=start, 1=saw #/%:, 2=saw #include, 3=code
    while pos < n:
        if state == 1 and (m_inc := _SPLICED_INC_RE.match(text, pos)):
            out.append(m_inc.group(0))
            pos, state = m_inc.end(), 2
            continue
        if (m := _TOK_RE.match(text, pos)) is None:
            end = nxt.start() if (nxt := _TOK_RE.search(text, pos + 1)) else n
            out.append(text[pos:end])
            pos, state = end, 3
            continue
        kind, tok, pos = m.lastgroup, m.group(0), m.end()
        if kind in ("nl", "cont", "ws", "hash", "num") or (kind == "dstr" and state == 2):
            out.append(tok)
            if kind == "nl":
                state = 0
            elif kind == "hash":
                state = 1 if state == 0 else (3 if state == 1 else state)
            elif kind == "num":
                state = 3
            elif kind == "dstr":
                state = 0 if tok.endswith("\n") else 3
        elif kind == "bcom" and state in (1, 2) and "\n" in tok:
            out.append("".join("\\\n" if c == "\n" else " " for c in tok))
        else:
            out.append("".join("\n" if c == "\n" else " " for c in tok))
            if kind == "bcom" and "\n" in tok:
                state = 0
            elif kind in ("dstr", "cstr", "raw"):
                state = 0 if (kind != "raw" and tok.endswith("\n")) else 3
    return "".join(out)


def _iter_top_level(text: str, start: int = 0) -> Iterator[tuple[int, str]]:
    ang = par = brk = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch in "()[]":
            par += (ch == "(") - (ch == ")" and par > 0)
            brk += (ch == "[") - (ch == "]" and brk > 0)
        elif ch in "<>" and par == 0 and brk == 0:
            ang += (ch == "<") - (ch == ">" and ang > 0)
        elif ang == par == brk == 0:
            yield idx, ch


def _norm_type(raw: str) -> str:
    return re.sub(r"\s*::\s*", "::", re.sub(r"\s+", " ", raw).strip()).removesuffix("...").strip()


def _splice(clean: str) -> tuple[str, list[int]]:
    out, breaks, last, cur = [], [], 0, 0
    for m in re.finditer(r"\\\n|\n", clean):
        chunk = clean[last : m.start()]
        out.append(chunk)
        cur += len(chunk)
        breaks.append(cur)
        if m.group(0) == "\n":
            out.append("\n")
            cur += 1
        last = m.end()
    return "".join((*out, clean[last:])), breaks


def _parse_base_clause(clause: str, *, already_sanitized: bool = False) -> tuple[str, ...]:
    sp = clause if already_sanitized else _splice(sanitize_cpp(clause))[0]
    seps = [i for i, ch in _iter_top_level(sp) if ch == ","]
    bases: list[str] = []
    for a, b in zip([0, *(i + 1 for i in seps)], [*seps, len(sp)]):
        part = sp[a:b].strip()
        while m := _BASE_LEAD_RE.match(part):
            part = part[m.end() :].lstrip()
        if norm := _norm_type(part):
            bases.append(norm)
    return tuple(bases)


def extract_cpp_lexical(
    source: str, *, sanitized: str | None = None
) -> tuple[tuple[CppInclude, ...], tuple[CppClass, ...]]:
    """Extract C/C++ includes and class definitions using the zero-dep lexical scanner."""
    sp, breaks = _splice(sanitize_cpp(source) if sanitized is None else sanitized)
    includes, off = [], 0
    for line in sp.split("\n"):
        if m := _INC_RE.match(line):
            g1, g2, g3 = m.groups()
            if hdr := (g1 or g2 or g3 or "").strip():
                ln = bisect_right(breaks, off) + 1
                includes.append(CppInclude(ln, hdr, g1 is not None, g1 is None and g2 is None))
        off += len(line) + 1

    def skip_bal(pos: int, op: str, cl: str) -> int | None:
        if pos >= len(sp) or sp[pos] != op:
            return None
        d = 0
        for i in range(pos, len(sp)):
            if (d := d + (sp[i] == op) - (sp[i] == cl)) == 0:
                return i + 1
        return None

    def skip_attrs(pos: int) -> int:
        while True:
            pos = _WS_RE.match(sp, pos).end()
            if sp.startswith("[[", pos) and (end := skip_bal(pos, "[", "]")):
                pos = end
            elif (
                (m := _ID_RE.match(sp, pos))
                and m.group(0) in _ATTRS
                and (end := skip_bal(_WS_RE.match(sp, m.end()).end(), "(", ")"))
            ):
                pos = end
            else:
                return pos

    n, classes = len(sp), []
    for kw in _CLS_RE.finditer(sp):
        if (prev := _PREV_RE.search(sp, 0, kw.start())) and prev.group(1) in ("enum", "friend"):
            continue
        ln, pos = bisect_right(breaks, kw.start()) + 1, skip_attrs(kw.end())
        if (nm := _QUAL_RE.match(sp, pos)) is None:
            continue
        name, pos = _norm_type(nm.group(0)), nm.end()
        if "::" not in name and name.isupper() and name[0].isalpha():
            pr = _WS_RE.match(sp, pos).end()
            pr = skip_attrs(skip_bal(pr, "(", ")") or pr)
            if (nxt := _QUAL_RE.match(sp, pr)) and nxt.group(0) != "final":
                name, pos = _norm_type(nxt.group(0)), nxt.end()
        pos = _WS_RE.match(sp, pos).end()
        if pos < n and sp[pos] == "<":
            if (end := skip_bal(pos, "<", ">")) is None:
                continue
            name, pos = f"{name}{_norm_type(sp[pos:end])}", end
        while (mf := _ID_RE.match(sp, pos := skip_attrs(pos))) and mf.group(0) == "final":
            pos = mf.end()
        if pos < n and sp[pos] == "{":
            classes.append(CppClass(ln, name, ()))
        elif pos < n and sp[pos] == ":" and not sp.startswith("::", pos):
            for idx, ch in _iter_top_level(sp, pos + 1):
                if ch in "{;}":
                    if ch == "{":
                        classes.append(
                            CppClass(
                                ln,
                                name,
                                _parse_base_clause(sp[pos + 1 : idx], already_sanitized=True),
                            )
                        )
                    break
    return tuple(includes), tuple(sorted(classes, key=lambda c: (c.line, c.name)))


@lru_cache(maxsize=1)
def _get_tree_sitter_parser() -> Any | None:
    try:
        import tree_sitter  # type: ignore[import-not-found]
        import tree_sitter_cpp  # type: ignore[import-not-found]
    except ImportError:
        return None
    return tree_sitter.Parser(tree_sitter.Language(tree_sitter_cpp.language()))


def extract_cpp_with_tree_sitter(
    source: str,
) -> tuple[tuple[CppInclude, ...], tuple[CppClass, ...]] | None:
    """Parse C/C++ includes and class bases via optional tree-sitter, or return None."""
    if (parser := _get_tree_sitter_parser()) is None:
        return None
    sb, incs, clss = source.encode("utf-8"), [], []

    def txt(nd: Any) -> str:
        r = getattr(nd, "text", None)
        return (
            bytes(r) if isinstance(r, (bytes, bytearray)) else sb[nd.start_byte : nd.end_byte]
        ).decode("utf-8", "replace")

    stack: list[Any] = [parser.parse(sb).root_node]
    while stack:
        nd = stack.pop()
        if nd.type == "preproc_include" and (pn := nd.child_by_field_name("path")):
            raw, ln = txt(pn).strip(), int(nd.start_point[0]) + 1
            if pn.type in ("system_lib_string", "string_literal") and len(raw) >= 2:
                incs.append(CppInclude(ln, raw[1:-1].strip(), pn.type == "system_lib_string"))
            elif raw:
                incs.append(CppInclude(ln, raw, False, is_macro=True))
            continue
        if nd.type in ("class_specifier", "struct_specifier"):
            body, nn = nd.child_by_field_name("body"), nd.child_by_field_name("name")
            if body is not None and nn is not None and (name := _norm_type(txt(nn))):
                bc = next((c for c in nd.children if c.type == "base_class_clause"), None)
                bases = _parse_base_clause(txt(bc).lstrip().removeprefix(":")) if bc else ()
                clss.append(CppClass(int(nd.start_point[0]) + 1, name, bases))
        stack.extend(reversed(getattr(nd, "children", ())))
    incs.sort(key=lambda x: (x.line, x.header))
    clss.sort(key=lambda x: (x.line, x.name))
    return tuple(incs), tuple(clss)


def resolve_cpp_include(
    header: str, rel_path: str, is_system: bool, include_roots: Sequence[str], inventory: Inventory
) -> tuple[str, bool]:
    """Resolve an `#include` header to ``(canonical_path, is_internal)``."""
    nh = posixpath.normpath(header.replace("\\", "/").strip()).removeprefix("./")
    if not nh.startswith("/"):
        pdir = str(PurePosixPath(normalize_rel_path(rel_path)).parent)
        for root in (*([] if is_system else [pdir]), *include_roots):
            nr = normalize_rel_path(root)
            cand = posixpath.normpath(f"{nr}/{nh}" if nr else nh)
            if cand.startswith(".."):
                continue
            if inventory.get(cand) is not None:
                return cand, True
            if inventory.partial:
                full = inventory.root / cand
                try:
                    if full.is_file() and full.resolve().is_relative_to(inventory.root):
                        return cand, True
                except (OSError, RuntimeError):
                    continue
    return nh, False


def _extract_cpp_module(entry: FileEntry, _inventory: Inventory) -> CppModuleFact:
    src = entry.read_text(encoding="utf-8", errors="replace")
    clean = sanitize_cpp(src)
    ts = extract_cpp_with_tree_sitter(src)
    incs, clss = ts if ts is not None else extract_cpp_lexical(src, sanitized=clean)
    return CppModuleFact(entry.rel_path, incs, clss, clean, "tree-sitter" if ts else "lexical")


CPP_MODULE: Extractor[CppModuleFact] = Extractor("cpp.module", _extract_cpp_module, CPP_SUFFIXES)
