"""Structured configuration (TOML, JSON, and optional YAML) fact extractors."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
import tomllib
from typing import Any, Literal

from plumb.core.types import Extractor, FileEntry, Inventory

YamlBackend = Literal["pyyaml", "stdlib"]

_INT_DEC_RE = re.compile(r"^[+-]?(?:0|[1-9][0-9]*)$")
_INT_HEX_RE = re.compile(r"^[+-]?0x[0-9a-fA-F]+$")
_INT_OCT_RE = re.compile(r"^[+-]?0o[0-7]+$")
_FLOAT_RE = re.compile(
    r"^[+-]?(?:[0-9]+\.[0-9]*(?:[eE][+-]?[0-9]+)?|\.[0-9]+(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)$"
)
_BLOCK_SCALAR_RE = re.compile(r"^[|>][+-]?[1-9]?$|^[|>][1-9]?[+-]?$")


class YamlParseError(ValueError):
    """Raised when the stdlib YAML subset parser encounters invalid or unsupported syntax."""


@dataclass(frozen=True, slots=True)
class TomlFact:
    """Parsed TOML document or decode error for one ``.toml`` file."""

    rel_path: str
    data: dict[str, Any] | None
    error: str | None


@dataclass(frozen=True, slots=True)
class JsonFact:
    """Parsed JSON value or decode error for one ``.json`` file."""

    rel_path: str
    data: Any
    error: str | None


@dataclass(frozen=True, slots=True)
class YamlFact:
    """Parsed YAML document or decode error for one ``.yaml``/``.yml`` file."""

    rel_path: str
    data: Any
    error: str | None
    parser_backend: YamlBackend


def _import_pyyaml() -> Any | None:
    """Lazily import optional PyYAML without violating stdlib-only eager imports."""
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return None
    return yaml


@dataclass(slots=True)
class _YamlLine:
    lineno: int
    indent: int
    text: str


def _strip_yaml_comment(text: str, lineno: int) -> str:
    in_single = False
    in_double = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_single:
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    i += 2
                    continue
                in_single = False
        elif in_double:
            if ch == "\\":
                if i + 1 >= n:
                    raise YamlParseError(
                        f"line {lineno}: trailing backslash in double-quoted string"
                    )
                i += 2
                continue
            if ch == '"':
                in_double = False
        else:
            if ch == "'":
                in_single = True
            elif ch == '"':
                in_double = True
            elif ch == "#" and (i == 0 or text[i - 1] in (" ", "\t")):
                return text[:i].rstrip()
        i += 1
    if in_single or in_double:
        raise YamlParseError(f"line {lineno}: unterminated quoted string")
    return text.rstrip()


def _tokenize_yaml_lines(text: str) -> list[_YamlLine]:
    tokens: list[_YamlLine] = []
    saw_doc_end = False
    saw_doc_start = False

    for lineno, raw_line in enumerate(text.splitlines(), 1):
        if not raw_line.strip():
            continue

        lead_len = len(raw_line) - len(raw_line.lstrip(" \t"))
        leading = raw_line[:lead_len]
        if "\t" in leading:
            raise YamlParseError(f"line {lineno}: tabs are not allowed in indentation")

        body = _strip_yaml_comment(raw_line[lead_len:], lineno)
        if not body:
            continue

        if saw_doc_end:
            raise YamlParseError(
                f"line {lineno}: unexpected content after document end marker '...'"
            )

        if lead_len == 0 and body == "---":
            if tokens or saw_doc_start:
                raise YamlParseError(
                    f"line {lineno}: multi-document YAML streams are not supported"
                )
            saw_doc_start = True
            continue
        if lead_len == 0 and body == "...":
            saw_doc_end = True
            continue

        tokens.append(_YamlLine(lineno=lineno, indent=lead_len, text=body))

    return tokens


def _unescape_double_quoted(raw: str, lineno: int) -> str:
    # raw excludes surrounding double quotes.
    out: list[str] = []
    i = 0
    n = len(raw)
    simple_escapes = {
        '"': '"',
        "\\": "\\",
        "/": "/",
        "b": "\b",
        "f": "\f",
        "n": "\n",
        "r": "\r",
        "t": "\t",
        "0": "\0",
        " ": " ",
    }
    while i < n:
        ch = raw[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        if i + 1 >= n:
            raise YamlParseError(f"line {lineno}: incomplete escape sequence")
        esc = raw[i + 1]
        if esc in simple_escapes:
            out.append(simple_escapes[esc])
            i += 2
        elif esc == "x" and i + 4 <= n:
            hex_str = raw[i + 2 : i + 4]
            try:
                out.append(chr(int(hex_str, 16)))
            except ValueError as exc:
                raise YamlParseError(f"line {lineno}: invalid \\x escape {hex_str!r}") from exc
            i += 4
        elif esc == "u" and i + 6 <= n:
            hex_str = raw[i + 2 : i + 6]
            try:
                out.append(chr(int(hex_str, 16)))
            except ValueError as exc:
                raise YamlParseError(f"line {lineno}: invalid \\u escape {hex_str!r}") from exc
            i += 6
        elif esc == "U" and i + 10 <= n:
            hex_str = raw[i + 2 : i + 10]
            try:
                out.append(chr(int(hex_str, 16)))
            except ValueError as exc:
                raise YamlParseError(f"line {lineno}: invalid \\U escape {hex_str!r}") from exc
            i += 10
        else:
            raise YamlParseError(f"line {lineno}: unsupported escape sequence '\\{esc}'")
    return "".join(out)


def _parse_quoted_prefix(text: str, pos: int, lineno: int) -> tuple[str, int]:
    quote = text[pos]
    n = len(text)
    if quote == "'":
        i = pos + 1
        chars: list[str] = []
        while i < n:
            ch = text[i]
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    chars.append("'")
                    i += 2
                    continue
                return "".join(chars), i + 1
            chars.append(ch)
            i += 1
        raise YamlParseError(f"line {lineno}: unterminated single-quoted string")

    i = pos + 1
    start = i
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == '"':
            return _unescape_double_quoted(text[start:i], lineno), i + 1
        i += 1
    raise YamlParseError(f"line {lineno}: unterminated double-quoted string")


def _parse_plain_scalar(raw: str, lineno: int) -> Any:
    if not raw or raw in ("~", "null", "Null", "NULL"):
        return None
    if raw[0] in ("&", "*", "!"):
        raise YamlParseError(
            f"line {lineno}: unsupported YAML construct {raw!r} in stdlib fallback"
        )
    if _BLOCK_SCALAR_RE.match(raw):
        raise YamlParseError(
            f"line {lineno}: block scalar {raw!r} is not supported in stdlib fallback"
        )
    if raw in ("true", "True", "TRUE"):
        return True
    if raw in ("false", "False", "FALSE"):
        return False
    if raw in (".inf", ".Inf", ".INF", "+.inf", "+.Inf", "+.INF"):
        return float("inf")
    if raw in ("-.inf", "-.Inf", "-.INF"):
        return float("-inf")
    if raw in (".nan", ".NaN", ".NAN"):
        return float("nan")
    if _INT_DEC_RE.match(raw):
        return int(raw, 10)
    if _INT_HEX_RE.match(raw):
        return int(raw, 16)
    if _INT_OCT_RE.match(raw):
        return int(raw, 8)
    if _FLOAT_RE.match(raw):
        return float(raw)
    return raw


class _FlowParser:
    """Recursive-descent parser for inline YAML flow sequences and mappings."""

    def __init__(self, text: str, lineno: int) -> None:
        self._text = text
        self._lineno = lineno
        self._pos = 0
        self._len = len(text)

    def _skip_ws(self) -> None:
        while self._pos < self._len and self._text[self._pos] in (" ", "\t"):
            self._pos += 1

    def parse_complete(self) -> Any:
        val = self._parse_value()
        self._skip_ws()
        if self._pos != self._len:
            raise YamlParseError(
                f"line {self._lineno}: unexpected trailing characters {self._text[self._pos :]!r}"
            )
        return val

    def _parse_value(self) -> Any:
        self._skip_ws()
        if self._pos >= self._len:
            raise YamlParseError(f"line {self._lineno}: unexpected end of flow value")
        ch = self._text[self._pos]
        if ch == "[":
            return self._parse_list()
        if ch == "{":
            return self._parse_dict()
        if ch in ("'", '"'):
            val, next_pos = _parse_quoted_prefix(self._text, self._pos, self._lineno)
            self._pos = next_pos
            return val
        start = self._pos
        while self._pos < self._len and self._text[self._pos] not in (",", "]", "}"):
            self._pos += 1
        token = self._text[start : self._pos].strip()
        if not token:
            raise YamlParseError(f"line {self._lineno}: empty element in flow collection")
        return _parse_plain_scalar(token, self._lineno)

    def _parse_list(self) -> list[Any]:
        self._pos += 1  # consume '['
        items: list[Any] = []
        self._skip_ws()
        if self._pos < self._len and self._text[self._pos] == "]":
            self._pos += 1
            return items
        while True:
            items.append(self._parse_value())
            self._skip_ws()
            if self._pos >= self._len:
                raise YamlParseError(f"line {self._lineno}: unterminated '[' flow sequence")
            ch = self._text[self._pos]
            if ch == "]":
                self._pos += 1
                return items
            if ch == ",":
                self._pos += 1
                self._skip_ws()
                if self._pos < self._len and self._text[self._pos] == "]":
                    self._pos += 1
                    return items
                continue
            raise YamlParseError(
                f"line {self._lineno}: expected ',' or ']' in flow sequence, got {ch!r}"
            )

    def _parse_key(self) -> Any:
        self._skip_ws()
        if self._pos >= self._len:
            raise YamlParseError(f"line {self._lineno}: unexpected end of flow mapping")
        ch = self._text[self._pos]
        if ch in ("'", '"'):
            val, next_pos = _parse_quoted_prefix(self._text, self._pos, self._lineno)
            self._pos = next_pos
            return val
        start = self._pos
        while self._pos < self._len:
            cur = self._text[self._pos]
            if cur in (",", "}", "["):
                break
            if cur == ":":
                nxt = self._text[self._pos + 1] if self._pos + 1 < self._len else ""
                if nxt in ("", " ", "\t", ",", "}"):
                    break
            self._pos += 1
        raw_key = self._text[start : self._pos].strip()
        if not raw_key:
            raise YamlParseError(f"line {self._lineno}: empty key in flow mapping")
        if raw_key == "<<":
            raise YamlParseError(f"line {self._lineno}: merge key '<<' is not supported")
        return _parse_plain_scalar(raw_key, self._lineno)

    def _parse_dict(self) -> dict[Any, Any]:
        self._pos += 1  # consume '{'
        mapping: dict[Any, Any] = {}
        self._skip_ws()
        if self._pos < self._len and self._text[self._pos] == "}":
            self._pos += 1
            return mapping
        while True:
            key = self._parse_key()
            self._skip_ws()
            if self._pos >= self._len or self._text[self._pos] != ":":
                raise YamlParseError(f"line {self._lineno}: expected ':' after flow mapping key")
            self._pos += 1
            self._skip_ws()
            if self._pos < self._len and self._text[self._pos] in (",", "}"):
                val: Any = None
            else:
                val = self._parse_value()
            mapping[key] = val
            self._skip_ws()
            if self._pos >= self._len:
                raise YamlParseError(f"line {self._lineno}: unterminated '{{' flow mapping")
            ch = self._text[self._pos]
            if ch == "}":
                self._pos += 1
                return mapping
            if ch == ",":
                self._pos += 1
                self._skip_ws()
                if self._pos < self._len and self._text[self._pos] == "}":
                    self._pos += 1
                    return mapping
                continue
            raise YamlParseError(
                f"line {self._lineno}: expected ',' or '}}' in flow mapping, got {ch!r}"
            )


def _parse_yaml_value(raw: str, lineno: int) -> Any:
    text = raw.strip()
    if not text:
        return None
    if text[0] in ("[", "{"):
        return _FlowParser(text, lineno).parse_complete()
    if text[0] in ("'", '"'):
        val, end_pos = _parse_quoted_prefix(text, 0, lineno)
        if text[end_pos:].strip():
            raise YamlParseError(
                f"line {lineno}: unexpected trailing characters after quoted scalar"
            )
        return val
    return _parse_plain_scalar(text, lineno)


def _split_yaml_mapping(text: str, lineno: int) -> tuple[str, str] | None:
    if not text or text[0] in ("[", "{"):
        return None
    in_single = False
    in_double = False
    bracket_depth = 0
    brace_depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_single:
            if ch == "'":
                if i + 1 < n and text[i + 1] == "'":
                    i += 2
                    continue
                in_single = False
        elif in_double:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_double = False
        else:
            if ch == "'":
                in_single = True
            elif ch == '"':
                in_double = True
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]":
                bracket_depth -= 1
            elif ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth -= 1
            elif (
                ch == ":"
                and bracket_depth == 0
                and brace_depth == 0
                and (i + 1 == n or text[i + 1] == " ")
            ):
                key_raw = text[:i].strip()
                if not key_raw:
                    raise YamlParseError(f"line {lineno}: empty mapping key")
                return key_raw, text[i + 1 :].strip()
        i += 1
    return None


def _is_seq_line(text: str) -> bool:
    return text == "-" or text.startswith("- ")


def _parse_yaml_key(raw: str, lineno: int) -> Any:
    if raw == "<<":
        raise YamlParseError(f"line {lineno}: merge key '<<' is not supported in stdlib fallback")
    key = _parse_yaml_value(raw, lineno)
    if isinstance(key, (list, dict)):
        raise YamlParseError(f"line {lineno}: complex mapping keys are not supported")
    return key


class _BlockYamlParser:
    def __init__(self, lines: list[_YamlLine]) -> None:
        self._lines = lines
        self._pos = 0

    def parse(self) -> Any:
        if not self._lines:
            return None
        first = self._lines[0]
        if (
            len(self._lines) == 1
            and not _is_seq_line(first.text)
            and _split_yaml_mapping(first.text, first.lineno) is None
        ):
            return _parse_yaml_value(first.text, first.lineno)
        result = self._parse_block(first.indent)
        if self._pos < len(self._lines):
            extra = self._lines[self._pos]
            raise YamlParseError(
                f"line {extra.lineno}: unexpected indentation or trailing content {extra.text!r}"
            )
        return result

    def _parse_block(self, expected_indent: int) -> Any:
        cur = self._lines[self._pos]
        if _is_seq_line(cur.text):
            return self._parse_sequence(expected_indent)
        if _split_yaml_mapping(cur.text, cur.lineno) is not None:
            return self._parse_mapping(expected_indent)
        raise YamlParseError(
            f"line {cur.lineno}: expected mapping or sequence entry, got {cur.text!r}"
        )

    def _parse_sequence(self, base_indent: int) -> list[Any]:
        items: list[Any] = []
        while self._pos < len(self._lines):
            cur = self._lines[self._pos]
            if cur.indent < base_indent:
                break
            if cur.indent > base_indent:
                raise YamlParseError(f"line {cur.lineno}: unexpected indentation in sequence")
            if not _is_seq_line(cur.text):
                break

            if cur.text == "-":
                self._pos += 1
                if self._pos < len(self._lines) and self._lines[self._pos].indent > base_indent:
                    items.append(self._parse_block(self._lines[self._pos].indent))
                else:
                    items.append(None)
                continue

            after = cur.text[2:]
            extra_spaces = len(after) - len(after.lstrip(" "))
            sub_text = after.lstrip(" ")
            sub_indent = base_indent + 2 + extra_spaces

            if _is_seq_line(sub_text) or _split_yaml_mapping(sub_text, cur.lineno) is not None:
                self._lines[self._pos] = _YamlLine(
                    lineno=cur.lineno, indent=sub_indent, text=sub_text
                )
                items.append(self._parse_block(sub_indent))
            else:
                self._pos += 1
                items.append(_parse_yaml_value(sub_text, cur.lineno))
                if self._pos < len(self._lines) and self._lines[self._pos].indent > base_indent:
                    nxt = self._lines[self._pos]
                    raise YamlParseError(
                        f"line {nxt.lineno}: unexpected indentation after scalar list item"
                    )
        return items

    def _parse_mapping(self, base_indent: int) -> dict[Any, Any]:
        mapping: dict[Any, Any] = {}
        while self._pos < len(self._lines):
            cur = self._lines[self._pos]
            if cur.indent < base_indent:
                break
            if cur.indent > base_indent:
                raise YamlParseError(f"line {cur.lineno}: unexpected indentation in mapping")
            if _is_seq_line(cur.text):
                break

            split = _split_yaml_mapping(cur.text, cur.lineno)
            if split is None:
                raise YamlParseError(
                    f"line {cur.lineno}: expected 'key: value' entry, got {cur.text!r}"
                )
            key_raw, val_raw = split
            key = _parse_yaml_key(key_raw, cur.lineno)
            self._pos += 1

            if val_raw:
                value = _parse_yaml_value(val_raw, cur.lineno)
                if self._pos < len(self._lines) and self._lines[self._pos].indent > base_indent:
                    nxt = self._lines[self._pos]
                    raise YamlParseError(
                        f"line {nxt.lineno}: unexpected indentation after value for key {key!r}"
                    )
            elif self._pos < len(self._lines) and self._lines[self._pos].indent > base_indent:
                nxt = self._lines[self._pos]
                if _is_seq_line(nxt.text) or _split_yaml_mapping(nxt.text, nxt.lineno) is not None:
                    value = self._parse_block(nxt.indent)
                else:
                    self._pos += 1
                    value = _parse_yaml_value(nxt.text, nxt.lineno)
                    if self._pos < len(self._lines) and self._lines[self._pos].indent >= nxt.indent:
                        bad = self._lines[self._pos]
                        raise YamlParseError(
                            f"line {bad.lineno}: unexpected multiline scalar continuation"
                        )
            elif (
                self._pos < len(self._lines)
                and self._lines[self._pos].indent == base_indent
                and _is_seq_line(self._lines[self._pos].text)
            ):
                value = self._parse_sequence(base_indent)
            else:
                value = None

            mapping[key] = value
        return mapping


def parse_yaml_stdlib(text: str) -> Any:
    """Parse a clean YAML subset using only Python stdlib."""
    tokens = _tokenize_yaml_lines(text)
    return _BlockYamlParser(tokens).parse()


def extract_toml(entry: FileEntry, _inventory: Inventory) -> TomlFact:
    """Parse a TOML file via stdlib ``tomllib``, capturing decode errors cleanly."""
    try:
        data = tomllib.loads(entry.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        return TomlFact(rel_path=entry.rel_path, data=None, error=str(exc))
    return TomlFact(rel_path=entry.rel_path, data=data, error=None)


def extract_json(entry: FileEntry, _inventory: Inventory) -> JsonFact:
    """Parse a JSON file via stdlib ``json``, capturing decode errors cleanly."""
    try:
        data = json.loads(entry.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return JsonFact(rel_path=entry.rel_path, data=None, error=str(exc))
    return JsonFact(rel_path=entry.rel_path, data=data, error=None)


def extract_yaml(entry: FileEntry, _inventory: Inventory) -> YamlFact:
    """Parse a YAML file using PyYAML when installed, else the stdlib subset parser."""
    pyyaml = _import_pyyaml()
    backend: YamlBackend = "pyyaml" if pyyaml is not None else "stdlib"
    try:
        text = entry.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return YamlFact(rel_path=entry.rel_path, data=None, error=str(exc), parser_backend=backend)

    if pyyaml is not None:
        try:
            data = pyyaml.safe_load(text)
        except Exception as exc:
            return YamlFact(
                rel_path=entry.rel_path,
                data=None,
                error=str(exc),
                parser_backend="pyyaml",
            )
        return YamlFact(rel_path=entry.rel_path, data=data, error=None, parser_backend="pyyaml")

    try:
        data = parse_yaml_stdlib(text)
    except YamlParseError as exc:
        return YamlFact(
            rel_path=entry.rel_path,
            data=None,
            error=str(exc),
            parser_backend="stdlib",
        )
    return YamlFact(rel_path=entry.rel_path, data=data, error=None, parser_backend="stdlib")


TOML_EXTRACTOR: Extractor[TomlFact] = Extractor(
    id="structured.toml",
    version="1",
    fn=extract_toml,
    suffixes=(".toml",),
)

JSON_EXTRACTOR: Extractor[JsonFact] = Extractor(
    id="structured.json",
    version="1",
    fn=extract_json,
    suffixes=(".json",),
)

YAML_EXTRACTOR: Extractor[YamlFact] = Extractor(
    id="structured.yaml",
    version="1",
    fn=extract_yaml,
    suffixes=(".yaml", ".yml"),
)
