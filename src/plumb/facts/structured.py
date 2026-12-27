"""Thin structured document extractors for TOML, JSON, and optional PyYAML."""

from __future__ import annotations

from dataclasses import dataclass
import json
import tomllib
from typing import Any, Literal

from plumb.core.glob import PlumbConfigError
from plumb.core.model import Extractor, FileEntry, Inventory


@dataclass(frozen=True, slots=True)
class StructuredDocFact:
    """Parsed structured configuration document or syntax error."""

    rel_path: str
    data: Any
    error: str | None
    backend: Literal["tomllib", "json", "pyyaml"]


def _extract_toml(entry: FileEntry, _inventory: Inventory) -> StructuredDocFact:
    text = entry.read_text(encoding="utf-8", errors="replace")
    try:
        return StructuredDocFact(entry.rel_path, tomllib.loads(text), None, "tomllib")
    except tomllib.TOMLDecodeError as exc:
        return StructuredDocFact(entry.rel_path, None, str(exc), "tomllib")


def _extract_json(entry: FileEntry, _inventory: Inventory) -> StructuredDocFact:
    text = entry.read_text(encoding="utf-8", errors="replace")
    try:
        return StructuredDocFact(entry.rel_path, json.loads(text), None, "json")
    except json.JSONDecodeError as exc:
        return StructuredDocFact(entry.rel_path, None, str(exc), "json")


def _extract_yaml(entry: FileEntry, _inventory: Inventory) -> StructuredDocFact:
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError as exc:
        raise PlumbConfigError(
            "YAML rules require optional extra: pip install 'plumb-arch[yaml]'"
        ) from exc
    text = entry.read_text(encoding="utf-8", errors="replace")
    try:
        return StructuredDocFact(entry.rel_path, yaml.safe_load(text), None, "pyyaml")
    except yaml.YAMLError as exc:
        return StructuredDocFact(entry.rel_path, None, str(exc), "pyyaml")


TOML_DOC: Extractor[StructuredDocFact] = Extractor(
    id="structured.toml",
    fn=_extract_toml,
    suffixes=(".toml",),
)

JSON_DOC: Extractor[StructuredDocFact] = Extractor(
    id="structured.json",
    fn=_extract_json,
    suffixes=(".json",),
)

YAML_DOC: Extractor[StructuredDocFact] = Extractor(
    id="structured.yaml",
    fn=_extract_yaml,
    suffixes=(".yaml", ".yml"),
)
