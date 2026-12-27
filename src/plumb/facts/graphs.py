"""Parameterized RelationGraph queries for Python, C/C++, and pyproject.toml."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
import re
import sys
from typing import Any

from plumb.core.glob import has_glob_meta, match_posix_glob, normalize_rel_path
from plumb.core.graph import Edge, GraphSource, RelationGraph
from plumb.core.model import FactReader, FileScope, Query
from plumb.core.validate import require_bool, require_mapping, require_str, require_str_list
from plumb.facts.cpp import CPP_MODULE, resolve_cpp_include
from plumb.facts.python import python_module_facts, resolve_import_base_and_members
from plumb.facts.structured import TOML_DOC, lookup_dotted

_DEP_SPLIT_RE = re.compile(r"[\s\[;<>!=~@,(]")
_PEP503_RE = re.compile(r"[-_.]+")
_CPP_KINDS = ("local", "system", "macro")
_PYP_KINDS = ("dep_runtime", "dep_optional", "dep_group", "workspace_member")


def normalize_pep503(spec: str) -> str:
    """Extract and PEP 503-normalize a package name from a PEP 508 specifier."""
    s = spec.strip()
    return _PEP503_RE.sub("-", _DEP_SPLIT_RE.split(s, maxsplit=1)[0]).lower() if s else ""


@dataclass(frozen=True, slots=True)
class PythonGraphParams:
    scope: FileScope | None = None
    src_roots: tuple[str, ...] = ("src",)
    package_prefix: str = ""
    include_type_checking: bool = False
    eager_only: bool = False


def _match_root(rel: str, roots: tuple[str, ...]) -> tuple[str, str] | None:
    parts = rel.split("/")
    for raw in roots:
        pat = normalize_rel_path(raw)
        if not pat:
            return "", rel
        if not has_glob_meta(pat):
            if rel.startswith(f"{pat}/"):
                return pat, rel[len(pat) + 1 :]
        else:
            for k in range(1, len(parts)):
                if match_posix_glob(cand := "/".join(parts[:k]), pat):
                    return cand, "/".join(parts[k:])
    return None


def _parse_py(raw: Mapping[str, Any], scope: FileScope | None) -> PythonGraphParams:
    require_mapping(
        raw,
        "graph source 'python'",
        allowed_keys=("src_roots", "package_prefix", "include_type_checking", "eager_only"),
        key_label="parameter",
    )
    roots = require_str_list(raw["src_roots"], "src_roots") if "src_roots" in raw else ("src",)
    pkg_pfx = require_str(raw.get("package_prefix", ""), "package_prefix", non_empty=False)
    include_tc = require_bool(raw.get("include_type_checking", False), "include_type_checking")
    eager_only = require_bool(raw.get("eager_only", False), "eager_only")
    return PythonGraphParams(scope, roots, pkg_pfx, include_tc, eager_only)


def _build_py(store: FactReader, params: PythonGraphParams) -> RelationGraph:
    recs, node_files = [], {}
    for entry, fact in python_module_facts(store, params.scope):
        if (matched := _match_root(entry.rel_path, params.src_roots)) is None:
            continue
        root_dir, inner = matched
        pts = list(PurePosixPath(inner).with_suffix("").parts)
        if pts and pts[-1] == "__init__":
            pts.pop()
        mod, pfx = ".".join(pts), params.package_prefix
        if not pts or (pfx and mod != pfx and not mod.startswith(f"{pfx}.")):
            continue
        node_files.setdefault(mod, []).append(entry.rel_path)
        recs.append((mod, root_dir, fact))

    nodes, stdlib, edges = frozenset(node_files), sys.stdlib_module_names, []
    for mod, root_dir, fact in recs:
        for imp in fact.imports:
            if (imp.in_type_checking and not params.include_type_checking) or (
                params.eager_only and not imp.eager
            ):
                continue
            kind = (
                "type_checking"
                if imp.in_type_checking
                else ("import_eager" if imp.eager else "import_lazy")
            )
            base, members = resolve_import_base_and_members(imp, fact.rel_path, root_dir or None)

            def emit(dst: str, internal: bool, syms: str = "") -> None:
                attrs: dict[str, str | bool] = {
                    "internal": internal,
                    "stdlib": dst.split(".", 1)[0] in stdlib,
                    "eager": imp.eager,
                    "in_type_checking": imp.in_type_checking,
                }
                if syms:
                    attrs["symbols"] = syms
                edges.append(Edge(mod, dst, kind, fact.rel_path, imp.line, imp.col, attrs))

            if not imp.names:
                if base is not None:
                    emit(base, base in nodes)
                continue
            rem = [x for x in members if x not in nodes]
            for x in members:
                if x in nodes:
                    emit(x, True)
            if base is not None and (rem or "*" in imp.names):
                emit(base, base in nodes, ",".join(rem))
            elif base is None:
                for x in rem:
                    emit(x, False)
        any_attrs = {
            "internal": False,
            "stdlib": True,
            "eager": True,
            "in_type_checking": False,
            "symbols": "typing.Any",
        }
        for ln, col in fact.typing_any_refs:
            edges.append(Edge(mod, "typing.Any", "symbol_ref", fact.rel_path, ln, col, any_attrs))
    return RelationGraph(
        "python", nodes, {k: tuple(sorted(v)) for k, v in node_files.items()}, tuple(edges)
    )


@dataclass(frozen=True, slots=True)
class CppGraphParams:
    scope: FileScope | None = None
    include_roots: tuple[str, ...] = ()
    include_kinds: tuple[str, ...] = _CPP_KINDS


def _parse_cpp(raw: Mapping[str, Any], scope: FileScope | None) -> CppGraphParams:
    require_mapping(
        raw,
        "graph source 'cpp'",
        allowed_keys=("include_roots", "include_kinds"),
        key_label="parameter",
    )
    roots = (
        require_str_list(raw["include_roots"], "include_roots") if "include_roots" in raw else ()
    )
    kinds = (
        require_str_list(raw["include_kinds"], "include_kinds", allowed=_CPP_KINDS)
        if "include_kinds" in raw
        else _CPP_KINDS
    )
    return CppGraphParams(scope, roots, kinds)


def _build_cpp(store: FactReader, params: CppGraphParams) -> RelationGraph:
    entries, sdirs = store.facts(CPP_MODULE, params.scope), sorted(store.inventory.dirs)
    roots_list: list[str] = []
    for raw_root in params.include_roots:
        nr = normalize_rel_path(raw_root)
        roots_list.extend(
            [d for d in sdirs if match_posix_glob(d, nr)] if has_glob_meta(nr) else [nr]
        )
    roots, allowed = tuple(dict.fromkeys(roots_list)), set(params.include_kinds)
    nodes, edges = frozenset(e.rel_path for e, _ in entries), []
    for entry, fact in entries:
        rel_path = entry.rel_path
        for inc in fact.includes:
            inc_kind = "macro" if inc.is_macro else ("system" if inc.is_system else "local")
            if inc_kind not in allowed:
                continue
            dst, ok = (
                (f"<macro:{inc.header}>", False)
                if inc.is_macro
                else resolve_cpp_include(
                    inc.header, rel_path, inc.is_system, roots, store.inventory
                )
            )
            attrs: dict[str, str | bool] = {
                "internal": ok,
                "raw": inc.header,
                "is_system": inc.is_system,
                "is_macro": inc.is_macro,
            }
            edges.append(
                Edge(rel_path, dst, f"include_{inc_kind}", rel_path, inc.line, attrs=attrs)
            )
    return RelationGraph("cpp", nodes, {p: (p,) for p in nodes}, tuple(edges))


@dataclass(frozen=True, slots=True)
class PyprojectGraphParams:
    scope: FileScope | None = None
    edge_kinds: tuple[str, ...] = _PYP_KINDS


def _parse_pyp(raw: Mapping[str, Any], scope: FileScope | None) -> PyprojectGraphParams:
    require_mapping(
        raw,
        "graph source 'pyproject'",
        allowed_keys=("edge_kinds",),
        key_label="parameter",
    )
    kinds = (
        require_str_list(raw["edge_kinds"], "edge_kinds", allowed=_PYP_KINDS)
        if "edge_kinds" in raw
        else _PYP_KINDS
    )
    return PyprojectGraphParams(scope, kinds)


def _build_pyp(store: FactReader, params: PyprojectGraphParams) -> RelationGraph:
    parsed, node_files = [], {}
    for entry in store.iter_files(params.scope, suffixes=("pyproject.toml",)):
        if PurePosixPath(entry.rel_path).name != "pyproject.toml":
            continue
        if not isinstance(data := store.fact(TOML_DOC, entry.rel_path).data, Mapping):
            continue
        _, raw_name = lookup_dotted(data, "project.name")
        node = (
            normalize_pep503(raw_name)
            if isinstance(raw_name, str) and raw_name.strip()
            else entry.rel_path
        )
        node_files.setdefault(node, []).append(entry.rel_path)
        parsed.append((node, entry.rel_path, data))
    nodes, allowed, edges = frozenset(node_files), set(params.edge_kinds), []

    def add(node: str, rel: str, specs: Any, kind: str, **extra: str) -> None:
        for spec in specs if isinstance(specs, list) else ():
            if isinstance(spec, str) and (dst := normalize_pep503(spec)):
                attrs: dict[str, str | bool] = {"internal": dst in nodes, "raw": spec, **extra}
                edges.append(Edge(node, dst, kind, rel, attrs=attrs))

    for node, rel, data in parsed:
        if "dep_runtime" in allowed:
            add(node, rel, lookup_dotted(data, "project.dependencies")[1], "dep_runtime")
        _, opt = lookup_dotted(data, "project.optional-dependencies")
        if "dep_optional" in allowed and isinstance(opt, Mapping):
            for key in sorted(opt):
                add(node, rel, opt[key], "dep_optional", extra=str(key))
        if "dep_group" in allowed and isinstance(groups := data.get("dependency-groups"), Mapping):
            for key in sorted(groups):
                add(node, rel, groups[key], "dep_group", group=str(key))
        _, members = lookup_dotted(data, "tool.uv.workspace.members")
        if "workspace_member" in allowed and isinstance(members, list):
            for member in members:
                if isinstance(member, str):
                    edges.append(
                        Edge(
                            node,
                            member,
                            "workspace_member",
                            rel,
                            attrs={"internal": False, "raw": member},
                        )
                    )
    return RelationGraph(
        "pyproject", nodes, {k: tuple(sorted(v)) for k, v in node_files.items()}, tuple(edges)
    )


PYTHON_GRAPH_QUERY = Query("graph.python", _build_py, ("python.module",))
CPP_GRAPH_QUERY = Query("graph.cpp", _build_cpp, ("cpp.module",))
PYPROJECT_GRAPH_QUERY = Query("graph.pyproject", _build_pyp, ("structured.toml",))

PYTHON_GRAPH_SOURCE = GraphSource("python", PYTHON_GRAPH_QUERY, _parse_py)
CPP_GRAPH_SOURCE = GraphSource("cpp", CPP_GRAPH_QUERY, _parse_cpp)
PYPROJECT_GRAPH_SOURCE = GraphSource("pyproject", PYPROJECT_GRAPH_QUERY, _parse_pyp)
BUILTIN_GRAPH_SOURCES = (PYTHON_GRAPH_SOURCE, CPP_GRAPH_SOURCE, PYPROJECT_GRAPH_SOURCE)
