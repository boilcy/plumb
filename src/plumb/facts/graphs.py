"""Parameterized RelationGraph queries for Python, C/C++, and pyproject.toml."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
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


def _expand_disk_dirs(
    root: Path, patterns: Sequence[str], extra_dirs: Sequence[str] = ()
) -> tuple[str, ...]:
    """Expand static and glob directory patterns safely under repo root (used for partial scans)."""
    found: list[str] = [normalize_rel_path(d) for d in extra_dirs]
    for raw in patterns:
        norm = normalize_rel_path(raw)
        if not norm:
            found.append("")
        elif not has_glob_meta(norm):
            found.append(norm)
        else:
            for path in sorted(root.glob(norm)):
                try:
                    if (
                        path.is_dir()
                        and not path.is_symlink()
                        and path.resolve().is_relative_to(root)
                    ):
                        found.append(normalize_rel_path(path.relative_to(root).as_posix()))
                except (OSError, RuntimeError, ValueError):
                    continue
    return tuple(dict.fromkeys(found))


def _disk_python_module_exists(root: Path, mod_name: str, src_dirs: Sequence[str]) -> bool:
    """Safely check on disk whether dotted mod_name exists as a .py or package under src_dirs."""
    parts = mod_name.split(".")
    if not parts or any(not p or p in (".", "..") or "/" in p or "\\" in p for p in parts):
        return False
    for sdir in src_dirs:
        base = root / sdir if sdir else root
        candidates = (
            base.joinpath(*parts[:-1], f"{parts[-1]}.py"),
            base.joinpath(*parts, "__init__.py"),
        )
        for cand in candidates:
            try:
                if cand.is_file() and cand.resolve().is_relative_to(root):
                    return True
            except (OSError, RuntimeError):
                continue
    return False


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
    inv = store.inventory
    disk_src_dirs = (
        _expand_disk_dirs(inv.root, params.src_roots, [r for _, r, _ in recs])
        if inv.partial
        else ()
    )
    disk_cache: dict[str, bool] = {}

    def is_known_module(target: str) -> bool:
        if target in nodes:
            return True
        if not inv.partial:
            return False
        if target not in disk_cache:
            disk_cache[target] = _disk_python_module_exists(inv.root, target, disk_src_dirs)
        return disk_cache[target]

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
                    emit(base, is_known_module(base))
                continue
            rem = [x for x in members if not is_known_module(x)]
            for x in members:
                if is_known_module(x):
                    emit(x, True)
            if base is not None and (rem or "*" in imp.names):
                emit(base, is_known_module(base), ",".join(rem))
            elif base is None:
                for x in rem:
                    emit(x, False)

        for ref in fact.typing_any_refs:
            if (ref.in_type_checking and not params.include_type_checking) or (
                params.eager_only and not ref.eager
            ):
                continue
            target = f"{ref.module}.Any"
            any_attrs: dict[str, str | bool] = {
                "internal": False,
                "stdlib": ref.module in stdlib,
                "eager": ref.eager,
                "in_type_checking": ref.in_type_checking,
                "symbols": target,
            }
            edges.append(
                Edge(mod, target, "symbol_ref", fact.rel_path, ref.line, ref.col, any_attrs)
            )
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
    entries = store.facts(CPP_MODULE, params.scope)
    inv = store.inventory
    if inv.partial:
        roots = _expand_disk_dirs(inv.root, params.include_roots)
    else:
        sdirs = sorted(inv.dirs)
        roots_list: list[str] = []
        for raw_root in params.include_roots:
            nr = normalize_rel_path(raw_root)
            roots_list.extend(
                [d for d in sdirs if match_posix_glob(d, nr)] if has_glob_meta(nr) else [nr]
            )
        roots = tuple(dict.fromkeys(roots_list))
    allowed = set(params.include_kinds)
    nodes, edges = frozenset(e.rel_path for e, _ in entries), []
    for entry, fact in entries:
        rel_path = entry.rel_path
        for inc in fact.includes:
            inc_kind = "macro" if inc.is_macro else ("system" if inc.is_system else "local")
            if inc_kind not in allowed:
                continue
            dst, resolved_in_repo = (
                (f"<macro:{inc.header}>", False)
                if inc.is_macro
                else resolve_cpp_include(inc.header, rel_path, inc.is_system, roots, inv)
            )
            is_internal = resolved_in_repo if inv.partial else (dst in nodes)
            attrs: dict[str, str | bool] = {
                "internal": is_internal,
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
