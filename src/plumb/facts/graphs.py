"""Parameterized RelationGraph queries for Python, C/C++, and pyproject.toml."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
import re
import sys
from typing import Any

from plumb.core.glob import PlumbConfigError, match_posix_glob, normalize_rel_path
from plumb.core.graph import Edge, GraphSource, RelationGraph
from plumb.core.model import FactReader, FileScope, Query
from plumb.facts.cpp import CPP_MODULE, resolve_cpp_include
from plumb.facts.python import python_module_facts, resolve_import_base_and_members
from plumb.facts.structured import TOML_DOC

_DEP_SPLIT_RE = re.compile(r"[\s\[;<>!=~@,(]")
_PEP503_RE = re.compile(r"[-_.]+")
_CPP_KINDS = ("local", "system", "macro")
_PYP_KINDS = ("dep_runtime", "dep_optional", "dep_group", "workspace_member")


def normalize_pep503(spec: str) -> str:
    """Extract and PEP 503-normalize a package name from a PEP 508 specifier."""
    s = spec.strip()
    return _PEP503_RE.sub("-", _DEP_SPLIT_RE.split(s, maxsplit=1)[0]).lower() if s else ""


def _str_tuple(
    raw: Mapping[str, Any], key: str, default: tuple[str, ...], allowed: tuple[str, ...] = ()
) -> tuple[str, ...]:
    if key not in raw:
        return default
    val = raw[key]
    if not isinstance(val, (list, tuple)) or not all(isinstance(x, str) for x in val):
        raise PlumbConfigError(f"Parameter {key!r} must be a list of strings")
    if allowed and (bad := [x for x in val if x not in allowed]):
        raise PlumbConfigError(f"Invalid value(s) for {key!r}: {bad}")
    return tuple(val)


def _validate(raw: Mapping[str, Any], keys: set[str], src: str, scalars: dict[str, type]) -> None:
    if unknown := sorted(set(raw) - keys):
        raise PlumbConfigError(f"Unknown parameter(s) for graph source {src!r}: {unknown}")
    for k, typ in scalars.items():
        if k in raw and type(raw[k]) is not typ:
            raise PlumbConfigError(f"Parameter {k!r} must be {typ.__name__}")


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
        if not any(c in pat for c in "*?["):
            if rel.startswith(f"{pat}/"):
                return pat, rel[len(pat) + 1 :]
        else:
            for k in range(1, len(parts)):
                if match_posix_glob(cand := "/".join(parts[:k]), pat):
                    return cand, "/".join(parts[k:])
    return None


def _parse_py(raw: Mapping[str, Any], scope: FileScope | None) -> PythonGraphParams:
    sc = {"package_prefix": str, "include_type_checking": bool, "eager_only": bool}
    _validate(raw, {"src_roots", *sc}, "python", sc)
    roots = _str_tuple(raw, "src_roots", ("src",))
    tc, eag = raw.get("include_type_checking", False), raw.get("eager_only", False)
    return PythonGraphParams(scope, roots, raw.get("package_prefix", ""), tc, eag)


def _build_py(store: FactReader, params: PythonGraphParams) -> RelationGraph:
    recs, nf = [], {}
    for entry, fact in python_module_facts(store, params.scope):
        if (m := _match_root(entry.rel_path, params.src_roots)) is None:
            continue
        rdir, inner = m
        pts = list(PurePosixPath(inner).with_suffix("").parts)
        if pts and pts[-1] == "__init__":
            pts.pop()
        mod, pfx = ".".join(pts), params.package_prefix
        if not pts or (pfx and mod != pfx and not mod.startswith(f"{pfx}.")):
            continue
        nf.setdefault(mod, []).append(entry.rel_path)
        recs.append((mod, rdir, fact))

    nodes, stdlib, edges = frozenset(nf), sys.stdlib_module_names, []
    for mod, rdir, fact in recs:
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
            base, members = resolve_import_base_and_members(imp, fact.rel_path, rdir or None)

            def emit(dst: str, internal: bool, syms: str = "") -> None:
                a: dict[str, str | bool] = {
                    "internal": internal,
                    "stdlib": dst.split(".", 1)[0] in stdlib,
                    "eager": imp.eager,
                    "in_type_checking": imp.in_type_checking,
                }
                if syms:
                    a["symbols"] = syms
                edges.append(Edge(mod, dst, kind, fact.rel_path, imp.line, imp.col, a))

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
        any_a = {
            "internal": False,
            "stdlib": True,
            "eager": True,
            "in_type_checking": False,
            "symbols": "typing.Any",
        }
        for ln, col in fact.typing_any_refs:
            edges.append(Edge(mod, "typing.Any", "symbol_ref", fact.rel_path, ln, col, any_a))
    return RelationGraph(
        "python", nodes, {k: tuple(sorted(v)) for k, v in nf.items()}, tuple(edges)
    )


@dataclass(frozen=True, slots=True)
class CppGraphParams:
    scope: FileScope | None = None
    include_roots: tuple[str, ...] = ()
    include_kinds: tuple[str, ...] = _CPP_KINDS


def _parse_cpp(raw: Mapping[str, Any], scope: FileScope | None) -> CppGraphParams:
    _validate(raw, {"include_roots", "include_kinds"}, "cpp", {})
    kinds = _str_tuple(raw, "include_kinds", _CPP_KINDS, _CPP_KINDS)
    return CppGraphParams(scope, _str_tuple(raw, "include_roots", ()), kinds)


def _build_cpp(store: FactReader, params: CppGraphParams) -> RelationGraph:
    entries, sdirs = store.facts(CPP_MODULE, params.scope), sorted(store.inventory.dirs)
    roots_l: list[str] = []
    for raw_r in params.include_roots:
        nr = normalize_rel_path(raw_r)
        is_g = any(c in nr for c in "*?[")
        roots_l.extend([d for d in sdirs if match_posix_glob(d, nr)] if is_g else [nr])
    roots, allowed = tuple(dict.fromkeys(roots_l)), set(params.include_kinds)
    nodes, edges = frozenset(e.rel_path for e, _ in entries), []
    for entry, fact in entries:
        rp = entry.rel_path
        for inc in fact.includes:
            kk = "macro" if inc.is_macro else ("system" if inc.is_system else "local")
            if kk not in allowed:
                continue
            dst, ok = (
                (f"<macro:{inc.header}>", False)
                if inc.is_macro
                else resolve_cpp_include(inc.header, rp, inc.is_system, roots, store.inventory)
            )
            a: dict[str, str | bool] = {
                "internal": ok,
                "raw": inc.header,
                "is_system": inc.is_system,
                "is_macro": inc.is_macro,
            }
            edges.append(Edge(rp, dst, f"include_{kk}", rp, inc.line, attrs=a))
    return RelationGraph("cpp", nodes, {p: (p,) for p in nodes}, tuple(edges))


@dataclass(frozen=True, slots=True)
class PyprojectGraphParams:
    scope: FileScope | None = None
    edge_kinds: tuple[str, ...] = _PYP_KINDS


def _parse_pyp(raw: Mapping[str, Any], scope: FileScope | None) -> PyprojectGraphParams:
    _validate(raw, {"edge_kinds"}, "pyproject", {})
    return PyprojectGraphParams(scope, _str_tuple(raw, "edge_kinds", _PYP_KINDS, _PYP_KINDS))


def _nested(data: Any, *keys: str) -> Any:
    for k in keys:
        data = data.get(k) if isinstance(data, Mapping) else None
    return data


def _build_pyp(store: FactReader, params: PyprojectGraphParams) -> RelationGraph:
    parsed, nf = [], {}
    for entry in store.iter_files(params.scope, suffixes=("pyproject.toml",)):
        if PurePosixPath(entry.rel_path).name != "pyproject.toml":
            continue
        if not isinstance(data := store.fact(TOML_DOC, entry.rel_path).data, Mapping):
            continue
        rn = _nested(data, "project", "name")
        node = normalize_pep503(rn) if isinstance(rn, str) and rn.strip() else entry.rel_path
        nf.setdefault(node, []).append(entry.rel_path)
        parsed.append((node, entry.rel_path, data))
    nodes, allowed, edges = frozenset(nf), set(params.edge_kinds), []

    def add(node: str, rel: str, specs: Any, kind: str, **ex: str) -> None:
        for s in specs if isinstance(specs, list) else ():
            if isinstance(s, str) and (dst := normalize_pep503(s)):
                a: dict[str, str | bool] = {"internal": dst in nodes, "raw": s, **ex}
                edges.append(Edge(node, dst, kind, rel, attrs=a))

    for node, rel, data in parsed:
        if "dep_runtime" in allowed:
            add(node, rel, _nested(data, "project", "dependencies"), "dep_runtime")
        opt = _nested(data, "project", "optional-dependencies")
        if "dep_optional" in allowed and isinstance(opt, Mapping):
            for k in sorted(opt):
                add(node, rel, opt[k], "dep_optional", extra=str(k))
        if "dep_group" in allowed and isinstance(grps := data.get("dependency-groups"), Mapping):
            for k in sorted(grps):
                add(node, rel, grps[k], "dep_group", group=str(k))
        ms = _nested(data, "tool", "uv", "workspace", "members")
        if "workspace_member" in allowed and isinstance(ms, list):
            for m in ms:
                if isinstance(m, str):
                    edges.append(
                        Edge(node, m, "workspace_member", rel, attrs={"internal": False, "raw": m})
                    )
    return RelationGraph(
        "pyproject", nodes, {k: tuple(sorted(v)) for k, v in nf.items()}, tuple(edges)
    )


PYTHON_GRAPH_QUERY = Query("graph.python", _build_py, ("python.module",))
CPP_GRAPH_QUERY = Query("graph.cpp", _build_cpp, ("cpp.module",))
PYPROJECT_GRAPH_QUERY = Query("graph.pyproject", _build_pyp, ("structured.toml",))

PYTHON_GRAPH_SOURCE = GraphSource("python", PYTHON_GRAPH_QUERY, _parse_py)
CPP_GRAPH_SOURCE = GraphSource("cpp", CPP_GRAPH_QUERY, _parse_cpp)
PYPROJECT_GRAPH_SOURCE = GraphSource("pyproject", PYPROJECT_GRAPH_QUERY, _parse_pyp)
BUILTIN_GRAPH_SOURCES = (PYTHON_GRAPH_SOURCE, CPP_GRAPH_SOURCE, PYPROJECT_GRAPH_SOURCE)
