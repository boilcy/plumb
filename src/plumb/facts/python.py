"""Shared Python AST extractor and derived Python module facts (stdlib only)."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import io
from pathlib import PurePosixPath
import tokenize

from plumb.core.model import Extractor, FactReader, FileEntry, FileScope, Inventory, Query


@dataclass(frozen=True, slots=True)
class PythonAstFact:
    rel_path: str
    source: str
    tree: ast.Module | None
    syntax_error: str | None


@dataclass(frozen=True, slots=True)
class PythonImport:
    line: int
    col: int
    module: str | None
    names: tuple[str, ...]
    aliases: tuple[tuple[str, str | None], ...]
    level: int
    eager: bool
    in_type_checking: bool


@dataclass(frozen=True, slots=True)
class PythonClass:
    line: int
    name: str
    bases: tuple[str, ...]
    decorators: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PythonFunction:
    line: int
    name: str
    qualname: str
    is_async: bool
    decorators: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PythonCall:
    line: int
    col: int
    callee: str
    resolved: str
    eager: bool
    in_type_checking: bool


@dataclass(frozen=True, slots=True)
class PythonComment:
    line: int
    col: int
    text: str


@dataclass(frozen=True, slots=True)
class PythonModuleFact:
    rel_path: str
    syntax_error: str | None
    imports: tuple[PythonImport, ...]
    classes: tuple[PythonClass, ...]
    functions: tuple[PythonFunction, ...]
    calls: tuple[PythonCall, ...]
    comments: tuple[PythonComment, ...]
    string_constants: tuple[tuple[int, str], ...]
    typing_any_refs: tuple[tuple[int, int], ...] = ()


def _extract_python_ast(entry: FileEntry, _inventory: Inventory) -> PythonAstFact:
    raw = entry.read_bytes()
    try:
        enc, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
    except (SyntaxError, LookupError):
        enc = "utf-8"
    src = raw.decode(enc, errors="replace")
    try:
        return PythonAstFact(entry.rel_path, src, ast.parse(src, entry.rel_path), None)
    except SyntaxError as exc:
        msg = exc.msg or str(exc)
        err = f"{msg} (line {exc.lineno})" if exc.lineno is not None else msg
        return PythonAstFact(entry.rel_path, src, None, err)


def _extract_comments(source: str) -> tuple[PythonComment, ...]:
    out: list[PythonComment] = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(source).readline):
            if t.type == tokenize.COMMENT:
                out.append(PythonComment(t.start[0], t.start[1] + 1, t.string))
    except (tokenize.TokenError, IndentationError):
        pass
    return tuple(sorted(out, key=lambda c: (c.line, c.col)))


def _is_tc(expr: ast.expr, aliases: set[str]) -> bool:
    if isinstance(expr, ast.Name):
        return expr.id == "TYPE_CHECKING"
    if isinstance(expr, ast.Attribute) and expr.attr == "TYPE_CHECKING":
        return isinstance(expr.value, ast.Name) and expr.value.id in (aliases | {"typing"})
    if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.And):
        return any(_is_tc(v, aliases) for v in expr.values)
    return False


def _dotted(expr: ast.expr) -> str:
    parts: list[str] = []
    cur: ast.expr = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        return ".".join((cur.id, *reversed(parts)))
    return f".{parts[0]}" if parts else ""


def _query_python_module(store: FactReader, rel_path: str) -> PythonModuleFact:
    af = store.fact(PYTHON_AST, rel_path)
    comments = _extract_comments(af.source)
    if af.tree is None:
        return PythonModuleFact(af.rel_path, af.syntax_error, (), (), (), (), comments, ())

    imps, clss, fns, calls = [], [], [], []
    strs, t_als, any_refs = [], set(), []

    def visit(n: ast.AST, eager: bool, tc: bool, sc: tuple[str, ...], als: dict[str, str]) -> None:
        if isinstance(n, ast.Import):
            ln, col = n.lineno, n.col_offset + 1
            for a in n.names:
                b = a.asname or a.name.split(".", 1)[0]
                als[b] = a.name if a.asname else b
                if a.name in ("typing", "typing_extensions"):
                    t_als.add(a.asname or a.name)
                imps.append(PythonImport(ln, col, a.name, (), ((a.name, a.asname),), 0, eager, tc))
            return
        if isinstance(n, ast.ImportFrom):
            for a in n.names:
                if a.name != "*":
                    als[a.asname or a.name] = f"{n.module}.{a.name}" if n.module else a.name
            nms = tuple(a.name for a in n.names)
            prs = tuple((a.name, a.asname) for a in n.names)
            imp = PythonImport(n.lineno, n.col_offset + 1, n.module, nms, prs, n.level, eager, tc)
            imps.append(imp)
            return
        if isinstance(n, ast.Call) and (cal := _dotted(n.func)):
            hd, sep, tl = cal.partition(".")
            res = cal if cal.startswith(".") or hd not in als else f"{als[hd]}{sep}{tl}"
            calls.append(PythonCall(n.lineno, n.col_offset + 1, cal, res, eager, tc))
        if isinstance(n, ast.Attribute) and n.attr == "Any" and isinstance(n.value, ast.Name):
            any_refs.append((n.lineno, n.col_offset + 1, n.value.id))
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            strs.append((n.lineno, n.value))
            return
        if isinstance(n, ast.ClassDef):
            bs = tuple(ast.unparse(b) for b in n.bases)
            ds = tuple(ast.unparse(d) for d in n.decorator_list)
            clss.append(PythonClass(n.lineno, n.name, bs, ds))
            ca, cs = dict(als), (*sc, n.name)
            for ch in ast.iter_child_nodes(n):
                visit(ch, eager, tc, cs, ca)
            return
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            ds = tuple(ast.unparse(d) for d in n.decorator_list)
            qn, is_a = ".".join((*sc, n.name)), isinstance(n, ast.AsyncFunctionDef)
            fns.append(PythonFunction(n.lineno, n.name, qn, is_a, ds))
            a = n.args
            aa = (*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg)
            hdr = (*n.decorator_list, *a.defaults, *a.kw_defaults, n.returns)
            for e in (*hdr, *(x.annotation for x in aa if x)):
                if e is not None:
                    visit(e, eager, tc, sc, als)
            fa, fs = dict(als), (*sc, n.name)
            for stmt in n.body:
                visit(stmt, False, tc, fs, fa)
            return
        if isinstance(n, ast.Lambda):
            for ch in ast.iter_child_nodes(n):
                visit(ch, False, tc, sc, dict(als))
            return
        if isinstance(n, ast.If):
            visit(n.test, eager, tc, sc, als)
            pos, t = _is_tc(n.test, t_als), n.test
            is_not = isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.Not)
            if pos or (is_not and _is_tc(t.operand, t_als)):
                tb, lb = (n.body, n.orelse) if pos else (n.orelse, n.body)
                for s in tb:
                    visit(s, False, True, sc, als)
                for s in lb:
                    visit(s, eager, tc, sc, als)
                return
        for ch in ast.iter_child_nodes(n):
            visit(ch, eager, tc, sc, als)

    visit(af.tree, True, False, (), {})
    t_any = tuple(sorted((ln, col) for ln, col, nm in any_refs if nm in t_als))
    return PythonModuleFact(
        af.rel_path,
        None,
        tuple(sorted(imps, key=lambda x: (x.line, x.col))),
        tuple(sorted(clss, key=lambda x: (x.line, x.name))),
        tuple(sorted(fns, key=lambda x: (x.line, x.qualname))),
        tuple(sorted(calls, key=lambda x: (x.line, x.col))),
        comments,
        tuple(strs),
        t_any,
    )


def resolve_import_base_and_members(
    imp: PythonImport, rel_path: str, src_root: str | None = None
) -> tuple[str | None, list[str]]:
    """Resolve an absolute or relative import into ``(base_module, member_targets)``."""
    if imp.level == 0:
        base = imp.module or ""
    else:
        rel, nr = rel_path.strip("/"), (src_root.strip("/") if src_root else "")
        inner = rel[len(nr) + 1 :] if nr and nr != "." and rel.startswith(f"{nr}/") else rel
        pkg = PurePosixPath(inner).parent.parts
        if imp.level - 1 > len(pkg):
            return None, []
        pfx = pkg[: len(pkg) - (imp.level - 1)]
        base = ".".join((*pfx, imp.module)) if imp.module else ".".join(pfx)
    return (base or None), [f"{base}.{m}" if base else m for m in imp.names if m != "*"]


def python_module_facts(
    store: FactReader, scope: FileScope | None = None
) -> list[tuple[FileEntry, PythonModuleFact]]:
    entries = store.iter_files(scope, suffixes=(".py",))
    return [(e, store.query(PYTHON_MODULE, e.rel_path)) for e in entries]


PYTHON_AST = Extractor("python.ast", _extract_python_ast, (".py",))
PYTHON_MODULE = Query("python.module", _query_python_module, ("python.ast",))
