"""Shared Python AST extractor and derived Python module facts (stdlib only)."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import io
from pathlib import PurePosixPath
import tokenize
from typing import Any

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
    enclosing_function: str | None = None
    literal_kwargs: tuple[tuple[str, Any], ...] = ()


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


def _is_tc(expr: ast.expr, typing_aliases: set[str]) -> bool:
    if isinstance(expr, ast.Name):
        return expr.id == "TYPE_CHECKING"
    if isinstance(expr, ast.Attribute) and expr.attr == "TYPE_CHECKING":
        return isinstance(expr.value, ast.Name) and expr.value.id in (typing_aliases | {"typing"})
    if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.And):
        return any(_is_tc(v, typing_aliases) for v in expr.values)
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


def _eval_literal(expr: ast.expr) -> tuple[bool, Any]:
    if isinstance(expr, ast.Constant):
        return True, expr.value
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
        ok, val = _eval_literal(expr.operand)
        if ok and isinstance(val, (int, float, complex)) and not isinstance(val, bool):
            return True, (-val if isinstance(expr.op, ast.USub) else +val)
    return False, None


def _literal_kwargs(call: ast.Call) -> tuple[tuple[str, Any], ...]:
    items: list[tuple[str, Any]] = []
    for kw in call.keywords:
        if kw.arg:
            ok, val = _eval_literal(kw.value)
            if ok:
                items.append((kw.arg, val))
    return tuple(items)


def _query_python_module(store: FactReader, rel_path: str) -> PythonModuleFact:
    ast_fact = store.fact(PYTHON_AST, rel_path)
    comments = _extract_comments(ast_fact.source)
    if ast_fact.tree is None:
        return PythonModuleFact(
            ast_fact.rel_path, ast_fact.syntax_error, (), (), (), (), comments, ()
        )

    imports: list[PythonImport] = []
    classes: list[PythonClass] = []
    functions: list[PythonFunction] = []
    calls: list[PythonCall] = []
    strings: list[tuple[int, str]] = []
    typing_aliases: set[str] = set()
    any_refs: list[tuple[int, int, str]] = []

    def visit(
        node: ast.AST,
        eager: bool,
        in_tc: bool,
        scope_stack: tuple[str, ...],
        aliases: dict[str, str],
        enclosing_fn: str | None,
    ) -> None:
        if isinstance(node, ast.Import):
            ln, col = node.lineno, node.col_offset + 1
            for alias in node.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                aliases[bound] = alias.name if alias.asname else bound
                if alias.name in ("typing", "typing_extensions"):
                    typing_aliases.add(alias.asname or alias.name)
                imports.append(
                    PythonImport(
                        ln, col, alias.name, (), ((alias.name, alias.asname),), 0, eager, in_tc
                    )
                )
            return
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    aliases[alias.asname or alias.name] = (
                        f"{node.module}.{alias.name}" if node.module else alias.name
                    )
            names = tuple(a.name for a in node.names)
            pairs = tuple((a.name, a.asname) for a in node.names)
            imports.append(
                PythonImport(
                    node.lineno,
                    node.col_offset + 1,
                    node.module,
                    names,
                    pairs,
                    node.level,
                    eager,
                    in_tc,
                )
            )
            return
        if isinstance(node, ast.Call) and (callee := _dotted(node.func)):
            head, sep, tail = callee.partition(".")
            resolved = (
                callee
                if callee.startswith(".") or head not in aliases
                else f"{aliases[head]}{sep}{tail}"
            )
            calls.append(
                PythonCall(
                    node.lineno,
                    node.col_offset + 1,
                    callee,
                    resolved,
                    eager,
                    in_tc,
                    enclosing_fn,
                    _literal_kwargs(node),
                )
            )
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "Any"
            and isinstance(node.value, ast.Name)
        ):
            any_refs.append((node.lineno, node.col_offset + 1, node.value.id))
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            strings.append((node.lineno, node.value))
            return
        if isinstance(node, ast.ClassDef):
            bases = tuple(ast.unparse(b) for b in node.bases)
            decs = tuple(ast.unparse(d) for d in node.decorator_list)
            classes.append(PythonClass(node.lineno, node.name, bases, decs))
            cls_aliases, cls_scope = dict(aliases), (*scope_stack, node.name)
            for child in ast.iter_child_nodes(node):
                visit(child, eager, in_tc, cls_scope, cls_aliases, enclosing_fn)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            decs = tuple(ast.unparse(d) for d in node.decorator_list)
            qualname = ".".join((*scope_stack, node.name))
            is_async = isinstance(node, ast.AsyncFunctionDef)
            functions.append(PythonFunction(node.lineno, node.name, qualname, is_async, decs))
            args = node.args
            all_args = (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg)
            header = (*node.decorator_list, *args.defaults, *args.kw_defaults, node.returns)
            for expr in (*header, *(x.annotation for x in all_args if x)):
                if expr is not None:
                    visit(expr, eager, in_tc, scope_stack, aliases, enclosing_fn)
            fn_aliases, fn_scope = dict(aliases), (*scope_stack, node.name)
            for stmt in node.body:
                visit(stmt, False, in_tc, fn_scope, fn_aliases, qualname)
            return
        if isinstance(node, ast.Lambda):
            for child in ast.iter_child_nodes(node):
                visit(child, False, in_tc, scope_stack, dict(aliases), enclosing_fn)
            return
        if isinstance(node, ast.If):
            visit(node.test, eager, in_tc, scope_stack, aliases, enclosing_fn)
            pos, test = _is_tc(node.test, typing_aliases), node.test
            is_not = isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
            if pos or (is_not and _is_tc(test.operand, typing_aliases)):
                tc_branch, live_branch = (
                    (node.body, node.orelse) if pos else (node.orelse, node.body)
                )
                for stmt in tc_branch:
                    visit(stmt, False, True, scope_stack, aliases, enclosing_fn)
                for stmt in live_branch:
                    visit(stmt, eager, in_tc, scope_stack, aliases, enclosing_fn)
                return
        for child in ast.iter_child_nodes(node):
            visit(child, eager, in_tc, scope_stack, aliases, enclosing_fn)

    visit(ast_fact.tree, True, False, (), {}, None)
    resolved_any = tuple(sorted((ln, col) for ln, col, name in any_refs if name in typing_aliases))
    return PythonModuleFact(
        ast_fact.rel_path,
        None,
        tuple(sorted(imports, key=lambda x: (x.line, x.col))),
        tuple(sorted(classes, key=lambda x: (x.line, x.name))),
        tuple(sorted(functions, key=lambda x: (x.line, x.qualname))),
        tuple(sorted(calls, key=lambda x: (x.line, x.col))),
        comments,
        tuple(strings),
        resolved_any,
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
