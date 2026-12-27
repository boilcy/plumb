"""Python AST and tokenize fact extractor with zero third-party dependencies."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import io
from pathlib import PurePosixPath
import tokenize

from plumb.core.engine import extractor
from plumb.core.types import FileEntry, Inventory


@dataclass(frozen=True, slots=True)
class PythonImport:
    """Single parsed Python import statement (one per alias for `import`, one per `from`)."""

    line: int
    col: int
    module: str | None
    names: tuple[str, ...]
    level: int
    eager: bool
    in_type_checking: bool


@dataclass(frozen=True, slots=True)
class PythonClass:
    """Parsed Python class definition with unparsed base expressions."""

    line: int
    name: str
    bases: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PythonComment:
    """Single tokenized `#` comment in a Python source file."""

    line: int
    col: int
    text: str


@dataclass(frozen=True, slots=True)
class PythonModuleFact:
    """Immutable per-file facts extracted from a single `.py` module."""

    rel_path: str
    syntax_error: str | None
    imports: tuple[PythonImport, ...]
    classes: tuple[PythonClass, ...]
    comments: tuple[PythonComment, ...]
    string_constants: tuple[tuple[int, str], ...]
    has_dunder_all: bool
    typing_any_refs: tuple[tuple[int, int, str], ...] = ()


def _is_type_checking_expr(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Name) and expr.id == "TYPE_CHECKING":
        return True
    if (
        isinstance(expr, ast.Attribute)
        and expr.attr == "TYPE_CHECKING"
        and isinstance(expr.value, ast.Name)
        and expr.value.id == "typing"
    ):
        return True
    if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.And):
        return any(_is_type_checking_expr(v) for v in expr.values)
    return False


def _is_negated_type_checking_expr(expr: ast.expr) -> bool:
    return (
        isinstance(expr, ast.UnaryOp)
        and isinstance(expr.op, ast.Not)
        and _is_type_checking_expr(expr.operand)
    )


def _assigns_dunder_all(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Assign):
        return any(isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets)
    if isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
        return isinstance(stmt.target, ast.Name) and stmt.target.id == "__all__"
    return False


def _decode_source(entry: FileEntry) -> str:
    raw = entry.read_bytes()
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
    except (SyntaxError, LookupError):
        encoding = "utf-8"
    return raw.decode(encoding, errors="replace")


def _extract_comments(source: str) -> tuple[PythonComment, ...]:
    comments: list[PythonComment] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                comments.append(
                    PythonComment(
                        line=tok.start[0],
                        col=tok.start[1] + 1,
                        text=tok.string,
                    )
                )
    except (tokenize.TokenError, IndentationError):
        pass
    comments.sort(key=lambda c: (c.line, c.col))
    return tuple(comments)


def _extract_python_module(entry: FileEntry, _inventory: Inventory) -> PythonModuleFact:
    source = _decode_source(entry)
    comments = _extract_comments(source)

    try:
        tree = ast.parse(source, filename=entry.rel_path)
    except SyntaxError as exc:
        msg = exc.msg or str(exc)
        err = f"{msg} (line {exc.lineno})" if exc.lineno is not None else msg
        return PythonModuleFact(
            rel_path=entry.rel_path,
            syntax_error=err,
            imports=(),
            classes=(),
            comments=comments,
            string_constants=(),
            has_dunder_all=False,
        )

    imports: list[PythonImport] = []
    classes: list[PythonClass] = []
    string_constants: list[tuple[int, str]] = []
    typing_aliases: set[str] = set()
    any_attr_candidates: list[tuple[int, int, str]] = []
    has_dunder_all = False

    def visit(
        node: ast.AST,
        *,
        eager: bool,
        in_type_checking: bool,
        in_class: bool = False,
    ) -> None:
        nonlocal has_dunder_all

        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("typing", "typing_extensions"):
                    typing_aliases.add(alias.asname or alias.name)
                imports.append(
                    PythonImport(
                        line=node.lineno,
                        col=node.col_offset + 1,
                        module=alias.name,
                        names=(),
                        level=0,
                        eager=eager,
                        in_type_checking=in_type_checking,
                    )
                )
            return

        if isinstance(node, ast.ImportFrom):
            imports.append(
                PythonImport(
                    line=node.lineno,
                    col=node.col_offset + 1,
                    module=node.module,
                    names=tuple(alias.name for alias in node.names),
                    level=node.level,
                    eager=eager,
                    in_type_checking=in_type_checking,
                )
            )
            return

        if isinstance(node, ast.Attribute):
            if node.attr == "Any" and isinstance(node.value, ast.Name):
                any_attr_candidates.append((node.lineno, node.col_offset + 1, node.value.id))

        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            string_constants.append((node.lineno, node.value))
            return

        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            if eager and not in_type_checking and not in_class and _assigns_dunder_all(node):
                has_dunder_all = True

        if isinstance(node, ast.ClassDef):
            classes.append(
                PythonClass(
                    line=node.lineno,
                    name=node.name,
                    bases=tuple(ast.unparse(base) for base in node.bases),
                )
            )
            for child in ast.iter_child_nodes(node):
                visit(
                    child,
                    eager=eager,
                    in_type_checking=in_type_checking,
                    in_class=True,
                )
            return

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for child in ast.iter_child_nodes(node):
                visit(child, eager=False, in_type_checking=in_type_checking, in_class=in_class)
            return

        if isinstance(node, ast.If):
            visit(node.test, eager=eager, in_type_checking=in_type_checking, in_class=in_class)
            if _is_type_checking_expr(node.test):
                for stmt in node.body:
                    visit(stmt, eager=False, in_type_checking=True, in_class=in_class)
                for stmt in node.orelse:
                    visit(stmt, eager=eager, in_type_checking=in_type_checking, in_class=in_class)
                return
            if _is_negated_type_checking_expr(node.test):
                for stmt in node.body:
                    visit(stmt, eager=eager, in_type_checking=in_type_checking, in_class=in_class)
                for stmt in node.orelse:
                    visit(stmt, eager=False, in_type_checking=True, in_class=in_class)
                return

        for child in ast.iter_child_nodes(node):
            visit(child, eager=eager, in_type_checking=in_type_checking, in_class=in_class)

    visit(tree, eager=True, in_type_checking=False, in_class=False)

    imports.sort(key=lambda imp: (imp.line, imp.col))
    classes.sort(key=lambda cls: (cls.line, cls.name))
    typing_any_refs = sorted(
        (line, col, f"{alias}.Any")
        for line, col, alias in any_attr_candidates
        if alias in typing_aliases
    )

    return PythonModuleFact(
        rel_path=entry.rel_path,
        syntax_error=None,
        imports=tuple(imports),
        classes=tuple(classes),
        comments=comments,
        string_constants=tuple(string_constants),
        has_dunder_all=has_dunder_all,
        typing_any_refs=tuple(typing_any_refs),
    )


def resolve_import_base_and_members(
    imp: PythonImport,
    rel_path: str,
    src_root: str | None = None,
) -> tuple[str | None, list[str]]:
    """Resolve an import into ``(base_module, member_targets)`` against ``src_root``."""
    if imp.level == 0:
        base = imp.module or ""
    else:
        norm_rel = rel_path.strip("/")
        if src_root is not None:
            norm_root = src_root.strip("/")
            if norm_root and norm_root != "." and norm_rel.startswith(f"{norm_root}/"):
                inner = norm_rel[len(norm_root) + 1 :]
            else:
                inner = norm_rel
        else:
            inner = norm_rel

        package_parts = PurePosixPath(inner).parent.parts
        up = imp.level - 1
        if up > len(package_parts):
            return None, []
        prefix_parts = package_parts[: len(package_parts) - up]
        if imp.module:
            base = ".".join((*prefix_parts, imp.module))
        else:
            base = ".".join(prefix_parts)

    members = [f"{base}.{name}" if base else name for name in imp.names if name != "*"]
    return (base or None), members


def resolve_import_targets(
    imp: PythonImport,
    rel_path: str,
    src_root: str | None = None,
) -> list[str]:
    """Resolve an absolute or relative PythonImport into fully-qualified module/member names."""
    base, members = resolve_import_base_and_members(imp, rel_path, src_root=src_root)
    if members:
        return members
    if base is not None:
        return [base]
    return []


PYTHON_MODULE_EXTRACTOR = extractor(
    "python.module",
    version="1",
    suffixes=(".py",),
)(_extract_python_module)
