"""Comprehensive unit tests for Plumb v0.3.0 Wave 1 (L1 core primitives & L2 facts layer)."""

from __future__ import annotations

import ast
from collections.abc import Hashable
from pathlib import Path
import sys
from types import MappingProxyType, SimpleNamespace
from typing import Any

import pytest

from plumb.core.gitignore import (
    could_match_descendant,
    evaluate_rules,
    has_possible_reinclusion,
    matches_rule,
    parse_ignore_lines,
)
from plumb.core.glob import (
    PlumbConfigError,
    compile_posix_glob,
    match_posix_glob,
    normalize_rel_path,
)
from plumb.core.graph import (
    Edge,
    RelationGraph,
    find_cycles,
    project_graph,
    shortest_path,
    tarjan_scc,
)
from plumb.core.model import (
    BaselineEntry,
    Diagnostic,
    Extractor,
    FileEntry,
    FileScope,
    Inventory,
    PlumbConfigError as ModelConfigError,
    Query,
    Rule,
    RuleStats,
    RunResult,
    Suppression,
    ViolationBaseline,
)
from plumb.facts.cpp import (
    CPP_MODULE,
    CPP_SUFFIXES,
    CppClass,
    CppInclude,
    CppModuleFact,
    _get_tree_sitter_parser,
    extract_cpp_lexical,
    extract_cpp_with_tree_sitter,
    resolve_cpp_include,
    sanitize_cpp,
)
from plumb.facts.graphs import (
    BUILTIN_GRAPH_SOURCES,
    CPP_GRAPH_QUERY,
    CPP_GRAPH_SOURCE,
    PYPROJECT_GRAPH_QUERY,
    PYPROJECT_GRAPH_SOURCE,
    PYTHON_GRAPH_QUERY,
    PYTHON_GRAPH_SOURCE,
    CppGraphParams,
    PyprojectGraphParams,
    PythonGraphParams,
    normalize_pep503,
)
from plumb.facts.justfile import JUSTFILE, JustRecipe, extract_justfile
from plumb.facts.markdown import (
    MARKDOWN,
    MarkdownCodeSpan,
    MarkdownFence,
    MarkdownLink,
    extract_markdown,
    iter_markdown_lines,
)
from plumb.facts.python import (
    PYTHON_AST,
    PYTHON_MODULE,
    PythonCall,
    PythonClass,
    PythonFunction,
    PythonImport,
    python_module_facts,
    resolve_import_base_and_members,
)
from plumb.facts.structured import JSON_DOC, TOML_DOC, YAML_DOC


def _build_inventory(
    tmp_path: Path,
    files: dict[str, str | bytes],
    *,
    sparse_roots: tuple[str, ...] = (),
    partial: bool = False,
) -> Inventory:
    entries: list[FileEntry] = []
    dirs: set[str] = set()
    for rel, content in sorted(files.items()):
        norm = normalize_rel_path(rel)
        abs_path = tmp_path / norm
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            abs_path.write_bytes(content)
        else:
            abs_path.write_text(content, encoding="utf-8")
        entries.append(FileEntry(norm, abs_path, abs_path.suffix.lower(), abs_path.stat().st_size))
        parts = norm.split("/")[:-1]
        for idx in range(1, len(parts) + 1):
            dirs.add("/".join(parts[:idx]))
    by_path = {e.rel_path: e for e in entries}
    return Inventory(
        tmp_path,
        tuple(entries),
        by_path,
        frozenset(dirs),
        sparse_roots=sparse_roots,
        partial=partial,
    )


class _MiniFactReader:
    """Minimal L1 FactReader test double for exercising L2 facts without v0.2 engine."""

    def __init__(self, inv: Inventory) -> None:
        self._inv = inv
        self._fact_cache: dict[tuple[str, str], Any] = {}
        self._query_cache: dict[tuple[str, Hashable], Any] = {}
        self.extract_calls: dict[str, int] = {}
        self.inspected: set[str] = set()

    @property
    def inventory(self) -> Inventory:
        return self._inv

    def record_inspected(self, rel_path: str) -> None:
        self.inspected.add(normalize_rel_path(rel_path))

    def iter_files(
        self, scope: FileScope | None = None, *, suffixes: tuple[str, ...] = ()
    ) -> list[FileEntry]:
        entries = self._inv.iter_files(scope, suffixes=suffixes)
        self.inspected.update(e.rel_path for e in entries)
        return entries

    def fact(self, ext: Extractor[Any] | str, rel_path: str) -> Any:
        assert isinstance(ext, Extractor)
        norm = normalize_rel_path(rel_path)
        self.inspected.add(norm)
        key = (ext.id, norm)
        if key not in self._fact_cache:
            entry = self._inv.get(norm)
            assert entry is not None, f"missing {norm}"
            self.extract_calls[ext.id] = self.extract_calls.get(ext.id, 0) + 1
            self._fact_cache[key] = ext.fn(entry, self._inv)
        return self._fact_cache[key]

    def facts(
        self,
        ext: Extractor[Any] | str,
        scope: FileScope | None = None,
        *,
        suffixes: tuple[str, ...] = (),
    ) -> list[tuple[FileEntry, Any]]:
        assert isinstance(ext, Extractor)
        sfx = suffixes or ext.suffixes
        return [(e, self.fact(ext, e.rel_path)) for e in self.iter_files(scope, suffixes=sfx)]

    def query(self, q: Query[Any, Any] | str, params: Hashable) -> Any:
        assert isinstance(q, Query)
        key = (q.id, params)
        if key not in self._query_cache:
            self._query_cache[key] = q.fn(self, params)
        return self._query_cache[key]


# --- 1. core/glob.py ---


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", ""),
        (".", ""),
        ("/", ""),
        ("./src/a.py", "src/a.py"),
        ("src\\sub\\a.py", "src/sub/a.py"),
        ("/src//sub/./a.py/", "src/sub/a.py"),
    ],
)
def test_normalize_rel_path(raw: str, expected: str) -> None:
    assert normalize_rel_path(raw) == expected


@pytest.mark.parametrize(
    ("path", "pattern", "expected"),
    [
        ("a/b/c.py", "**/*.py", True),
        ("root.py", "**/*.py", True),
        ("packages/foo/bar.py", "packages/**/*.py", True),
        ("packages/bar.py", "packages/**/*.py", True),
        ("tools/bar.py", "packages/**/*.py", False),
        ("tasks/t1/pyproject.toml", "tasks/*/pyproject.toml", True),
        ("tasks/t1/sub/pyproject.toml", "tasks/*/pyproject.toml", False),
        ("a/b.py", "a/*.py", True),
        ("a/x/b.py", "a/*.py", False),
        ("a/x/y/b.py", "a/**/b.py", True),
        ("a/b.py", "a/**/b.py", True),
        ("foo", "foo/**", False),
        ("foobar", "foo/**", False),
        ("foo/a.py", "foo/**", True),
        ("foo/a/b.py", "foo/**", True),
        ("x/y", "x?y", False),
        ("xby", "x?y", True),
        ("x/y", "x[!a]y", False),
        ("x/y", "x[^a]y", False),
        ("xby", "x[!a]y", True),
        ("xay", "x[!a]y", False),
        ("5", "[!-a]", True),
        ("-", "[!-a]", False),
        ("b", "[!]a]", True),
        ("]", "[!]a]", False),
        ("a", "[\\]", False),
        ("\\", "[\\]", True),
        ("a", "[!\\]", True),
        ("/", "[!\\]", False),
        ("/", "[.-0]", False),
        (".", "[.-0]", True),
        ("a[b", "a[b", True),
        ("a.py", "", False),
    ],
)
def test_match_posix_glob_edge_cases(path: str, pattern: str, expected: bool) -> None:
    assert match_posix_glob(path, pattern) is expected


def test_compile_posix_glob_invalid_range_raises_config_error() -> None:
    with pytest.raises(PlumbConfigError, match="Invalid glob pattern"):
        compile_posix_glob("[z-a]")


# --- 2. core/model.py ---


def test_core_model_immutability_sparse_and_result(tmp_path: Path) -> None:
    assert ModelConfigError is PlumbConfigError
    inv = _build_inventory(
        tmp_path,
        {
            "packages/a/src/mod.py": "x = 1\n",
            "packages/a/tests/test_mod.py": "assert True\n",
            "packages/b/src/mod.py": "y = 2\n",
        },
        sparse_roots=("packages/a",),
    )
    assert isinstance(inv.by_path, MappingProxyType)
    with pytest.raises(TypeError):
        inv.by_path["x"] = inv.files[0]  # type: ignore[index]

    assert inv.get("./packages/a/src/mod.py") is not None
    assert inv.has_dir("packages/a/src")
    assert inv.has_dir("")
    assert inv.is_checked_out("packages/a/src/mod.py")
    assert not inv.is_checked_out("packages/b/src/mod.py")
    assert inv.scope_intersects_sparse(FileScope(under="packages"))
    assert inv.scope_intersects_sparse(FileScope(under="packages/a/src"))
    assert not inv.scope_intersects_sparse(FileScope(under="packages/b"))
    assert not inv.scope_intersects_sparse(FileScope(include_globs=("packages/b/**/*.py",)))
    assert inv.scope_intersects_sparse(FileScope(include_globs=("**/*.py",)))
    assert inv.scope_intersects_sparse(FileScope(include_globs=("packages/*/src/*.py",)))

    hits: set[str] = set()
    matched = inv.iter_files(
        FileScope(
            under="packages/a",
            exclude_globs=("packages/a/tests/**", "**/test_*.py", "packages/a/unused/**"),
        ),
        suffixes=(".py",),
        exclude_hits=hits,
    )
    assert [e.rel_path for e in matched] == ["packages/a/src/mod.py"]
    assert hits == {"packages/a/tests/**", "**/test_*.py"}
    assert inv.files[0].sha256() == inv.files[0].sha256()
    assert len(inv.files[0].sha256()) == 64

    diag_warn = Diagnostic("W001", "a.py", "warn msg", line=3, column=2, severity="warning")
    assert diag_warn.format_text() == "a.py:3:2: W001 warn msg"
    assert Suppression("W001", "*.py", "ok").matches(diag_warn)
    assert not Suppression("E001", "*.py", "no").matches(diag_warn)

    res = RunResult(
        repo_root=tmp_path,
        diagnostics=(diag_warn,),
        suppressed=(),
        unused_suppressions=(),
        rules_executed=("r1",),
        skipped_rules=(),
        files_scanned=3,
        rule_stats=(RuleStats("r1", "W001", 1, 1),),
        resolved_baseline=(BaselineEntry("W001", "a.py", "s", "fp", "m"),),
    )
    assert res.ok
    assert not res.failed("error")
    assert res.failed("warning")
    assert res.failed("note")
    with pytest.raises(PlumbConfigError, match="Invalid fail_on"):
        res.failed("fatal")  # type: ignore[arg-type]
    assert ViolationBaseline().schema_version == 2
    assert Rule("r", "C1", "d", (), lambda _s: ()).scope == "repo"


# --- 3. core/gitignore.py ---


def test_gitignore_parsing_escapes_anchoring_and_dir_only() -> None:
    rules = parse_ignore_lines(
        [
            "# comment",
            "   ",
            "*.pyc   ",
            "trailing\\   ",
            "\\#literal_hash",
            "\\!literal_bang",
            "build/",
            "/root_only.txt",
            "sub/anchored.py",
            "!build/keep/file.py",
        ],
        source=".gitignore",
        start_order=10,
    )
    assert [r.order for r in rules] == list(range(10, 18))

    r_pyc, r_space, r_hash, r_bang, r_build, r_root, r_sub, r_keep = rules
    assert matches_rule(r_pyc, "a/b.pyc", is_dir=False)
    assert matches_rule(r_space, "dir/trailing ", is_dir=False)
    assert not matches_rule(r_space, "dir/trailing", is_dir=False)
    assert matches_rule(r_hash, "#literal_hash", is_dir=False)
    assert matches_rule(r_bang, "sub/!literal_bang", is_dir=False)

    assert r_build.dir_only and not r_build.anchored
    assert matches_rule(r_build, "build", is_dir=True)
    assert matches_rule(r_build, "pkg/build", is_dir=True)
    assert not matches_rule(r_build, "build", is_dir=False)

    assert r_root.anchored
    assert matches_rule(r_root, "root_only.txt", is_dir=False)
    assert not matches_rule(r_root, "sub/root_only.txt", is_dir=False)

    assert r_sub.anchored
    assert matches_rule(r_sub, "sub/anchored.py", is_dir=False)
    assert not matches_rule(r_sub, "x/sub/anchored.py", is_dir=False)

    assert r_keep.negated and r_keep.anchored


def test_gitignore_could_match_descendant_and_ancestor_reinclusion() -> None:
    root_rules = parse_ignore_lines(["dir/", "other/"], source=".gitignore", start_order=1)
    toml_rules = parse_ignore_lines(
        ["!dir/sub/keep.py", "!nested/a**b/file.txt"], source="plumb.toml", start_order=100
    )
    nested_rules = parse_ignore_lines(
        ["!special.py"], source="pkg/sub/.gitignore", base_dir="pkg/sub", start_order=50
    )
    all_rules = [*root_rules, *nested_rules, *toml_rules]

    r_dir_ignore = root_rules[0]
    r_keep = toml_rules[0]
    r_mid_ds = toml_rules[1]
    r_nested = nested_rules[0]

    # Soundness: every ancestor of dir/sub/keep.py returns True; disjoint siblings return False.
    assert could_match_descendant(r_keep, "dir")
    assert could_match_descendant(r_keep, "dir/sub")
    assert not could_match_descendant(r_keep, "dir/other")
    assert not could_match_descendant(r_keep, "other")

    # Mid-segment '**' stays sound across arbitrary depth.
    assert could_match_descendant(r_mid_ds, "nested")
    assert could_match_descendant(r_mid_ds, "nested/ax")
    assert could_match_descendant(r_mid_ds, "nested/ax/y/z")

    # Nested .gitignore base_dir soundness.
    assert could_match_descendant(r_nested, "pkg")
    assert could_match_descendant(r_nested, "pkg/sub")
    assert could_match_descendant(r_nested, "pkg/sub/deep")
    assert not could_match_descendant(r_nested, "other")
    assert matches_rule(r_nested, "pkg/sub/deep/special.py", is_dir=False)
    assert not matches_rule(r_nested, "pkg/special.py", is_dir=False)

    # Full walk simulation: dir/ ignored, NOT pruned because !dir/sub/keep.py has higher order.
    ignored_dir, win_dir, _ = evaluate_rules(all_rules, "dir", is_dir=True)
    assert ignored_dir and win_dir == r_dir_ignore
    assert has_possible_reinclusion(all_rules, "dir", win_dir)
    assert has_possible_reinclusion(all_rules, "dir/sub", win_dir)
    assert not has_possible_reinclusion(all_rules, "dir/other", win_dir)

    ignored_keep, win_keep, trace = evaluate_rules(
        all_rules, "dir/sub/keep.py", is_dir=False, inherited=win_dir, record_trace=True
    )
    assert not ignored_keep and win_keep == r_keep
    assert any("re-include" in line for line in trace)

    ignored_drop, win_drop, _ = evaluate_rules(
        all_rules, "dir/sub/drop.py", is_dir=False, inherited=win_dir
    )
    assert ignored_drop and win_drop == r_dir_ignore


# --- 4. core/graph.py ---


def test_graph_tarjan_scc_iterative_deep_chain_and_cycle() -> None:
    depth = 1500
    chain = {f"n{i:04d}": [f"n{i + 1:04d}"] for i in range(depth)}
    sccs = tarjan_scc(chain)
    assert len(sccs) == depth + 1
    assert find_cycles(chain) == []

    ring = dict(chain)
    ring[f"n{depth:04d}"] = ["n0000"]
    ring_sccs = tarjan_scc(ring)
    assert len(ring_sccs) == 1
    assert len(ring_sccs[0]) == depth + 1
    cycles = find_cycles(ring)
    assert len(cycles) == 1
    assert cycles[0][0] == "n0000" and cycles[0][-1] == "n0000"
    assert len(cycles[0]) == depth + 2


def test_graph_find_cycles_shortest_path_and_project_graph() -> None:
    adj = {
        "a": ["b", "c"],
        "b": ["a"],
        "c": ["a"],
        "d": ["d"],
        "e": ["f"],
        "f": ["g"],
        "g": ["e"],
    }
    cycles = find_cycles(adj)
    assert cycles == [
        ("a", "b", "a"),
        ("a", "c", "a"),
        ("d", "d"),
        ("e", "f", "g", "e"),
    ]
    assert len(find_cycles(adj, max_cycles=2)) == 2
    assert find_cycles(adj, max_cycles=0) == []

    # Deterministic BFS shortest path picks lexicographically smallest branch.
    sp_adj = {"a": ["c", "b"], "b": ["d"], "c": ["d"], "d": ["z"]}
    assert shortest_path(sp_adj, ["a"], frozenset({"d"})) == ("a", "b", "d")
    assert shortest_path(sp_adj, ["a"], lambda n: n == "z") == ("a", "b", "d", "z")
    assert shortest_path(sp_adj, ["d"], frozenset({"a"})) is None
    assert shortest_path(sp_adj, ["a"], frozenset({"a"})) == ("a",)

    e1 = Edge("pkg.a.m1", "pkg.b.m1", "import_eager", "src/pkg/a/m1.py", 1, 1, {"internal": True})
    e2 = Edge("pkg.a.m2", "pkg.b.m2", "import_eager", "src/pkg/a/m2.py", 2, 1, {"internal": True})
    e_intra = Edge("pkg.a.m1", "pkg.a.m2", "import_eager", "src/pkg/a/m1.py", 3, 1)
    assert isinstance(e1.attrs, MappingProxyType)
    g = RelationGraph(
        "python",
        frozenset({"pkg.a.m1", "pkg.a.m2", "pkg.b.m1", "pkg.b.m2", "pkg.c.solo"}),
        {},
        (e1, e2, e_intra),
    )
    proj_adj, witnesses = project_graph(g, lambda n: ".".join(n.split(".")[:2]))
    assert proj_adj == {"pkg.a": {"pkg.b"}, "pkg.b": set(), "pkg.c": set()}
    assert witnesses == {("pkg.a", "pkg.b"): e1}


# --- 5. facts/python.py ---


def test_python_ast_single_parse_and_module_facts(tmp_path: Path) -> None:
    src = """\
# -*- coding: utf-8 -*-
import typing as t
import typing_extensions as te
import subprocess as sp
from pkg.sub import Alpha as A, Beta

if t.TYPE_CHECKING:
    import slow_dep

class Base:
    pass

@dec
class Child(Base):
    import class_eager_dep
    x: t.Any = 1

    async def run(self, y: te.Any) -> t.Any:
        import lazy_dep
        sp.run(["ls"])
        A()
        get_obj().execute()
        return "hello"

def outer():
    class LocalClass:
        import local_class_lazy
"""
    inv = _build_inventory(tmp_path, {"src/pkg/mod.py": src, "src/pkg/bad.py": "def broken(:\n"})
    store = _MiniFactReader(inv)

    ast_fact = store.fact(PYTHON_AST, "src/pkg/mod.py")
    assert ast_fact.tree is not None and ast_fact.syntax_error is None
    mod = store.query(PYTHON_MODULE, "src/pkg/mod.py")
    # Single parse shared between PYTHON_AST direct call and PYTHON_MODULE query.
    assert store.extract_calls["python.ast"] == 1
    assert not hasattr(mod, "has_dunder_all")

    by_mod = {(imp.module, imp.names): imp for imp in mod.imports}
    assert by_mod[("pkg.sub", ("Alpha", "Beta"))].aliases == (("Alpha", "A"), ("Beta", None))
    assert by_mod[("slow_dep", ())].in_type_checking and not by_mod[("slow_dep", ())].eager
    assert by_mod[("class_eager_dep", ())].eager
    assert not by_mod[("lazy_dep", ())].eager
    assert not by_mod[("local_class_lazy", ())].eager

    assert PythonClass(14, "Child", ("Base",), ("dec",)) in mod.classes
    assert PythonFunction(18, "run", "Child.run", True, ()) in mod.functions
    assert PythonCall(20, 9, "sp.run", "subprocess.run", False, False, "Child.run", ()) in mod.calls
    assert any(c.callee == "A" and c.resolved == "pkg.sub.Alpha" for c in mod.calls)
    assert any(c.callee == ".execute" and c.resolved == ".execute" for c in mod.calls)
    assert len(mod.typing_any_refs) == 3
    assert any(c.text.startswith("# -*-") for c in mod.comments)
    assert any(s == "hello" for _, s in mod.string_constants)

    bad = store.query(PYTHON_MODULE, "src/pkg/bad.py")
    assert bad.syntax_error is not None
    assert len(python_module_facts(store)) == 2

    imp_rel = PythonImport(
        1, 1, "sub", ("X",), (("X", None),), level=1, eager=True, in_type_checking=False
    )
    assert resolve_import_base_and_members(imp_rel, "src/pkg/mod.py", "src") == (
        "pkg.sub",
        ["pkg.sub.X"],
    )


# --- 6. facts/cpp.py ---


def test_cpp_sanitize_lexical_macro_resolve_and_cached_treesitter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert {".ipp", ".inl", ".tpp"}.issubset(set(CPP_SUFFIXES))
    source = """\
// #include <commented.hpp>
/*
#include "block_commented.hpp"
*/
#inc\\
lude "pkg/spliced.hpp"
%:include <digraph/sys.hpp>
#include MY_COMPUTED_HDR
#include <v> /*
*/ const char* fake = "class Fake : public Bad {};";
const char* raw = R"DOC(
#include <raw_fake.hpp>
)DOC";
int sep = 1'000'000;
class MY_API Foo final : public ns::Base<int, std::pair<int, int>> {
};
"""
    clean = sanitize_cpp(source)
    assert len(clean.splitlines()) == len(source.splitlines())

    includes, classes = extract_cpp_lexical(source)
    assert includes == (
        CppInclude(5, "pkg/spliced.hpp", False, False),
        CppInclude(7, "digraph/sys.hpp", True, False),
        CppInclude(8, "MY_COMPUTED_HDR", False, True),
        CppInclude(9, "v", True, False),
    )
    assert classes == (CppClass(15, "Foo", ("ns::Base<int, std::pair<int, int>>",)),)

    inv = _build_inventory(
        tmp_path,
        {
            "pkg/src/app.cpp": '#include "local.hpp"\n#include <pkg/api.hpp>\n',
            "pkg/src/local.hpp": "// local\n",
            "pkg/include/pkg/api.hpp": "// api\n",
        },
    )
    assert resolve_cpp_include("local.hpp", "pkg/src/app.cpp", False, (), inv) == (
        "pkg/src/local.hpp",
        True,
    )
    assert resolve_cpp_include("pkg/api.hpp", "pkg/src/app.cpp", True, ("pkg/include",), inv) == (
        "pkg/include/pkg/api.hpp",
        True,
    )
    assert resolve_cpp_include("vector", "pkg/src/app.cpp", True, ("pkg/include",), inv) == (
        "vector",
        False,
    )
    assert resolve_cpp_include("../../etc/passwd", "pkg/src/app.cpp", False, (), inv) == (
        "../../etc/passwd",
        False,
    )

    _get_tree_sitter_parser.cache_clear()
    try:
        monkeypatch.setitem(sys.modules, "tree_sitter", None)
        monkeypatch.setitem(sys.modules, "tree_sitter_cpp", None)
        assert extract_cpp_with_tree_sitter(source) is None
        store = _MiniFactReader(inv)
        fact = store.fact(CPP_MODULE, "pkg/src/app.cpp")
        assert isinstance(fact, CppModuleFact)
        assert fact.parser_backend == "lexical"
        assert "//" not in fact.sanitized

        # Mocked tree-sitter verifies parser caching (1 init) + macro include extraction.
        class _Node:
            def __init__(
                self,
                t: str,
                text: bytes,
                row: int,
                ch: list[Any] | None = None,
                f: dict[str, Any] | None = None,
            ) -> None:
                self.type, self.text, self.start_point = t, text, (row, 0)
                self.children, self._f = ch or [], f or {}

            def child_by_field_name(self, k: str) -> Any:
                return self._f.get(k)

        p_mac = _Node("identifier", b"HDR_MACRO", 0)
        inc_mac = _Node("preproc_include", b"#include HDR_MACRO", 0, f={"path": p_mac})
        root = _Node("translation_unit", b"#include HDR_MACRO", 0, ch=[inc_mac])
        inits = 0

        class _Parser:
            def __init__(self, _lang: Any) -> None:
                nonlocal inits
                inits += 1

            def parse(self, _b: bytes) -> Any:
                return SimpleNamespace(root_node=root)

        monkeypatch.setitem(
            sys.modules, "tree_sitter", SimpleNamespace(Language=lambda c: c, Parser=_Parser)
        )
        monkeypatch.setitem(
            sys.modules, "tree_sitter_cpp", SimpleNamespace(language=lambda: object())
        )
        _get_tree_sitter_parser.cache_clear()
        ts1 = extract_cpp_with_tree_sitter("#include HDR_MACRO\n")
        ts2 = extract_cpp_with_tree_sitter("#include HDR_MACRO\n")
        assert ts1 == ((CppInclude(1, "HDR_MACRO", False, True),), ())
        assert ts2 == ts1 and inits == 1
    finally:
        _get_tree_sitter_parser.cache_clear()


# --- 7, 8, 9. facts/markdown.py, justfile.py, structured.py ---


def test_markdown_justfile_and_structured_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    md_text = (
        "See [doc](docs/a.md) and `inline/path.py` and `` nested `tick` ``.\n"
        "```python title=ex\n"
        "x = [ignored](not/a/link.md)\n"
        "```\n"
        "~~~mermaid\n"
        "flowchart LR\n"
        "    A --> B\n"
        "~~~\n"
    )
    just_text = (
        'uv := "uv run"\n'
        "alias t := test\n"
        "[private]\n"
        "@default:\n"
        "    @just --list\n\n"
        "test:\n"
        "    {{uv}} pytest\n\n"
        "    echo done\n"
    )
    inv = _build_inventory(
        tmp_path,
        {
            "README.md": md_text,
            "justfile": just_text,
            "ok.toml": 'name = "plumb"\n',
            "bad.toml": "not = [valid\n",
            "ok.json": '{"a": 1}\n',
            "bad.json": "{bad\n",
            "ok.yaml": "k: v\n",
        },
    )

    md = extract_markdown(inv.get("README.md"), inv)  # type: ignore[arg-type]
    assert MARKDOWN.id == "markdown.doc"
    assert md.links == (MarkdownLink(1, "docs/a.md"),)
    assert not hasattr(md.links[0], "is_image")
    assert md.code_spans == (
        MarkdownCodeSpan(1, "inline/path.py"),
        MarkdownCodeSpan(1, "nested `tick`"),
    )
    assert md.fences == (
        MarkdownFence(2, 4, "python", ("x = [ignored](not/a/link.md)",)),
        MarkdownFence(5, 8, "mermaid", ("flowchart LR", "    A --> B")),
    )
    assert len(list(iter_markdown_lines(md.lines))) == 8

    jf = extract_justfile(inv.get("justfile"), inv)  # type: ignore[arg-type]
    assert JUSTFILE.id == "justfile.doc"
    assert jf.all_names == frozenset({"default", "test", "t"})
    assert jf.recipes == (
        JustRecipe("default", 4, (), ("    @just --list",)),
        JustRecipe("test", 7, ("t",), ("    {{uv}} pytest", "", "    echo done")),
    )

    store = _MiniFactReader(inv)
    assert store.fact(TOML_DOC, "ok.toml").data == {"name": "plumb"}
    assert store.fact(TOML_DOC, "bad.toml").error is not None
    assert store.fact(JSON_DOC, "ok.json").data == {"a": 1}
    assert store.fact(JSON_DOC, "bad.json").error is not None

    monkeypatch.setitem(sys.modules, "yaml", None)
    with pytest.raises(PlumbConfigError, match=r"plumb-arch\[yaml\]"):
        YAML_DOC.fn(inv.get("ok.yaml"), inv)  # type: ignore[arg-type]

    class _FakeYamlErr(Exception):
        pass

    fake_yaml = SimpleNamespace(safe_load=lambda _s: {"k": "v"}, YAMLError=_FakeYamlErr)
    monkeypatch.setitem(sys.modules, "yaml", fake_yaml)
    yfact = YAML_DOC.fn(inv.get("ok.yaml"), inv)  # type: ignore[arg-type]
    assert yfact.data == {"k": "v"} and yfact.backend == "pyyaml" and yfact.error is None


# --- 10. facts/graphs.py ---


def test_builtin_graph_sources_python_cpp_pyproject(tmp_path: Path) -> None:
    assert tuple(s.name for s in BUILTIN_GRAPH_SOURCES) == ("python", "cpp", "pyproject")
    inv = _build_inventory(
        tmp_path,
        {
            "packages/p1/src/acme/__init__.py": "",
            "packages/p1/src/acme/core.py": "import typing as t\nx: t.Any = 1\n",
            "packages/p1/src/acme/app.py": (
                "from acme import core, Helper\n"
                "from typing import Any, Literal\n"
                "from external_lib import Foo, Bar\n"
                "if TYPE_CHECKING:\n"
                "    import tc_only\n"
            ),
            "workcell/pkg_a/include/pkg_a/core.hpp": "#include <vector>\n",
            "workcell/pkg_a/src/node.cpp": (
                '#include <pkg_a/core.hpp>\n#include "local.hpp"\n#include CFG_HDR\n'
            ),
            "workcell/pkg_a/src/local.hpp": "// local\n",
            "pyproject.toml": ('[tool.uv.workspace]\nmembers = ["packages/*"]\n'),
            "packages/p1/pyproject.toml": (
                '[project]\nname = "Acme_Core"\n'
                'dependencies = ["PyYAML>=6.0", "acme.util[extra]>=1"]\n'
                '[project.optional-dependencies]\ndev = ["pytest>=8"]\n'
                '[dependency-groups]\ntest = [{include-group = "lint"}, "ruff==0.14"]\n'
            ),
            "packages/p2/pyproject.toml": '[project]\nname = "acme-util"\ndependencies = []\n',
            "plumb.toml": "[plumb]\n",
        },
    )
    store = _MiniFactReader(inv)

    # Python graph adapter
    py_params = PYTHON_GRAPH_SOURCE.parse_params({"src_roots": ["packages/*/src"]}, None)
    assert isinstance(py_params, PythonGraphParams)
    py_g = store.query(PYTHON_GRAPH_QUERY, py_params)
    assert py_g.nodes == frozenset({"acme", "acme.core", "acme.app"})
    app_edges = [e for e in py_g.edges if e.src == "acme.app"]
    # `from acme import core, Helper` splits internal submodule `acme.core` + deduplicated symbol `acme.Helper`
    assert any(e.dst == "acme.core" and e.attrs["internal"] is True for e in app_edges)
    assert any(e.dst == "acme" and e.attrs.get("symbols") == "acme.Helper" for e in app_edges)
    # `from external_lib import Foo, Bar` emits ONE deduplicated edge with symbols attr.
    ext_edges = [e for e in app_edges if e.dst == "external_lib"]
    assert (
        len(ext_edges) == 1 and ext_edges[0].attrs["symbols"] == "external_lib.Foo,external_lib.Bar"
    )
    # `typing.Any` caught both via `from typing import Any` symbols and `t.Any` symbol_ref.
    assert any(
        e.dst == "typing" and "typing.Any" in str(e.attrs.get("symbols", "")) for e in app_edges
    )
    assert any(
        e.src == "acme.core" and e.dst == "typing.Any" and e.kind == "symbol_ref"
        for e in py_g.edges
    )
    assert not any(e.dst == "tc_only" for e in app_edges)

    with pytest.raises(PlumbConfigError, match="Unknown parameter"):
        PYTHON_GRAPH_SOURCE.parse_params({"include_roots": ["inc"]}, None)

    # C++ graph adapter with wildcard include_roots
    cpp_params = CPP_GRAPH_SOURCE.parse_params({"include_roots": ["workcell/*/include"]}, None)
    assert isinstance(cpp_params, CppGraphParams)
    cpp_g = store.query(CPP_GRAPH_QUERY, cpp_params)
    node_edges = {e.dst: e for e in cpp_g.edges if e.src == "workcell/pkg_a/src/node.cpp"}
    assert node_edges["workcell/pkg_a/include/pkg_a/core.hpp"].attrs["internal"] is True
    assert node_edges["workcell/pkg_a/src/local.hpp"].attrs["internal"] is True
    assert node_edges["<macro:CFG_HDR>"].kind == "include_macro"
    assert node_edges["<macro:CFG_HDR>"].attrs["is_macro"] is True

    with pytest.raises(PlumbConfigError, match="Invalid value"):
        CPP_GRAPH_SOURCE.parse_params({"include_kinds": ["bogus"]}, None)

    # Pyproject graph adapter
    assert normalize_pep503("My_Pkg.Core[all]>=1.2") == "my-pkg-core"
    pyp_params = PYPROJECT_GRAPH_SOURCE.parse_params({}, None)
    assert isinstance(pyp_params, PyprojectGraphParams)
    pyp_g = store.query(PYPROJECT_GRAPH_QUERY, pyp_params)
    assert pyp_g.nodes == frozenset({"pyproject.toml", "acme-core", "acme-util"})
    core_edges = {(e.kind, e.dst): e for e in pyp_g.edges if e.src == "acme-core"}
    assert core_edges[("dep_runtime", "acme-util")].attrs["internal"] is True
    assert core_edges[("dep_runtime", "pyyaml")].attrs["internal"] is False
    assert ("dep_optional", "pytest") in core_edges
    assert ("dep_group", "ruff") in core_edges
    assert any(
        e.src == "pyproject.toml" and e.kind == "workspace_member" and e.dst == "packages/*"
        for e in pyp_g.edges
    )

    with pytest.raises(PlumbConfigError, match="Unknown parameter"):
        PYPROJECT_GRAPH_SOURCE.parse_params({"src_roots": ["src"]}, None)


# --- 11. Strict L1/L2 Layer & Zero-Cycle Invariant Verification ---


def test_wave1_modules_strictly_acyclic_even_with_type_checking() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    l1_files = {
        f"plumb.core.{name}": repo_root / f"src/plumb/core/{name}.py"
        for name in ("glob", "validate", "model", "gitignore", "graph")
    }
    l2_files = {
        f"plumb.facts.{p.stem}": p
        for p in sorted((repo_root / "src/plumb/facts").glob("*.py"))
        if p.stem != "__init__"
    }
    all_mods = {**l1_files, **l2_files}

    adj: dict[str, set[str]] = {m: set() for m in all_mods}
    for mod, path in all_mods.items():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            targets: list[str] = []
            if isinstance(node, ast.Import):
                targets = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                targets = [node.module]
            for target in targets:
                if mod.startswith("plumb.core."):
                    assert not target.startswith("plumb.facts"), (
                        f"L1->L2 violation: {mod} -> {target}"
                    )
                    assert target not in (
                        "plumb.core.scanner",
                        "plumb.core.baseline",
                        "plumb.core.engine",
                    ), f"Forbidden core dep: {mod} -> {target}"
                if mod.startswith("plumb.facts."):
                    assert not target.startswith(
                        (
                            "plumb.rules",
                            "plumb.app",
                            "plumb.testing",
                            "plumb.extractors",
                            "plumb.derived",
                        )
                    ), f"L2 upward dep: {mod} -> {target}"
                if target in adj:
                    adj[mod].add(target)

    assert find_cycles(adj) == []


def test_python_typing_any_scoping_shadowing_eager_tc_and_pep695(tmp_path: Path) -> None:
    src = """\
import typing as t
import typing_extensions as te

x: t.Any = 1
y: te.Any = 2

if t.TYPE_CHECKING:
    tc_val: t.Any = 3

def shadowed_param(t):
    return t.Any

def shadowed_assign():
    t = object()
    return t.Any

def local_import():
    import typing as loc
    z: loc.Any = 4

def other_fn(loc):
    return loc.Any

comp = [t.Any for t in [object()]]
"""
    inv = _build_inventory(tmp_path, {"src/pkg/mod.py": src})
    store = _MiniFactReader(inv)
    mod = store.query(PYTHON_MODULE, "src/pkg/mod.py")
    # Expect ONLY: x: t.Any (eager, !tc), y: te.Any (eager, !tc), tc_val: t.Any (!eager, tc), z: loc.Any (!eager, !tc)
    summary = [(r.line, r.module, r.eager, r.in_type_checking) for r in mod.typing_any_refs]
    assert summary == [
        (4, "typing", True, False),
        (5, "typing_extensions", True, False),
        (8, "typing", False, True),
        (19, "typing", False, False),
    ]

    # Default graph: excludes TYPE_CHECKING (line 8), includes eager + lazy (lines 4, 5, 19).
    g_def = store.query(PYTHON_GRAPH_QUERY, PythonGraphParams(src_roots=("src",)))
    sym_edges = [(e.line, e.dst, e.attrs["stdlib"]) for e in g_def.edges if e.kind == "symbol_ref"]
    assert sym_edges == [
        (4, "typing.Any", True),
        (5, "typing_extensions.Any", False),
        (19, "typing.Any", True),
    ]

    # eager_only=True excludes lazy line 19 and TYPE_CHECKING line 8.
    g_eager = store.query(
        PYTHON_GRAPH_QUERY, PythonGraphParams(src_roots=("src",), eager_only=True)
    )
    assert [(e.line, e.dst) for e in g_eager.edges if e.kind == "symbol_ref"] == [
        (4, "typing.Any"),
        (5, "typing_extensions.Any"),
    ]

    # include_type_checking=True includes line 8.
    g_tc = store.query(
        PYTHON_GRAPH_QUERY, PythonGraphParams(src_roots=("src",), include_type_checking=True)
    )
    assert any(e.line == 8 and e.dst == "typing.Any" for e in g_tc.edges)

    if sys.version_info >= (3, 12):
        pep695_src = (
            "import typing as t\n"
            "def f[T: t.Any](x: T) -> T:\n    return x\n"
            "class C[U: t.Any]:\n    pass\n"
            "type Alias[V: t.Any] = t.Any\n"
        )
        inv2 = _build_inventory(tmp_path / "p695", {"src/p.py": pep695_src})
        mod2 = _MiniFactReader(inv2).query(PYTHON_MODULE, "src/p.py")
        assert [r.line for r in mod2.typing_any_refs] == [2, 4, 6, 6]


def test_cpp_hex_digit_separators_include_next_and_multiline_bcom_include() -> None:
    source = """\
#include_next <stdlib.h>
#include /* multi
line */ "secret.hpp"
#include /* multi
line */ <sys/hdr.hpp>
int hex_val = 0xFF'FF; class BadHex : public BaseHex {};
int bin_val = 0b1010'0101; class BadBin : public BaseBin {};
char c = u8'a';
#include <v> /*
*/ const char* fake = "class Fake : public Bad {};";
"""
    clean = sanitize_cpp(source)
    assert len(clean.splitlines()) == len(source.splitlines())
    includes, classes = extract_cpp_lexical(source, sanitized=clean)
    assert includes == (
        CppInclude(2, "secret.hpp", False, False),
        CppInclude(4, "sys/hdr.hpp", True, False),
        CppInclude(9, "v", True, False),
    )
    assert classes == (
        CppClass(6, "BadHex", ("BaseHex",)),
        CppClass(7, "BadBin", ("BaseBin",)),
    )


def test_collapse_node_and_markdown_link_titles_and_angle_brackets(tmp_path: Path) -> None:
    from plumb.core.graph import collapse_node

    assert collapse_node("pkg.a.b", 2, source="python") == "pkg.a"
    assert collapse_node("pyproject.toml", 1, source="pyproject") == "pyproject.toml"
    assert collapse_node("main.cpp", 1, source="cpp") == "main.cpp"
    assert collapse_node("workcell/pkg_a/src/a.cpp", 2, source="cpp") == "workcell/pkg_a"

    inv = _build_inventory(
        tmp_path,
        {
            "README.md": (
                "See [a](missing.md 'single title') and [b](<ok.md>) and [c](<sub/my doc.md> \"dbl\").\n"
            )
        },
    )
    md = extract_markdown(inv.get("README.md"), inv)  # type: ignore[arg-type]
    assert [lk.raw_target for lk in md.links] == ["missing.md", "ok.md", "sub/my doc.md"]


def test_python_if_elif_test_not_double_visited_facts(tmp_path: Path) -> None:
    src = """\
import typing as t

if eval("1"):
    pass
elif eval("2"):
    pass
if isinstance(x, t.Any):
    pass
"""
    inv = _build_inventory(tmp_path, {"src/pkg/mod.py": src})
    mod = _MiniFactReader(inv).query(PYTHON_MODULE, "src/pkg/mod.py")
    assert [(c.line, c.col, c.callee) for c in mod.calls] == [
        (3, 4, "eval"),
        (5, 6, "eval"),
        (7, 4, "isinstance"),
    ]
    assert [
        (r.line, r.col, r.module, r.eager, r.in_type_checking) for r in mod.typing_any_refs
    ] == [
        (7, 18, "typing", True, False),
    ]
    assert mod.string_constants == ((3, "1"), (5, "2"))
