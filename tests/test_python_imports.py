"""Tests for Python AST/tokenize extractor, cycle graph derivation, and import/symbol rules."""

from __future__ import annotations

from pathlib import Path

import pytest

from plumb.derived.graph import (
    PYTHON_IMPORT_GRAPH_DERIVED,
    PythonImportGraph,
    build_python_import_graph,
    find_cycles,
)
from plumb.core.engine import FactStore, PlumbConfigError, PlumbEngine, run_rules
from plumb.extractors.python import (
    PYTHON_MODULE_EXTRACTOR,
    PythonImport,
    PythonModuleFact,
    resolve_import_targets,
)
from plumb.rules.python_imports import (
    RULE_FACTORIES,
    make_forbid_comments_rule,
    make_forbid_import_cycles_rule,
    make_forbid_imports_rule,
    make_forbid_symbols_rule,
)
from plumb.core.scanner import scan_repo
from plumb.testing import assert_diagnostics, make_repo


def _extract_single(tmp_path: Path, rel_path: str, source: str) -> PythonModuleFact:
    repo = make_repo(tmp_path, {rel_path: source})
    inv = scan_repo(repo)
    store = FactStore(inv, {PYTHON_MODULE_EXTRACTOR.id: PYTHON_MODULE_EXTRACTOR}, {})
    fact = store.fact("python.module", rel_path)
    assert isinstance(fact, PythonModuleFact)
    return fact


# ---------------------------------------------------------------------------
# Extractor tests
# ---------------------------------------------------------------------------


def test_python_extractor_eager_and_type_checking_variants(tmp_path: Path) -> None:
    src = """\
#!/usr/bin/env python3
from __future__ import annotations

import os
import typing
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import mod_tc_short
else:
    import mod_tc_else

if typing.TYPE_CHECKING:
    from mod_tc_qualified import Foo
else:
    from mod_tc_qualified_else import Bar

if not TYPE_CHECKING:
    import mod_not_tc_runtime
else:
    import mod_not_tc_else

def helper() -> None:
    import mod_in_func

    class LocalClass:
        import mod_in_local_class

async def ahelper() -> None:
    from mod_in_async import Baz

class Box(dict[str, int], typing.Protocol):
    import mod_in_class

    def method(self) -> None:
        import mod_in_method

__all__ = ["Box"]
"""
    fact = _extract_single(tmp_path, "src/pkg/sample.py", src)
    assert fact.syntax_error is None
    assert fact.has_dunder_all is True

    by_mod = {imp.module: imp for imp in fact.imports}
    assert by_mod["os"].eager is True
    assert by_mod["os"].in_type_checking is False

    assert by_mod["mod_tc_short"].eager is False
    assert by_mod["mod_tc_short"].in_type_checking is True

    assert by_mod["mod_tc_else"].eager is True
    assert by_mod["mod_tc_else"].in_type_checking is False

    assert by_mod["mod_tc_qualified"].eager is False
    assert by_mod["mod_tc_qualified"].in_type_checking is True

    assert by_mod["mod_tc_qualified_else"].eager is True
    assert by_mod["mod_tc_qualified_else"].in_type_checking is False

    assert by_mod["mod_not_tc_runtime"].eager is True
    assert by_mod["mod_not_tc_runtime"].in_type_checking is False

    assert by_mod["mod_not_tc_else"].eager is False
    assert by_mod["mod_not_tc_else"].in_type_checking is True

    assert by_mod["mod_in_func"].eager is False
    assert by_mod["mod_in_func"].in_type_checking is False

    assert by_mod["mod_in_local_class"].eager is False
    assert by_mod["mod_in_local_class"].in_type_checking is False

    assert by_mod["mod_in_async"].eager is False
    assert by_mod["mod_in_async"].in_type_checking is False

    assert by_mod["mod_in_class"].eager is True
    assert by_mod["mod_in_class"].in_type_checking is False

    assert by_mod["mod_in_method"].eager is False
    assert by_mod["mod_in_method"].in_type_checking is False

    assert len(fact.classes) == 2
    box_cls = next(cls for cls in fact.classes if cls.name == "Box")
    assert box_cls.bases == ("dict[str, int]", "typing.Protocol")

    assert len(fact.comments) == 1
    assert fact.comments[0].line == 1
    assert fact.comments[0].text == "#!/usr/bin/env python3"


def test_python_extractor_dunder_all_scope(tmp_path: Path) -> None:
    src = """\
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    __all__ = ["ignored"]

def fn():
    __all__ = ["local"]

class C:
    __all__ = ["class_attr"]
"""
    fact = _extract_single(tmp_path, "pkg/no_all.py", src)
    assert fact.has_dunder_all is False

    fact_ann = _extract_single(tmp_path, "pkg/ann_all.py", '__all__: list[str] = ["A"]\n')
    assert fact_ann.has_dunder_all is True


def test_python_extractor_syntax_error_is_graceful(tmp_path: Path) -> None:
    src = "# keep comment\ndef broken(:\n    pass\n"
    fact = _extract_single(tmp_path, "pkg/broken.py", src)
    assert fact.syntax_error is not None
    assert "line 2" in fact.syntax_error
    assert fact.imports == ()
    assert fact.classes == ()
    assert fact.has_dunder_all is False
    assert len(fact.comments) == 1
    assert fact.comments[0].text == "# keep comment"


def test_resolve_import_targets_absolute_and_relative() -> None:
    imp_abs = PythonImport(1, 1, "pkg.sub", (), 0, True, False)
    assert resolve_import_targets(imp_abs, "src/a/b.py", src_root="src") == ["pkg.sub"]

    imp_from = PythonImport(1, 1, "pkg.sub", ("x", "y"), 0, True, False)
    assert resolve_import_targets(imp_from, "src/a/b.py", src_root="src") == [
        "pkg.sub.x",
        "pkg.sub.y",
    ]

    imp_star = PythonImport(1, 1, "pkg.sub", ("*",), 0, True, False)
    assert resolve_import_targets(imp_star, "src/a/b.py", src_root="src") == ["pkg.sub"]

    imp_rel_dot = PythonImport(1, 1, None, ("foo",), 1, True, False)
    assert resolve_import_targets(imp_rel_dot, "packages/p/src/a/b/mod.py", "packages/p/src") == [
        "a.b.foo"
    ]
    assert resolve_import_targets(
        imp_rel_dot, "packages/p/src/a/b/__init__.py", "packages/p/src"
    ) == ["a.b.foo"]

    imp_rel_up = PythonImport(1, 1, "pkg", ("bar",), 2, True, False)
    assert resolve_import_targets(imp_rel_up, "src/a/b/mod.py", src_root="src") == ["a.pkg.bar"]

    imp_rel_no_root = PythonImport(1, 1, "util", ("fn",), 2, True, False)
    assert resolve_import_targets(imp_rel_no_root, "a/b/mod.py") == ["a.util.fn"]

    imp_too_high = PythonImport(1, 1, "oops", ("x",), 5, True, False)
    assert resolve_import_targets(imp_too_high, "src/a/mod.py", src_root="src") == []


# ---------------------------------------------------------------------------
# Graph & cycle detection tests
# ---------------------------------------------------------------------------


def test_find_cycles_dag_simple_multiple_self_and_deterministic() -> None:
    assert find_cycles({}) == []
    assert find_cycles({"a": ["b"], "b": ["c"], "c": []}) == []
    assert find_cycles({"a": ["a"]}) == [["a", "a"]]

    edges_1 = {"b": ["c"], "c": ["a"], "a": ["b"], "y": ["x"], "x": ["y"]}
    edges_2 = {"x": ["y"], "a": ["b"], "y": ["x"], "c": ["a"], "b": ["c"]}
    expected = [["a", "b", "c", "a"], ["x", "y", "x"]]
    assert find_cycles(edges_1) == expected
    assert find_cycles(edges_2) == expected


def test_build_python_import_graph_and_derived(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/pkg/__init__.py": "from .a import A\n",
            "src/pkg/a.py": "from typing import TYPE_CHECKING\nfrom . import b\n"
            "if TYPE_CHECKING:\n    from pkg.b import B\nclass A: pass\n",
            "src/pkg/b.py": "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n    from pkg.a import A\nclass B: pass\n",
            "src/other/x.py": "import os\n",
        },
    )
    inv = scan_repo(repo)
    store = FactStore(
        inv,
        {PYTHON_MODULE_EXTRACTOR.id: PYTHON_MODULE_EXTRACTOR},
        {PYTHON_IMPORT_GRAPH_DERIVED.id: PYTHON_IMPORT_GRAPH_DERIVED},
    )

    graph = build_python_import_graph(store, src_root="src", package_prefix="pkg")
    assert set(graph.module_files) == {"pkg", "pkg.a", "pkg.b"}
    assert graph.edges["pkg"] == {"pkg.a"}
    assert graph.edges["pkg.a"] == {"pkg.b"}
    assert graph.edges["pkg.b"] == set()
    assert find_cycles(graph.edges) == []

    graph_tc = build_python_import_graph(
        store, src_root="src", package_prefix="pkg", include_type_checking=True
    )
    assert find_cycles(graph_tc.edges) == [["pkg.a", "pkg.b", "pkg.a"]]

    whole_graph = store.derived("python.import_graph")
    assert isinstance(whole_graph, PythonImportGraph)
    assert "src.pkg.a" in whole_graph.module_files
    assert "src.other.x" in whole_graph.module_files


# ---------------------------------------------------------------------------
# Rule: python.forbid_imports
# ---------------------------------------------------------------------------


def test_forbid_imports_prefixes_relative_and_exemptions(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "packages/core/src/core/ok.py": (
                "import os\nimport torchvision\nfrom core.public import api\n"
            ),
            "packages/core/src/core/bad.py": (
                "import torch\nfrom torch.nn import Module\nfrom . import secret\n"
            ),
            "packages/core/src/core/secret.py": "VALUE = 1\n",
            "packages/core/src/core/public.py": "api = 1\n",
        },
    )
    rule = make_forbid_imports_rule(
        id="no-torch-or-secret",
        code="IMP001",
        under="packages/core/src",
        src_root="packages/core/src",
        forbidden_prefixes=("torch", "core.secret", "core.public"),
        allowed_prefixes=("core.public",),
    )
    result = run_rules(repo, [rule], extractors=[PYTHON_MODULE_EXTRACTOR])
    assert_diagnostics(
        result,
        [
            ("IMP001", "packages/core/src/core/bad.py:1", "'torch'"),
            ("IMP001", "packages/core/src/core/bad.py:2", "'torch.nn'"),
            ("IMP001", "packages/core/src/core/bad.py:3", "'core.secret'"),
        ],
    )


def test_forbid_imports_eager_only_and_type_checking(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/mod.py": (
                "from typing import TYPE_CHECKING\n"
                "if TYPE_CHECKING:\n"
                "    import grpc\n"
                "else:\n"
                "    import httpx\n"
                "def lazy() -> None:\n"
                "    import grpc\n"
            ),
        },
    )

    eager_rule = make_forbid_imports_rule(
        id="eager-only",
        code="IMP002",
        under="src",
        forbidden_prefixes=("grpc", "httpx"),
        eager_only=True,
    )
    res_eager = run_rules(repo, [eager_rule], extractors=[PYTHON_MODULE_EXTRACTOR])
    assert_diagnostics(res_eager, [("IMP002", "src/mod.py:5", "'httpx'")])

    all_runtime_rule = make_forbid_imports_rule(
        id="all-runtime",
        code="IMP003",
        under="src",
        forbidden_prefixes=("grpc",),
        eager_only=False,
        ignore_type_checking=True,
    )
    res_runtime = run_rules(repo, [all_runtime_rule], extractors=[PYTHON_MODULE_EXTRACTOR])
    assert_diagnostics(res_runtime, [("IMP003", "src/mod.py:7", "'grpc'")])

    include_tc_rule = make_forbid_imports_rule(
        id="include-tc",
        code="IMP004",
        under="src",
        forbidden_prefixes=("grpc",),
        eager_only=False,
        ignore_type_checking=False,
    )
    res_tc = run_rules(repo, [include_tc_rule], extractors=[PYTHON_MODULE_EXTRACTOR])
    assert_diagnostics(
        res_tc,
        [
            ("IMP004", "src/mod.py:3", "'grpc'"),
            ("IMP004", "src/mod.py:7", "'grpc'"),
        ],
    )


def test_forbid_imports_allow_only_stdlib(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/pure.py": (
                "from __future__ import annotations\n"
                "import ast\n"
                "from pathlib import Path\n"
                "from plumb.core.types import Diagnostic\n"
            ),
            "src/impure.py": (
                "import yaml\nfrom numpy import array, zeros\nfrom plumb.other import X\n"
            ),
        },
    )
    rule = make_forbid_imports_rule(
        id="stdlib-only",
        code="STD001",
        under="src",
        allow_only_stdlib=True,
        allowed_prefixes=("plumb.core.types",),
    )
    result = run_rules(repo, [rule], extractors=[PYTHON_MODULE_EXTRACTOR])
    assert_diagnostics(
        result,
        [
            ("STD001", "src/impure.py:1", "'yaml'"),
            ("STD001", "src/impure.py:2", "'numpy'"),
            ("STD001", "src/impure.py:3", "'plumb.other'"),
        ],
    )


def test_forbid_imports_sibling_isolation(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "packages/hw/src/drivers/__init__.py": "VERSION = '1.0'\n",
            "packages/hw/src/drivers/common/__init__.py": "",
            "packages/hw/src/drivers/common/bus.py": "class Bus: pass\n",
            "packages/hw/src/drivers/alpha/__init__.py": "",
            "packages/hw/src/drivers/alpha/arm.py": (
                "import os\n"
                "from drivers import VERSION\n"
                "from drivers.common.bus import Bus\n"
                "from drivers.alpha import helper\n"
                "from drivers.beta.arm import BetaArm\n"
                "from .. import beta\n"
            ),
            "packages/hw/src/drivers/alpha/helper.py": "X = 1\n",
            "packages/hw/src/drivers/beta/__init__.py": "",
            "packages/hw/src/drivers/beta/arm.py": "class BetaArm: pass\n",
        },
    )
    rule = make_forbid_imports_rule(
        id="driver-sibling-isolation",
        code="SIB001",
        sibling_isolation_root="packages/*/src/drivers",
        allowed_siblings=("common",),
    )
    result = run_rules(repo, [rule], extractors=[PYTHON_MODULE_EXTRACTOR])
    assert_diagnostics(
        result,
        [
            ("SIB001", "packages/hw/src/drivers/alpha/arm.py:5", "sibling 'beta'"),
            ("SIB001", "packages/hw/src/drivers/alpha/arm.py:6", "sibling 'beta'"),
        ],
    )


# ---------------------------------------------------------------------------
# Rule: python.forbid_import_cycles
# ---------------------------------------------------------------------------


def test_forbid_import_cycles_rule_positive_and_negative(tmp_path: Path) -> None:
    clean_repo = make_repo(
        tmp_path / "clean",
        {
            "src/app/__init__.py": "from .a import A\n",
            "src/app/a.py": "from .b import B\nclass A: pass\n",
            "src/app/b.py": "class B: pass\n",
        },
    )
    rule = make_forbid_import_cycles_rule(
        id="no-cycles",
        code="CYC001",
        src_root="src",
        package_prefix="app",
    )
    clean_res = run_rules(clean_repo, [rule], extractors=[PYTHON_MODULE_EXTRACTOR])
    assert clean_res.ok
    assert clean_res.diagnostics == ()

    cyclic_repo = make_repo(
        tmp_path / "cyclic",
        {
            "src/app/a.py": "from app.b import B\nclass A: pass\n",
            "src/app/b.py": "from .c import C\nclass B: pass\n",
            "src/app/c.py": "from app.a import A\nclass C: pass\n",
        },
    )
    cyclic_res = run_rules(cyclic_repo, [rule], extractors=[PYTHON_MODULE_EXTRACTOR])
    assert not cyclic_res.ok
    assert_diagnostics(
        cyclic_res,
        [("CYC001", "src/app/a.py", "app.a -> app.b -> app.c -> app.a")],
    )


# ---------------------------------------------------------------------------
# Rule: python.forbid_comments
# ---------------------------------------------------------------------------


def test_forbid_comments_rule(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/clean.py": (
                "#!/usr/bin/env python3\n"
                "x = 1  # noqa: E501\n"
                "y: int = 2  # type: ignore[assignment]\n"
            ),
            "src/noisy.py": ("x = 1\n#! not line 1\ny = 2  # explain obvious code\n"),
            "src/allowed_dir/legacy.py": "# allowed by allow_globs\nx = 1\n",
        },
    )
    rule = make_forbid_comments_rule(
        id="no-comments",
        code="CMT001",
        under="src",
        allow_patterns=(r"^#\s*(noqa|type:\s*ignore)",),
        allow_globs=("src/allowed_dir/**",),
    )
    result = run_rules(repo, [rule], extractors=[PYTHON_MODULE_EXTRACTOR])
    assert_diagnostics(
        result,
        [
            ("CMT001", "src/noisy.py:2", "#! not line 1"),
            ("CMT001", "src/noisy.py:3", "# explain obvious code"),
        ],
    )


# ---------------------------------------------------------------------------
# Rule: python.forbid_symbols
# ---------------------------------------------------------------------------


def test_forbid_symbols_rule(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/clean.py": (
                "from typing import Optional\n"
                "class MyBaseModel:\n"
                "    pass\n"
                "class GoodService(MyBaseModel):\n"
                "    msg = 'just test'\n"
            ),
            "src/bad.py": (
                "from typing import Any\n"
                "class ForbiddenThing:\n"
                "    pass\n"
                "class UserManager:\n"
                "    pass\n"
                "class Payload(pydantic.BaseModel[int]):\n"
                "    cmd = 'pixi run test'\n"
            ),
        },
    )
    rule = make_forbid_symbols_rule(
        id="no-bad-symbols",
        code="SYM001",
        under="src",
        forbidden_class_names=("ForbiddenThing",),
        forbidden_class_suffixes=("Manager",),
        forbidden_bases=("BaseModel",),
        forbid_typing_any=True,
        forbidden_string_patterns=(r"\bpixi\s+run\b",),
    )
    result = run_rules(repo, [rule], extractors=[PYTHON_MODULE_EXTRACTOR])
    assert_diagnostics(
        result,
        [
            ("SYM001", "src/bad.py:1", "typing.Any"),
            ("SYM001", "src/bad.py:2", "'ForbiddenThing'"),
            ("SYM001", "src/bad.py:4", "'Manager'"),
            ("SYM001", "src/bad.py:6", "'pydantic.BaseModel[int]'"),
            ("SYM001", "src/bad.py:7", "pixi"),
        ],
    )


def test_forbid_symbols_typing_any_attribute_and_alias_forms(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/clean.py": (
                "import typing\n"
                "import other_mod\n"
                "x: typing.Optional[int] = None\n"
                "y: other_mod.Any = 1\n"
            ),
            "src/direct.py": ("import typing\nx: typing.Any = 1\n"),
            "src/aliased.py": (
                "import typing as t\n"
                "import typing_extensions as te\n"
                "import typing_extensions\n"
                "def fn(a: t.Any) -> list[te.Any]:\n"
                "    z: typing_extensions.Any = a\n"
                "    return [z]\n"
            ),
        },
    )
    rule = make_forbid_symbols_rule(
        id="no-any",
        code="SYM002",
        under="src",
        forbid_typing_any=True,
    )
    result = run_rules(repo, [rule], extractors=[PYTHON_MODULE_EXTRACTOR])
    assert_diagnostics(
        result,
        [
            ("SYM002", "src/aliased.py:4", "t.Any"),
            ("SYM002", "src/aliased.py:4", "te.Any"),
            ("SYM002", "src/aliased.py:5", "typing_extensions.Any"),
            ("SYM002", "src/direct.py:2", "typing.Any"),
        ],
    )
    assert [(d.line, d.column) for d in result.diagnostics] == [(4, 11), (4, 26), (5, 8), (2, 4)]


def test_python_rules_invalid_regex_raises_config_error() -> None:
    with pytest.raises(PlumbConfigError, match="allow_patterns"):
        make_forbid_comments_rule("r.bad_cmt", "CMT999", allow_patterns=("[unclosed",))
    with pytest.raises(PlumbConfigError, match="forbidden_string_patterns"):
        make_forbid_symbols_rule("r.bad_sym", "SYM999", forbidden_string_patterns=("[unclosed",))


def test_rule_factories_registry_and_engine_wiring(tmp_path: Path) -> None:
    assert set(RULE_FACTORIES) == {
        "python.forbid_imports",
        "python.forbid_import_cycles",
        "python.forbid_comments",
        "python.forbid_symbols",
    }
    repo = make_repo(tmp_path, {"src/a.py": "import os\n"})
    engine = PlumbEngine()
    engine.register_extractor(PYTHON_MODULE_EXTRACTOR)
    engine.register_derived(PYTHON_IMPORT_GRAPH_DERIVED)
    engine.register_rule(
        RULE_FACTORIES["python.forbid_imports"](
            id="r1", code="R001", under="src", forbidden_prefixes=("torch",)
        )
    )
    engine.register_rule(
        RULE_FACTORIES["python.forbid_import_cycles"](id="r2", code="R002", src_root="src")
    )
    engine.register_rule(RULE_FACTORIES["python.forbid_comments"](id="r3", code="R003"))
    engine.register_rule(
        RULE_FACTORIES["python.forbid_symbols"](id="r4", code="R004", forbid_typing_any=True)
    )
    res = engine.run(repo)
    assert res.ok
    assert res.rules_executed == ("r1", "r2", "r3", "r4")
