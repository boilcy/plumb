"""Tests for all 5 unified RelationGraph rules (`graph.layers/independence/forbid/protected/acyclic`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from plumb.app.builtin import build_default_engine
from plumb.core.engine import DEAD_RULE_CODE, RunOptions
from plumb.core.glob import PlumbConfigError
from plumb.testing import assert_diagnostics, make_repo


def _run_factory(repo: Path, rule_type: str, **kwargs):
    engine = build_default_engine()
    rule = engine.rule_factories[rule_type](**kwargs)
    engine.register_rule(rule)
    return engine.run(repo)


def test_graph_layers_closed_exhaustive_siblings_firewalls_optional_and_transitive(
    tmp_path: Path,
) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/app/__init__.py": "",
            "src/app/cli.py": "import app.svc_a\nimport app.core\n",
            "src/app/svc_a.py": "import app.svc_b\nimport app.core\n",
            "src/app/svc_b.py": "import app.bridge\n",
            "src/app/bridge.py": "import app.cli\n",
            "src/app/core.py": "import requests\nimport json\n",
            "src/app/rogue.py": "x = 1\n",
            "src/app/testing.py": "import app.cli\n",
        },
    )
    layers = [
        {"name": "testing", "match": ["=app.testing"], "may_depend_on": ["core"]},
        {"name": "cli", "match": ["=app.cli"]},
        {
            "name": "services",
            "siblings": [
                {"name": "svc_a", "match": ["=app.svc_a"]},
                {"name": "svc_b", "match": ["=app.svc_b"]},
            ],
        },
        {"name": "core", "match": ["=app.core"], "allow_external": ["json"]},
        {"name": "empty_req", "match": ["app.never_exists"]},
        {"name": "empty_opt", "match": ["app.also_optional"], "optional": True},
    ]
    res = _run_factory(
        repo,
        "graph.layers",
        id="arch.layers",
        code="LAY001",
        source="python",
        src_roots=["src"],
        layers=layers,
        exhaustive=True,
        closed=True,
        allow_stdlib=True,
        ignore_nodes=["=app", "=app.bridge"],
    )
    assert_diagnostics(
        res,
        [
            # Unlayered rogue module
            ("LAY001", "src/app/rogue.py", "not assigned to any layer"),
            # Non-optional empty layer -> PLUMB901 (empty_opt skipped!)
            (DEAD_RULE_CODE, "", "layer 'empty_req'"),
            # Sibling cross-dependency svc_a -> svc_b
            ("LAY001", "src/app/svc_a.py:1", "must not depend on 'app.svc_b'"),
            # Transitive bypass through ignored bridge: svc_b -> bridge -> cli
            (
                "LAY001",
                "src/app/svc_b.py",
                "transitive layer violation (svc_b -> cli): app.svc_b -> app.bridge -> app.cli",
            ),
            # Unlisted external dep requests from core
            ("LAY001", "src/app/core.py:1", "unlisted external dependency 'requests'"),
            # Firewall testing -> cli violates may_depend_on=["core"]
            ("LAY001", "src/app/testing.py:1", "must not depend on 'app.cli'"),
        ],
    )


def test_graph_layers_check_transitive_firewall(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/p/top.py": "import p.mid\n",
            "src/p/mid.py": "import p.low\n",
            "src/p/low.py": "x = 1\n",
        },
    )
    res = _run_factory(
        repo,
        "graph.layers",
        id="fw",
        code="LAY002",
        src_roots=["src"],
        check_transitive=True,
        layers=[
            {"name": "top", "match": ["=p.top"], "may_depend_on": ["mid"]},
            {"name": "mid", "match": ["=p.mid"], "may_depend_on": ["low"]},
            {"name": "low", "match": ["=p.low"], "may_depend_on": []},
        ],
    )
    assert_diagnostics(
        res,
        [
            (
                "LAY002",
                "src/p/top.py",
                "transitive layer violation (top -> low): p.top -> p.mid -> p.low",
            )
        ],
    )


def test_graph_independence_slices_and_slice_root(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/drivers/yam/arm.py": "import drivers.so101.arm\nimport drivers.shared.bus\n",
            "src/drivers/so101/arm.py": "x = 1\n",
            "src/drivers/shared/bus.py": "y = 2\n",
        },
    )
    res = _run_factory(
        repo,
        "graph.independence",
        id="ind.drivers",
        code="IND001",
        src_roots=["src"],
        slice_root="drivers",
        allow_shared=["shared"],
    )
    assert_diagnostics(
        res,
        [("IND001", "src/drivers/yam/arm.py:1", "slice 'yam'")],
    )

    res2 = _run_factory(
        repo,
        "graph.independence",
        id="ind.explicit",
        code="IND002",
        src_roots=["src"],
        slices=[
            {"name": "yam", "match": ["drivers.yam"]},
            {"name": "so101", "match": ["drivers.so101"]},
        ],
    )
    assert_diagnostics(res2, [("IND002", "src/drivers/yam/arm.py:1", "drivers.so101.arm")])


def test_graph_forbid_python_typing_any_transitive_cpp_and_pyproject(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/pkg/a.py": "from typing import Any\nimport pkg.b\n",
            "src/pkg/b.py": "import typing as t\nx: t.Any = 1\nimport forbidden_ext\n",
            "src/pkg/c.py": "from ext_mod import X, Y\n",
            "cpp/include/pkg/api.hpp": "#include <vector>\n",
            "cpp/src/node.cpp": "#include <rclcpp/rclcpp.hpp>\n#include MY_MACRO_HDR\n",
            "packages/p1/pyproject.toml": (
                '[project]\nname = "p1"\ndependencies = ["banned-dep>=1.0", "ok-dep"]\n'
            ),
        },
    )
    # Catch BOTH `from typing import Any` AND `t.Any`!
    res_any = _run_factory(
        repo, "graph.forbid", id="no.any", code="F001", src_roots=["src"], to=["typing.Any"]
    )
    assert_diagnostics(
        res_any,
        [
            ("F001", "src/pkg/a.py:1", "typing.Any"),
            ("F001", "src/pkg/b.py:2", "typing.Any"),
        ],
    )

    # Deduplication on `from ext_mod import X, Y` (fires ONCE!) + transitive witness from a -> b -> forbidden_ext.
    res_tr = _run_factory(
        repo,
        "graph.forbid",
        id="no.ext",
        code="F002",
        src_roots=["src"],
        to=["ext_mod", "forbidden_ext"],
        transitive=True,
    )
    assert_diagnostics(
        res_tr,
        [
            ("F002", "src/pkg/a.py", "pkg.a -> pkg.b -> forbidden_ext"),
            ("F002", "src/pkg/b.py:3", "forbidden_ext"),
            ("F002", "src/pkg/c.py:1", "ext_mod"),
        ],
    )

    # C++ include forbid + macro include
    res_cpp = _run_factory(
        repo,
        "graph.forbid",
        id="no.rclcpp",
        code="CPP001",
        source="cpp",
        include_roots=["cpp/include"],
        to=["rclcpp", "<macro:*"],
    )
    assert_diagnostics(
        res_cpp,
        [
            ("CPP001", "cpp/src/node.cpp:1", "rclcpp/rclcpp.hpp"),
            ("CPP001", "cpp/src/node.cpp:2", "<macro:MY_MACRO_HDR>"),
        ],
    )

    # Pyproject runtime dep forbid
    res_pyp = _run_factory(
        repo,
        "graph.forbid",
        id="no.banned",
        code="DEP001",
        source="pyproject",
        to=["banned-dep"],
        edge_kinds=["dep_runtime"],
    )
    assert_diagnostics(res_pyp, [("DEP001", "packages/p1/pyproject.toml", "banned-dep")])

    # Unknown source parameter fails fast
    with pytest.raises(PlumbConfigError, match="Unknown parameter"):
        _run_factory(
            repo,
            "graph.forbid",
            id="bad",
            code="X1",
            source="python",
            to=["x"],
            include_roots=["inc"],
        )


def test_graph_protected_explicit_and_private_modules(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/pkg/a/__init__.py": "import pkg.a._helper\n",
            "src/pkg/a/_helper.py": "x = 1\n",
            "src/pkg/b/caller.py": "import pkg.a._helper\nimport pkg.secret\n",
            "src/pkg/secret.py": "y = 2\n",
            "src/pkg/gateway.py": "import pkg.secret\n",
        },
    )
    res = _run_factory(
        repo,
        "graph.protected",
        id="prot",
        code="PRT001",
        src_roots=["src"],
        targets=["pkg.secret"],
        allowed_importers=["=pkg.gateway"],
        private_modules=True,
    )
    assert_diagnostics(
        res,
        [
            ("PRT001", "src/pkg/b/caller.py:1", "private module 'pkg.a._helper'"),
            ("PRT001", "src/pkg/b/caller.py:2", "protected target 'pkg.secret'"),
        ],
    )


def test_graph_acyclic_granularities_and_type_checking(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/pkg/a/m1.py": "import pkg.b.m1\n",
            "src/pkg/b/m1.py": "import pkg.a.m2\n",
            "src/pkg/a/m2.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import pkg.a.m1\n",
        },
    )
    # Module level without TYPE_CHECKING: acyclic!
    res_mod = _run_factory(repo, "graph.acyclic", id="cyc.m", code="CYC1", src_roots=["src"])
    assert res_mod.ok

    # Module level WITH TYPE_CHECKING: catches 3-node cycle!
    res_tc = _run_factory(
        repo,
        "graph.acyclic",
        id="cyc.tc",
        code="CYC2",
        src_roots=["src"],
        include_type_checking=True,
    )
    assert_diagnostics(
        res_tc, [("CYC2", "src/pkg/a/m1.py:1", "pkg.a.m1 -> pkg.b.m1 -> pkg.a.m2 -> pkg.a.m1")]
    )

    # Subpackage granularity catches pkg.a <-> pkg.b even WITHOUT TYPE_CHECKING, with witness edge!
    res_sub = _run_factory(
        repo,
        "graph.acyclic",
        id="cyc.sub",
        code="CYC3",
        src_roots=["src"],
        granularity="subpackage",
    )
    assert_diagnostics(
        res_sub,
        [("CYC3", "src/pkg/a/m1.py:1", "pkg.a -> pkg.b -> pkg.a (e.g. pkg.a.m1 -> pkg.b.m1)")],
    )

    # RunOptions(empty_rule_behavior="allow") suppresses per-layer PLUMB901 cleanly
    engine = build_default_engine()
    engine.register_rule(
        engine.rule_factories["graph.layers"](
            id="l",
            code="L",
            src_roots=["src"],
            allow_stdlib=True,
            layers=[{"name": "pkg", "match": ["pkg"]}, {"name": "none", "match": ["zzz"]}],
        )
    )
    assert engine.run(repo, RunOptions(empty_rule_behavior="allow")).ok
