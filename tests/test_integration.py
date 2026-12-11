"""End-to-end integration tests wiring plumb.toml, built-in rules, plugins, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from plumb.app.builtin import BUILTIN_RULE_FACTORIES, build_default_engine
from plumb.app.cli import main
from plumb.testing import make_repo


def test_builtin_registry_exposes_all_v02_rule_types() -> None:
    expected = {
        "python.forbid_imports",
        "python.forbid_import_cycles",
        "python.forbid_comments",
        "python.forbid_symbols",
        "docs.broken_links",
        "docs.unknown_just_recipes",
        "docs.forbidden_patterns",
        "fs.forbid_paths",
        "fs.require_files",
        "fs.asset_budget",
        "integrity.manifest_sha256",
        "integrity.no_lfs_pointers",
        "config.dep_policy",
        "config.entry_points",
        "cpp.forbid_includes",
        "cpp.forbid_base_classes",
    }
    assert expected.issubset(set(BUILTIN_RULE_FACTORIES))
    engine = build_default_engine()
    assert {
        "python.module",
        "markdown.doc",
        "justfile.recipes",
        "structured.toml",
        "structured.json",
        "structured.yaml",
        "fs.stat",
        "cpp.module",
    }.issubset(set(engine.extractors))
    assert "python.import_graph" in engine.derived_predicates


def test_end_to_end_plumb_toml_with_builtins_and_custom_plugin(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_repo(
        tmp_path,
        {
            "justfile": "check:\n    echo ok\n",
            "README.md": "Run `just check` and see [guide](docs/guide.md).\n",
            "docs/guide.md": "Good doc with `just missing_recipe`.\n",
            "packages/core/src/core/__init__.py": "",
            "packages/core/src/core/domain.py": "import rclpy\n",
            "packages/core/src/core/dup_pb2.py": "# generated\n",
            "tools/custom_rules.py": (
                "from plumb import Diagnostic, FactStore, repo_rule\n"
                "@repo_rule('custom.marker', code='CUST001')\n"
                "def check_marker(store: FactStore) -> list[Diagnostic]:\n"
                "    if store.inventory.get('MARKER.txt') is None:\n"
                "        return [Diagnostic('CUST001', '', 'missing MARKER.txt')]\n"
                "    return []\n"
                "RULES = [check_marker]\n"
            ),
            "plumb.toml": (
                "[plumb]\n"
                'plugins = ["tools/custom_rules.py"]\n'
                "\n"
                "[[rules]]\n"
                'id = "core.no_ros"\n'
                'code = "PURITY001"\n'
                'type = "python.forbid_imports"\n'
                'under = "packages/core/src"\n'
                'src_root = "packages/core/src"\n'
                'forbidden_prefixes = ["rclpy"]\n'
                "\n"
                "[[rules]]\n"
                'id = "pb.single_source"\n'
                'code = "PURITY002"\n'
                'type = "fs.forbid_paths"\n'
                'forbidden_suffixes = ["_pb2.py"]\n'
                'allow_under = ["packages/api/src"]\n'
                "\n"
                "[[rules]]\n"
                'id = "docs.links"\n'
                'code = "DOC001"\n'
                'type = "docs.broken_links"\n'
                "\n"
                "[[rules]]\n"
                'id = "docs.just"\n'
                'code = "DOC002"\n'
                'type = "docs.unknown_just_recipes"\n'
            ),
        },
    )

    rc = main(["check", str(root), "--format", "sarif"])
    assert rc == 1
    sarif = json.loads(capsys.readouterr().out)
    assert sarif["version"] == "2.1.0"
    results = sarif["runs"][0]["results"]
    rule_ids = {r["ruleId"] for r in results}
    assert rule_ids == {"PURITY001", "PURITY002", "DOC002", "CUST001"}

    rc_list = main(["list-rules", str(root)])
    assert rc_list == 0
    listed = capsys.readouterr().out
    assert "PURITY001" in listed
    assert "CUST001" in listed
