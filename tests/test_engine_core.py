"""Unit tests for plumb core types, scanner, FactStore, DAG engine, and suppressions."""

from __future__ import annotations

from pathlib import Path

import pytest

from plumb.core.engine import (
    UNUSED_SUPPRESSION_CODE,
    FactStore,
    PlumbConfigError,
    PlumbEngine,
    derived,
    extractor,
    file_rule,
    repo_rule,
    run_rules,
)
from plumb.core.scanner import scan_repo
from plumb.testing import assert_diagnostics, make_repo
from plumb.core.types import Diagnostic, FileEntry, Inventory, Suppression, match_posix_glob


def test_match_posix_glob_handles_double_star() -> None:
    assert match_posix_glob("a/b/c.py", "**/*.py")
    assert match_posix_glob("root.py", "**/*.py")
    assert match_posix_glob("packages/foo/bar.py", "packages/**/*.py")
    assert match_posix_glob("packages/bar.py", "packages/**/*.py")
    assert not match_posix_glob("tools/bar.py", "packages/**/*.py")
    assert match_posix_glob("tasks/grape_pluck/pyproject.toml", "tasks/*/pyproject.toml")
    assert not match_posix_glob("tasks/grape_pluck/eval/pyproject.toml", "tasks/*/pyproject.toml")


def test_scanner_excludes_default_dirs_and_sorts_deterministically(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "b.py": "x = 1\n",
            "a/c.py": "y = 2\n",
            "__pycache__/ignored.py": "",
            ".venv/lib/ignored.py": "",
            "pkg.egg-info/PKG-INFO": "",
        },
    )
    inv = scan_repo(root)
    assert [f.rel_path for f in inv.files] == ["a/c.py", "b.py"]
    assert inv.has_dir("a")
    assert not inv.has_dir("__pycache__")


def test_fact_store_parses_each_file_once_across_multiple_rules(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"pkg/a.py": "hello\n", "pkg/b.py": "world\n"})
    calls: list[str] = []

    @extractor("demo.lines", version="1", suffixes=(".py",))
    def lines_ext(entry: FileEntry, _inv: Inventory) -> list[str]:
        calls.append(entry.rel_path)
        return entry.read_text().splitlines()

    @file_rule("r1", code="T001", extractor_id="demo.lines")
    def r1(entry: FileEntry, lines: list[str], _store: FactStore) -> list[Diagnostic]:
        return [Diagnostic("T001", entry.rel_path, f"first={lines[0]}", line=1)]

    @file_rule("r2", code="T002", extractor_id="demo.lines")
    def r2(entry: FileEntry, lines: list[str], _store: FactStore) -> list[Diagnostic]:
        return [Diagnostic("T002", entry.rel_path, f"count={len(lines)}", line=1)]

    result = run_rules(root, [r1, r2], extractors=[lines_ext])
    assert calls == ["pkg/a.py", "pkg/b.py"]
    assert len(result.diagnostics) == 4
    assert not result.ok


def test_derived_dependency_cycle_raises_config_error(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"a.txt": "hi"})

    @derived("d.a", requires=("d.b",))
    def da(store: FactStore) -> int:
        return int(store.derived("d.b")) + 1

    @derived("d.b", requires=("d.a",))
    def db(store: FactStore) -> int:
        return int(store.derived("d.a")) + 1

    @repo_rule("r.cycle", code="C001", requires=("d.a",))
    def r_cycle(store: FactStore) -> list[Diagnostic]:
        store.derived("d.a")
        return []

    engine = PlumbEngine()
    engine.register_derived(da)
    engine.register_derived(db)
    engine.register_rule(r_cycle)

    with pytest.raises(PlumbConfigError, match="Cyclic derived dependency"):
        engine.run(root)


def test_suppressions_and_strict_unused_suppression_detection(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"src/a.py": "bad", "src/b.py": "bad"})

    @repo_rule("r.flag", code="E001")
    def flag_all(store: FactStore) -> list[Diagnostic]:
        return [
            Diagnostic("E001", f.rel_path, "forbidden file", line=1) for f in store.inventory.files
        ]

    sups = [
        Suppression(code="E001", path_glob="src/a.py", reason="legacy exemption"),
        Suppression(code="E001", path_glob="src/gone.py", reason="stale exemption"),
    ]

    non_strict = run_rules(root, [flag_all], suppressions=sups, strict_suppressions=False)
    assert_diagnostics(non_strict, [("E001", "src/b.py:1", "forbidden file")])
    assert len(non_strict.suppressed) == 1
    assert len(non_strict.unused_suppressions) == 1

    strict = run_rules(root, [flag_all], suppressions=sups, strict_suppressions=True)
    assert_diagnostics(
        strict,
        [
            ("E001", "src/b.py:1", "forbidden file"),
            (UNUSED_SUPPRESSION_CODE, "src/gone.py", "unused suppression"),
        ],
    )


def test_inventory_sparse_roots_checkout_check(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"shared/a.xml": "<x/>", "tasks/t1/scene.yaml": "name: t1\n"})
    inv = scan_repo(root, sparse_roots=("shared", "tasks/t1"))
    assert inv.is_checked_out("shared/a.xml")
    assert inv.is_checked_out("tasks/t1/scene.yaml")
    assert not inv.is_checked_out("tasks/t2/scene.yaml")
