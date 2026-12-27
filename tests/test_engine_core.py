"""Unit tests for plumb core types, scanner, FactStore, DAG engine, and suppressions."""

from __future__ import annotations

from pathlib import Path

import pytest

from plumb.core.engine import (
    DEAD_RULE_CODE,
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


def test_match_posix_glob_edge_cases() -> None:
    # Trailing /** matches descendants only, never a plain file of the same name.
    assert not match_posix_glob("foo", "foo/**")
    assert not match_posix_glob("foobar", "foo/**")
    assert match_posix_glob("src/a.py", "src/**")
    assert match_posix_glob("src/a/b.py", "src/**")

    # Negated character classes must not cross '/'.
    assert not match_posix_glob("x/y", "x[!a]y")
    assert not match_posix_glob("x/y", "x[^a]y")
    assert match_posix_glob("xby", "x[!a]y")
    assert not match_posix_glob("xay", "x[!a]y")
    assert match_posix_glob("5", "[!-a]")
    assert not match_posix_glob("-", "[!-a]")
    assert match_posix_glob("b", "[!]a]")
    assert not match_posix_glob("]", "[!]a]")

    # Backslash inside character class must not crash regex compilation.
    assert not match_posix_glob("a", "[\\]")
    assert match_posix_glob("\\", "[\\]")
    assert match_posix_glob("a", "[!\\]")
    assert not match_posix_glob("/", "[!\\]")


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


def test_derived_cache_hit_replays_inspected_files_for_audit_rules(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "src/a.py": "x = 1\n",
            "src/b.py": "y = 2\n",
            "docs/readme.md": "# hi\n",
        },
    )

    @extractor("demo.text", version="1")
    def text_ext(entry: FileEntry, _inv: Inventory) -> str:
        return entry.read_text()

    @derived("demo.py_texts", requires=("demo.text",))
    def py_texts(store: FactStore) -> dict[str, str]:
        return {e.rel_path: val for e, val in store.facts("demo.text", suffixes=(".py",))}

    @derived("demo.all_texts", requires=("demo.py_texts", "demo.text"))
    def all_texts(store: FactStore) -> dict[str, str]:
        merged = dict(store.derived("demo.py_texts"))
        for e, val in store.facts("demo.text", suffixes=(".md",)):
            merged[e.rel_path] = val
        return merged

    @repo_rule("r.first", code="D001", requires=("demo.all_texts",))
    def first_rule(store: FactStore) -> list[Diagnostic]:
        assert len(store.derived("demo.all_texts")) == 3
        return []

    @repo_rule("r.second", code="D002", requires=("demo.all_texts",))
    def second_rule(store: FactStore) -> list[Diagnostic]:
        assert len(store.derived("demo.all_texts")) == 3
        return []

    @repo_rule("r.child_only", code="D003", requires=("demo.py_texts",))
    def child_only_rule(store: FactStore) -> list[Diagnostic]:
        assert len(store.derived("demo.py_texts")) == 2
        return []

    result = run_rules(
        root,
        [first_rule, second_rule, child_only_rule],
        extractors=[text_ext],
        derived_predicates=[py_texts, all_texts],
        audit_rules=True,
    )
    assert result.ok
    assert [d for d in result.diagnostics if d.code == DEAD_RULE_CODE] == []
    stats = {s.rule_id: s for s in result.rule_stats}
    assert stats["r.first"].files_inspected == 3
    assert stats["r.second"].files_inspected == 3
    # Child derived predicate must only record its own read-set (2 .py files), not parent's .md.
    assert stats["r.child_only"].files_inspected == 2


def test_strict_suppressions_scoped_under_only_codes_and_only_ids(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"src/a.py": "ok\n"})

    @repo_rule("r.one", code="E001")
    def rule_one(store: FactStore) -> list[Diagnostic]:
        store.iter_files()
        return []

    @repo_rule("r.two", code="E002")
    def rule_two(store: FactStore) -> list[Diagnostic]:
        store.iter_files()
        return []

    sups = [
        Suppression(code="E001", path_glob="src/stale1.py", reason="stale E001"),
        Suppression(code="E002", path_glob="src/stale2.py", reason="stale E002"),
        Suppression(code="*", path_glob="src/stale_any.py", reason="stale wildcard"),
    ]

    by_code = run_rules(
        root,
        [rule_one, rule_two],
        suppressions=sups,
        strict_suppressions=True,
        only_codes=["E001"],
    )
    assert {s.code for s in by_code.unused_suppressions} == {"E001"}
    assert_diagnostics(
        by_code,
        [
            (UNUSED_SUPPRESSION_CODE, "src/stale1.py", "'E001'"),
        ],
    )

    by_id = run_rules(
        root,
        [rule_one, rule_two],
        suppressions=sups,
        strict_suppressions=True,
        only_ids=["r.two"],
    )
    assert {s.code for s in by_id.unused_suppressions} == {"E002"}
    assert_diagnostics(
        by_id,
        [
            (UNUSED_SUPPRESSION_CODE, "src/stale2.py", "'E002'"),
        ],
    )

    # Unfiltered run checks all suppressions including wildcard "*".
    unfiltered = run_rules(
        root,
        [rule_one, rule_two],
        suppressions=sups,
        strict_suppressions=True,
    )
    assert {s.code for s in unfiltered.unused_suppressions} == {"E001", "E002", "*"}


def test_wildcard_suppression_not_false_positive_when_filtered(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"src/a.py": "bad\n"})

    @repo_rule("r.e1", code="E001")
    def rule_e1(store: FactStore) -> list[Diagnostic]:
        store.iter_files()
        return []

    @repo_rule("r.e2", code="E002")
    def rule_e2(store: FactStore) -> list[Diagnostic]:
        return [Diagnostic("E002", f.rel_path, "e2 hit", line=1) for f in store.iter_files()]

    active_wildcard = [Suppression(code="*", path_glob="src/a.py", reason="used by E002")]

    # Filtered to E001 or an unmatched code must NOT flag wildcard suppression as unused.
    res_e1 = run_rules(
        root,
        [rule_e1, rule_e2],
        suppressions=active_wildcard,
        strict_suppressions=True,
        only_codes=["E001"],
    )
    assert res_e1.ok
    assert res_e1.unused_suppressions == ()
    assert res_e1.diagnostics == ()

    res_none = run_rules(
        root,
        [rule_e1, rule_e2],
        suppressions=active_wildcard,
        strict_suppressions=True,
        only_codes=["NO_SUCH_RULE"],
    )
    assert res_none.ok
    assert res_none.unused_suppressions == ()
    assert res_none.diagnostics == ()

    # Unfiltered run accepts active wildcard (used by E002) and catches genuinely unused "*".
    res_full_ok = run_rules(
        root,
        [rule_e1, rule_e2],
        suppressions=active_wildcard,
        strict_suppressions=True,
    )
    assert res_full_ok.ok
    assert len(res_full_ok.suppressed) == 1
    assert res_full_ok.unused_suppressions == ()

    stale_wildcard = [Suppression(code="*", path_glob="src/never.py", reason="stale")]
    res_full_stale = run_rules(
        root,
        [rule_e1, rule_e2],
        suppressions=[*active_wildcard, *stale_wildcard],
        strict_suppressions=True,
    )
    assert_diagnostics(
        res_full_stale,
        [(UNUSED_SUPPRESSION_CODE, "src/never.py", "'*'")],
    )


def test_shared_rule_code_suppression_guarded_under_only_ids(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"src/a.py": "bad\n"})

    @repo_rule("r1", code="S001")
    def rule_clean(store: FactStore) -> list[Diagnostic]:
        store.iter_files()
        return []

    @repo_rule("r2", code="S001")
    def rule_emitting(store: FactStore) -> list[Diagnostic]:
        return [Diagnostic("S001", f.rel_path, "shared hit", line=1) for f in store.iter_files()]

    sup_active = [Suppression(code="S001", path_glob="src/a.py", reason="used by r2")]
    sup_stale = [Suppression(code="S001", path_glob="src/gone.py", reason="stale")]

    # Running only r1 does not cover all S001 rules -> must NOT emit false PLUMB900.
    partial = run_rules(
        root,
        [rule_clean, rule_emitting],
        suppressions=sup_active,
        strict_suppressions=True,
        only_ids=["r1"],
    )
    assert partial.ok
    assert partial.unused_suppressions == ()
    assert partial.diagnostics == ()

    # Running all S001 rules via only_codes=["S001"] covers S001 fully and catches stale entries.
    full_code = run_rules(
        root,
        [rule_clean, rule_emitting],
        suppressions=[*sup_active, *sup_stale],
        strict_suppressions=True,
        only_codes=["S001"],
    )
    assert len(full_code.suppressed) == 1
    assert_diagnostics(
        full_code,
        [(UNUSED_SUPPRESSION_CODE, "src/gone.py", "'S001'")],
    )


def test_rule_execution_exception_wrapped_in_config_error(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"src/a.py": "x = 1\n"})

    @repo_rule("plugin.boom", code="BOOM001")
    def broken_rule(_store: FactStore) -> list[Diagnostic]:
        raise RuntimeError("unexpected crash")

    with pytest.raises(
        PlumbConfigError, match=r"Rule 'plugin\.boom' \(BOOM001\) failed: unexpected crash"
    ):
        run_rules(root, [broken_rule])
