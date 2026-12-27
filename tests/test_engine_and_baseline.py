"""Tests for PlumbEngine, FactStore Read-Set tracking, governance PLUMB900-902, and baseline v2."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from plumb.core.baseline import (
    BASELINE_SCHEMA_VERSION,
    apply_baseline,
    baseline_from_diagnostics,
    diagnostic_fingerprint,
    load_baseline,
    save_baseline,
)
from plumb.core.engine import (
    DEAD_RULE_CODE,
    STALE_CONFIG_CODE,
    UNUSED_SUPPRESSION_CODE,
    FactStore,
    PlumbEngine,
    RunOptions,
    extractor,
    query,
    repo_rule,
    run_rules,
)
from plumb.core.glob import PlumbConfigError
from plumb.core.graph import GraphSource, RelationGraph
from plumb.core.model import Diagnostic, FileScope, Rule, Suppression
from plumb.core.scanner import ScanOptions
from plumb.testing import assert_diagnostics, make_repo


def test_engine_rejects_duplicate_registrations_across_all_5_registries() -> None:
    engine = PlumbEngine()
    ext = extractor("e1")(lambda e, _inv: e.rel_path)
    q = query("q1", requires=("e1",))(lambda _s, _p: RelationGraph("s", frozenset(), {}, ()))
    gs = GraphSource("s1", q, lambda _r, _sc: ())
    r = repo_rule("r1", code="C1")(lambda _s: ())

    engine.register_extractor(ext)
    with pytest.raises(PlumbConfigError, match="Duplicate extractor"):
        engine.register_extractor(ext)

    engine.register_query(q)
    with pytest.raises(PlumbConfigError, match="Duplicate query"):
        engine.register_query(q)

    engine.register_graph_source(gs)
    with pytest.raises(PlumbConfigError, match="Duplicate graph source"):
        engine.register_graph_source(gs)

    engine.register_rule_factory("f1", lambda **_kw: r)
    with pytest.raises(PlumbConfigError, match="Duplicate rule factory"):
        engine.register_rule_factory("f1", lambda **_kw: r)

    engine.register_rule(r)
    with pytest.raises(PlumbConfigError, match="Duplicate rule id"):
        engine.register_rule(r)


def test_engine_validates_missing_and_cyclic_query_deps_and_wraps_rule_errors(
    tmp_path: Path,
) -> None:
    repo = make_repo(tmp_path, {"a.txt": "hi\n"})

    eng = PlumbEngine()
    eng.register_rule(Rule("r1", "C1", "", ("missing.ext",), lambda _s: ()))
    with pytest.raises(PlumbConfigError, match="requires unknown"):
        eng.run(repo)

    eng2 = PlumbEngine()
    eng2.register_query(query("qa", requires=("qb",))(lambda s, p: s.query("qb", p)))
    eng2.register_query(query("qb", requires=("qa",))(lambda s, p: s.query("qa", p)))
    eng2.register_rule(Rule("r1", "C1", "", ("qa",), lambda s: s.query("qa", None)))
    with pytest.raises(PlumbConfigError, match="Cyclic query"):
        eng2.run(repo)

    eng3 = PlumbEngine()

    def boom(_s: FactStore) -> list[Diagnostic]:
        raise RuntimeError("kaboom")

    eng3.register_rule(Rule("r_boom", "B1", "", (), boom))
    with pytest.raises(PlumbConfigError, match=r"Rule 'r_boom' \(B1\) failed: kaboom"):
        eng3.run(repo)


def test_factstore_read_set_and_exclude_hits_replay_across_cached_queries(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, {"src/a.txt": "ok\n", "src/skip.txt": "no\n"})
    calls = 0

    @extractor("txt", suffixes=(".txt",))
    def ext_txt(entry, _inv):
        nonlocal calls
        calls += 1
        return entry.read_text()

    @query("q_all", requires=("txt",))
    def q_all(store, scope: FileScope):
        return [e.rel_path for e, _ in store.facts(ext_txt, scope)]

    scope = FileScope(under="src", exclude_globs=("src/skip.txt",))
    r1 = Rule(
        "r1", "C1", "", ("q_all",), lambda s: (s.query(q_all, scope), ())[1], file_scope=scope
    )
    r2 = Rule(
        "r2", "C2", "", ("q_all",), lambda s: (s.query(q_all, scope), ())[1], file_scope=scope
    )

    res = run_rules(repo, [r1, r2], extractors=[ext_txt], queries=[q_all])
    assert res.ok
    assert calls == 1  # single extraction shared
    # Both rules observe 1 inspected file and 0 stale excludes (cache hit replayed Read-Set & exclude_hits!)
    assert [(st.rule_id, st.files_inspected, st.stale_excludes) for st in res.rule_stats] == [
        ("r1", 1, ()),
        ("r2", 1, ()),
    ]


def test_governance_plumb901_empty_rule_and_plumb902_stale_exclude(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, {"src/a.py": "x = 1\n", "src/b.py": "y = 2\n"})
    empty_scope = FileScope(under="missing_dir")
    stale_scope = FileScope(under="src", exclude_globs=("src/never_matches.py",))

    r_empty = Rule(
        "r.empty",
        "E1",
        "",
        (),
        lambda s: [Diagnostic("E1", e.rel_path, "m") for e in s.iter_files(empty_scope)],
        file_scope=empty_scope,
    )
    r_allowed = Rule(
        "r.allow",
        "E2",
        "",
        (),
        lambda s: [Diagnostic("E2", e.rel_path, "m") for e in s.iter_files(empty_scope)],
        file_scope=empty_scope,
        allow_empty=True,
    )
    r_neg = Rule(
        "r.neg",
        "E3",
        "",
        (),
        lambda s: [Diagnostic("E3", e.rel_path, "m") for e in s.iter_files(empty_scope)],
        file_scope=empty_scope,
        negative_existence=True,
    )
    r_stale = Rule(
        "r.stale",
        "E4",
        "",
        (),
        lambda s: (s.iter_files(stale_scope), ())[1],
        file_scope=stale_scope,
    )

    # Default empty_rule_behavior = "error"
    res = run_rules(repo, [r_empty, r_allowed, r_neg, r_stale])
    codes_sev = [(d.code, d.severity, d.subject) for d in res.diagnostics]
    assert (DEAD_RULE_CODE, "error", "empty_rule:r.empty") in codes_sev
    assert (STALE_CONFIG_CODE, "warning", "stale_exclude:r.stale:src/never_matches.py") in codes_sev
    assert not any("r.allow" in d.subject or "r.neg" in d.subject for d in res.diagnostics)

    # Warn mode + sparse exemption
    res_warn = run_rules(
        repo,
        [r_empty],
        options=RunOptions(empty_rule_behavior="warn"),
    )
    assert res_warn.diagnostics[0].severity == "warning"

    res_sparse = run_rules(
        repo,
        [r_empty],
        options=RunOptions(scan=ScanOptions(sparse_roots=("src",))),
    )
    assert res_sparse.diagnostics == ()


def test_partial_files_mode_and_filtered_suppression_baseline_scoping(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, {"a.py": "x = 1\n", "b.py": "y = 2\n"})
    r_file = Rule(
        "r.file",
        "C1",
        "",
        (),
        lambda s: [
            Diagnostic("C1", e.rel_path, "bad", subject=f"bad:{e.rel_path}") for e in s.iter_files()
        ],
        scope="file",
    )
    r_repo = Rule(
        "r.repo",
        "C1",
        "",
        (),
        lambda _s: [Diagnostic("C1", "b.py", "repo issue", subject="repo:b.py")],
        scope="repo",
    )

    # Full baseline captures all 3 violations.
    full = run_rules(repo, [r_file, r_repo])
    assert len(full.diagnostics) == 3
    base = baseline_from_diagnostics(full.diagnostics)
    assert base.schema_version == BASELINE_SCHEMA_VERSION == 2

    # Partial --files run executes ONLY file-scoped rule, skips repo rule, suppresses PLUMB900-902,
    # and freezes matching violation without falsely resolving untouched baseline entries.
    partial = run_rules(
        repo,
        [r_file, r_repo],
        options=RunOptions(
            files=("a.py",),
            suppressions=(Suppression("C1", "never.py", "unused"),),
            baseline=base,
            strict_baseline=True,
        ),
    )
    assert partial.rules_executed == ("r.file",)
    assert partial.skipped_rules == ("r.repo",)
    assert len(partial.frozen) == 1
    assert partial.resolved_baseline == ()
    assert partial.diagnostics == ()  # No PLUMB900/901/902 on partial run!

    # Filtered full-repo run by only_ids=("r.file",): C1 is shared with r.repo, so NOT fully covered!
    filt = run_rules(
        repo,
        [r_file, r_repo],
        options=RunOptions(
            only_ids=("r.file",),
            suppressions=(
                Suppression("C1", "never.py", "shared code"),
                Suppression("*", "never.py", "wildcard"),
            ),
            baseline=base,
            strict_baseline=True,
        ),
    )
    assert filt.unused_suppressions == ()
    assert filt.resolved_baseline == ()
    assert filt.diagnostics == ()


def test_baseline_v2_subject_stability_strict_baseline_and_v1_rejection(tmp_path: Path) -> None:
    d_old = Diagnostic("X1", "src/a.py", "old wording", line=10, subject="src.a->src.b")
    d_new_msg = Diagnostic("X1", "src/a.py", "reworded message", line=42, subject="src.a->src.b")
    assert diagnostic_fingerprint(d_old) == diagnostic_fingerprint(d_new_msg)

    base = baseline_from_diagnostics([d_old])
    b_path = tmp_path / ".plumb-baseline.json"
    save_baseline(base, b_path)
    loaded = load_baseline(b_path)
    assert loaded == base

    new_d, frozen, resolved = apply_baseline([d_new_msg], loaded)
    assert new_d == () and len(frozen) == 1 and resolved == ()

    # v1 baseline rejected with helpful message.
    v1_path = tmp_path / "v1.json"
    v1_path.write_text(json.dumps({"schema_version": 1, "entries": []}), encoding="utf-8")
    with pytest.raises(PlumbConfigError, match="schema_version"):
        load_baseline(v1_path)

    # strict_baseline emits PLUMB902 error when an entry is resolved.
    repo = make_repo(tmp_path, {"src/a.py": "ok = 1\n"})
    clean_rule = Rule("r.x1", "X1", "", (), lambda s: (s.iter_files(), ())[1])
    res = run_rules(repo, [clean_rule], options=RunOptions(baseline=base, strict_baseline=True))
    assert_diagnostics(res, [(STALE_CONFIG_CODE, "src/a.py", "resolved baseline entry X1")])
    assert not res.ok


def test_strict_suppressions_emits_plumb900_and_centralized_stamping(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, {"a.py": "x = 1\n"})
    r = Rule(
        "r.warn",
        "W1",
        "desc",
        (),
        lambda s: [Diagnostic("", e.rel_path, "msg") for e in s.iter_files()],
        severity="warning",
        rationale="why",
        fix_hint="how",
    )
    res = run_rules(
        repo,
        [r],
        options=RunOptions(suppressions=(Suppression("W1", "other.py", "stale"),)),
    )
    by_code = {d.code: d for d in res.diagnostics}
    assert by_code["W1"].severity == "warning"
    assert by_code["W1"].rule_id == "r.warn"
    assert by_code["W1"].rationale == "why"
    assert by_code["W1"].fix_hint == "how"
    assert UNUSED_SUPPRESSION_CODE in by_code


def test_governance_codes_never_baselined_and_stale_exclude_with_all_excluded(
    tmp_path: Path,
) -> None:
    repo = make_repo(tmp_path, {"src/a.py": "x = 1\n"})
    # Rule where 1st exclude_glob excludes ALL files (allow_empty=True), 2nd exclude_glob is stale!
    scope = FileScope(under="src", exclude_globs=("src/**", "src/never_hits.py"))
    rule = Rule(
        "r.all_exc",
        "E1",
        "",
        (),
        lambda s: [Diagnostic("E1", e.rel_path, "hit") for e in s.iter_files(scope)],
        file_scope=scope,
        allow_empty=True,
    )
    stale_sup = Suppression("E1", "missing.py", "stale")
    # First run produces PLUMB900 (unused suppression) and PLUMB902 (stale exclude_glob).
    res1 = run_rules(repo, [rule], options=RunOptions(suppressions=(stale_sup,)))
    codes1 = {d.code for d in res1.diagnostics}
    assert UNUSED_SUPPRESSION_CODE in codes1
    assert STALE_CONFIG_CODE in codes1

    # Even if a baseline explicitly contains those PLUMB900/PLUMB902 entries, they MUST NOT be frozen!
    bogus_base = baseline_from_diagnostics(res1.diagnostics)
    res2 = run_rules(
        repo,
        [rule],
        options=RunOptions(suppressions=(stale_sup,), baseline=bogus_base),
    )
    assert res2.frozen == ()
    codes2 = {d.code for d in res2.diagnostics}
    assert UNUSED_SUPPRESSION_CODE in codes2
    assert STALE_CONFIG_CODE in codes2
