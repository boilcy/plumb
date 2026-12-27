"""Unit tests for ViolationStore baseline freezing, multiset matching, and rule auditing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from plumb.core.baseline import (
    BASELINE_SCHEMA_VERSION,
    BaselineEntry,
    ViolationBaseline,
    apply_baseline,
    baseline_from_diagnostics,
    diagnostic_fingerprint,
    load_baseline,
    save_baseline,
)
from plumb.core.engine import (
    DEAD_RULE_CODE,
    FactStore,
    PlumbConfigError,
    PlumbEngine,
    extractor,
    file_rule,
)
from plumb.core.types import Diagnostic, FileEntry, Inventory
from plumb.testing import make_repo


def test_diagnostic_fingerprint_ignores_line_and_column() -> None:
    d1 = Diagnostic(code="E001", path="src/a.py", message="bad import", line=10, column=1)
    d2 = Diagnostic(code="E001", path="src/a.py", message="bad import", line=42, column=8)
    d3 = Diagnostic(code="E001", path="src/a.py", message="bad import", line=None, column=None)
    d_diff_msg = Diagnostic(code="E001", path="src/a.py", message="other import", line=10, column=1)
    d_diff_path = Diagnostic(code="E001", path="src/b.py", message="bad import", line=10, column=1)
    d_diff_code = Diagnostic(code="E002", path="src/a.py", message="bad import", line=10, column=1)

    fp1 = diagnostic_fingerprint(d1)
    assert len(fp1) == 16
    assert fp1 == fp1.lower()
    assert all(ch in "0123456789abcdef" for ch in fp1)
    assert fp1 == diagnostic_fingerprint(d2) == diagnostic_fingerprint(d3)
    assert fp1 != diagnostic_fingerprint(d_diff_msg)
    assert fp1 != diagnostic_fingerprint(d_diff_path)
    assert fp1 != diagnostic_fingerprint(d_diff_code)


def test_save_and_load_baseline_roundtrip_and_determinism(tmp_path: Path) -> None:
    diags = [
        Diagnostic(code="E002", path="src/z.py", message="second", line=5),
        Diagnostic(code="E001", path="src/a.py", message="first", line=1),
        Diagnostic(code="E001", path="src/a.py", message="first", line=9),
    ]
    baseline = baseline_from_diagnostics(diags)
    assert baseline.schema_version == BASELINE_SCHEMA_VERSION
    assert [(e.code, e.path) for e in baseline.entries] == [
        ("E001", "src/a.py"),
        ("E001", "src/a.py"),
        ("E002", "src/z.py"),
    ]

    out_path = tmp_path / "nested" / "dir" / ".plumb-baseline.json"
    save_baseline(baseline, out_path)
    raw = out_path.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    parsed = json.loads(raw)
    assert parsed["schema_version"] == 1
    assert len(parsed["entries"]) == 3

    loaded = load_baseline(out_path)
    assert loaded == baseline


def test_load_baseline_errors(tmp_path: Path) -> None:
    with pytest.raises(PlumbConfigError, match="Failed to read baseline file"):
        load_baseline(tmp_path / "missing.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(PlumbConfigError, match="Invalid baseline JSON"):
        load_baseline(bad_json)

    not_obj = tmp_path / "list.json"
    not_obj.write_text("[]", encoding="utf-8")
    with pytest.raises(PlumbConfigError, match="JSON object"):
        load_baseline(not_obj)

    wrong_version = tmp_path / "wrong_version.json"
    wrong_version.write_text(json.dumps({"schema_version": 2, "entries": []}), encoding="utf-8")
    with pytest.raises(PlumbConfigError, match="schema_version"):
        load_baseline(wrong_version)

    bool_version = tmp_path / "bool_version.json"
    bool_version.write_text(json.dumps({"schema_version": True, "entries": []}), encoding="utf-8")
    with pytest.raises(PlumbConfigError, match="schema_version"):
        load_baseline(bool_version)

    bad_entries_type = tmp_path / "bad_entries.json"
    bad_entries_type.write_text(
        json.dumps({"schema_version": 1, "entries": {}}),
        encoding="utf-8",
    )
    with pytest.raises(PlumbConfigError, match="'entries' must be a list"):
        load_baseline(bad_entries_type)

    bad_entry_item = tmp_path / "bad_entry_item.json"
    bad_entry_item.write_text(
        json.dumps({"schema_version": 1, "entries": [{"code": "E001", "path": "a.py"}]}),
        encoding="utf-8",
    )
    with pytest.raises(PlumbConfigError, match="fingerprint"):
        load_baseline(bad_entry_item)


def test_apply_baseline_new_frozen_multiset_and_resolved() -> None:
    dup_a = Diagnostic(code="E001", path="src/dup.py", message="forbidden call", line=3)
    dup_b = Diagnostic(code="E001", path="src/dup.py", message="forbidden call", line=12)
    dup_c = Diagnostic(code="E001", path="src/dup.py", message="forbidden call", line=25)
    resolved_diag = Diagnostic(code="E002", path="src/fixed.py", message="old violation", line=7)
    brand_new = Diagnostic(code="E003", path="src/new.py", message="new violation", line=1)

    # Baseline freezes two occurrences of dup, plus one resolved_diag.
    baseline = baseline_from_diagnostics([dup_a, dup_b, resolved_diag])

    # Run with three occurrences of dup (shifted lines) + one brand-new violation; resolved_diag is gone.
    shifted_1 = Diagnostic(code="E001", path="src/dup.py", message="forbidden call", line=103)
    shifted_2 = Diagnostic(code="E001", path="src/dup.py", message="forbidden call", line=112)
    new_diags, frozen_diags, resolved_entries = apply_baseline(
        [shifted_1, shifted_2, dup_c, brand_new],
        baseline,
    )

    assert frozen_diags == (shifted_1, shifted_2)
    assert new_diags == (dup_c, brand_new)
    assert resolved_entries == (
        BaselineEntry(
            code="E002",
            path="src/fixed.py",
            fingerprint=diagnostic_fingerprint(resolved_diag),
            message="old violation",
        ),
    )


def test_apply_baseline_tracks_partial_multiset_resolution() -> None:
    d1 = Diagnostic(code="E001", path="src/dup.py", message="same", line=1)
    d2 = Diagnostic(code="E001", path="src/dup.py", message="same", line=2)
    baseline = baseline_from_diagnostics([d1, d2])

    # Fixing one of the two identical violations leaves one frozen and one resolved.
    new_diags, frozen_diags, resolved_entries = apply_baseline([d1], baseline)
    assert new_diags == ()
    assert frozen_diags == (d1,)
    assert len(resolved_entries) == 1
    assert resolved_entries[0].code == "E001"
    assert resolved_entries[0].path == "src/dup.py"


def test_engine_baseline_and_audit_rules_integration(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "src/legacy.py": "BAD_TOKEN\n",
            "src/clean.py": "ok = 1\n",
        },
    )

    @extractor("test.text", version="1", suffixes=(".py",))
    def text_ext(entry: FileEntry, _inv: Inventory) -> str:
        return entry.read_text()

    @file_rule("r.bad_token", code="T001", extractor_id="test.text", under="src")
    def bad_token_rule(entry: FileEntry, text: str, _store: FactStore) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        for idx, line in enumerate(text.splitlines(), start=1):
            if "BAD_TOKEN" in line:
                diags.append(Diagnostic("T001", entry.rel_path, "contains BAD_TOKEN", line=idx))
        return diags

    @file_rule("r.dead_scope", code="T002", extractor_id="test.text", under="does_not_exist")
    def dead_scope_rule(entry: FileEntry, _text: str, _store: FactStore) -> list[Diagnostic]:
        return [Diagnostic("T002", entry.rel_path, "unreachable", line=1)]

    engine = PlumbEngine()
    engine.register_extractor(text_ext)
    engine.register_rule(bad_token_rule)
    engine.register_rule(dead_scope_rule)

    # Initial run fails on legacy violation; freeze it into baseline.
    initial = engine.run(root)
    assert not initial.ok
    assert len(initial.diagnostics) == 1
    baseline = baseline_from_diagnostics(initial.diagnostics)

    # Shift the violation down by inserting blank lines above it: still frozen -> result.ok is True.
    (root / "src/legacy.py").write_text("\n\n\nBAD_TOKEN\n", encoding="utf-8")
    frozen_run = engine.run(root, baseline=baseline, audit_rules=True)
    assert frozen_run.ok
    assert len(frozen_run.frozen) == 1
    assert frozen_run.frozen[0].line == 4
    assert frozen_run.resolved_baseline == ()

    # audit_rules=True emits PLUMB901 warning only for the dead rule (0 files inspected).
    assert len(frozen_run.diagnostics) == 1
    audit_diag = frozen_run.diagnostics[0]
    assert audit_diag.code == DEAD_RULE_CODE
    assert audit_diag.severity == "warning"
    assert "r.dead_scope" in audit_diag.message
    assert "r.bad_token" not in audit_diag.message

    stats_by_id = {stat.rule_id: stat for stat in frozen_run.rule_stats}
    assert stats_by_id["r.bad_token"].files_inspected == 2
    assert stats_by_id["r.bad_token"].diagnostics_emitted == 1
    assert stats_by_id["r.dead_scope"].files_inspected == 0
    assert stats_by_id["r.dead_scope"].diagnostics_emitted == 0

    # Introduce a new violation: result.ok becomes False while legacy violation stays frozen.
    (root / "src/clean.py").write_text("BAD_TOKEN\n", encoding="utf-8")
    regression_run = engine.run(root, baseline=baseline, audit_rules=False)
    assert not regression_run.ok
    assert len(regression_run.frozen) == 1
    assert [(d.code, d.path) for d in regression_run.diagnostics] == [("T001", "src/clean.py")]

    # Fix both violations: resolved_baseline reports the fixed legacy entry, and PLUMB901 still
    # does NOT fire for r.bad_token (which inspected 2 files even with 0 diagnostics).
    (root / "src/legacy.py").write_text("ok = 1\n", encoding="utf-8")
    (root / "src/clean.py").write_text("ok = 2\n", encoding="utf-8")
    fixed_run = engine.run(root, baseline=baseline, audit_rules=True)
    assert fixed_run.ok
    assert fixed_run.frozen == ()
    assert len(fixed_run.resolved_baseline) == 1
    assert fixed_run.resolved_baseline[0].path == "src/legacy.py"
    assert [d.code for d in fixed_run.diagnostics] == [DEAD_RULE_CODE]
    assert all("r.dead_scope" in d.message for d in fixed_run.diagnostics)


def test_empty_violation_baseline_defaults() -> None:
    empty = ViolationBaseline()
    assert empty.schema_version == BASELINE_SCHEMA_VERSION
    assert empty.entries == ()


def test_apply_baseline_scopes_resolved_entries_to_active_codes(tmp_path: Path) -> None:
    d_e1 = Diagnostic(code="E001", path="src/a.py", message="issue 1", line=1)
    d_e2 = Diagnostic(code="E002", path="src/b.py", message="issue 2", line=1)
    baseline = baseline_from_diagnostics([d_e1, d_e2])

    # Filtering to E001 when E001 is still present must NOT report E002 as resolved.
    new_diags, frozen_diags, resolved = apply_baseline([d_e1], baseline, active_codes=["E001"])
    assert new_diags == ()
    assert frozen_diags == (d_e1,)
    assert resolved == ()

    # Filtering to E001 when E001 is fixed reports only E001 as resolved, not E002.
    new_diags, frozen_diags, resolved = apply_baseline([], baseline, active_codes=["E001"])
    assert new_diags == ()
    assert frozen_diags == ()
    assert [(e.code, e.path) for e in resolved] == [("E001", "src/a.py")]

    # End-to-end through PlumbEngine.run with only_codes and only_ids.
    root = make_repo(tmp_path, {"src/a.py": "bad\n", "src/b.py": "bad\n"})

    @extractor("test.raw", version="1", suffixes=(".py",))
    def raw_ext(entry: FileEntry, _inv: Inventory) -> str:
        return entry.read_text()

    @file_rule("r.e1", code="E001", extractor_id="test.raw", include_globs=("src/a.py",))
    def r_e1(entry: FileEntry, _text: str, _store: FactStore) -> list[Diagnostic]:
        return [Diagnostic("E001", entry.rel_path, "issue 1", line=1)]

    @file_rule("r.e2", code="E002", extractor_id="test.raw", include_globs=("src/b.py",))
    def r_e2(entry: FileEntry, _text: str, _store: FactStore) -> list[Diagnostic]:
        return [Diagnostic("E002", entry.rel_path, "issue 2", line=1)]

    engine = PlumbEngine()
    engine.register_extractor(raw_ext)
    engine.register_rule(r_e1)
    engine.register_rule(r_e2)

    res_filtered = engine.run(root, baseline=baseline, only_codes=["E001"])
    assert res_filtered.ok
    assert len(res_filtered.frozen) == 1
    assert res_filtered.resolved_baseline == ()

    res_by_id = engine.run(root, baseline=baseline, only_ids=["r.e2"])
    assert res_by_id.ok
    assert len(res_by_id.frozen) == 1
    assert res_by_id.resolved_baseline == ()


def test_shared_rule_code_baseline_not_falsely_resolved_under_only_ids(tmp_path: Path) -> None:
    root = make_repo(tmp_path, {"src/a.py": "bad\n"})

    @extractor("test.shared_raw", version="1", suffixes=(".py",))
    def raw_ext(entry: FileEntry, _inv: Inventory) -> str:
        return entry.read_text()

    @file_rule("r1", code="S001", extractor_id="test.shared_raw")
    def r1_clean(_entry: FileEntry, _text: str, _store: FactStore) -> list[Diagnostic]:
        return []

    @file_rule("r2", code="S001", extractor_id="test.shared_raw")
    def r2_emitting(entry: FileEntry, text: str, _store: FactStore) -> list[Diagnostic]:
        if "bad" in text:
            return [Diagnostic("S001", entry.rel_path, "shared issue", line=1)]
        return []

    engine = PlumbEngine()
    engine.register_extractor(raw_ext)
    engine.register_rule(r1_clean)
    engine.register_rule(r2_emitting)

    baseline = baseline_from_diagnostics(engine.run(root).diagnostics)
    assert len(baseline.entries) == 1

    # Running only r1 (clean) while r2 (emitting) did not run must NOT mark S001 resolved.
    res_partial = engine.run(root, baseline=baseline, only_ids=["r1"])
    assert res_partial.ok
    assert res_partial.frozen == ()
    assert res_partial.resolved_baseline == ()

    # Fixing the file and running all S001 rules reports S001 as resolved.
    (root / "src/a.py").write_text("ok\n", encoding="utf-8")
    res_full_code = engine.run(root, baseline=baseline, only_codes=["S001"])
    assert res_full_code.ok
    assert [(e.code, e.path) for e in res_full_code.resolved_baseline] == [("S001", "src/a.py")]
