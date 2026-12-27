"""Unit tests for plumb reporters, TOML config/plugin loader, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pytest

import plumb
from plumb.app.cli import main
from plumb.app.config import LoadedConfig, load_config_into_engine
from plumb.core.baseline import diagnostic_fingerprint
from plumb.core.engine import FactStore, PlumbConfigError, PlumbEngine, repo_rule
from plumb.app.reporters import SARIF_SCHEMA, SARIF_VERSION, format_json, format_sarif, format_text
from plumb.testing import make_repo
from plumb.core.types import Diagnostic, Rule, RuleStats, RunResult, Suppression


def _make_sample_result(
    tmp_path: Path,
    *,
    diagnostics: tuple[Diagnostic, ...] = (),
    suppressed: tuple[Diagnostic, ...] = (),
    unused_suppressions: tuple[Suppression, ...] = (),
    rules_executed: tuple[str, ...] = ("demo.rule_a",),
    files_scanned: int = 3,
    rule_stats: tuple[RuleStats, ...] = (),
) -> RunResult:
    return RunResult(
        repo_root=tmp_path,
        diagnostics=diagnostics,
        suppressed=suppressed,
        unused_suppressions=unused_suppressions,
        rules_executed=rules_executed,
        files_scanned=files_scanned,
        rule_stats=rule_stats,
    )


def _sample_rule_factory(
    *,
    id: str,
    code: str,
    forbidden_name: str,
    description: str = "",
) -> Rule:
    @repo_rule(id=id, code=code, description=description or f"Forbid file named {forbidden_name}")
    def _check(store: FactStore) -> list[Diagnostic]:
        return [
            Diagnostic(
                code=code,
                path=entry.rel_path,
                message=f"forbidden file {forbidden_name!r}",
                line=1,
            )
            for entry in store.inventory.files
            if Path(entry.rel_path).name == forbidden_name
        ]

    return _check


# ---------------------------------------------------------------------------
# Reporters
# ---------------------------------------------------------------------------


def test_format_text_clean_and_suppressed(tmp_path: Path) -> None:
    clean = _make_sample_result(tmp_path, rules_executed=("r1", "r2"), files_scanned=5)
    assert format_text(clean) == "plumb: OK (2 rule(s), 5 file(s) scanned, 0 violations)"

    with_sup = _make_sample_result(
        tmp_path,
        suppressed=(Diagnostic(code="E001", path="a.py", message="ignored"),),
        rules_executed=("r1",),
        files_scanned=2,
    )
    out = format_text(with_sup)
    assert out == "plumb: OK (1 rule(s), 2 file(s) scanned, 0 violations, 1 suppressed)"


def test_format_text_diagnostics_and_verbose(tmp_path: Path) -> None:
    d1 = Diagnostic(
        code="ARCH001",
        path="pkg/bad.py",
        line=12,
        column=5,
        message="disallowed import 'rclpy'",
        rule_id="arch.no_ros",
        rationale="SDK must stay ROS-free.",
        fix_hint="Remove the rclpy import.",
    )
    d2 = Diagnostic(
        code="ARCH002",
        path="README.md",
        severity="warning",
        message="minor warning",
        rule_id="arch.warn",
    )
    res = _make_sample_result(
        tmp_path,
        diagnostics=(d1, d2),
        files_scanned=4,
        rule_stats=(
            RuleStats(
                rule_id="arch.no_ros",
                code="ARCH001",
                files_inspected=4,
                diagnostics_emitted=1,
            ),
        ),
    )

    concise = format_text(res, verbose=False)
    lines = concise.splitlines()
    assert lines[0] == "pkg/bad.py:12:5: ARCH001 disallowed import 'rclpy'"
    assert lines[1] == "  fix: Remove the rclpy import."
    assert lines[2] == "README.md: ARCH002 minor warning"
    assert "rationale:" not in concise
    assert "rule stats:" not in concise
    assert lines[-1] == "plumb: FAILED (1 rule(s), 4 file(s) scanned, 2 violation(s), 1 error(s))"

    verbose = format_text(res, verbose=True)
    assert "  rationale: SDK must stay ROS-free." in verbose
    assert "  fix: Remove the rclpy import." in verbose
    assert "rule stats:" in verbose
    assert "  ARCH001 arch.no_ros: 4 file(s) inspected, 1 diagnostic(s)" in verbose


def test_format_text_warning_only_reports_ok(tmp_path: Path) -> None:
    warn = Diagnostic(code="W001", path="docs/a.md", severity="warning", message="heads up")
    res = _make_sample_result(tmp_path, diagnostics=(warn,), files_scanned=1)
    out = format_text(res)
    assert "plumb: OK (1 rule(s), 1 file(s) scanned, 1 violation(s), 0 error(s))" in out


def test_format_json_structure_and_determinism(tmp_path: Path) -> None:
    d1 = Diagnostic(
        code="E001",
        path="src/a.py",
        line=3,
        column=1,
        message="bad import",
        rule_id="r.bad_import",
        rationale="why",
        fix_hint="fix it",
    )
    sup_diag = Diagnostic(code="E002", path="src/b.py", message="suppressed finding")
    unused = Suppression(code="E003", path_glob="src/c.py", reason="legacy exception")
    res = _make_sample_result(
        tmp_path,
        diagnostics=(d1,),
        suppressed=(sup_diag,),
        unused_suppressions=(unused,),
        rules_executed=("r.bad_import",),
        files_scanned=7,
    )

    text_1 = format_json(res)
    text_2 = format_json(res)
    assert text_1 == text_2

    data = json.loads(text_1)
    assert data["ok"] is False
    assert data["repo_root"] == str(tmp_path)
    assert data["files_scanned"] == 7
    assert data["rules_executed"] == ["r.bad_import"]
    assert len(data["diagnostics"]) == 1
    assert data["diagnostics"][0]["code"] == "E001"
    assert data["diagnostics"][0]["line"] == 3
    assert data["diagnostics"][0]["column"] == 1
    assert len(data["suppressed"]) == 1
    assert data["suppressed"][0]["code"] == "E002"
    assert data["unused_suppressions"] == [
        {"code": "E003", "path_glob": "src/c.py", "reason": "legacy exception"}
    ]


def test_format_sarif_v210_schema(tmp_path: Path) -> None:
    d1 = Diagnostic(
        code="P001",
        path="src/foo.py",
        line=10,
        column=4,
        severity="error",
        message="forbidden symbol",
        rule_id="py.forbid_symbols",
        rationale="Keep API surface minimal.",
        fix_hint="Delete symbol.",
    )
    d2 = Diagnostic(
        code="P001",
        path="src/bar.py",
        line=20,
        severity="warning",
        message="another finding",
        rule_id="py.forbid_symbols",
    )
    d3 = Diagnostic(
        code="P002",
        path="",
        severity="note",
        message="repo-level note",
        rule_id="repo.note",
    )
    res = _make_sample_result(tmp_path, diagnostics=(d1, d2, d3), files_scanned=2)

    sarif = json.loads(format_sarif(res, tool_version="9.9.9"))
    assert sarif["$schema"] == SARIF_SCHEMA
    assert sarif["version"] == SARIF_VERSION == "2.1.0"
    assert len(sarif["runs"]) == 1

    run = sarif["runs"][0]
    driver = run["tool"]["driver"]
    assert driver["name"] == "plumb"
    assert driver["version"] == "9.9.9"
    assert [r["id"] for r in driver["rules"]] == ["P001", "P002"]
    assert driver["rules"][0]["fullDescription"]["text"] == "Keep API surface minimal."
    assert driver["rules"][0]["help"]["text"] == "Delete symbol."

    results = run["results"]
    assert len(results) == 3

    r0 = results[0]
    assert r0["ruleId"] == "P001"
    assert r0["level"] == "error"
    assert r0["message"]["text"] == "forbidden symbol"
    assert r0["partialFingerprints"] == {"plumb/v1": diagnostic_fingerprint(d1)}
    loc0 = r0["locations"][0]["physicalLocation"]
    assert loc0["artifactLocation"]["uri"] == "src/foo.py"
    assert loc0["region"] == {"startLine": 10, "startColumn": 4}

    r1 = results[1]
    assert r1["level"] == "warning"
    assert r1["partialFingerprints"] == {"plumb/v1": diagnostic_fingerprint(d2)}
    assert r1["locations"][0]["physicalLocation"]["region"] == {"startLine": 20}

    r2 = results[2]
    assert r2["ruleId"] == "P002"
    assert r2["level"] == "note"
    assert r2["partialFingerprints"] == {"plumb/v1": diagnostic_fingerprint(d3)}
    loc2 = r2["locations"][0]["physicalLocation"]
    assert loc2["artifactLocation"]["uri"] == "."
    assert "region" not in loc2


# ---------------------------------------------------------------------------
# Config & Plugin Loader
# ---------------------------------------------------------------------------


def test_load_config_absent_default_returns_defaults(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, {"README.md": "# hi\n"})
    engine = PlumbEngine()
    loaded = load_config_into_engine(engine, repo)
    assert loaded == LoadedConfig(
        config_path=None,
        exclude_dirs=None,
        extra_exclude_dirs=(),
        strict_suppressions=False,
        detect_sparse=False,
        suppressions=(),
        plugins=(),
    )


def test_load_config_explicit_missing_raises(tmp_path: Path) -> None:
    repo = make_repo(tmp_path, {"README.md": "# hi\n"})
    engine = PlumbEngine()
    with pytest.raises(PlumbConfigError, match="Config file not found"):
        load_config_into_engine(engine, repo, config_path=repo / "missing.toml")


def test_load_config_rules_nested_params_and_flat_kwargs(tmp_path: Path) -> None:
    toml_text = """
[plumb]
extra_exclude_dirs = ["generated"]
strict_suppressions = true
detect_sparse = true

[[rules]]
id = "rule.nested"
code = "F001"
type = "demo.forbid_file"
rationale = "No secret files."
fix_hint = "Remove secret.txt"
params = { forbidden_name = "secret.txt" }

[[rules]]
id = "rule.flat"
code = "F002"
type = "demo.forbid_file"
description = "Custom flat description"
forbidden_name = "legacy.txt"

[[suppressions]]
code = "F002"
path_glob = "ok/**"
reason = "Approved temporary waiver"
"""
    repo = make_repo(
        tmp_path,
        {
            "plumb.toml": toml_text,
            "src/secret.txt": "nope",
            "ok/legacy.txt": "waived",
            "generated/secret.txt": "excluded",
        },
    )
    engine = PlumbEngine()
    loaded = load_config_into_engine(
        engine,
        repo,
        rule_factories={"demo.forbid_file": _sample_rule_factory},
    )

    assert loaded.config_path == (repo / "plumb.toml").resolve()
    assert loaded.extra_exclude_dirs == ("generated",)
    assert loaded.strict_suppressions is True
    assert loaded.detect_sparse is True
    assert len(loaded.suppressions) == 1
    assert engine.rules["rule.nested"].rationale == "No secret files."
    assert engine.rules["rule.nested"].fix_hint == "Remove secret.txt"
    assert engine.rules["rule.flat"].description == "Custom flat description"

    res = engine.run(
        repo,
        suppressions=loaded.suppressions,
        strict_suppressions=loaded.strict_suppressions,
        exclude_dirs=loaded.exclude_dirs,
        extra_exclude_dirs=loaded.extra_exclude_dirs,
    )
    assert [(d.code, d.path) for d in res.diagnostics] == [("F001", "src/secret.txt")]
    assert [(d.code, d.path) for d in res.suppressed] == [("F002", "ok/legacy.txt")]
    assert res.unused_suppressions == ()


def test_load_config_rejects_unknown_rule_type_and_bad_kwargs(tmp_path: Path) -> None:
    repo_unknown = make_repo(
        tmp_path / "u",
        {
            "plumb.toml": """
[[rules]]
id = "r1"
code = "X001"
type = "does.not.exist"
""",
        },
    )
    with pytest.raises(PlumbConfigError, match="unknown rule type"):
        load_config_into_engine(PlumbEngine(), repo_unknown)

    repo_bad_kw = make_repo(
        tmp_path / "b",
        {
            "plumb.toml": """
[[rules]]
id = "r1"
code = "X001"
type = "demo.forbid_file"
params = { nonexistent_kw = 123 }
""",
        },
    )
    with pytest.raises(PlumbConfigError, match="invalid rule parameters"):
        load_config_into_engine(
            PlumbEngine(),
            repo_bad_kw,
            rule_factories={"demo.forbid_file": _sample_rule_factory},
        )


def test_load_config_rejects_suppression_without_reason(tmp_path: Path) -> None:
    repo_missing = make_repo(
        tmp_path / "m",
        {
            "plumb.toml": """
[[suppressions]]
code = "E001"
path_glob = "src/**"
""",
        },
    )
    with pytest.raises(PlumbConfigError, match="reason"):
        load_config_into_engine(PlumbEngine(), repo_missing)

    repo_blank = make_repo(
        tmp_path / "w",
        {
            "plumb.toml": """
[[suppressions]]
code = "E001"
path_glob = "src/**"
reason = "   "
""",
        },
    )
    with pytest.raises(PlumbConfigError, match="reason"):
        load_config_into_engine(PlumbEngine(), repo_blank)


def test_load_config_rejects_unknown_keys(tmp_path: Path) -> None:
    repo_top = make_repo(
        tmp_path / "top",
        {"plumb.toml": "[unknown_section]\nfoo = 1\n"},
    )
    with pytest.raises(PlumbConfigError, match="Unknown top-level key"):
        load_config_into_engine(PlumbEngine(), repo_top)

    repo_plumb = make_repo(
        tmp_path / "plumb_tbl",
        {"plumb.toml": "[plumb]\nstrict_supression = true\n"},
    )
    with pytest.raises(PlumbConfigError, match=r"Unknown key\(s\) in \[plumb\]"):
        load_config_into_engine(PlumbEngine(), repo_plumb)

    repo_sup = make_repo(
        tmp_path / "sup",
        {
            "plumb.toml": (
                "[[suppressions]]\n"
                'code = "E001"\n'
                'path_glob = "src/**"\n'
                'reason = "waived"\n'
                'extra_typo = "boom"\n'
            ),
        },
    )
    with pytest.raises(PlumbConfigError, match=r"suppressions\[0\]: unknown key"):
        load_config_into_engine(PlumbEngine(), repo_sup)


def test_load_config_resolves_plugin_paths_relative_to_config_dir_then_repo_root(
    tmp_path: Path,
) -> None:
    plugin_a = (
        "from plumb.core.engine import FactStore, repo_rule\n"
        "from plumb.core.types import Diagnostic\n"
        "@repo_rule('cfg.a', code='CFGA')\n"
        "def rule_a(_store: FactStore) -> list[Diagnostic]:\n"
        "    return [Diagnostic(code='CFGA', path='a.txt', message='from config dir')]\n"
        "RULES = [rule_a]\n"
    )
    plugin_b = (
        "from plumb.core.engine import FactStore, repo_rule\n"
        "from plumb.core.types import Diagnostic\n"
        "@repo_rule('cfg.b', code='CFGB')\n"
        "def rule_b(_store: FactStore) -> list[Diagnostic]:\n"
        "    return [Diagnostic(code='CFGB', path='b.txt', message='from repo root')]\n"
        "RULES = [rule_b]\n"
    )
    repo = make_repo(
        tmp_path,
        {
            "configs/plumb.toml": '[plumb]\nplugins = ["local_plugin.py", "tools/root_plugin.py"]\n',
            "configs/local_plugin.py": plugin_a,
            "tools/root_plugin.py": plugin_b,
            "README.md": "# ok\n",
        },
    )
    engine = PlumbEngine()
    load_config_into_engine(engine, repo, config_path=repo / "configs" / "plumb.toml")
    res = engine.run(repo)
    assert [(d.code, d.message) for d in res.diagnostics] == [
        ("CFGA", "from config dir"),
        ("CFGB", "from repo root"),
    ]


def test_load_config_plugin_file_with_register(tmp_path: Path) -> None:
    plugin_src = """
from plumb.core.engine import FactStore, PlumbEngine, extractor, repo_rule
from plumb.core.types import Diagnostic, FileEntry, Inventory

@extractor("custom.line_count", suffixes=(".txt",))
def count_lines(entry: FileEntry, inv: Inventory) -> int:
    return len(entry.read_text().splitlines())

@repo_rule("custom.max_lines", code="CUST001", requires=("custom.line_count",))
def max_two_lines(store: FactStore) -> list[Diagnostic]:
    diags: list[Diagnostic] = []
    for entry, n_lines in store.facts("custom.line_count"):
        if n_lines > 2:
            diags.append(
                Diagnostic(code="CUST001", path=entry.rel_path, line=3, message=f"{n_lines} lines")
            )
    return diags

def register(engine: PlumbEngine) -> None:
    engine.register_extractor(count_lines)
    engine.register_rule(max_two_lines)
"""
    repo = make_repo(
        tmp_path,
        {
            "plumb.toml": '[plumb]\nplugins = ["tools/my_plugin.py"]\n',
            "tools/my_plugin.py": plugin_src,
            "notes/ok.txt": "a\nb\n",
            "notes/too_long.txt": "1\n2\n3\n",
        },
    )
    engine = PlumbEngine()
    loaded = load_config_into_engine(engine, repo)
    assert loaded.plugins == ("tools/my_plugin.py",)
    res = engine.run(repo)
    assert [(d.code, d.path, d.line) for d in res.diagnostics] == [
        ("CUST001", "notes/too_long.txt", 3)
    ]


def test_load_config_plugin_dotted_module_with_lists(tmp_path: Path) -> None:
    pkg_name = "plumb_test_pkg_unique_8472"
    plugin_src = """
from plumb.core.engine import FactStore, derived, extractor, repo_rule
from plumb.core.types import Diagnostic, FileEntry, Inventory

@extractor("dotted.ext", suffixes=(".dat",))
def ext_fn(entry: FileEntry, inv: Inventory) -> str:
    return entry.read_text().strip()

@derived("dotted.all_values", requires=("dotted.ext",))
def all_values(store: FactStore) -> list[tuple[str, str]]:
    return [(e.rel_path, val) for e, val in store.facts("dotted.ext")]

@repo_rule("dotted.no_bad", code="DOT001", requires=("dotted.all_values",))
def check_bad(store: FactStore) -> list[Diagnostic]:
    return [
        Diagnostic(code="DOT001", path=p, message="contains BAD")
        for p, val in store.derived("dotted.all_values")
        if val == "BAD"
    ]

EXTRACTORS = [ext_fn]
DERIVED = [all_values]
RULES = [check_bad]
"""
    repo = make_repo(
        tmp_path,
        {
            "plumb.toml": f'[plumb]\nplugins = ["{pkg_name}.rules"]\n',
            f"{pkg_name}/__init__.py": "",
            f"{pkg_name}/rules.py": plugin_src,
            "data/good.dat": "OK",
            "data/bad.dat": "BAD",
        },
    )
    path_before = list(sys.path)
    try:
        engine = PlumbEngine()
        load_config_into_engine(engine, repo)
        assert sys.path == path_before
        res = engine.run(repo)
        assert [(d.code, d.path) for d in res.diagnostics] == [("DOT001", "data/bad.dat")]
    finally:
        sys.modules.pop(f"{pkg_name}.rules", None)
        sys.modules.pop(pkg_name, None)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _make_cli_repo(tmp_path: Path, *, include_violation: bool = True) -> Path:
    plugin_src = """
from plumb.core.engine import FactStore, repo_rule
from plumb.core.types import Diagnostic

@repo_rule(
    "cli.forbid_bad",
    code="CLI001",
    description="Forbid bad.txt files",
    rationale="Bad files break builds.",
    fix_hint="Delete bad.txt.",
)
def forbid_bad(store: FactStore) -> list[Diagnostic]:
    return [
        Diagnostic(code="CLI001", path=e.rel_path, line=1, message="found bad.txt")
        for e in store.inventory.files
        if e.rel_path.endswith("bad.txt")
    ]

@repo_rule(
    "cli.always_ok",
    code="CLI002",
    description="Always passes",
)
def always_ok(store: FactStore) -> list[Diagnostic]:
    return []

RULES = [forbid_bad, always_ok]
"""
    files: dict[str, str] = {
        "plumb.toml": '[plumb]\nplugins = ["plumb_rules.py"]\n',
        "plumb_rules.py": plugin_src,
        "good.txt": "hello\n",
    }
    if include_violation:
        files["sub/bad.txt"] = "oops\n"
    return make_repo(tmp_path, files)


def test_cli_version_and_no_args(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"plumb {plumb.__version__}"

    rc = main([])
    assert rc == 0
    assert "usage: plumb" in capsys.readouterr().out


def test_cli_check_formats_and_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clean_repo = _make_cli_repo(tmp_path / "clean", include_violation=False)
    assert main(["check", str(clean_repo)]) == 0
    out_clean = capsys.readouterr().out
    assert "plumb: OK" in out_clean

    bad_repo = _make_cli_repo(tmp_path / "bad", include_violation=True)

    # text + verbose
    assert main(["check", str(bad_repo), "--verbose"]) == 1
    out_text = capsys.readouterr().out
    assert "sub/bad.txt:1: CLI001 found bad.txt" in out_text
    assert "rationale: Bad files break builds." in out_text
    assert "fix: Delete bad.txt." in out_text

    # json
    assert main(["check", str(bad_repo), "--format", "json"]) == 1
    parsed_json: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert parsed_json["ok"] is False
    assert parsed_json["diagnostics"][0]["code"] == "CLI001"

    # sarif
    assert main(["check", str(bad_repo), "--format", "sarif"]) == 1
    parsed_sarif = json.loads(capsys.readouterr().out)
    assert parsed_sarif["version"] == "2.1.0"
    assert parsed_sarif["runs"][0]["results"][0]["ruleId"] == "CLI001"
    assert (
        parsed_sarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["region"][
            "startLine"
        ]
        == 1
    )

    # --rule filter selecting only the passing rule returns 0
    assert main(["check", str(bad_repo), "--rule", "CLI002"]) == 0
    assert "plumb: OK" in capsys.readouterr().out


def test_cli_check_strict_suppressions_and_config_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_cli_repo(tmp_path / "strict", include_violation=False)
    (repo / "plumb.toml").write_text(
        '[plumb]\nplugins = ["plumb_rules.py"]\n\n'
        '[[suppressions]]\ncode = "CLI001"\npath_glob = "nonexistent.txt"\nreason = "stale"\n',
        encoding="utf-8",
    )

    assert main(["check", str(repo)]) == 0
    capsys.readouterr()

    assert main(["check", str(repo), "--strict-suppressions"]) == 1
    out = capsys.readouterr().out
    assert "PLUMB900" in out

    # Missing explicit --config returns exit code 2 on stderr
    assert main(["check", str(repo), "--config", str(repo / "nope.toml")]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "config error" in captured.err


def test_cli_list_rules(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = _make_cli_repo(tmp_path / "list", include_violation=False)
    assert main(["list-rules", str(repo)]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) >= 2
    cli_lines = [line for line in lines if line.startswith("CLI")]
    assert len(cli_lines) == 2
    assert cli_lines[0].startswith("CLI001\tcli.forbid_bad\t[repo]")
    assert "Forbid bad.txt files" in cli_lines[0]
    assert cli_lines[1].startswith("CLI002\tcli.always_ok\t[repo]")


def test_cli_check_fail_on_severity_and_invalid_regex_and_rule_crash(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    plugin_src = """
from plumb.core.engine import FactStore, repo_rule
from plumb.core.types import Diagnostic

@repo_rule("sev.warn", code="W001")
def emit_warning(store: FactStore) -> list[Diagnostic]:
    store.iter_files()
    return [Diagnostic(code="W001", path="a.py", severity="warning", message="warn msg")]

@repo_rule("sev.note", code="N001")
def emit_note(store: FactStore) -> list[Diagnostic]:
    store.iter_files()
    return [Diagnostic(code="N001", path="a.py", severity="note", message="note msg")]

RULES = [emit_warning, emit_note]
"""
    repo = make_repo(
        tmp_path / "sev",
        {
            "plumb.toml": '[plumb]\nplugins = ["sev_plugin.py"]\n',
            "sev_plugin.py": plugin_src,
            "a.py": "x = 1\n",
        },
    )

    # Warning-only passes on default --fail-on error, fails on --fail-on warning/note.
    assert main(["check", str(repo), "--rule", "W001"]) == 0
    assert "plumb: OK" in capsys.readouterr().out
    assert main(["check", str(repo), "--rule", "W001", "--fail-on", "warning"]) == 1
    assert "plumb: FAILED" in capsys.readouterr().out
    assert main(["check", str(repo), "--rule", "W001", "--fail-on", "note"]) == 1
    capsys.readouterr()

    # Note-only passes on error and warning, fails on note.
    assert main(["check", str(repo), "--rule", "N001", "--fail-on", "warning"]) == 0
    capsys.readouterr()
    assert main(["check", str(repo), "--rule", "N001", "--fail-on", "note"]) == 1
    assert "plumb: FAILED" in capsys.readouterr().out

    # Invalid regex in plumb.toml returns exit code 2 (not traceback).
    bad_re_repo = make_repo(
        tmp_path / "bad_re",
        {
            "plumb.toml": (
                "[[rules]]\n"
                'id = "docs.bad"\n'
                'code = "DOC999"\n'
                'type = "docs.forbidden_patterns"\n'
                'pattern = "[unclosed"\n'
            ),
            "README.md": "# hi\n",
        },
    )
    assert main(["check", str(bad_re_repo)]) == 2
    assert "config error" in capsys.readouterr().err

    # Crashing plugin rule returns exit code 2 with rule ID in stderr.
    crash_repo = make_repo(
        tmp_path / "crash",
        {
            "plumb.toml": '[plumb]\nplugins = ["crash_plugin.py"]\n',
            "crash_plugin.py": (
                "from plumb.core.engine import FactStore, repo_rule\n"
                "@repo_rule('plugin.crash', code='CR001')\n"
                "def boom(_store: FactStore):\n"
                "    raise ValueError('kaboom')\n"
                "RULES = [boom]\n"
            ),
        },
    )
    assert main(["check", str(crash_repo)]) == 2
    err = capsys.readouterr().err
    assert "plugin.crash" in err
    assert "kaboom" in err
