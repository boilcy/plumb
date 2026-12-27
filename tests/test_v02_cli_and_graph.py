"""Unit tests for v0.2 Mermaid/DOT graph exporters, baseline/audit reporters, and CLI commands."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import pytest

from plumb.app.cli import main
from plumb.app.reporters import format_json, format_text
from plumb.core.types import Diagnostic, RuleStats, RunResult
from plumb.derived.graph import format_dot, format_mermaid
from plumb.testing import make_repo


@dataclass(frozen=True)
class _StubBaselineEntry:
    """Minimal BaselineEntry-compatible stand-in for reporter unit tests."""

    code: str
    path: str
    fingerprint: str
    message: str


# ---------------------------------------------------------------------------
# Mermaid & DOT graph exporters
# ---------------------------------------------------------------------------


def test_format_mermaid_deterministic_quoting_and_isolated() -> None:
    edges_a = {
        "pkg.b(v2)": ["pkg.a", "pkg.c"],
        "pkg.a": ['pkg."quoted"'],
        "pkg.isolated": [],
    }
    edges_b = {
        "pkg.isolated": [],
        "pkg.a": ['pkg."quoted"'],
        "pkg.b(v2)": ["pkg.c", "pkg.a", "pkg.a"],
    }

    out_a = format_mermaid(edges_a, title="My Graph", direction="TD", include_isolated=False)
    out_b = format_mermaid(edges_b, title="My Graph", direction="TD", include_isolated=False)
    assert out_a == out_b

    lines = out_a.splitlines()
    assert lines[0] == "%% My Graph"
    assert lines[1] == "flowchart TD"
    assert '    n0["pkg.&quot;quoted&quot;"]' in lines
    assert '    n1["pkg.a"]' in lines
    assert '    n2["pkg.b(v2)"]' in lines
    assert '    n3["pkg.c"]' in lines
    assert all("pkg.isolated" not in line for line in lines)
    assert "    n1 --> n0" in lines
    assert "    n2 --> n1" in lines
    assert "    n2 --> n3" in lines

    with_isolated = format_mermaid(edges_a, include_isolated=True)
    assert not with_isolated.startswith("%%")
    assert with_isolated.splitlines()[0] == "flowchart LR"
    assert 'n4["pkg.isolated"]' in with_isolated


def test_format_dot_deterministic_quoting_and_isolated() -> None:
    edges_a = {
        "pkg.b(v2)": ["pkg.a"],
        "pkg.a": ['pkg."quoted"'],
        "pkg.isolated": [],
    }
    edges_b = {
        "pkg.isolated": [],
        "pkg.a": ['pkg."quoted"', 'pkg."quoted"'],
        "pkg.b(v2)": ["pkg.a"],
    }

    out_a = format_dot(edges_a, title='deps "v2"', include_isolated=False)
    out_b = format_dot(edges_b, title='deps "v2"', include_isolated=False)
    assert out_a == out_b

    lines = out_a.splitlines()
    assert lines[0] == 'digraph "deps \\"v2\\"" {'
    assert lines[-1] == "}"
    assert '  "pkg.\\"quoted\\"";' in lines
    assert '  "pkg.a";' in lines
    assert '  "pkg.b(v2)";' in lines
    assert all("pkg.isolated" not in line for line in lines)
    assert '  "pkg.a" -> "pkg.\\"quoted\\"";' in lines
    assert '  "pkg.b(v2)" -> "pkg.a";' in lines

    with_isolated = format_dot(edges_a, include_isolated=True)
    assert with_isolated.splitlines()[0] == 'digraph "plumb" {'
    assert '  "pkg.isolated";' in with_isolated


# ---------------------------------------------------------------------------
# plumb graph CLI
# ---------------------------------------------------------------------------


def test_cli_graph_mermaid_and_dot_on_multimodule_repo(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/demo/__init__.py": "",
            "src/demo/core.py": "VALUE = 1\n",
            "src/demo/service.py": "from demo.core import VALUE\n",
            "src/demo/app.py": "import demo.service\n",
            "src/demo/orphan.py": "X = 0\n",
            "src/other/__init__.py": "",
            "src/other/util.py": "Y = 2\n",
        },
    )

    rc = main(["graph", str(repo), "--package-prefix", "demo"])
    assert rc == 0
    mermaid_out = capsys.readouterr().out
    assert "%% demo" in mermaid_out
    assert "flowchart LR" in mermaid_out
    assert '["demo.app"]' in mermaid_out
    assert '["demo.service"]' in mermaid_out
    assert '["demo.core"]' in mermaid_out
    assert "demo.orphan" not in mermaid_out
    assert "other.util" not in mermaid_out
    assert "-->" in mermaid_out

    rc = main(["graph", str(repo), "--package-prefix", "demo", "--include-isolated"])
    assert rc == 0
    mermaid_iso = capsys.readouterr().out
    assert '["demo.orphan"]' in mermaid_iso

    rc = main(["graph", str(repo), "--format", "dot", "--package-prefix", "demo"])
    assert rc == 0
    dot_out = capsys.readouterr().out
    assert dot_out.startswith('digraph "demo" {')
    assert '"demo.app" -> "demo.service";' in dot_out
    assert '"demo.service" -> "demo.core";' in dot_out
    assert "demo.orphan" not in dot_out

    # Non-existent repo root exits 2 with config error.
    assert main(["graph", str(tmp_path / "does_not_exist")]) == 2
    assert "config error" in capsys.readouterr().err


def test_cli_graph_loads_plumb_toml_exclusions_and_explicit_config(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = make_repo(
        tmp_path,
        {
            "plumb.toml": '[plumb]\nextra_exclude_dirs = ["generated"]\n',
            "alt.toml": '[plumb]\nextra_exclude_dirs = ["legacy"]\n',
            "src/demo/__init__.py": "",
            "src/demo/core.py": "VALUE = 1\n",
            "src/demo/app.py": "from demo.core import VALUE\n",
            "src/demo/generated/__init__.py": "",
            "src/demo/generated/stub.py": "from demo.core import VALUE\n",
            "src/demo/legacy/__init__.py": "",
            "src/demo/legacy/old.py": "from demo.core import VALUE\n",
        },
    )

    assert main(["graph", str(repo), "--package-prefix", "demo"]) == 0
    out_default = capsys.readouterr().out
    assert "demo.app" in out_default
    assert "demo.legacy.old" in out_default
    assert "demo.generated.stub" not in out_default

    assert main(["graph", str(repo), "--config", "alt.toml", "--package-prefix", "demo"]) == 0
    out_alt = capsys.readouterr().out
    assert "demo.generated.stub" in out_alt
    assert "demo.legacy.old" not in out_alt

    assert main(["graph", str(repo), "--config", "missing.toml"]) == 2
    assert "config error" in capsys.readouterr().err


def test_cli_graph_does_not_execute_plugins_or_instantiate_rules(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sentinel = tmp_path / "plugin_executed.flag"
    repo = make_repo(
        tmp_path,
        {
            "plumb.toml": """\
[plumb]
extra_exclude_dirs = ["generated"]
plugins = ["boom_plugin.py", "missing_plugin.py"]

[[rules]]
id = "custom.rule"
code = "CUST001"
type = "nonexistent.custom_factory"
""",
            "boom_plugin.py": (
                f"from pathlib import Path\n"
                f"Path({str(sentinel)!r}).write_text('ran', encoding='utf-8')\n"
                f"raise RuntimeError('must not execute')\n"
            ),
            "bad_key.toml": "[plumb]\nunknown_option = true\n",
            "src/demo/__init__.py": "",
            "src/demo/core.py": "VALUE = 1\n",
            "src/demo/app.py": "from demo.core import VALUE\n",
            "src/demo/generated/__init__.py": "",
            "src/demo/generated/stub.py": "from demo.core import VALUE\n",
        },
    )

    assert main(["graph", str(repo), "--package-prefix", "demo"]) == 0
    out = capsys.readouterr().out
    assert "demo.app" in out
    assert "demo.core" in out
    assert "demo.generated.stub" not in out
    assert not sentinel.exists()

    # Unknown [plumb] keys are still rejected cleanly.
    assert main(["graph", str(repo), "--config", "bad_key.toml"]) == 2
    assert "Unknown key(s) in [plumb]" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# plumb check --audit-rules (Reflexion Absence PLUMB901)
# ---------------------------------------------------------------------------


def test_cli_check_audit_rules_flags_dead_rule(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    plugin_src = """
from plumb.core.engine import FactStore, repo_rule
from plumb.core.types import Diagnostic

@repo_rule("audit.active", code="AUD001", description="Inspects python files")
def active_rule(store: FactStore) -> list[Diagnostic]:
    store.iter_files(suffixes=(".py",))
    return []

@repo_rule("audit.dead", code="AUD002", description="Matches nothing")
def dead_rule(store: FactStore) -> list[Diagnostic]:
    store.iter_files(include_globs=("nonexistent_dir/**/*.py",))
    return []

RULES = [active_rule, dead_rule]
"""
    repo = make_repo(
        tmp_path,
        {
            "plumb.toml": '[plumb]\nplugins = ["audit_plugin.py"]\n',
            "audit_plugin.py": plugin_src,
            "src/sample.py": "x = 1\n",
        },
    )

    # Without --audit-rules: clean run with 0 diagnostics.
    assert main(["check", str(repo)]) == 0
    out_plain = capsys.readouterr().out
    assert "PLUMB901" not in out_plain

    # With --audit-rules in text mode: PLUMB901 warning emitted (still exits 0 since warning).
    assert main(["check", str(repo), "--audit-rules"]) == 0
    out_text = capsys.readouterr().out
    assert "PLUMB901" in out_text
    assert "audit.dead" in out_text
    assert "audit.active" not in out_text

    # With --audit-rules --fail-on warning: PLUMB901 warning causes exit code 1.
    assert main(["check", str(repo), "--audit-rules", "--fail-on", "warning"]) == 1
    out_strict = capsys.readouterr().out
    assert "PLUMB901" in out_strict
    assert "plumb: FAILED" in out_strict

    # With --audit-rules in JSON mode: PLUMB901 diagnostic and rule_stats present.
    assert main(["check", str(repo), "--audit-rules", "--format", "json"]) == 0
    payload: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert len(payload["diagnostics"]) == 1
    diag = payload["diagnostics"][0]
    assert diag["code"] == "PLUMB901"
    assert diag["severity"] == "warning"
    assert "audit.dead" in diag["message"]

    stats_by_id = {entry["rule_id"]: entry for entry in payload["rule_stats"]}
    assert stats_by_id["audit.active"]["files_inspected"] >= 1
    assert stats_by_id["audit.active"]["diagnostics_emitted"] == 0
    assert stats_by_id["audit.dead"]["files_inspected"] == 0
    assert stats_by_id["audit.dead"]["diagnostics_emitted"] == 0


def test_cli_check_update_baseline_requires_baseline_flag(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = make_repo(tmp_path, {"README.md": "# ok\n"})
    assert main(["check", str(repo), "--update-baseline"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--update-baseline requires --baseline" in captured.err


def test_cli_freeze_config_error_exits_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = make_repo(tmp_path, {"README.md": "# ok\n"})
    assert main(["freeze", str(repo), "--config", str(repo / "missing.toml")]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "config error" in captured.err


def test_cli_freeze_and_baseline_update_lifecycle(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    plugin_src = """
from plumb.core.engine import FactStore, repo_rule
from plumb.core.types import Diagnostic

@repo_rule("base.forbid_bad", code="BAS001", description="Forbid files ending in _bad.txt")
def forbid_bad(store: FactStore) -> list[Diagnostic]:
    return [
        Diagnostic(code="BAS001", path=e.rel_path, line=1, message=f"bad file {e.rel_path}")
        for e in store.iter_files(suffixes=(".txt",))
        if e.rel_path.endswith("_bad.txt")
    ]

RULES = [forbid_bad]
"""
    repo = make_repo(
        tmp_path,
        {
            "plumb.toml": '[plumb]\nplugins = ["base_plugin.py"]\n',
            "base_plugin.py": plugin_src,
            "a_bad.txt": "1\n",
            "b_bad.txt": "2\n",
        },
    )
    baseline_path = repo / ".plumb-baseline.json"

    # Freeze existing violations.
    assert main(["freeze", str(repo)]) == 0
    freeze_out = capsys.readouterr().out
    assert "plumb: froze 2 violation(s) ->" in freeze_out
    assert baseline_path.is_file()

    # Checking with baseline passes with 2 frozen violations.
    assert main(["check", str(repo), "--baseline", str(baseline_path)]) == 0
    check_out = capsys.readouterr().out
    assert "0 violations, 2 frozen" in check_out

    # Fix a_bad.txt and introduce a brand-new c_bad.txt.
    (repo / "a_bad.txt").unlink()
    (repo / "c_bad.txt").write_text("3\n", encoding="utf-8")

    # --update-baseline shrinks resolved a_bad.txt but MUST NOT freeze new c_bad.txt.
    assert main(["check", str(repo), "--baseline", str(baseline_path), "--update-baseline"]) == 1
    upd_out = capsys.readouterr().out
    assert "c_bad.txt:1: BAS001" in upd_out
    assert "1 frozen" in upd_out
    assert "1 baseline entry/entries resolved" in upd_out

    saved = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert [e["path"] for e in saved["entries"]] == ["b_bad.txt"]


# ---------------------------------------------------------------------------
# Reporters: frozen, resolved_baseline, rule_stats
# ---------------------------------------------------------------------------


def test_reporters_include_frozen_resolved_baseline_and_rule_stats(tmp_path: Path) -> None:
    active_diag = Diagnostic(
        code="E100",
        path="src/new.py",
        line=4,
        message="new violation",
        rule_id="r.new",
    )
    frozen_diag = Diagnostic(
        code="E100",
        path="src/legacy.py",
        line=10,
        message="legacy violation",
        rule_id="r.new",
    )
    resolved_entry = _StubBaselineEntry(
        code="E100",
        path="src/fixed.py",
        fingerprint="0123456789abcdef",
        message="fixed violation",
    )
    stat_active = RuleStats(
        rule_id="r.new",
        code="E100",
        files_inspected=5,
        diagnostics_emitted=2,
    )
    stat_dead = RuleStats(
        rule_id="r.dead",
        code="E200",
        files_inspected=0,
        diagnostics_emitted=0,
    )

    # Case 1: clean active diagnostics with frozen + resolved baseline
    clean_res = RunResult(
        repo_root=tmp_path,
        diagnostics=(),
        suppressed=(),
        unused_suppressions=(),
        rules_executed=("r.new", "r.dead"),
        files_scanned=5,
        rule_stats=(stat_active, stat_dead),
        frozen=(frozen_diag,),
        resolved_baseline=(resolved_entry,),  # type: ignore[arg-type]
    )
    clean_text = format_text(clean_res)
    clean_lines = clean_text.splitlines()
    assert clean_lines[0] == "plumb: OK (2 rule(s), 5 file(s) scanned, 0 violations, 1 frozen)"
    assert clean_lines[1] == (
        "plumb: 1 baseline entry/entries resolved; "
        "run 'plumb check --baseline <file> --update-baseline' to shrink baseline"
    )

    # Case 2: active diagnostics + frozen + resolved baseline
    failing_res = RunResult(
        repo_root=tmp_path,
        diagnostics=(active_diag,),
        suppressed=(),
        unused_suppressions=(),
        rules_executed=("r.new", "r.dead"),
        files_scanned=5,
        rule_stats=(stat_active, stat_dead),
        frozen=(frozen_diag,),
        resolved_baseline=(resolved_entry,),  # type: ignore[arg-type]
    )
    fail_text = format_text(failing_res)
    fail_lines = fail_text.splitlines()
    assert fail_lines[0] == "src/new.py:4: E100 new violation"
    assert fail_lines[1] == (
        "plumb: FAILED (2 rule(s), 5 file(s) scanned, 1 violation(s), 1 error(s), 1 frozen)"
    )
    assert fail_lines[2] == (
        "plumb: 1 baseline entry/entries resolved; "
        "run 'plumb check --baseline <file> --update-baseline' to shrink baseline"
    )

    # JSON output includes frozen, resolved_baseline, and rule_stats
    parsed: dict[str, Any] = json.loads(format_json(failing_res))
    assert parsed["frozen"] == [
        {
            "code": "E100",
            "path": "src/legacy.py",
            "line": 10,
            "column": None,
            "severity": "error",
            "message": "legacy violation",
            "rule_id": "r.new",
            "rationale": "",
            "fix_hint": "",
        }
    ]
    assert parsed["resolved_baseline"] == [
        {
            "code": "E100",
            "path": "src/fixed.py",
            "fingerprint": "0123456789abcdef",
            "message": "fixed violation",
        }
    ]
    assert parsed["rule_stats"] == [
        {
            "rule_id": "r.new",
            "code": "E100",
            "files_inspected": 5,
            "diagnostics_emitted": 2,
        },
        {
            "rule_id": "r.dead",
            "code": "E200",
            "files_inspected": 0,
            "diagnostics_emitted": 0,
        },
    ]
