"""Tests for L4 app layer (config, groups, plugins, reporters, CLI), lazy __init__, and dogfooding."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import plumb
from plumb.app.cli import main
from plumb.app.config import load_scan_config, run_config
from plumb.app.reporters import format_dot, format_json, format_mermaid, format_sarif, format_text
from plumb.core.glob import PlumbConfigError
from plumb.testing import make_repo


def test_lazy_init_imports_only_version_eagerly() -> None:
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": src_dir, "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, plumb; "
                "leaked = [m for m in sys.modules if m.startswith('plumb.') and m != 'plumb._version']; "
                "assert not leaked, leaked; "
                "assert plumb.__version__; "
                "assert plumb.PlumbEngine.__name__ == 'PlumbEngine'; "
                "print('OK')"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK"
    with pytest.raises(AttributeError):
        _ = plumb.nonexistent_symbol_xyz  # type: ignore[attr-defined]


def test_config_strict_keys_groups_expansion_and_cycle_detection(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/pkg/a.py": "import forbidden_one\nimport literal_at\n",
            "plumb.toml": (
                "[groups]\n"
                'base = ["forbidden_one"]\n'
                'all_bad = ["@base", "@@literal_at"]\n'
                "[[rules]]\n"
                'id = "r1"\ncode = "G1"\ntype = "graph.forbid"\n'
                'src_roots = ["src"]\nto = ["@all_bad"]\n'
            ),
        },
    )
    res = run_config(repo)
    assert len(res.diagnostics) == 1
    assert res.diagnostics[0].subject == "pkg.a->forbidden_one"

    # Unknown top-level / [plumb] / [[rules]] / params={} / cyclic groups all raise PlumbConfigError
    bad_configs = [
        "unknown_top = 1\n",
        "[plumb]\nbogus_key = true\n",
        '[groups]\na = ["@b"]\nb = ["@a"]\n',
        '[groups]\na = ["@missing"]\n',
        '[[rules]]\nid = "r"\ncode = "C"\ntype = "fs.forbid_paths"\nparams = { forbidden_names = ["x"] }\n',
        '[[rules]]\nid = "r"\ncode = "C"\ntype = "fs.forbid_paths"\nforbidden_names = ["x"]\ntypo_key = 1\n',
        '[[suppressions]]\ncode = "C"\npath_glob = "*"\nreason = "ok"\nextra = 1\n',
    ]
    for idx, toml_text in enumerate(bad_configs):
        p = tmp_path / f"bad_{idx}.toml"
        p.write_text(toml_text, encoding="utf-8")
        with pytest.raises(PlumbConfigError):
            run_config(repo, config_path=p)


def test_additive_plugin_loading_and_custom_graph_source(tmp_path: Path) -> None:
    plugin_code = """\
from plumb.core.graph import Edge, GraphSource, RelationGraph
from plumb.core.model import Diagnostic, Query, Rule

def _q_custom(store, _params):
    store.iter_files()
    return RelationGraph("custom", frozenset({"n1", "n2"}), {"n1": ("a.txt",), "n2": ("b.txt",)}, (Edge("n1", "n2", "link", "a.txt", 1, attrs={"internal": True}),))

CUSTOM_Q = Query("graph.custom", _q_custom)
GRAPH_SOURCES = [GraphSource("custom", CUSTOM_Q, lambda raw, _sc: tuple(sorted(raw.items())))]

def register(engine):
    engine.register_rule(Rule("plug.reg", "P1", "from register", (), lambda s: [Diagnostic("P1", "a.txt", "reg hit", subject="reg")] if s.iter_files() else []))

RULES = [Rule("plug.decl", "P2", "from RULES", (), lambda s: [Diagnostic("P2", "b.txt", "decl hit", subject="decl")] if s.iter_files() else [])]
"""
    repo = make_repo(
        tmp_path,
        {
            "a.txt": "1\n",
            "b.txt": "2\n",
            "cfg/my_plugin.py": plugin_code,
            "cfg/plumb.toml": (
                '[plumb]\nplugins = ["my_plugin.py"]\n'
                "[[rules]]\n"
                'id = "custom.forbid"\ncode = "P3"\ntype = "graph.forbid"\n'
                'source = "custom"\nto = ["n2"]\n'
            ),
        },
    )
    res = run_config(repo, config_path=repo / "cfg/plumb.toml")
    # Additive: register(engine) AND declarative RULES AND GRAPH_SOURCES all ran!
    assert {d.code for d in res.diagnostics} == {"P1", "P2", "P3"}


def test_cli_scan_and_graph_isolate_broken_plugins(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_repo(
        tmp_path,
        {
            "broken_plugin.py": 'raise RuntimeError("plugin must not execute during scan or builtin graph")\n',
            "plumb.toml": '[plumb]\nplugins = ["broken_plugin.py"]\nexclude = ["ignored/**"]\n',
            "src/pkg/a.py": "import pkg.b\n",
            "src/pkg/b.py": "x = 1\n",
            "ignored/secret.py": "y = 2\n",
        },
    )
    assert load_scan_config(repo).exclude == ("ignored/**",)

    # `plumb scan` does NOT run broken_plugin.py!
    assert main(["scan", str(repo), "--show-files"]) == 0
    out_scan = capsys.readouterr().out
    assert "src/pkg/a.py" in out_scan and "ignored/secret.py" not in out_scan

    assert main(["scan", str(repo), "--explain", "ignored/secret.py"]) == 0
    out_exp = capsys.readouterr().out
    assert "EXCLUDED" in out_exp and "[plumb].exclude" in out_exp

    # `plumb graph --source python` does NOT run broken_plugin.py AND honors [plumb].exclude!
    assert main(["graph", str(repo), "--source", "python", "--collapse", "2"]) == 0
    out_g = capsys.readouterr().out
    assert "flowchart LR" in out_g and "pkg.a" in out_g and "pkg.b" in out_g

    assert (
        main(["graph", str(repo), "--source", "python", "--format", "dot", "--collapse", "1"]) == 0
    )
    out_dot = capsys.readouterr().out
    assert 'digraph "python"' in out_dot

    # `plumb check` DOES load plugins and exits 2 on plugin execution failure.
    assert main(["check", str(repo)]) == 2
    assert "config error" in capsys.readouterr().err


def test_cli_check_freeze_baseline_strict_update_files_and_reporters(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/pkg/a.py": "import forbidden_pkg\n",
            "src/pkg/b.py": "x = 1\n",
            "plumb.toml": (
                "[[rules]]\n"
                'id = "no.forb"\ncode = "E001"\ntype = "graph.forbid"\n'
                'src_roots = ["src"]\nto = ["forbidden_pkg"]\n'
                'rationale = "keep clean"\nfix_hint = "remove forbidden_pkg"\n'
            ),
        },
    )
    # list-rules
    assert main(["list-rules", str(repo)]) == 0
    assert "E001\tno.forb\t[file/error]" in capsys.readouterr().out

    # check fails (1) and prints hint by default
    assert main(["check", str(repo)]) == 1
    txt = capsys.readouterr().out
    assert "hint: remove forbidden_pkg" in txt

    # json + sarif v2 partialFingerprints
    assert main(["check", str(repo), "--format", "json"]) == 1
    jdata = json.loads(capsys.readouterr().out)
    assert jdata["ok"] is False and jdata["diagnostics"][0]["subject"] == "pkg.a->forbidden_pkg"
    assert len(jdata["diagnostics"][0]["fingerprint"]) == 16

    assert main(["check", str(repo), "--format", "sarif"]) == 1
    sdata = json.loads(capsys.readouterr().out)
    assert sdata["version"] == "2.1.0"
    assert "plumb/v2" in sdata["runs"][0]["results"][0]["partialFingerprints"]

    # --files on clean file passes!
    assert main(["check", str(repo), "--files", "src/pkg/b.py"]) == 0
    capsys.readouterr()

    # freeze v2 baseline -> check passes
    bpath = repo / ".plumb-baseline.json"
    assert main(["freeze", str(repo)]) == 0
    capsys.readouterr()
    assert json.loads(bpath.read_text(encoding="utf-8"))["schema_version"] == 2
    assert main(["check", str(repo), "--baseline", str(bpath)]) == 0
    capsys.readouterr()

    # Fix violation -> --strict-baseline fails with PLUMB902; --update-baseline shrinks it!
    (repo / "src/pkg/a.py").write_text("x = 2\n", encoding="utf-8")
    assert main(["check", str(repo), "--baseline", str(bpath), "--strict-baseline"]) == 1
    assert "PLUMB902" in capsys.readouterr().out

    assert main(["check", str(repo), "--baseline", str(bpath), "--update-baseline"]) == 0
    capsys.readouterr()
    assert json.loads(bpath.read_text(encoding="utf-8"))["entries"] == []

    # Reject --update-baseline with --files
    assert (
        main(
            [
                "check",
                str(repo),
                "--baseline",
                str(bpath),
                "--update-baseline",
                "--files",
                "src/pkg/a.py",
            ]
        )
        == 2
    )
    capsys.readouterr()

    # Direct reporter functions sanity
    res = run_config(repo)
    assert "plumb: OK" in format_text(res, verbose=True)
    assert json.loads(format_json(res))["ok"] is True
    assert json.loads(format_sarif(res))["version"] == "2.1.0"
    assert format_mermaid(plumb.RelationGraph("p", frozenset({"a.b"}), {}, ()))
    assert format_dot(plumb.RelationGraph("p", frozenset({"a.b"}), {}, ()))


def test_dogfood_plumb_repo_and_precommit_hooks() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    res = run_config(repo_root)
    assert res.ok, format_text(res, verbose=True)
    assert not res.failed("warning"), format_text(res, verbose=True)
    assert len(res.rules_executed) == 7

    hooks = (repo_root / ".pre-commit-hooks.yaml").read_text(encoding="utf-8")
    assert "id: plumb-check" in hooks and "plumb check --files" in hooks
    assert "id: plumb-check-repo" in hooks and "pass_filenames: false" in hooks


def test_cli_freeze_filters_governance_update_baseline_message_sarif_uri_and_bad_inputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/pkg/a.py": "import forbidden_pkg\n",
            "docs/my guide #1.md": "See [missing](gone.md)\n",
            "pyproject.toml": '[tool.uv.workspace]\nmembers = ["packages/*"]\n',
            "plumb.toml": (
                "[[rules]]\n"
                'id = "no.forb"\ncode = "E001"\ntype = "graph.forbid"\n'
                'src_roots = ["src"]\nto = ["forbidden_pkg"]\n'
                'exclude_globs = ["src/stale_never_matches.py"]\n'
                "[[rules]]\n"
                'id = "docs"\ncode = "DOC1"\ntype = "docs.broken_links"\n'
            ),
        },
    )
    bpath = repo / ".plumb-baseline.json"
    # Freeze excludes PLUMB902 stale_exclude warning so strict-baseline immediately passes!
    assert main(["freeze", str(repo)]) == 0
    capsys.readouterr()
    entries = json.loads(bpath.read_text(encoding="utf-8"))["entries"]
    assert all(not e["code"].startswith("PLUMB9") for e in entries)
    assert main(["check", str(repo), "--baseline", str(bpath), "--strict-baseline"]) == 0
    capsys.readouterr()

    # SARIF percent-encodes spaces and '#' in artifactLocation.uri
    assert main(["check", str(repo), "--rule", "DOC1", "--format", "sarif"]) == 1
    sarif = json.loads(capsys.readouterr().out)
    uri = sarif["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"][
        "uri"
    ]
    assert uri == "docs/my%20guide%20%231.md"

    # --update-baseline prints 'updated baseline' rather than telling user to re-run --update-baseline
    (repo / "src/pkg/a.py").write_text("x = 1\n", encoding="utf-8")
    assert main(["check", str(repo), "--baseline", str(bpath), "--update-baseline"]) == 0
    out_upd = capsys.readouterr().out
    assert "updated baseline" in out_upd
    assert "--update-baseline' to shrink" not in out_upd

    # --collapse 1 on pyproject keeps 'pyproject.toml' intact (does not split on '.')
    assert (
        main(
            [
                "graph",
                str(repo),
                "--source",
                "pyproject",
                "--collapse",
                "1",
                "--include-isolated",
            ]
        )
        == 0
    )
    assert '"pyproject.toml"' in capsys.readouterr().out

    # Invalid UTF-8 plumb.toml -> exit 2 config error
    bad_utf8 = tmp_path / "bad_utf8.toml"
    bad_utf8.write_bytes(b"\xff\xfe[plumb]\n")
    assert main(["check", str(repo), "--config", str(bad_utf8)]) == 2
    assert "config error" in capsys.readouterr().err

    # Non-sequence plugin export (int / str / dict) -> exit 2 config error
    for idx, expr in enumerate(["RULES = 123", 'RULES = "bad"', "EXTRACTORS = {}"]):
        pfile = repo / f"bad_plug_{idx}.py"
        pfile.write_text(f"{expr}\n", encoding="utf-8")
        cfile = tmp_path / f"plug_cfg_{idx}.toml"
        cfile.write_text(f'[plumb]\nplugins = ["{pfile.name}"]\n', encoding="utf-8")
        assert main(["check", str(repo), "--config", str(cfile)]) == 2
        assert "config error" in capsys.readouterr().err
