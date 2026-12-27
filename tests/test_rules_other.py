"""Tests for non-graph built-in rules (text, python_calls, cpp_bases, docs, fs, integrity, config_glob)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from plumb.app.builtin import build_default_engine
from plumb.core.engine import RunOptions
from plumb.core.glob import PlumbConfigError
from plumb.core.scanner import ScanOptions
from plumb.testing import assert_diagnostics, make_repo


def _run(repo: Path, rule_type: str, *, options: RunOptions = RunOptions(), **kwargs):
    engine = build_default_engine()
    engine.register_rule(engine.rule_factories[rule_type](**kwargs))
    return engine.run(repo, options)


def test_text_forbid_patterns_all_four_modes_and_lfs(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "assets/model.bin": "version https://git-lfs.github.com/spec/v1\noid sha256:abc\n",
            "assets/real.bin": b"\x00\x01\x02version https://git-lfs.github.com/spec/v1\n",
            "docs/a.md": "Bad token: TODO_BAD\n```\nTODO_BAD\n```\nAllow: OK_CAP and NO_CAP\n",
            "src/mod.py": "#!/usr/bin/env python3\n# allowed: ok\n# banned comment\nx = 1\n",
            "cpp/ctrl.cpp": (
                "// std::cout ignored in comment\n// allow-io\nstd::cout << 1;\nstd::cout << 2;\n"
            ),
        },
    )
    # 1. lines mode (LFS pointer + binary skip)
    r_lfs = _run(
        repo,
        "text.forbid_patterns",
        id="lfs",
        code="T1",
        under="assets",
        mode="lines",
        max_file_bytes=1024,
        patterns=[r"^version https://git-lfs\.github\.com/spec/v1$"],
        message="unhydrated LFS pointer",
    )
    assert_diagnostics(r_lfs, [("T1", "assets/model.bin:1", "unhydrated LFS pointer")])

    # 2. markdown mode with skip_fences and capture_group/allow_captures
    r_md = _run(
        repo,
        "text.forbid_patterns",
        id="md",
        code="T2",
        mode="markdown",
        skip_fences=True,
        patterns=[r"\b([A-Z]+_CAP|TODO_BAD)\b"],
        capture_group=1,
        allow_captures=["OK_CAP"],
    )
    assert_diagnostics(
        r_md,
        [
            ("T2", "docs/a.md:1", "TODO_BAD"),
            ("T2", "docs/a.md:5", "NO_CAP"),
        ],
    )

    # 3. python_comments with forbid_all + allow_patterns (shebang auto-exempt)
    r_py = _run(
        repo,
        "text.forbid_patterns",
        id="py.com",
        code="T3",
        mode="python_comments",
        forbid_all=True,
        allow_patterns=[r"^#\s*allowed:"],
    )
    assert_diagnostics(r_py, [("T3", "src/mod.py:3", "banned comment")])

    # 4. cpp_code scans sanitized code + allow_marker checks raw lines
    r_cpp = _run(
        repo,
        "text.forbid_patterns",
        id="cpp.io",
        code="T4",
        mode="cpp_code",
        patterns=[r"\bstd::cout\b"],
        allow_marker="allow-io",
        allow_marker_window=1,
    )
    assert_diagnostics(r_cpp, [("T4", "cpp/ctrl.cpp:4", "std::cout")])

    with pytest.raises(PlumbConfigError, match="Invalid regex"):
        _run(repo, "text.forbid_patterns", id="bad", code="T5", patterns=["[unclosed"])


def test_python_forbid_calls_aliases_eager_kwargs_and_shallow_helpers(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/m.py": (
                "import subprocess as sp\n"
                "from os import system as sys_call\n"
                "sp.run(['echo'], check=True)\n"
                "sp.run(['echo'], check=False)\n"
                "def helper():\n"
                "    sys_call('ls')\n"
                "def step():\n"
                "    helper()\n"
                "    obj.load_weights()\n"
                "def unrelated():\n"
                "    sys_call('ok')\n"
            )
        },
    )
    r_eager = _run(
        repo,
        "python.forbid_calls",
        id="c1",
        code="CALL1",
        calls=["subprocess.run"],
        eager_only=True,
        allow_when_kwargs={"check": False},
    )
    assert_diagnostics(r_eager, [("CALL1", "src/m.py:3", "subprocess.run")])

    r_step = _run(
        repo,
        "python.forbid_calls",
        id="c2",
        code="CALL2",
        calls=["os.system", ".load_weights"],
        in_functions=["step"],
        shallow_helper_depth=1,
    )
    assert_diagnostics(
        r_step,
        [
            ("CALL2", "src/m.py:6", "os.system"),
            ("CALL2", "src/m.py:9", ".load_weights"),
        ],
    )


def test_cpp_forbid_base_classes_with_marker_and_templates(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/node.hpp": (
                "class Bad1 : public ::rclcpp::Node {};\n"
                "// allow-node\n"
                "class Allowed : public rclcpp::Node {};\n"
                "class Bad2 : public ns::CustomBase<int> {};\n"
            )
        },
    )
    res = _run(
        repo,
        "cpp.forbid_base_classes",
        id="cpp.base",
        code="BASE1",
        forbidden_bases=["rclcpp::Node", "CustomBase"],
        allow_marker="allow-node",
        allow_marker_window=1,
    )
    assert_diagnostics(
        res,
        [
            ("BASE1", "src/node.hpp:1", "Bad1"),
            ("BASE1", "src/node.hpp:4", "Bad2"),
        ],
    )


def test_docs_rules_links_line_bounds_code_spans_just_and_mermaid(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/ok.py": "line1\nline2\nline3\n",
            "justfile": (
                "alias t := test\n"
                "[private]\n"
                "@default:\n"
                "    just test\n"
                "test:\n"
                "    echo ok\n"
                "broken_recipe:\n"
                "    just nonexistent_sub\n"
            ),
            "docs/guide.md": (
                "Good: [ok](../src/ok.py#L1-L3)\n"
                "Out of range: [oob](../src/ok.py#L1-L99)\n"
                "Missing: [gone](../src/missing.py)\n"
                "Sparse skipped: [other](../other_pkg/foo.py)\n"
                "Spans: `src/ok.py` and `src/nope.py`\n"
                "Prose just works fine, `just t` ok, `just ghost` bad.\n"
                "```bash\n"
                "just default\n"
                "just phantom\n"
                "```\n"
                "```mermaid\n"
                "flowchart TD\n"
                "    subgraph S1\n"
                '        A["good"] --> B\n'
                "    end\n"
                "```\n"
                "```mermaid\n"
                "bogusDiagram\n"
                "    A --> B\n"
                "```\n"
                "```mermaid\n"
                "flowchart LR\n"
                "    subgraph Unclosed\n"
                '        A["<b>bad</b>"] --> B\n'
                "        C[unbalanced\n"
                "```\n"
            ),
        },
    )
    r_links = _run(
        repo,
        "docs.broken_links",
        id="d1",
        code="DOC1",
        check_line_ranges=True,
        check_code_spans=True,
        code_span_prefixes=["src"],
        options=RunOptions(scan=ScanOptions(sparse_roots=("docs", "src"))),
    )
    assert_diagnostics(
        r_links,
        [
            ("DOC1", "docs/guide.md:2", "out of bounds"),
            ("DOC1", "docs/guide.md:3", "broken local link"),
            ("DOC1", "docs/guide.md:5", "src/nope.py"),
        ],
    )

    r_just = _run(repo, "docs.unknown_just_recipes", id="d2", code="DOC2", check_recipe_bodies=True)
    assert_diagnostics(
        r_just,
        [
            ("DOC2", "docs/guide.md:6", "just ghost"),
            ("DOC2", "docs/guide.md:9", "just phantom"),
            ("DOC2", "justfile:8", "just nonexistent_sub"),
        ],
    )

    r_mmd = _run(repo, "docs.mermaid_syntax", id="d3", code="DOC3", forbid_html_tags=True)
    assert_diagnostics(
        r_mmd,
        [
            ("DOC3", "docs/guide.md:18", "bogusDiagram"),
            ("DOC3", "docs/guide.md:24", "HTML tags"),
            ("DOC3", "docs/guide.md:25", "unclosed '['"),
            ("DOC3", "docs/guide.md:26", "1 unclosed block"),
        ],
    )


def test_fs_rules_forbid_paths_negative_existence_and_require_files(tmp_path: Path) -> None:
    empty = make_repo(tmp_path / "e", {})
    # Unscoped fs.forbid_paths has negative_existence=True -> NO PLUMB901 on empty repo!
    assert _run(empty, "fs.forbid_paths", id="fp", code="FS1", forbidden_suffixes=[".bak"]).ok

    repo = make_repo(
        tmp_path / "r",
        {
            "pkg/a/README.md": "ok\n",
            "pkg/b/code.py": "x = 1\n",
            "pkg/_internal/x.py": "x = 1\n",
            "junk.bak": "no\n",
            "allowed/ok.bak": "yes\n",
        },
    )
    r_forbid = _run(
        repo,
        "fs.forbid_paths",
        id="fp",
        code="FS1",
        forbidden_suffixes=[".bak"],
        allow_under=["allowed"],
    )
    assert_diagnostics(r_forbid, [("FS1", "junk.bak", "forbidden suffix")])

    r_req = _run(
        repo,
        "fs.require_files",
        id="req",
        code="FS2",
        parent_dir="pkg",
        required_files=["README.md"],
    )
    assert_diagnostics(r_req, [("FS2", "pkg/b/README.md", "missing required file")])

    r_glob = _run(
        repo,
        "fs.require_files",
        id="reqg",
        code="FS3",
        parent_glob="pkg/*",
        required_files=["README.md"],
    )
    assert_diagnostics(r_glob, [("FS3", "pkg/b/README.md", "missing required file")])


def test_integrity_manifest_traversal_and_value_parity_and_config_glob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok_bytes = b"hello\n"
    ok_sha = hashlib.sha256(ok_bytes).hexdigest()
    manifest = {
        "sha256": {
            "ok.txt": ok_sha,
            "changed.txt": "0" * 64,
            "missing.txt": "1" * 64,
            "../escape.txt": "2" * 64,
        }
    }
    repo = make_repo(
        tmp_path,
        {
            "vendor/SOURCE.json": json.dumps(manifest),
            "vendor/ok.txt": ok_bytes,
            "vendor/changed.txt": b"tampered\n",
            "vendor/untracked.txt": b"extra\n",
            "escape.txt": b"secret\n",
            "pyproject.toml": '[project]\nversion = "1.2.3"\n[tool.cov]\ninclude = ["src/**", "stale/**"]\nexclude = ["src/excluded.py"]\n',
            "src/_version.py": '__version__: str = "1.2.4"\n',
            "src/excluded.py": "x = 1\n",
            "meta.json": '{"ver": "1.2.3"}\n',
            "meta.yaml": "ver: 1.2.3\n",
            "VERSION": "v1.2.3\n",
        },
    )
    r_man = _run(repo, "integrity.manifest_sha256", id="man", code="INT1")
    assert_diagnostics(
        r_man,
        [
            ("INT1", "vendor/SOURCE.json", "traversal"),
            ("INT1", "vendor/changed.txt", "sha256 mismatch"),
            ("INT1", "vendor/missing.txt", "missing file"),
            ("INT1", "vendor/untracked.txt", "untracked file"),
        ],
    )

    class _YamlErr(Exception):
        pass

    monkeypatch.setitem(
        sys.modules,
        "yaml",
        SimpleNamespace(safe_load=lambda _s: {"ver": "1.2.3"}, YAMLError=_YamlErr),
    )
    r_par = _run(
        repo,
        "integrity.value_parity",
        id="par",
        code="INT2",
        label="version",
        sources=[
            {"path": "pyproject.toml", "format": "toml", "key": "project.version"},
            {"path": "meta.json", "format": "json", "key": "ver"},
            {"path": "meta.yaml", "format": "yaml", "key": "ver"},
            {"path": "VERSION", "format": "regex", "pattern": r"v(\d+\.\d+\.\d+)"},
            {"path": "src/_version.py", "format": "python_assign", "name": "__version__"},
            {"path": "optional.txt", "format": "regex", "pattern": r"(.*)", "optional": True},
        ],
    )
    assert_diagnostics(r_par, [("INT2", "src/_version.py", "parity mismatch")])

    r_cov = _run(
        repo,
        "config.glob_coverage",
        id="cov",
        code="CFG1",
        under="src",
        config_path="pyproject.toml",
        include_key="tool.cov.include",
        exclude_key="tool.cov.exclude",
        check_stale_globs=True,
    )
    assert_diagnostics(
        r_cov,
        [
            ("CFG1", "pyproject.toml", "stale glob 'stale/**'"),
            ("CFG1", "src/excluded.py", "not covered"),
        ],
    )


def test_docs_broken_links_security_query_and_root_relative(tmp_path: Path) -> None:
    (tmp_path / "outside.txt").write_text("secret\n", encoding="utf-8")
    repo = make_repo(
        tmp_path,
        {
            "docs/ok.md": "line1\nline2\n",
            "docs/index.md": (
                "Root rel ok: [ok](/docs/ok.md?raw=true#L1-L2)\n"
                "Root rel oob: [oob](/docs/ok.md?raw=true#L1-L9)\n"
                "Abs os path: [passwd](/etc/passwd)\n"
                "Escape rel: [esc](../../outside.txt#L1)\n"
                "Escape span: `../outside.txt`\n"
            ),
        },
    )
    res = _run(
        repo,
        "docs.broken_links",
        id="d.sec",
        code="DOC1",
        check_line_ranges=True,
        check_code_spans=True,
    )
    assert_diagnostics(
        res,
        [
            ("DOC1", "docs/index.md:2", "out of bounds"),
            ("DOC1", "docs/index.md:3", "broken local link '/etc/passwd'"),
            ("DOC1", "docs/index.md:4", "escapes repository root"),
            ("DOC1", "docs/index.md:5", "escapes repository root"),
        ],
    )


def test_docs_mermaid_multiline_braces_asymmetric_and_sequence_notes(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "docs/diagrams.md": (
                "```mermaid\n"
                "classDiagram\n"
                "    class Animal {\n"
                "        +String name\n"
                "        +makeSound()\n"
                "    }\n"
                "```\n"
                "```mermaid\n"
                "erDiagram\n"
                "    USER {\n"
                "        int id PK\n"
                "    }\n"
                "```\n"
                "```mermaid\n"
                "stateDiagram-v2\n"
                "    state Active {\n"
                "        [*] --> Running\n"
                "    }\n"
                "```\n"
                "```mermaid\n"
                "flowchart LR\n"
                "    A>Asymmetric Label] --> B[End]\n"
                "```\n"
                "```mermaid\n"
                "sequenceDiagram\n"
                "    note right of Alice\n"
                "        Multi-line note\n"
                "    end note\n"
                "    Note left of Bob: Single line note\n"
                "```\n"
                "```mermaid\n"
                "classDiagram\n"
                "    class Unclosed {\n"
                "        +int x\n"
                "```\n"
            )
        },
    )
    res = _run(repo, "docs.mermaid_syntax", id="mmd", code="DOC3")
    assert_diagnostics(res, [("DOC3", "docs/diagrams.md:35", "unclosed '{'")])


def test_docs_just_shell_fences_only_comments_and_dead_scope_plumb901(tmp_path: Path) -> None:
    from plumb.core.model import DEAD_RULE_CODE

    repo = make_repo(
        tmp_path,
        {
            "justfile": "test:\n    echo ok\n",
            "pyproject.toml": '[tool.cov]\ninclude = ["src/**"]\n',
            "docs/a.md": (
                "```python\n"
                'msg = "just bogus_in_python"\n'
                "```\n"
                "```bash\n"
                "# just commented_out\n"
                "just test\n"
                "just real_missing\n"
                "```\n"
            ),
        },
    )
    r_just = _run(repo, "docs.unknown_just_recipes", id="j1", code="DOC2")
    assert_diagnostics(r_just, [("DOC2", "docs/a.md:7", "just real_missing")])

    # Empty target scopes must emit PLUMB901 instead of being masked by reading justfile/pyproject.toml!
    r_dead_just = _run(repo, "docs.unknown_just_recipes", id="j.dead", code="DOC2", under="no_docs")
    assert_diagnostics(r_dead_just, [(DEAD_RULE_CODE, "no_docs", "inspected 0 files")])

    r_dead_cov = _run(
        repo,
        "config.glob_coverage",
        id="c.dead",
        code="CFG1",
        under="no_src",
        config_path="pyproject.toml",
        include_key="tool.cov.include",
    )
    assert_diagnostics(r_dead_cov, [(DEAD_RULE_CODE, "no_src", "inspected 0 files")])


def test_python_forbid_calls_tc_not_and_negative_kwargs_and_blank_validation(
    tmp_path: Path,
) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/m.py": (
                "from typing import TYPE_CHECKING\n"
                "import time\n"
                "if TYPE_CHECKING and True:\n"
                "    time.sleep(1)\n"
                "if not TYPE_CHECKING:\n"
                "    time.sleep(2)\n"
                "time.sleep(timeout=-1)\n"
                "time.sleep(timeout=-2)\n"
            )
        },
    )
    res = _run(
        repo,
        "python.forbid_calls",
        id="c.neg",
        code="CALL9",
        calls=["time.sleep"],
        allow_when_kwargs={"timeout": -1},
    )
    assert_diagnostics(
        res,
        [
            ("CALL9", "src/m.py:6", "time.sleep"),
            ("CALL9", "src/m.py:8", "time.sleep"),
        ],
    )
    with pytest.raises(PlumbConfigError, match="empty strings"):
        _run(repo, "python.forbid_calls", id="bad", code="CALL0", calls=["   "])


def test_value_parity_skips_unchecked_out_sparse_sources(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "pkg_a/pyproject.toml": '[project]\nversion = "1.0.0"\n',
        },
    )
    res = _run(
        repo,
        "integrity.value_parity",
        id="par.sparse",
        code="PAR1",
        label="version",
        sources=[
            {"path": "pkg_a/pyproject.toml", "format": "toml", "key": "project.version"},
            {"path": "pkg_b/pyproject.toml", "format": "toml", "key": "project.version"},
        ],
        options=RunOptions(scan=ScanOptions(sparse_roots=("pkg_a",))),
    )
    assert res.ok and res.diagnostics == ()


def test_python_if_elif_test_no_duplicate_rule_diagnostics(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/pkg/mod.py": (
                "import typing as t\n"
                "\n"
                "if eval('1'):\n"
                "    pass\n"
                "elif eval('2'):\n"
                "    pass\n"
                "if isinstance(x, t.Any):\n"
                "    pass\n"
            )
        },
    )
    r_calls = _run(
        repo,
        "python.forbid_calls",
        id="c.if",
        code="CALL_IF",
        calls=["eval"],
    )
    assert_diagnostics(
        r_calls,
        [
            ("CALL_IF", "src/pkg/mod.py:3", "eval"),
            ("CALL_IF", "src/pkg/mod.py:5", "eval"),
        ],
    )

    r_any = _run(
        repo,
        "graph.forbid",
        id="f.if_any",
        code="ANY_IF",
        src_roots=["src"],
        to=["typing.Any"],
    )
    assert_diagnostics(r_any, [("ANY_IF", "src/pkg/mod.py:7", "typing.Any")])
