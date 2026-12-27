"""Tests for pure-Python scanner, gitignore precedence, ancestor-preserving '!', and --files."""

from __future__ import annotations

from pathlib import Path

import pytest

from plumb.core.glob import PlumbConfigError
from plumb.core.scanner import (
    DEFAULT_EXCLUDED_DIRS,
    ScanOptions,
    detect_sparse_roots,
    explain_path,
    scan_files,
    scan_repo,
)
from plumb.testing import make_repo


def test_default_excluded_dirs_minimal_universal(tmp_path: Path) -> None:
    assert ".agents" not in DEFAULT_EXCLUDED_DIRS
    assert "build" not in DEFAULT_EXCLUDED_DIRS
    assert "dist" not in DEFAULT_EXCLUDED_DIRS
    assert ".env" not in DEFAULT_EXCLUDED_DIRS

    repo = make_repo(
        tmp_path,
        {
            "src/app.py": "x = 1\n",
            ".agents/skill.md": "# skill\n",
            "build/gen.py": "y = 2\n",
            "dist/out.txt": "ok\n",
            ".git/config": "[core]\n",
            "node_modules/pkg/index.js": "1\n",
            "src/__pycache__/app.cpython-313.pyc": b"\x00\x01",
            "src/pkg.egg-info/PKG-INFO": "Name: pkg\n",
        },
    )
    inv = scan_repo(repo)
    paths = {e.rel_path for e in inv.files}
    assert paths == {"src/app.py", ".agents/skill.md", "build/gen.py", "dist/out.txt"}
    assert "node_modules" not in inv.dirs
    assert "src/pkg.egg-info" not in inv.dirs


def test_gitignore_precedence_info_exclude_nested_and_no_parent_leak(tmp_path: Path) -> None:
    # Parent .gitignore ABOVE repo_root must NEVER affect scan_repo.
    (tmp_path / ".gitignore").write_text("*.py\n", encoding="utf-8")
    repo = make_repo(
        tmp_path,
        {
            ".gitignore": "ignored_root.txt\n*.log\nsub/overridden.txt\n",
            ".git/info/exclude": "local_only.txt\n",
            "sub/.gitignore": "!overridden.txt\ninner_ignored.txt\n",
            "app.py": "x = 1\n",
            "ignored_root.txt": "no\n",
            "debug.log": "no\n",
            "local_only.txt": "no\n",
            "sub/overridden.txt": "yes\n",
            "sub/inner_ignored.txt": "no\n",
            "sub/keep.py": "y = 2\n",
        },
    )
    inv = scan_repo(repo)
    paths = {e.rel_path for e in inv.files}
    assert "app.py" in paths
    assert "sub/overridden.txt" in paths
    assert "sub/keep.py" in paths
    assert "ignored_root.txt" not in paths
    assert "debug.log" not in paths
    assert "local_only.txt" not in paths
    assert "sub/inner_ignored.txt" not in paths

    # [plumb].exclude overrides nested .gitignore (highest precedence).
    inv2 = scan_repo(repo, ScanOptions(exclude=("!sub/inner_ignored.txt", "app.py")))
    paths2 = {e.rel_path for e in inv2.files}
    assert "sub/inner_ignored.txt" in paths2
    assert "app.py" not in paths2


def test_ancestor_preserving_reinclusion_and_dirs_invariant(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            ".gitignore": "build/\n",
            "build/sub/keep.py": "x = 1\n",
            "build/sub/drop.py": "y = 2\n",
            "build/other/junk.py": "z = 3\n",
            "build/empty_dir/ignored.py": "w = 4\n",
            "src/ok.py": "ok = True\n",
        },
    )
    opts = ScanOptions(exclude=("!build/sub/keep.py",))
    inv = scan_repo(repo, opts)
    assert {e.rel_path for e in inv.files} == {".gitignore", "build/sub/keep.py", "src/ok.py"}
    # Ancestors of re-included file are in dirs; excluded sibling dirs never leak into dirs.
    assert "build" in inv.dirs
    assert "build/sub" in inv.dirs
    assert "build/other" not in inv.dirs
    assert "build/empty_dir" not in inv.dirs

    # Negation BEFORE ignore loses (last matching rule wins).
    opts_rev = ScanOptions(respect_gitignore=False, exclude=("!build/sub/keep.py", "build/"))
    inv_rev = scan_repo(repo, opts_rev)
    assert "build/sub/keep.py" not in inv_rev.by_path
    assert "build" not in inv_rev.dirs


def test_explain_path_traces_and_outside_root(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            ".gitignore": "gen/\n",
            "gen/sub/keep.py": "x = 1\n",
            "gen/sub/drop.py": "y = 2\n",
            "gen/dead/file.py": "z = 3\n",
            "src/a.py": "a = 1\n",
        },
    )
    opts = ScanOptions(exclude=("!gen/sub/keep.py",))

    d_keep = explain_path(repo, "gen/sub/keep.py", opts)
    assert d_keep.included and d_keep.exists
    assert d_keep.matched_rule == "!gen/sub/keep.py"
    assert d_keep.matched_source == "[plumb].exclude"
    assert any("re-include" in t for t in d_keep.trace)

    d_drop = explain_path(repo, "gen/sub/drop.py", opts)
    assert not d_drop.included
    assert d_drop.matched_rule == "gen/"

    d_pruned = explain_path(repo, "gen/dead/file.py", opts)
    assert not d_pruned.included
    assert "pruned" in d_pruned.reason or "excluded" in d_pruned.reason

    d_ok = explain_path(repo, "src/a.py", opts)
    assert d_ok.included and d_ok.matched_rule is None

    with pytest.raises(PlumbConfigError, match="outside repository root"):
        explain_path(repo, tmp_path / "outside.py", opts)


def test_scan_files_force_exclude_partial_and_outside_guard(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            ".gitignore": "ignored.py\n",
            "src/a.py": "a = 1\n",
            "ignored.py": "b = 2\n",
        },
    )
    inv = scan_files(repo, ["src/a.py", "ignored.py", "deleted.py"])
    assert inv.partial is True
    assert [e.rel_path for e in inv.files] == ["src/a.py"]
    assert "src" in inv.dirs

    inv_no_exc = scan_files(repo, ["src/a.py", "ignored.py"], apply_excludes=False)
    assert [e.rel_path for e in inv_no_exc.files] == ["ignored.py", "src/a.py"]

    with pytest.raises(PlumbConfigError, match="outside repository root"):
        scan_files(repo, ["../outside.py"])

    assert detect_sparse_roots(repo) == ()
