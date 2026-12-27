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


def test_unanchored_gitignore_negation_never_enters_default_excluded_dirs(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            ".gitignore": ".venv/\nnode_modules/\n!README.md\n!.git/config\n!.venv/special.py\n",
            ".git/info/exclude": "!README.md\n!.venv/special.py\n",
            ".git/config": "[core]\n",
            ".git/README.md": "vcs internal\n",
            ".venv/README.md": "venv readme\n",
            ".venv/special.py": "x = 1\n",
            "node_modules/pkg/README.md": "npm readme\n",
            "README.md": "root readme\n",
        },
    )
    inv = scan_repo(repo)
    paths = {e.rel_path for e in inv.files}
    assert paths == {".gitignore", "README.md"}
    assert ".git" not in inv.dirs
    assert ".venv" not in inv.dirs
    assert "node_modules" not in inv.dirs
    assert not explain_path(repo, ".venv/README.md").included
    assert not explain_path(repo, ".git/config").included
    assert not explain_path(repo, "node_modules/pkg/README.md").included

    # Explicit [plumb].exclude CAN re-include inside .venv, while unanchored !README.md never enters .git.
    opts = ScanOptions(exclude=("!.venv/special.py", "!README.md"))
    inv2 = scan_repo(repo, opts)
    paths2 = {e.rel_path for e in inv2.files}
    assert ".venv/special.py" in paths2
    assert ".git/README.md" not in paths2
    assert ".git/config" not in paths2
    assert explain_path(repo, ".venv/special.py", opts).included
    assert not explain_path(repo, ".git/README.md", opts).included


def test_symlink_security_and_three_way_parity(tmp_path: Path) -> None:
    outside = tmp_path / "outside.py"
    outside.write_text("SECRET = 1\n", encoding="utf-8")
    repo = make_repo(
        tmp_path,
        {
            ".gitignore": "ignored_dir/\n",
            "src/real.py": "x = 1\n",
            "ignored_dir/secret.py": "y = 2\n",
        },
    )
    (repo / "escape.py").symlink_to(outside)
    (repo / "broken.py").symlink_to(repo / "nonexistent.py")
    (repo / "symdir").symlink_to(repo / "src")
    (repo / "ignored_dir" / "link_to_src.py").symlink_to(repo / "src" / "real.py")
    (repo / "ok_link.py").symlink_to(repo / "ignored_dir" / "secret.py")

    inv_full = scan_repo(repo)
    full_paths = {e.rel_path for e in inv_full.files}
    assert "src/real.py" in full_paths
    assert "ok_link.py" in full_paths
    assert "escape.py" not in full_paths
    assert "broken.py" not in full_paths
    assert "symdir/real.py" not in full_paths
    assert "ignored_dir/link_to_src.py" not in full_paths

    # Exact parity across scan_repo, explain_path, and scan_files!
    for rel, expected in [
        ("escape.py", False),
        ("broken.py", False),
        ("symdir/real.py", False),
        ("ignored_dir/link_to_src.py", False),
        ("ok_link.py", True),
    ]:
        dec = explain_path(repo, rel)
        assert dec.included is expected, f"explain_path mismatch on {rel}: {dec}"
        inv_part = scan_files(repo, [rel])
        assert (rel in inv_part.by_path) is expected, f"scan_files mismatch on {rel}"

    assert "escapes repository root" in explain_path(repo, "escape.py").reason
    # Even --no-exclude (apply_excludes=False) must NEVER include escaping or symlinked-dir files!
    inv_no_exc = scan_files(
        repo, ["escape.py", "symdir/real.py", "broken.py"], apply_excludes=False
    )
    assert inv_no_exc.files == ()


def test_dirs_tree_closure_under_ignored_ancestor_and_git_info_exclude_precedence(
    tmp_path: Path,
) -> None:
    repo = make_repo(
        tmp_path,
        {
            ".gitignore": "build/\n!build/empty_reinc/\n!override_info.txt\nonly_gi.txt\n",
            ".git/info/exclude": "override_info.txt\n!only_gi.txt\n",
            "build/empty_reinc/ignored.log": "nope\n",
            "override_info.txt": "re-included by root .gitignore over .git/info/exclude\n",
            "only_gi.txt": "ignored by root .gitignore over .git/info/exclude negation\n",
        },
    )
    # Remove the file inside build/empty_reinc so it's truly empty under ignored ancestor `build/`.
    (repo / "build/empty_reinc/ignored.log").unlink()

    inv = scan_repo(repo)
    # Tree-closure invariant: every dir in inv.dirs has all of its ancestor dirs in inv.dirs!
    for d in inv.dirs:
        parts = d.split("/")
        for i in range(1, len(parts)):
            assert "/".join(parts[:i]) in inv.dirs
    assert "build" not in inv.dirs
    assert "build/empty_reinc" not in inv.dirs

    # Real git precedence: .git/info/exclude < root .gitignore
    assert "override_info.txt" in inv.by_path
    assert "only_gi.txt" not in inv.by_path


def test_detect_sparse_roots_requires_cone_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    from plumb.core import scanner

    repo = make_repo(tmp_path, {".git/HEAD": "ref: refs/heads/main\n"})

    def fake_run_non_cone(_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
        if args == ("config", "--bool", "core.sparseCheckout"):
            return subprocess.CompletedProcess(args, 0, "true\n", "")
        if args == ("config", "--bool", "core.sparseCheckoutCone"):
            return subprocess.CompletedProcess(args, 0, "false\n", "")
        return subprocess.CompletedProcess(args, 0, "pkg_a\n", "")

    monkeypatch.setattr(scanner, "_git", fake_run_non_cone)
    assert detect_sparse_roots(repo) == ()

    def fake_run_cone(_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
        if args == ("config", "--bool", "core.sparseCheckout"):
            return subprocess.CompletedProcess(args, 0, "true\n", "")
        if args == ("config", "--bool", "core.sparseCheckoutCone"):
            return subprocess.CompletedProcess(args, 0, "true\n", "")
        return subprocess.CompletedProcess(args, 0, "pkg_b\npkg_a\n", "")

    monkeypatch.setattr(scanner, "_git", fake_run_cone)
    assert detect_sparse_roots(repo) == ("pkg_a", "pkg_b")
