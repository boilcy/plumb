"""Deterministic repository scanner producing an immutable Inventory."""

from __future__ import annotations

from collections.abc import Iterable
import os
from pathlib import Path
import subprocess

from plumb.core.types import DEFAULT_EXCLUDED_DIRS, FileEntry, Inventory


def detect_sparse_roots(repo_root: Path) -> tuple[str, ...]:
    """Return active git cone-mode sparse-checkout roots, or () for full checkouts."""
    if not (repo_root / ".git").exists():
        return ()
    cfg = subprocess.run(
        ["git", "-C", str(repo_root), "config", "--bool", "core.sparseCheckout"],
        check=False,
        capture_output=True,
        text=True,
    )
    if cfg.returncode != 0 or cfg.stdout.strip().lower() != "true":
        return ()
    ls = subprocess.run(
        ["git", "-C", str(repo_root), "sparse-checkout", "list"],
        check=False,
        capture_output=True,
        text=True,
    )
    if ls.returncode != 0:
        return ()
    return tuple(sorted(line.strip().strip("/") for line in ls.stdout.splitlines() if line.strip()))


def scan_repo(
    repo_root: Path,
    *,
    exclude_dirs: Iterable[str] | None = None,
    extra_exclude_dirs: Iterable[str] = (),
    detect_sparse: bool = False,
    sparse_roots: tuple[str, ...] | None = None,
) -> Inventory:
    """Walk repo_root deterministically and return a frozen Inventory snapshot."""
    root = repo_root.resolve()
    excluded = (
        frozenset(exclude_dirs) if exclude_dirs is not None else DEFAULT_EXCLUDED_DIRS
    ) | frozenset(extra_exclude_dirs)

    entries: list[FileEntry] = []
    dirs_seen: set[str] = set()

    if root.is_dir():
        for cur, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in excluded and not d.endswith(".egg-info"))
            cur_path = Path(cur)
            rel_dir = cur_path.relative_to(root).as_posix()
            if rel_dir != ".":
                dirs_seen.add(rel_dir)
            for name in sorted(files):
                abs_file = cur_path / name
                try:
                    stat = abs_file.stat()
                except OSError:
                    continue
                rel_path = f"{rel_dir}/{name}" if rel_dir != "." else name
                entries.append(
                    FileEntry(
                        rel_path=rel_path,
                        abs_path=abs_file,
                        suffix=abs_file.suffix.lower(),
                        size=stat.st_size,
                    )
                )

    entries.sort(key=lambda e: e.rel_path)
    resolved_sparse = (
        sparse_roots
        if sparse_roots is not None
        else (detect_sparse_roots(root) if detect_sparse else ())
    )
    return Inventory(
        root=root,
        files=tuple(entries),
        by_path={e.rel_path: e for e in entries},
        dirs=frozenset(dirs_seen),
        sparse_roots=resolved_sparse,
    )
