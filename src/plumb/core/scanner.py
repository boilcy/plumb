"""Deterministic pure-Python repository scanner with gitignore and ancestor-preserving '!'."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess

from plumb.core.gitignore import (
    IgnoreRule,
    evaluate_rules,
    has_possible_reinclusion,
    parse_ignore_lines,
)
from plumb.core.glob import PlumbConfigError, normalize_rel_path
from plumb.core.model import FileEntry, Inventory

DEFAULT_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".hypothesis",
        ".venv",
        "venv",
        "node_modules",
        ".tox",
        ".nox",
    }
)
_GI_ORDER, _CFG_ORDER = 1_000, 1_000_000_000


@dataclass(frozen=True, slots=True)
class ScanOptions:
    default_excludes: bool = True
    respect_gitignore: bool = True
    exclude: tuple[str, ...] = ()
    detect_sparse: bool = False
    sparse_roots: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class ScanDecision:
    rel_path: str
    exists: bool
    included: bool
    reason: str
    matched_rule: str | None
    matched_source: str | None
    trace: tuple[str, ...]


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", "-C", str(repo_root), *args],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None


def detect_sparse_roots(repo_root: Path) -> tuple[str, ...]:
    """Return active git cone-mode sparse-checkout roots, or () for full checkouts."""
    if not (repo_root / ".git").exists():
        return ()
    cfg = _git(repo_root, "config", "--bool", "core.sparseCheckout")
    if cfg is None or cfg.returncode != 0 or cfg.stdout.strip().lower() != "true":
        return ()
    ls = _git(repo_root, "sparse-checkout", "list")
    if ls is None or ls.returncode != 0:
        return ()
    return tuple(sorted(normalize_rel_path(ln) for ln in ls.stdout.splitlines() if ln.strip()))


def _read_ignore(path: Path, src: str, base_dir: str, order: int) -> list[IgnoreRule]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return parse_ignore_lines(lines, source=src, base_dir=base_dir, start_order=order)


def _init_rules(opts: ScanOptions) -> tuple[list[IgnoreRule], list[IgnoreRule]]:
    defs = (
        parse_ignore_lines(
            [*(f"{d}/" for d in sorted(DEFAULT_EXCLUDED_DIRS)), "*.egg-info/"],
            source="<default>",
            base_dir="",
            start_order=0,
        )
        if opts.default_excludes
        else []
    )
    cfgs = (
        parse_ignore_lines(
            opts.exclude, source="[plumb].exclude", base_dir="", start_order=_CFG_ORDER
        )
        if opts.exclude
        else []
    )
    return defs, cfgs


def _dir_ignores(
    root: Path, abs_d: Path, rel_d: str, opts: ScanOptions, nxt: list[int]
) -> list[IgnoreRule]:
    if not opts.respect_gitignore:
        return []
    out: list[IgnoreRule] = []
    if (gi := abs_d / ".gitignore").is_file():
        src = f"{rel_d}/.gitignore" if rel_d else ".gitignore"
        rs = _read_ignore(gi, src, rel_d, nxt[0])
        nxt[0] += len(rs)
        out.extend(rs)
    if not rel_d and (ie := root / ".git" / "info" / "exclude").is_file():
        rs = _read_ignore(ie, ".git/info/exclude", "", nxt[0])
        nxt[0] += len(rs)
        out.extend(rs)
    return out


def _sparse(root: Path, opts: ScanOptions) -> tuple[str, ...]:
    if opts.sparse_roots is not None:
        return opts.sparse_roots
    return detect_sparse_roots(root) if opts.detect_sparse else ()


def _rel_inside(root: Path, path: Path | str) -> tuple[Path, str]:
    raw = Path(path)
    abs_t = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    try:
        return abs_t, normalize_rel_path(abs_t.relative_to(root).as_posix())
    except ValueError as exc:
        raise PlumbConfigError(f"Path {path!r} is outside repository root {root}") from exc


def scan_repo(repo_root: Path, options: ScanOptions = ScanOptions()) -> Inventory:
    """Walk repo_root deterministically with ancestor-preserving gitignore/exclude semantics."""
    root = repo_root.resolve()
    defs, cfgs = _init_rules(options)
    nxt, entries, dirs = [_GI_ORDER], [], set()

    def walk(
        rel_d: str, abs_d: Path, pfx: list[IgnoreRule], parent_ignored: IgnoreRule | None
    ) -> bool:
        extra = _dir_ignores(root, abs_d, rel_d, options, nxt)
        cur = [*pfx, *extra] if extra else pfx
        active = [*cur, *cfgs] if cfgs else cur
        has_file = False
        try:
            items = sorted(os.scandir(abs_d), key=lambda d: d.name)
        except OSError:
            return False
        for de in items:
            crel = f"{rel_d}/{de.name}" if rel_d else de.name
            try:
                is_dir_nf, is_sym = de.is_dir(follow_symlinks=False), de.is_symlink()
                is_dir_f = de.is_dir(follow_symlinks=True) if is_sym else is_dir_nf
            except OSError:
                continue
            if is_dir_nf:
                ign, win, _ = evaluate_rules(active, crel, is_dir=True, inherited=parent_ignored)
                if not ign:
                    dirs.add(crel)
                    has_file = walk(crel, Path(de.path), cur, None) or has_file
                elif win and has_possible_reinclusion(active, crel, win):
                    if walk(crel, Path(de.path), cur, win):
                        dirs.add(crel)
                        has_file = True
            elif not (is_sym and is_dir_f):
                ign, _, _ = evaluate_rules(active, crel, is_dir=False, inherited=parent_ignored)
                if ign:
                    continue
                af = Path(de.path)
                try:
                    st = af.stat()
                except OSError:
                    continue
                entries.append(FileEntry(crel, af, af.suffix.lower(), st.st_size))
                has_file = True
        return has_file

    if root.is_dir():
        walk("", root, defs, None)
    entries.sort(key=lambda e: e.rel_path)
    by_p = {e.rel_path: e for e in entries}
    return Inventory(root, tuple(entries), by_p, frozenset(dirs), _sparse(root, options))


def explain_path(
    repo_root: Path, path: Path | str, options: ScanOptions = ScanOptions()
) -> ScanDecision:
    """Explain why a path is included or excluded by scan_repo with full rule trace."""
    root = repo_root.resolve()
    abs_t, rel = _rel_inside(root, path)
    exists = abs_t.exists()
    if not rel:
        return ScanDecision("", exists, True, "repository root", None, None, ())
    defs, cfgs = _init_rules(options)
    nxt = [_GI_ORDER]
    pfx = [*defs, *_dir_ignores(root, root, "", options, nxt)]
    trace: list[str] = []
    parent_ignored: IgnoreRule | None = None
    parts = rel.split("/")

    for i in range(len(parts) - 1):
        anc = "/".join(parts[: i + 1])
        active = [*pfx, *cfgs] if cfgs else pfx
        ign, win, at = evaluate_rules(
            active, anc, is_dir=True, inherited=parent_ignored, record_trace=True
        )
        trace.extend(f"[{anc}/] {t}" for t in at)
        if ign and win:
            if not has_possible_reinclusion(active, anc, win):
                trace.append(f"[{anc}/] pruned (no later negated rule can re-include)")
                msg = f"pruned ancestor directory by {win.raw!r} ({win.source})"
                return ScanDecision(rel, exists, False, msg, win.raw, win.source, tuple(trace))
            parent_ignored = win
        else:
            parent_ignored = None
        if (anc_abs := root / anc).is_dir():
            pfx.extend(_dir_ignores(root, anc_abs, anc, options, nxt))

    active = [*pfx, *cfgs] if cfgs else pfx
    is_dir = abs_t.is_dir() if exists else False
    ign, win, lt = evaluate_rules(
        active, rel, is_dir=is_dir, inherited=parent_ignored, record_trace=True
    )
    trace.extend(lt)
    if ign and win:
        reason = f"excluded by {win.raw!r} ({win.source})"
    elif win and win.negated:
        reason = f"re-included by {win.raw!r} ({win.source})"
    else:
        reason = "included (no matching exclude rule)"
    raw_r, src_r = (win.raw, win.source) if win else (None, None)
    return ScanDecision(rel, exists, not ign, reason, raw_r, src_r, tuple(trace))


def scan_files(
    repo_root: Path,
    paths: Sequence[Path | str],
    options: ScanOptions = ScanOptions(),
    *,
    apply_excludes: bool = True,
) -> Inventory:
    """Build a partial Inventory for an explicit file list (--files / pre-commit)."""
    root = repo_root.resolve()
    by_p: dict[str, FileEntry] = {}
    dirs: set[str] = set()
    for raw in paths:
        af, rel = _rel_inside(root, raw)
        if not rel or rel in by_p or not af.is_file():
            continue
        if apply_excludes and not explain_path(root, af, options).included:
            continue
        try:
            st = af.stat()
        except OSError:
            continue
        by_p[rel] = FileEntry(rel, af, af.suffix.lower(), st.st_size)
        parts = rel.split("/")[:-1]
        dirs.update("/".join(parts[: i + 1]) for i in range(len(parts)))
    files = tuple(sorted(by_p.values(), key=lambda e: e.rel_path))
    return Inventory(
        root,
        files,
        {e.rel_path: e for e in files},
        frozenset(dirs),
        _sparse(root, options),
        partial=True,
    )
