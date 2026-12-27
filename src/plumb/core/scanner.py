"""Deterministic pure-Python repository scanner with gitignore and ancestor-preserving '!'."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess

from plumb.core.gitignore import (
    CONFIG_IGNORE_SOURCE,
    DEFAULT_IGNORE_SOURCE,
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
# Depth-stratified rule precedence matching real git:
# <default> (0) < .git/info/exclude (1M) < root .gitignore (2M) < depth-d .gitignore < [plumb].exclude (1T)
_INFO_EXCLUDE_ORDER = 1_000_000
_GITIGNORE_DEPTH_STRIDE = 1_000_000
_CFG_ORDER = 1_000_000_000_000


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
    """Return active git cone-mode sparse-checkout roots, or () for full/non-cone checkouts."""
    if not (repo_root / ".git").exists():
        return ()
    for key in ("core.sparseCheckout", "core.sparseCheckoutCone"):
        cfg = _git(repo_root, "config", "--bool", key)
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
            source=DEFAULT_IGNORE_SOURCE,
            base_dir="",
            start_order=0,
        )
        if opts.default_excludes
        else []
    )
    cfgs = (
        parse_ignore_lines(
            opts.exclude, source=CONFIG_IGNORE_SOURCE, base_dir="", start_order=_CFG_ORDER
        )
        if opts.exclude
        else []
    )
    return defs, cfgs


def _dir_ignores(root: Path, abs_d: Path, rel_d: str, opts: ScanOptions) -> list[IgnoreRule]:
    """Load ignore rules for one directory with git precedence (.git/info/exclude < .gitignore)."""
    if not opts.respect_gitignore:
        return []
    out: list[IgnoreRule] = []
    if not rel_d and (ie := root / ".git" / "info" / "exclude").is_file():
        out.extend(_read_ignore(ie, ".git/info/exclude", "", _INFO_EXCLUDE_ORDER))
    if (gi := abs_d / ".gitignore").is_file():
        depth = 0 if not rel_d else rel_d.count("/") + 1
        start_order = (depth + 2) * _GITIGNORE_DEPTH_STRIDE
        src = f"{rel_d}/.gitignore" if rel_d else ".gitignore"
        out.extend(_read_ignore(gi, src, rel_d, start_order))
    return out


def _sparse(root: Path, opts: ScanOptions) -> tuple[str, ...]:
    if opts.sparse_roots is not None:
        return opts.sparse_roots
    return detect_sparse_roots(root) if opts.detect_sparse else ()


def _lexical_rel_inside(repo_root: Path, root: Path, path: Path | str) -> tuple[Path, str]:
    """Resolve lexical containment under root without dereferencing symlinks inside the repo."""
    raw = Path(path)
    if not raw.is_absolute():
        lex = Path(os.path.normpath(str(root / raw)))
    else:
        lex_raw = Path(os.path.normpath(str(raw)))
        unres_root = Path(os.path.normpath(str(repo_root.absolute())))
        if lex_raw.is_relative_to(root):
            lex = lex_raw
        elif lex_raw.is_relative_to(unres_root):
            lex = root / lex_raw.relative_to(unres_root)
        else:
            raise PlumbConfigError(f"Path {path!r} is outside repository root {root}")
    try:
        rel = normalize_rel_path(lex.relative_to(root).as_posix())
    except ValueError as exc:
        raise PlumbConfigError(f"Path {path!r} is outside repository root {root}") from exc
    return lex, rel


def _symlink_exclusion_reason(root: Path, lex: Path, rel: str) -> str | None:
    """Return exclusion reason if any ancestor dir is a symlink or leaf symlink is unsafe/dir."""
    parts = rel.split("/")
    for i in range(len(parts) - 1):
        anc = "/".join(parts[: i + 1])
        if (root / anc).is_symlink():
            return f"skipped symlinked directory {anc!r}"
    if lex.is_symlink():
        try:
            resolved = lex.resolve()
        except (OSError, RuntimeError):
            return "broken symlink"
        if not resolved.is_relative_to(root):
            return "symlink escapes repository root"
        try:
            if lex.is_dir():
                return "skipped symlinked directory"
            if not lex.exists():
                return "broken symlink"
        except OSError:
            return "broken symlink"
    return None


class _PathEvaluator:
    """Cached ancestor-aware path evaluator shared by explain_path() and scan_files()."""

    def __init__(self, root: Path, options: ScanOptions) -> None:
        self._root = root
        self._options = options
        self._defs, self._cfgs = _init_rules(options)
        self._dir_cache: dict[str, list[IgnoreRule]] = {}

    def _get_dir_rules(self, rel_d: str) -> list[IgnoreRule]:
        if rel_d not in self._dir_cache:
            abs_d = self._root / rel_d if rel_d else self._root
            self._dir_cache[rel_d] = (
                _dir_ignores(self._root, abs_d, rel_d, self._options)
                if abs_d.is_dir() and not abs_d.is_symlink()
                else []
            )
        return self._dir_cache[rel_d]

    def evaluate(self, lex: Path, rel: str, *, record_trace: bool) -> ScanDecision:
        exists = lex.exists()
        if not rel:
            return ScanDecision("", exists, True, "repository root", None, None, ())
        if (sym_reason := _symlink_exclusion_reason(self._root, lex, rel)) is not None:
            return ScanDecision(rel, exists, False, sym_reason, None, None, ())

        pfx: list[IgnoreRule] = [*self._defs, *self._get_dir_rules("")]
        trace: list[str] = []
        parent_ignored: IgnoreRule | None = None
        parts = rel.split("/")

        for i in range(len(parts) - 1):
            anc = "/".join(parts[: i + 1])
            active = [*pfx, *self._cfgs] if self._cfgs else pfx
            ign, win, at = evaluate_rules(
                active, anc, is_dir=True, inherited=parent_ignored, record_trace=record_trace
            )
            if record_trace:
                trace.extend(f"[{anc}/] {t}" for t in at)
            if ign and win:
                if not has_possible_reinclusion(active, anc, win):
                    if record_trace:
                        trace.append(f"[{anc}/] pruned (no later negated rule can re-include)")
                    msg = f"pruned ancestor directory by {win.raw!r} ({win.source})"
                    return ScanDecision(rel, exists, False, msg, win.raw, win.source, tuple(trace))
                parent_ignored = win
            else:
                parent_ignored = None
            pfx.extend(self._get_dir_rules(anc))

        active = [*pfx, *self._cfgs] if self._cfgs else pfx
        is_dir = lex.is_dir() if exists else False
        ign, win, lt = evaluate_rules(
            active, rel, is_dir=is_dir, inherited=parent_ignored, record_trace=record_trace
        )
        if record_trace:
            trace.extend(lt)
        if ign and win:
            reason = f"excluded by {win.raw!r} ({win.source})"
        elif win and win.negated:
            reason = f"re-included by {win.raw!r} ({win.source})"
        else:
            reason = "included (no matching exclude rule)"
        raw_r, src_r = (win.raw, win.source) if win else (None, None)
        return ScanDecision(rel, exists, not ign, reason, raw_r, src_r, tuple(trace))


def scan_repo(repo_root: Path, options: ScanOptions = ScanOptions()) -> Inventory:
    """Walk repo_root deterministically with ancestor-preserving gitignore/exclude semantics."""
    root = repo_root.resolve()
    defs, cfgs = _init_rules(options)
    entries: list[FileEntry] = []
    dirs: set[str] = set()

    def walk(
        rel_d: str,
        abs_d: Path,
        pfx: list[IgnoreRule],
        parent_ignored: IgnoreRule | None,
        under_ignored: bool,
    ) -> bool:
        extra = _dir_ignores(root, abs_d, rel_d, options)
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
                    if under_ignored:
                        if walk(crel, Path(de.path), cur, None, True):
                            dirs.add(crel)
                            has_file = True
                    else:
                        dirs.add(crel)
                        has_file = walk(crel, Path(de.path), cur, None, False) or has_file
                elif win and has_possible_reinclusion(active, crel, win):
                    if walk(crel, Path(de.path), cur, win, True):
                        dirs.add(crel)
                        has_file = True
            elif not (is_sym and is_dir_f):
                af = Path(de.path)
                if is_sym:
                    try:
                        if not af.resolve().is_relative_to(root):
                            continue
                    except (OSError, RuntimeError):
                        continue
                ign, _, _ = evaluate_rules(active, crel, is_dir=False, inherited=parent_ignored)
                if ign:
                    continue
                try:
                    st = af.stat()
                except OSError:
                    continue
                entries.append(FileEntry(crel, af, af.suffix.lower(), st.st_size))
                has_file = True
        return has_file

    if root.is_dir():
        walk("", root, defs, None, False)
    entries.sort(key=lambda e: e.rel_path)
    by_p = {e.rel_path: e for e in entries}
    return Inventory(root, tuple(entries), by_p, frozenset(dirs), _sparse(root, options))


def explain_path(
    repo_root: Path, path: Path | str, options: ScanOptions = ScanOptions()
) -> ScanDecision:
    """Explain why a path is included or excluded by scan_repo with full rule trace."""
    root = repo_root.resolve()
    lex, rel = _lexical_rel_inside(repo_root, root, path)
    return _PathEvaluator(root, options).evaluate(lex, rel, record_trace=True)


def scan_files(
    repo_root: Path,
    paths: Sequence[Path | str],
    options: ScanOptions = ScanOptions(),
    *,
    apply_excludes: bool = True,
) -> Inventory:
    """Build a partial Inventory for an explicit file list (--files / pre-commit)."""
    root = repo_root.resolve()
    evaluator = _PathEvaluator(root, options) if apply_excludes else None
    by_p: dict[str, FileEntry] = {}
    dirs: set[str] = set()
    for raw in paths:
        lex, rel = _lexical_rel_inside(repo_root, root, raw)
        if not rel or rel in by_p:
            continue
        if _symlink_exclusion_reason(root, lex, rel) is not None or not lex.is_file():
            continue
        if evaluator is not None and not evaluator.evaluate(lex, rel, record_trace=False).included:
            continue
        try:
            st = lex.stat()
        except OSError:
            continue
        by_p[rel] = FileEntry(rel, lex, lex.suffix.lower(), st.st_size)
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
