"""Pure-Python .gitignore and [plumb].exclude compiler with ancestor-preserving matching."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import re

from plumb.core.glob import (
    compile_posix_glob,
    is_under_path,
    match_posix_glob,
    normalize_rel_path,
)

DEFAULT_IGNORE_SOURCE = "<default>"
CONFIG_IGNORE_SOURCE = "[plumb].exclude"


@dataclass(frozen=True, slots=True)
class IgnoreRule:
    """Single compiled gitignore/exclude rule with source metadata and precedence order."""

    order: int
    raw: str
    source: str
    base_dir: str
    negated: bool
    dir_only: bool
    anchored: bool
    regex: re.Pattern[str]
    pat_parts: tuple[str, ...]


def _strip_trailing_spaces(line: str) -> str:
    """Strip trailing unescaped spaces while unescaping a trailing '\\ '."""
    end = len(line)
    while end > 0 and line[end - 1] == " ":
        slashes = 0
        pos = end - 2
        while pos >= 0 and line[pos] == "\\":
            slashes += 1
            pos -= 1
        if slashes % 2 == 1:
            return line[: end - 2] + " "
        end -= 1
    return line[:end]


def _unescape_pattern(pattern: str) -> str:
    """Unescape '\\#'/'\\!' at line start and '\\ ' escapes inside a gitignore pattern."""
    out: list[str] = []
    i = 0
    n = len(pattern)
    while i < n:
        if pattern[i] == "\\" and i + 1 < n and pattern[i + 1] in (" ", "#", "!"):
            out.append(pattern[i + 1])
            i += 2
        else:
            out.append(pattern[i])
            i += 1
    return "".join(out)


def parse_ignore_lines(
    lines: Iterable[str],
    *,
    source: str,
    base_dir: str = "",
    start_order: int = 0,
) -> list[IgnoreRule]:
    """Compile gitignore-style pattern lines into ordered IgnoreRule objects."""
    norm_base = normalize_rel_path(base_dir)
    rules: list[IgnoreRule] = []
    next_order = start_order

    for raw_line in lines:
        line = _strip_trailing_spaces(raw_line.rstrip("\r\n"))
        if not line or line.startswith("#"):
            continue

        negated = False
        if line.startswith("!"):
            negated = True
            line = line[1:]
        elif line.startswith(("\\#", "\\!")):
            line = line[1:]

        if not line:
            continue

        dir_only = line.endswith("/")
        if dir_only:
            line = line.rstrip("/")
            if not line:
                continue

        anchored = "/" in line
        if line.startswith("/"):
            line = line.lstrip("/")
            if not line:
                continue

        pat = _unescape_pattern(line)
        pat_parts = tuple(seg for seg in pat.split("/") if seg)
        if not pat_parts:
            continue

        norm_pat = "/".join(pat_parts)
        regex = compile_posix_glob(norm_pat if anchored else f"**/{norm_pat}")
        rules.append(
            IgnoreRule(
                order=next_order,
                raw=raw_line.rstrip("\r\n"),
                source=source,
                base_dir=norm_base,
                negated=negated,
                dir_only=dir_only,
                anchored=anchored,
                regex=regex,
                pat_parts=pat_parts,
            )
        )
        next_order += 1

    return rules


def can_override(winning: IgnoreRule, candidate: IgnoreRule) -> bool:
    """Return True if candidate has precedence to override winning.

    Default excluded directories (`.git/`, `.venv/`, `node_modules/`, etc.) can ONLY
    be overridden by explicit `[plumb].exclude` rules, never by `.gitignore` or
    `.git/info/exclude`, and unanchored negations never re-enter `.git/`.
    """
    if candidate is winning or candidate.order < winning.order:
        return False
    if winning.source == DEFAULT_IGNORE_SOURCE:
        if candidate.source != CONFIG_IGNORE_SOURCE:
            return False
        if (
            candidate.negated
            and winning.pat_parts == (".git",)
            and not (candidate.anchored and candidate.pat_parts[0] == ".git")
        ):
            return False
    return True


def matches_rule(rule: IgnoreRule, rel_path: str, *, is_dir: bool) -> bool:
    """Return True if rel_path matches rule within rule.base_dir."""
    if rule.dir_only and not is_dir:
        return False
    norm = normalize_rel_path(rel_path)
    if not norm:
        return False
    if rule.base_dir:
        if not norm.startswith(f"{rule.base_dir}/"):
            return False
        rel_under = norm[len(rule.base_dir) + 1 :]
    else:
        rel_under = norm
    return rule.regex.match(rel_under) is not None


def could_match_descendant(rule: IgnoreRule, rel_dir: str) -> bool:
    """Sound over-approximation: returns False ONLY when NO path under rel_dir can match rule."""
    norm_dir = normalize_rel_path(rel_dir)
    if not norm_dir:
        return True

    if rule.base_dir:
        if is_under_path(rule.base_dir, norm_dir):
            return True
        if not is_under_path(norm_dir, rule.base_dir):
            return False
        rel_under = norm_dir[len(rule.base_dir) + 1 :]
    else:
        rel_under = norm_dir

    if not rule.anchored:
        return True

    dir_parts = rel_under.split("/")
    pat_parts = rule.pat_parts
    for idx, seg in enumerate(dir_parts):
        if idx >= len(pat_parts):
            return False
        pseg = pat_parts[idx]
        if "**" in pseg:
            return True
        if not match_posix_glob(seg, pseg):
            return False
    return True


def evaluate_rules(
    rules: Sequence[IgnoreRule],
    rel_path: str,
    *,
    is_dir: bool,
    inherited: IgnoreRule | None = None,
    record_trace: bool = False,
) -> tuple[bool, IgnoreRule | None, tuple[str, ...]]:
    """Evaluate ordered ignore rules for rel_path (last matching higher-order rule wins)."""
    winning = inherited
    ignored = inherited is not None
    trace: list[str] = []
    if record_trace and inherited is not None:
        trace.append(f"inherited ignore {inherited.raw!r} from {inherited.source}")

    for rule in rules:
        if winning is not None and not can_override(winning, rule):
            continue
        if matches_rule(rule, rel_path, is_dir=is_dir):
            winning = rule
            ignored = not rule.negated
            if record_trace:
                action = "re-include" if rule.negated else "ignore"
                trace.append(f"{action} {rule.raw!r} from {rule.source}")
    return ignored, winning, tuple(trace)


def has_possible_reinclusion(
    rules: Sequence[IgnoreRule],
    rel_dir: str,
    winning: IgnoreRule,
) -> bool:
    """Return True if any later negated rule could override winning under rel_dir."""
    return any(
        rule.negated and can_override(winning, rule) and could_match_descendant(rule, rel_dir)
        for rule in rules
    )
