"""Documentation integrity rules: broken links, unknown just recipes, and Mermaid syntax."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import re
from typing import Any

from plumb.core.glob import is_under_path, normalize_rel_path
from plumb.core.model import Diagnostic, FactReader, Rule
from plumb.core.validate import require_bool, require_str, require_str_list
from plumb.facts.justfile import JUSTFILE
from plumb.facts.markdown import MARKDOWN, MarkdownFence
from plumb.rules._common import make_rule, pop_scope

_SKIP_PFX = ("#", "http://", "https://", "mailto:", "file://", "data:")
_LINE_RE = re.compile(r"^L(\d+)(?:-L?(\d+))?$")
_JUST_RE = re.compile(r"(?:^|[\s\"'(|;&])just\s+([a-zA-Z0-9][a-zA-Z0-9_-]*)")
_HTML_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s[^>]*)?/?>")
_SHELL_FENCE_LANGS = frozenset({"", "sh", "bash", "zsh", "shell", "console", "text", "just"})
_MERMAID_HEADERS = frozenset(
    {
        "flowchart",
        "graph",
        "sequenceDiagram",
        "classDiagram",
        "stateDiagram",
        "stateDiagram-v2",
        "erDiagram",
        "gantt",
        "pie",
        "gitGraph",
        "journey",
        "mindmap",
        "timeline",
        "quadrantChart",
        "requirementDiagram",
        "C4Context",
        "C4Container",
        "C4Component",
        "C4Dynamic",
        "C4Deployment",
        "sankey-beta",
        "xychart-beta",
        "block-beta",
        "packet-beta",
        "kanban",
        "architecture-beta",
    }
)
_BLOCK_OPENS = frozenset({"subgraph", "loop", "alt", "opt", "par", "critical", "break", "rect"})


def _sparse_unmapped(store: FactReader, resolved: Path) -> bool:
    if not store.inventory.sparse_roots:
        return False
    try:
        rel = resolved.relative_to(store.inventory.root).as_posix()
        return not store.inventory.is_checked_out(rel)
    except ValueError:
        return False


def make_docs_broken_links_rule(
    id: str,
    code: str = "DOC001",
    *,
    check_line_ranges: bool = True,
    check_code_spans: bool = False,
    code_span_prefixes: Sequence[str] = (),
    **kw: Any,
) -> Rule:
    """Verify local relative Markdown links (and optional #L ranges / code-span paths) exist."""
    scope = pop_scope(kw)
    chk_lines = require_bool(check_line_ranges, "check_line_ranges")
    chk_spans = require_bool(check_code_spans, "check_code_spans")
    pfxs = tuple(p.strip("/") for p in require_str_list(code_span_prefixes, "code_span_prefixes"))

    def check(store: FactReader) -> list[Diagnostic]:
        root = store.inventory.root
        diags: list[Diagnostic] = []
        counts: dict[Path, int] = {}

        def err(path: str, ln: int, msg: str, sub: str) -> None:
            diags.append(Diagnostic(code, path, msg, ln, subject=sub))

        def nlines(p: Path) -> int:
            if p not in counts:
                counts[p] = len(p.read_text(encoding="utf-8", errors="replace").splitlines())
            return counts[p]

        for entry, fact in store.facts(MARKDOWN, scope):
            rp = entry.rel_path
            for lk in fact.links:
                raw = lk.raw_target.strip()
                if not raw or raw.lower().startswith(_SKIP_PFX):
                    continue
                before_anchor, _, anchor = raw.partition("#")
                target, _, _ = before_anchor.partition("?")
                if not target:
                    continue
                base = (
                    root / target.lstrip("/")
                    if target.startswith("/")
                    else entry.abs_path.parent / target
                )
                try:
                    res = base.resolve()
                except (OSError, RuntimeError):
                    err(rp, lk.line, f"broken local link {raw!r}", f"link:{raw}")
                    continue
                if not res.is_relative_to(root):
                    err(
                        rp,
                        lk.line,
                        f"broken local link {raw!r} (escapes repository root)",
                        f"link:{raw}",
                    )
                    continue
                if not res.exists():
                    if not _sparse_unmapped(store, res):
                        err(rp, lk.line, f"broken local link {raw!r}", f"link:{raw}")
                    continue
                if chk_lines and anchor and res.is_file() and (m := _LINE_RE.match(anchor)):
                    st = int(m.group(1))
                    en = int(m.group(2)) if m.group(2) else None
                    tot = nlines(res)
                    if st < 1 or st > tot or (en is not None and (en < st or en > tot)):
                        msg = f"link line range '#{anchor}' out of bounds for {target!r} ({tot} lines)"
                        err(rp, lk.line, msg, f"link:{raw}")

            if chk_spans:
                for sp in fact.code_spans:
                    txt = sp.text.strip()
                    bad = not txt or any(c.isspace() or c in "*?[]{}<>" for c in txt)
                    if bad or txt.startswith(("/", "~", "$", "-", "http://", "https://")):
                        continue
                    cand = txt.split("#", 1)[0].split("?", 1)[0].split(":", 1)[0].strip()
                    if pfxs:
                        if not any(is_under_path(cand, p) for p in pfxs):
                            continue
                    elif "/" not in cand:
                        continue
                    if not (norm := normalize_rel_path(cand)):
                        continue
                    try:
                        full = (root / norm).resolve()
                    except (OSError, RuntimeError):
                        err(
                            rp,
                            sp.line,
                            f"broken code-span path {sp.text!r}",
                            f"code_span:{sp.text}",
                        )
                        continue
                    if not full.is_relative_to(root):
                        err(
                            rp,
                            sp.line,
                            f"broken code-span path {sp.text!r} (escapes repository root)",
                            f"code_span:{sp.text}",
                        )
                        continue
                    if not full.exists() and not _sparse_unmapped(store, full):
                        err(
                            rp,
                            sp.line,
                            f"broken code-span path {sp.text!r}",
                            f"code_span:{sp.text}",
                        )
        return diags

    desc = "Verify local relative Markdown links resolve to existing targets."
    return make_rule(id, code, desc, ("markdown.doc",), check, kw, scope="file", file_scope=scope)


def make_docs_unknown_just_recipes_rule(
    id: str,
    code: str = "DOC002",
    *,
    justfile_path: str = "justfile",
    check_recipe_bodies: bool = False,
    **kw: Any,
) -> Rule:
    """Verify `just <recipe>` commands in Markdown (and optional justfile bodies) exist."""
    scope = pop_scope(kw)
    jf_path = require_str(justfile_path, "justfile_path")
    chk_bodies = require_bool(check_recipe_bodies, "check_recipe_bodies")

    def check(store: FactReader) -> list[Diagnostic]:
        md_facts = store.facts(MARKDOWN, scope)
        if not md_facts and not chk_bodies:
            return []
        if store.inventory.get(jf_path) is None:
            return []
        jf = store.fact(JUSTFILE, jf_path)
        valid, diags = jf.all_names, []

        def scan(path: str, ln_no: int, text: str, note: str) -> None:
            for m in _JUST_RE.finditer(text):
                if (rec := m.group(1)) not in valid:
                    msg = f"unknown just recipe 'just {rec}' ({note})"
                    diags.append(Diagnostic(code, path, msg, ln_no, subject=f"just:{rec}"))

        for entry, fact in md_facts:
            for fence in fact.fences:
                if fence.language.lower() not in _SHELL_FENCE_LANGS:
                    continue
                for off, ln in enumerate(fence.lines, 1):
                    if ln.lstrip().startswith("#"):
                        continue
                    scan(entry.rel_path, fence.start_line + off, ln, f"not in {jf_path}")
            for sp in fact.code_spans:
                scan(entry.rel_path, sp.line, sp.text, f"not in {jf_path}")
        if chk_bodies:
            for r in jf.recipes:
                for off, ln in enumerate(r.body_lines, 1):
                    if ln.lstrip().startswith("#"):
                        continue
                    scan(jf_path, r.line + off, ln, f"in recipe {r.name!r}")
        return diags

    desc = f"Verify referenced 'just <recipe>' commands exist in {jf_path}."
    reqs = ("markdown.doc", "justfile.doc")
    return make_rule(id, code, desc, reqs, check, kw, scope="repo", file_scope=scope)


def _check_mermaid_line(
    line: str, brace_depth: int, *, is_flowchart: bool
) -> tuple[int, str | None]:
    in_q, esc, stack = False, False, []
    for idx, ch in enumerate(line):
        if esc:
            esc = False
            continue
        if in_q:
            esc, in_q = (ch == "\\"), (ch != '"')
        elif ch == '"':
            in_q = True
        elif (
            is_flowchart
            and ch == ">"
            and not stack
            and idx > 0
            and (line[idx - 1].isalnum() or line[idx - 1] == "_")
            and "]" in line[idx + 1 :]
        ):
            stack.append(">")
        elif ch in "([{":
            stack.append(ch)
        elif ch == ")":
            if not stack or stack[-1] != "(":
                return brace_depth, "unmatched ')'"
            stack.pop()
        elif ch == "]":
            if not stack or stack[-1] not in ("[", ">"):
                return brace_depth, "unmatched ']'"
            stack.pop()
        elif ch == "}":
            if stack and stack[-1] == "{":
                stack.pop()
            elif not stack and brace_depth > 0:
                brace_depth -= 1
            else:
                return brace_depth, "unmatched '}'"
    if in_q:
        return brace_depth, "unclosed double quote"
    if all(ch == "{" for ch in stack):
        return brace_depth + len(stack), None
    unclosed = next(ch for ch in reversed(stack) if ch != "{")
    return brace_depth, f"unclosed '{unclosed}'"


def _check_mermaid_fence(
    rel_path: str,
    fence: MarkdownFence,
    *,
    code: str,
    valid_hdrs: frozenset[str],
    forbid_html: bool,
    out: list[Diagnostic],
) -> None:
    def err(ln: int, msg: str, sub: str) -> None:
        out.append(Diagnostic(code, rel_path, msg, ln, subject=sub))

    idx, lines = 0, fence.lines
    if idx < len(lines) and lines[idx].strip() == "---":
        idx += 1
        while idx < len(lines) and lines[idx].strip() != "---":
            idx += 1
        idx = min(idx + 1, len(lines))
    hdr, h_off = "", 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        idx += 1
        if stripped and not stripped.startswith("%%"):
            hdr, h_off = stripped.split()[0], idx
            break
    if not hdr or hdr not in valid_hdrs:
        err(
            fence.start_line + (h_off or 1),
            f"invalid or unsupported Mermaid diagram header {hdr!r}",
            f"mermaid:header:{fence.start_line}",
        )
        return
    depth, brace_depth = 0, 0
    is_seq = hdr == "sequenceDiagram"
    is_flowchart = hdr in ("flowchart", "graph")
    for off in range(h_off, len(lines)):
        stripped = lines[off].strip()
        if not stripped or stripped.startswith("%%"):
            continue
        ln_no, tok = fence.start_line + off + 1, stripped.split()[0]
        if tok in _BLOCK_OPENS or (is_seq and tok.lower() == "note" and ":" not in stripped):
            depth += 1
        elif tok == "end":
            if depth == 0:
                err(ln_no, "Mermaid unmatched 'end' without open block", f"mermaid:block:{ln_no}")
            else:
                depth -= 1
        if forbid_html and _HTML_RE.search(stripped):
            err(ln_no, "HTML tags are forbidden in Mermaid diagram", f"mermaid:html:{ln_no}")
        target = stripped.split(":", 1)[0] if is_seq and ":" in stripped else stripped
        brace_depth, berr = _check_mermaid_line(target, brace_depth, is_flowchart=is_flowchart)
        if berr is not None:
            kind = "quote" if "quote" in berr else "bracket"
            err(ln_no, f"Mermaid syntax error: {berr}", f"mermaid:{kind}:{ln_no}")
    if depth > 0:
        err(
            fence.end_line,
            f"Mermaid diagram has {depth} unclosed block(s)",
            f"mermaid:block:{fence.end_line}",
        )
    if brace_depth > 0:
        err(
            fence.end_line,
            f"Mermaid syntax error: {brace_depth} unclosed '{{' block(s)",
            f"mermaid:bracket:{fence.end_line}",
        )


def make_docs_mermaid_syntax_rule(
    id: str,
    code: str = "DOC003",
    *,
    allowed_types: Sequence[str] = (),
    forbid_html_tags: bool = False,
    **kw: Any,
) -> Rule:
    """Validate Mermaid fenced diagrams structurally without external dependencies."""
    scope = pop_scope(kw)
    valid_hdrs = frozenset(require_str_list(allowed_types, "allowed_types")) or _MERMAID_HEADERS
    no_html = require_bool(forbid_html_tags, "forbid_html_tags")

    def check(store: FactReader) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        for entry, fact in store.facts(MARKDOWN, scope):
            for fence in fact.fences:
                if fence.language.lower() == "mermaid":
                    _check_mermaid_fence(
                        entry.rel_path,
                        fence,
                        code=code,
                        valid_hdrs=valid_hdrs,
                        forbid_html=no_html,
                        out=diags,
                    )
        return diags

    desc = "Validate Mermaid diagram syntax inside Markdown fences."
    return make_rule(id, code, desc, ("markdown.doc",), check, kw, scope="file", file_scope=scope)


RULE_FACTORIES = {
    "docs.broken_links": make_docs_broken_links_rule,
    "docs.unknown_just_recipes": make_docs_unknown_just_recipes_rule,
    "docs.mermaid_syntax": make_docs_mermaid_syntax_rule,
}
