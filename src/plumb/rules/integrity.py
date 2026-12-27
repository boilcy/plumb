"""Integrity rules: vendored manifest SHA-256 verification and cross-file value parity."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import posixpath
import re
from typing import Any

from plumb.core.glob import PlumbConfigError, compile_posix_glob, normalize_rel_path
from plumb.core.model import Diagnostic, FactReader, FileEntry, FileScope, Rule
from plumb.core.validate import (
    compile_regex,
    require_bool,
    require_choice,
    require_int,
    require_mapping,
    require_str,
    require_str_list,
)
from plumb.facts.python import PYTHON_AST
from plumb.facts.structured import JSON_DOC, STRUCTURED_BY_FORMAT, lookup_dotted
from plumb.rules._common import make_rule

_SRC_KEYS = frozenset({"path", "format", "key", "name", "pattern", "capture_group", "optional"})
_FMTS = frozenset({"toml", "json", "yaml", "python_assign", "regex"})


def make_manifest_sha256_rule(
    id: str,
    code: str,
    *,
    manifest_glob: str = "**/SOURCE.json",
    sha256_key: str = "sha256",
    ignore_suffixes: Sequence[str] = (".pyc", ".pyo"),
    **kw: Any,
) -> Rule:
    """Verify vendored SHA-256 manifests via JSON_DOC with path-traversal protection."""
    mglob = require_str(manifest_glob, "manifest_glob")
    compile_posix_glob(mglob.strip("/"))
    skey = require_str(sha256_key, "sha256_key")
    ign_sfxs = tuple(s.lower() for s in require_str_list(ignore_suffixes, "ignore_suffixes"))
    scope = FileScope(include_globs=(mglob,))

    def check(store: FactReader) -> list[Diagnostic]:
        inv, diags = store.inventory, []

        def err(path: str, msg: str, sub: str) -> None:
            diags.append(Diagnostic(code, path, msg, subject=sub))

        for me, doc in store.facts(JSON_DOC, scope):
            mp = me.rel_path
            if doc.error is not None:
                err(mp, f"failed to parse manifest JSON: {doc.error}", f"manifest:schema:{mp}")
                continue
            if not isinstance(doc.data, Mapping) or not isinstance(doc.data.get(skey), Mapping):
                err(mp, f"manifest missing mapping at key {skey!r}", f"manifest:schema:{mp}")
                continue
            mdir = mp.rsplit("/", 1)[0] if "/" in mp else ""
            declared: set[str] = set()
            for rk, exp in sorted(doc.data[skey].items()):
                if not isinstance(rk, str) or not isinstance(exp, str):
                    err(mp, f"invalid {skey!r} entry for {rk!r}", f"manifest:schema:{mp}:{rk}")
                    continue
                cleaned = rk.replace("\\", "/")
                nk = posixpath.normpath(cleaned)
                unsafe = (
                    cleaned.startswith("/")
                    or nk in ("", ".", "..")
                    or nk.startswith("../")
                    or "/../" in f"/{cleaned}/"
                )
                if unsafe:
                    err(
                        mp,
                        f"unsafe manifest path traversal entry {rk!r}",
                        f"manifest:traversal:{rk}",
                    )
                    continue
                fp = f"{mdir}/{nk}" if mdir else nk
                declared.add(fp)
                if (tgt := inv.get(fp)) is None:
                    err(fp, f"missing file declared in {mp}: {nk}", f"manifest:missing:{fp}")
                elif (act := tgt.sha256().lower()) != (eh := exp.strip().lower()):
                    err(
                        fp,
                        f"sha256 mismatch against {mp}: expected {eh}, got {act}",
                        f"manifest:mismatch:{fp}",
                    )
            for e in inv.iter_files(FileScope(under=mdir or None)):
                skip = (
                    e.rel_path == mp
                    or e.rel_path in declared
                    or any(e.rel_path.lower().endswith(s) for s in ign_sfxs)
                )
                if not skip:
                    err(
                        e.rel_path,
                        f"untracked file not listed in {mp}",
                        f"manifest:untracked:{e.rel_path}",
                    )
        return diags

    desc = f"Verify SHA-256 manifests matching {mglob!r}."
    return make_rule(
        id, code, desc, ("structured.json",), check, kw, scope="repo", file_scope=scope
    )


@dataclass(frozen=True, slots=True)
class _ParitySrc:
    path: str
    fmt: str
    key: str | None
    name: str | None
    regex: re.Pattern[str] | None
    cg: int
    optional: bool


def _py_assign(tree: ast.Module, name: str) -> tuple[bool, Any]:
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Constant):
            if any(isinstance(t, ast.Name) and t.id == name for t in stmt.targets):
                return True, stmt.value.value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == name
            and isinstance(stmt.value, ast.Constant)
        ):
            return True, stmt.value.value
    return False, None


def _extract_parity_value(
    store: FactReader, src: _ParitySrc, entry: FileEntry, label: str
) -> tuple[str | None, str | None]:
    """Return ``(value, error_message)`` for one parity source."""
    if src.fmt in STRUCTURED_BY_FORMAT:
        doc = store.fact(STRUCTURED_BY_FORMAT[src.fmt], src.path)
        if doc.error is not None:
            return None, f"failed to parse {src.path} for parity {label!r}: {doc.error}"
        found, val = lookup_dotted(doc.data, src.key or "")
        if not found:
            return None, f"key {src.key!r} missing in {src.path} for parity {label!r}"
        return str(val), None
    if src.fmt == "python_assign":
        af = store.fact(PYTHON_AST, src.path)
        if af.tree is None:
            return None, f"syntax error in {src.path}: {af.syntax_error}"
        found, val = _py_assign(af.tree, src.name or "")
        if not found:
            return None, f"literal assignment {src.name!r} not found in {src.path}"
        return str(val), None
    store.record_inspected(src.path)
    assert src.regex is not None
    if (m := src.regex.search(entry.read_text(encoding="utf-8", errors="replace"))) is None:
        return None, f"pattern did not match in {src.path} for parity {label!r}"
    return str(m.group(src.cg)), None


def make_value_parity_rule(
    id: str, code: str, *, label: str, sources: Sequence[Mapping[str, Any]], **kw: Any
) -> Rule:
    """Enforce exact stringified value parity across heterogeneous config and source files."""
    valid_label = require_str(label, "label")
    if not isinstance(sources, Sequence) or isinstance(sources, (str, bytes)) or len(sources) < 2:
        raise PlumbConfigError("integrity.value_parity requires at least 2 entries in 'sources'")
    parsed, reqs = [], set()
    for i, item in enumerate(sources):
        ctx = f"sources[{i}]"
        tbl = require_mapping(item, ctx, allowed_keys=_SRC_KEYS)
        path = require_str(tbl.get("path"), f"{ctx}.path")
        fmt = require_choice(tbl.get("format"), f"{ctx}.format", _FMTS)
        opt = require_bool(tbl.get("optional", False), f"{ctx}.optional")
        cg = require_int(tbl.get("capture_group", 1), f"{ctx}.capture_group", minimum=0)
        key, name, comp = None, None, None
        if fmt in STRUCTURED_BY_FORMAT:
            key = require_str(tbl.get("key"), f"{ctx}.key")
            reqs.add(STRUCTURED_BY_FORMAT[fmt].id)
        elif fmt == "python_assign":
            name = require_str(tbl.get("name"), f"{ctx}.name")
            reqs.add("python.ast")
        else:
            comp = compile_regex(tbl.get("pattern"), param_name=f"{ctx}.pattern")
            if cg > comp.groups:
                raise PlumbConfigError(f"{ctx}.capture_group={cg} exceeds groups in pattern")
        parsed.append(_ParitySrc(normalize_rel_path(path), fmt, key, name, comp, cg, opt))

    def check(store: FactReader) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        vals: list[tuple[str, str]] = []

        def err(path: str, msg: str) -> None:
            diags.append(Diagnostic(code, path, msg, subject=f"parity:{valid_label}:{path}"))

        for src in parsed:
            if not store.inventory.is_checked_out(src.path):
                continue
            if (entry := store.inventory.get(src.path)) is None:
                if not src.optional:
                    err(src.path, f"parity source missing for {valid_label!r}: {src.path}")
                continue
            val, err_msg = _extract_parity_value(store, src, entry, valid_label)
            if err_msg is not None:
                err(src.path, err_msg)
            elif val is not None:
                vals.append((src.path, val))
        if len(vals) >= 2:
            ref_path, ref_val = vals[0]
            for src_path, val in vals[1:]:
                if val != ref_val:
                    err(
                        src_path,
                        f"parity mismatch for {valid_label!r}: {src_path} has {val!r}, "
                        f"expected {ref_val!r} (from {ref_path})",
                    )
        return diags

    desc = f"Enforce value parity for {valid_label!r} across configured files."
    fscope = FileScope(include_globs=tuple(s.path for s in parsed))
    return make_rule(
        id, code, desc, tuple(sorted(reqs)), check, kw, scope="repo", file_scope=fscope
    )


RULE_FACTORIES = {
    "integrity.manifest_sha256": make_manifest_sha256_rule,
    "integrity.value_parity": make_value_parity_rule,
}
