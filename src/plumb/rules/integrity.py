"""Integrity rules: vendored manifest SHA-256 verification and cross-file value parity."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import posixpath
import re
from typing import Any

from plumb.core.glob import PlumbConfigError, compile_posix_glob, normalize_rel_path
from plumb.core.model import Diagnostic, FactReader, FileScope, Rule
from plumb.facts.python import PYTHON_AST
from plumb.facts.structured import JSON_DOC, TOML_DOC, YAML_DOC
from plumb.rules._common import (
    compile_regex,
    make_rule,
    require_bool,
    require_int,
    require_str_list,
)

_STRUCT = {"toml": TOML_DOC, "json": JSON_DOC, "yaml": YAML_DOC}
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
    if not isinstance(manifest_glob, str) or not manifest_glob.strip():
        raise PlumbConfigError("Parameter 'manifest_glob' must be a non-empty string")
    compile_posix_glob(manifest_glob.strip("/"))
    if not isinstance(sha256_key, str) or not sha256_key:
        raise PlumbConfigError("Parameter 'sha256_key' must be a non-empty string")
    ign_sfxs = tuple(s.lower() for s in require_str_list(ignore_suffixes, "ignore_suffixes"))
    scope = FileScope(include_globs=(manifest_glob,))

    def check(store: FactReader) -> list[Diagnostic]:
        inv, diags = store.inventory, []

        def err(path: str, msg: str, sub: str) -> None:
            diags.append(Diagnostic(code, path, msg, subject=sub))

        for me, doc in store.facts(JSON_DOC, scope):
            mp = me.rel_path
            if doc.error is not None:
                err(mp, f"failed to parse manifest JSON: {doc.error}", f"manifest:schema:{mp}")
                continue
            if not isinstance(doc.data, Mapping) or not isinstance(
                doc.data.get(sha256_key), Mapping
            ):
                err(mp, f"manifest missing mapping at key {sha256_key!r}", f"manifest:schema:{mp}")
                continue
            mdir = mp.rsplit("/", 1)[0] if "/" in mp else ""
            declared: set[str] = set()
            for rk, exp in sorted(doc.data[sha256_key].items()):
                if not isinstance(rk, str) or not isinstance(exp, str):
                    err(
                        mp, f"invalid {sha256_key!r} entry for {rk!r}", f"manifest:schema:{mp}:{rk}"
                    )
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

    desc = f"Verify SHA-256 manifests matching {manifest_glob!r}."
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


def _walk_key(data: Any, dotted: str) -> tuple[bool, Any]:
    cur = data
    for p in dotted.split("."):
        if isinstance(cur, Mapping) and p in cur:
            cur = cur[p]
        else:
            return False, None
    return True, cur


def _py_assign(tree: ast.Module, name: str) -> tuple[bool, Any]:
    for s in tree.body:
        if isinstance(s, ast.Assign) and isinstance(s.value, ast.Constant):
            if any(isinstance(t, ast.Name) and t.id == name for t in s.targets):
                return True, s.value.value
        elif (
            isinstance(s, ast.AnnAssign)
            and isinstance(s.target, ast.Name)
            and s.target.id == name
            and isinstance(s.value, ast.Constant)
        ):
            return True, s.value.value
    return False, None


def make_value_parity_rule(
    id: str, code: str, *, label: str, sources: Sequence[Mapping[str, Any]], **kw: Any
) -> Rule:
    """Enforce exact stringified value parity across heterogeneous config and source files."""
    if not isinstance(label, str) or not label.strip():
        raise PlumbConfigError("integrity.value_parity requires a non-empty 'label'")
    if not isinstance(sources, Sequence) or isinstance(sources, (str, bytes)) or len(sources) < 2:
        raise PlumbConfigError("integrity.value_parity requires at least 2 entries in 'sources'")
    parsed, reqs = [], set()
    for i, item in enumerate(sources):
        ctx = f"sources[{i}]"
        if not isinstance(item, Mapping) or (set(item) - _SRC_KEYS):
            raise PlumbConfigError(f"{ctx} must be a valid parity source table")
        p, fmt = item.get("path"), item.get("format")
        if not isinstance(p, str) or not p.strip() or not isinstance(fmt, str) or fmt not in _FMTS:
            raise PlumbConfigError(f"{ctx} requires valid 'path' and 'format' in {sorted(_FMTS)}")
        opt = require_bool(item.get("optional", False), f"{ctx}.optional")
        cg = require_int(item.get("capture_group", 1), f"{ctx}.capture_group", minimum=0)
        key, name, pat, comp = item.get("key"), item.get("name"), item.get("pattern"), None
        if fmt in _STRUCT:
            if not isinstance(key, str) or not key.strip():
                raise PlumbConfigError(f"{ctx}.key is required for format {fmt!r}")
            reqs.add(_STRUCT[fmt].id)
        elif fmt == "python_assign":
            if not isinstance(name, str) or not name.strip():
                raise PlumbConfigError(f"{ctx}.name is required for format 'python_assign'")
            reqs.add("python.ast")
        else:
            comp = compile_regex(pat if isinstance(pat, str) else "", param_name=f"{ctx}.pattern")
            if cg > comp.groups:
                raise PlumbConfigError(f"{ctx}.capture_group={cg} exceeds groups in pattern")
        parsed.append(_ParitySrc(normalize_rel_path(p), fmt, key, name, comp, cg, opt))

    def check(store: FactReader) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        vals: list[tuple[str, str]] = []

        def err(path: str, msg: str) -> None:
            diags.append(Diagnostic(code, path, msg, subject=f"parity:{label}:{path}"))

        for s in parsed:
            if (e := store.inventory.get(s.path)) is None:
                if not s.optional:
                    err(s.path, f"parity source missing for {label!r}: {s.path}")
                continue
            if s.fmt in _STRUCT:
                doc = store.fact(_STRUCT[s.fmt], s.path)
                if doc.error is not None:
                    err(s.path, f"failed to parse {s.path} for parity {label!r}: {doc.error}")
                elif not (res := _walk_key(doc.data, s.key or ""))[0]:
                    err(s.path, f"key {s.key!r} missing in {s.path} for parity {label!r}")
                else:
                    vals.append((s.path, str(res[1])))
            elif s.fmt == "python_assign":
                af = store.fact(PYTHON_AST, s.path)
                if af.tree is None:
                    err(s.path, f"syntax error in {s.path}: {af.syntax_error}")
                elif not (res := _py_assign(af.tree, s.name or ""))[0]:
                    err(s.path, f"literal assignment {s.name!r} not found in {s.path}")
                else:
                    vals.append((s.path, str(res[1])))
            else:
                store.record_inspected(s.path)
                assert s.regex is not None
                if (m := s.regex.search(e.read_text(encoding="utf-8", errors="replace"))) is None:
                    err(s.path, f"pattern did not match in {s.path} for parity {label!r}")
                else:
                    vals.append((s.path, str(m.group(s.cg))))
        if len(vals) >= 2:
            ref_p, ref_v = vals[0]
            for sp, v in vals[1:]:
                if v != ref_v:
                    err(
                        sp,
                        f"parity mismatch for {label!r}: {sp} has {v!r}, expected {ref_v!r} (from {ref_p})",
                    )
        return diags

    desc = f"Enforce value parity for {label!r} across configured files."
    return make_rule(id, code, desc, tuple(sorted(reqs)), check, kw, scope="repo")


RULE_FACTORIES = {
    "integrity.manifest_sha256": make_manifest_sha256_rule,
    "integrity.value_parity": make_value_parity_rule,
}
