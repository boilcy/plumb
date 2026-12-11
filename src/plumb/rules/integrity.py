"""Vendored manifest SHA-256 integrity and Git LFS pointer rules."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
from pathlib import PurePosixPath

from plumb.core.engine import FactStore
from plumb.extractors.fs import FileStatFact
from plumb.core.types import Diagnostic, Rule


def make_manifest_integrity_rule(
    id: str,
    code: str,
    *,
    description: str = "",
    rationale: str = "",
    fix_hint: str = "",
    manifest_glob: str = "**/SOURCE.json",
    sha256_key: str = "sha256",
    ignore_suffixes: Sequence[str] = (".pyc", ".pyo"),
) -> Rule:
    """Create a rule verifying vendored manifest SHA-256 digests and tree completeness."""
    lower_ignore = tuple(s.lower() for s in ignore_suffixes)

    def check(store: FactStore) -> list[Diagnostic]:
        inv = store.inventory
        diags: list[Diagnostic] = []
        manifests = store.iter_files(include_globs=(manifest_glob,))

        for manifest_entry in manifests:
            manifest_path = manifest_entry.rel_path
            try:
                data = json.loads(manifest_entry.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                diags.append(
                    Diagnostic(
                        code=code,
                        path=manifest_path,
                        message=f"failed to parse manifest JSON: {exc}",
                    )
                )
                continue

            if not isinstance(data, dict) or not isinstance(data.get(sha256_key), dict):
                diags.append(
                    Diagnostic(
                        code=code,
                        path=manifest_path,
                        message=f"manifest missing mapping at key {sha256_key!r}",
                    )
                )
                continue

            hashes = data[sha256_key]
            manifest_dir = manifest_path.rsplit("/", 1)[0] if "/" in manifest_path else ""
            declared_paths: set[str] = set()

            for rel_key, expected in sorted(hashes.items()):
                if not isinstance(rel_key, str) or not isinstance(expected, str):
                    diags.append(
                        Diagnostic(
                            code=code,
                            path=manifest_path,
                            message=f"invalid {sha256_key!r} entry for {rel_key!r}",
                        )
                    )
                    continue

                rel_norm = PurePosixPath(rel_key).as_posix().strip("/")
                full_path = f"{manifest_dir}/{rel_norm}" if manifest_dir else rel_norm
                declared_paths.add(full_path)

                target = inv.get(full_path)
                if target is None:
                    diags.append(
                        Diagnostic(
                            code=code,
                            path=full_path,
                            message=f"missing file declared in {manifest_path}: {rel_norm}",
                        )
                    )
                    continue

                actual_hex = target.sha256().lower()
                expected_hex = expected.strip().lower()
                if actual_hex != expected_hex:
                    diags.append(
                        Diagnostic(
                            code=code,
                            path=full_path,
                            message=(
                                f"sha256 mismatch against {manifest_path}: "
                                f"expected {expected_hex}, got {actual_hex}"
                            ),
                        )
                    )

            for entry in inv.iter_files(under=manifest_dir or None):
                if entry.rel_path == manifest_path:
                    continue
                rel_lower = entry.rel_path.lower()
                if any(rel_lower.endswith(sfx) for sfx in lower_ignore):
                    continue
                if entry.rel_path not in declared_paths:
                    diags.append(
                        Diagnostic(
                            code=code,
                            path=entry.rel_path,
                            message=f"untracked file not listed in {manifest_path}",
                        )
                    )

        return diags

    return Rule(
        id=id,
        code=code,
        description=description
        or f"Verify SHA-256 manifests matching {manifest_glob!r} have no missing, modified, or untracked files.",
        requires=(),
        fn=check,
        scope="repo",
        rationale=rationale,
        fix_hint=fix_hint,
    )


def make_no_lfs_pointers_rule(
    id: str,
    code: str,
    *,
    description: str = "",
    rationale: str = "",
    fix_hint: str = "",
    include_globs: Sequence[str] = (),
    under: str | None = None,
) -> Rule:
    """Create a rule flagging unhydrated Git LFS pointer files using fs.stat."""
    globs = tuple(include_globs)

    def check(store: FactStore) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        for entry, fact in store.facts("fs.stat", include_globs=globs, under=under):
            stat_fact: FileStatFact = fact
            if stat_fact.is_lfs_pointer:
                diags.append(
                    Diagnostic(
                        code=code,
                        path=entry.rel_path,
                        message=f"unhydrated Git LFS pointer file ({stat_fact.size} bytes)",
                    )
                )
        return diags

    return Rule(
        id=id,
        code=code,
        description=description or "Forbid unhydrated Git LFS pointer files.",
        requires=("fs.stat",),
        fn=check,
        scope="file",
        rationale=rationale,
        fix_hint=fix_hint,
    )


RULE_FACTORIES: dict[str, Callable[..., Rule]] = {
    "integrity.manifest_sha256": make_manifest_integrity_rule,
    "integrity.no_lfs_pointers": make_no_lfs_pointers_rule,
}
