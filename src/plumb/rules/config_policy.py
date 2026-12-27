"""Configuration policy rules for dependency hygiene and Python entry points."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import PurePosixPath
import re
from typing import Any

from plumb.core.engine import FactStore
from plumb.core.types import Diagnostic, PlumbConfigError, Rule, match_posix_glob
from plumb.extractors.structured import TomlFact

_DEFAULT_DEP_POLICY_GLOBS: tuple[str, ...] = ("**/pyproject.toml", "**/pixi.toml")
_DEP_SPLIT_RE = re.compile(r"[\s\[;<>!=~@,(]")
_PEP503_NORMALIZE_RE = re.compile(r"[-_.]+")
_PIXI_DEP_TABLES: tuple[str, ...] = ("dependencies", "pypi-dependencies")


def normalize_dep_name(spec: str) -> str:
    """Extract package name from a PEP 508 spec and normalize per PEP 503."""
    cleaned = spec.strip()
    if not cleaned:
        return ""
    name = _DEP_SPLIT_RE.split(cleaned, maxsplit=1)[0]
    return _PEP503_NORMALIZE_RE.sub("-", name).lower()


def _iter_pyproject_deps(data: Mapping[str, Any]) -> Iterable[tuple[str, str]]:
    """Yield ``(section_label, raw_spec)`` pairs from pyproject.toml dependency tables."""
    project = data.get("project")
    if isinstance(project, Mapping):
        deps = project.get("dependencies")
        if isinstance(deps, list):
            for spec in deps:
                if isinstance(spec, str):
                    yield ("[project].dependencies", spec)

        opt_deps = project.get("optional-dependencies")
        if isinstance(opt_deps, Mapping):
            for extra in sorted(opt_deps):
                extra_list = opt_deps[extra]
                if isinstance(extra_list, list):
                    for spec in extra_list:
                        if isinstance(spec, str):
                            yield (f"[project.optional-dependencies].{extra}", spec)

    dep_groups = data.get("dependency-groups")
    if isinstance(dep_groups, Mapping):
        for group in sorted(dep_groups):
            group_list = dep_groups[group]
            if isinstance(group_list, list):
                for item in group_list:
                    if isinstance(item, str):
                        yield (f"[dependency-groups].{group}", item)


def _iter_uv_workspace_members(data: Mapping[str, Any]) -> list[str]:
    tool = data.get("tool")
    if not isinstance(tool, Mapping):
        return []
    uv = tool.get("uv")
    if not isinstance(uv, Mapping):
        return []
    workspace = uv.get("workspace")
    if not isinstance(workspace, Mapping):
        return []
    members = workspace.get("members")
    if not isinstance(members, list):
        return []
    return [m for m in members if isinstance(m, str)]


def _active_pixi_features(
    data: Mapping[str, Any],
    ignored_envs: frozenset[str],
) -> set[str]:
    """Resolve active Pixi feature names across all non-ignored environments."""
    raw_envs = data.get("environments")
    env_features: dict[str, list[str]] = {}

    if isinstance(raw_envs, Mapping):
        if "default" not in raw_envs:
            env_features["default"] = ["default"]
        for env_name, env_spec in raw_envs.items():
            if not isinstance(env_name, str):
                continue
            if isinstance(env_spec, list):
                feats = [f for f in env_spec if isinstance(f, str)]
                no_default = False
            elif isinstance(env_spec, Mapping):
                raw_feats = env_spec.get("features", [])
                feats = (
                    [f for f in raw_feats if isinstance(f, str)]
                    if isinstance(raw_feats, list)
                    else []
                )
                no_default = bool(env_spec.get("no-default-feature", False))
            else:
                feats = []
                no_default = False

            resolved = list(feats)
            if not no_default and "default" not in resolved:
                resolved.append("default")
            env_features[env_name] = resolved
    else:
        env_features["default"] = ["default"]

    active: set[str] = set()
    for env_name, feats in env_features.items():
        if env_name in ignored_envs:
            continue
        active.update(feats)
    return active


def _iter_pixi_table_deps(
    table: Mapping[str, Any],
    section_prefix: str,
) -> Iterable[tuple[str, str]]:
    for dep_key in _PIXI_DEP_TABLES:
        dep_map = table.get(dep_key)
        if isinstance(dep_map, Mapping):
            label = f"[{section_prefix}.{dep_key}]" if section_prefix else f"[{dep_key}]"
            for pkg_name in sorted(dep_map):
                if isinstance(pkg_name, str):
                    yield (label, pkg_name)

    targets = table.get("target")
    if isinstance(targets, Mapping):
        for target_name in sorted(targets):
            target_tbl = targets[target_name]
            if not isinstance(target_tbl, Mapping):
                continue
            target_prefix = (
                f"{section_prefix}.target.{target_name}"
                if section_prefix
                else f"target.{target_name}"
            )
            for dep_key in _PIXI_DEP_TABLES:
                dep_map = target_tbl.get(dep_key)
                if isinstance(dep_map, Mapping):
                    label = f"[{target_prefix}.{dep_key}]"
                    for pkg_name in sorted(dep_map):
                        if isinstance(pkg_name, str):
                            yield (label, pkg_name)


def _iter_pixi_deps(
    data: Mapping[str, Any],
    ignored_envs: frozenset[str],
) -> Iterable[tuple[str, str]]:
    active_features = _active_pixi_features(data, ignored_envs)
    features_tbl = data.get("feature")

    if "default" in active_features:
        yield from _iter_pixi_table_deps(data, "")
        if isinstance(features_tbl, Mapping):
            default_feat = features_tbl.get("default")
            if isinstance(default_feat, Mapping):
                yield from _iter_pixi_table_deps(default_feat, "feature.default")

    if isinstance(features_tbl, Mapping):
        for feat_name in sorted(features_tbl):
            if feat_name == "default" or feat_name not in active_features:
                continue
            feat_tbl = features_tbl[feat_name]
            if isinstance(feat_tbl, Mapping):
                yield from _iter_pixi_table_deps(feat_tbl, f"feature.{feat_name}")


def _lookup_group_table(root: Any, group: str) -> Any:
    if not isinstance(root, Mapping):
        return None
    if group in root:
        return root[group]
    if "." in group:
        current: Any = root
        for part in group.split("."):
            if not isinstance(current, Mapping) or part not in current:
                return None
            current = current[part]
        return current
    return None


def _compile_regex(pattern: str, *, param_name: str) -> re.Pattern[str]:
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise PlumbConfigError(f"invalid regex for {param_name!r} ({pattern!r}): {exc}") from exc


def make_dep_policy_rule(
    id: str,
    code: str,
    *,
    description: str = "",
    rationale: str = "",
    fix_hint: str = "",
    include_globs: Sequence[str] = (),
    exclude_globs: Sequence[str] = (),
    under: str | None = None,
    forbidden_deps: Sequence[str] = (),
    allowed_deps: Sequence[str] = (),
    forbid_workspace_member_patterns: Sequence[str] = (),
    ignore_pixi_environments: Sequence[str] = (),
) -> Rule:
    """Create a rule enforcing dependency allow/deny lists and uv workspace member policies."""
    effective_globs = tuple(include_globs) if include_globs else _DEFAULT_DEP_POLICY_GLOBS
    exc_globs = tuple(exclude_globs)
    forbidden_set = frozenset(norm for d in forbidden_deps if (norm := normalize_dep_name(d)))
    allowed_set = frozenset(norm for d in allowed_deps if (norm := normalize_dep_name(d)))
    member_patterns = tuple(
        (pat, _compile_regex(pat, param_name="forbid_workspace_member_patterns"))
        for pat in forbid_workspace_member_patterns
    )
    ignored_envs = frozenset(ignore_pixi_environments)

    def _check_dep(
        rel_path: str,
        section: str,
        raw_spec: str,
        diags: list[Diagnostic],
    ) -> None:
        dep_norm = normalize_dep_name(raw_spec)
        if not dep_norm:
            return
        if dep_norm in forbidden_set:
            diags.append(
                Diagnostic(
                    code=code,
                    path=rel_path,
                    message=f"forbidden dependency {dep_norm!r} in {section}",
                    rule_id=id,
                    rationale=rationale,
                    fix_hint=fix_hint,
                )
            )
        elif allowed_set and dep_norm not in allowed_set:
            diags.append(
                Diagnostic(
                    code=code,
                    path=rel_path,
                    message=f"dependency {dep_norm!r} in {section} is not in allowed_deps",
                    rule_id=id,
                    rationale=rationale,
                    fix_hint=fix_hint,
                )
            )

    def check(store: FactStore) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        for entry, raw_fact in store.facts(
            "structured.toml",
            include_globs=effective_globs,
            exclude_globs=exc_globs,
            under=under,
        ):
            fact: TomlFact = raw_fact
            if fact.error is not None or fact.data is None:
                diags.append(
                    Diagnostic(
                        code=code,
                        path=entry.rel_path,
                        message=f"failed to parse TOML: {fact.error}",
                        rule_id=id,
                        rationale=rationale,
                        fix_hint=fix_hint,
                    )
                )
                continue

            data = fact.data
            filename = PurePosixPath(entry.rel_path).name

            if filename == "pyproject.toml":
                for section, spec in _iter_pyproject_deps(data):
                    _check_dep(entry.rel_path, section, spec, diags)

                if member_patterns:
                    for member in _iter_uv_workspace_members(data):
                        for raw_pat, compiled in member_patterns:
                            if compiled.search(member):
                                diags.append(
                                    Diagnostic(
                                        code=code,
                                        path=entry.rel_path,
                                        message=(
                                            f"forbidden uv workspace member {member!r} "
                                            f"matches pattern {raw_pat!r}"
                                        ),
                                        rule_id=id,
                                        rationale=rationale,
                                        fix_hint=fix_hint,
                                    )
                                )
                                break

                tool = data.get("tool")
                if isinstance(tool, Mapping) and isinstance(tool.get("pixi"), Mapping):
                    for section, pkg in _iter_pixi_deps(tool["pixi"], ignored_envs):
                        _check_dep(entry.rel_path, f"tool.pixi {section}", pkg, diags)

            elif filename == "pixi.toml":
                for section, pkg in _iter_pixi_deps(data, ignored_envs):
                    _check_dep(entry.rel_path, section, pkg, diags)

            else:
                if "project" in data or "dependency-groups" in data:
                    for section, spec in _iter_pyproject_deps(data):
                        _check_dep(entry.rel_path, section, spec, diags)
                if member_patterns:
                    for member in _iter_uv_workspace_members(data):
                        for raw_pat, compiled in member_patterns:
                            if compiled.search(member):
                                diags.append(
                                    Diagnostic(
                                        code=code,
                                        path=entry.rel_path,
                                        message=(
                                            f"forbidden uv workspace member {member!r} "
                                            f"matches pattern {raw_pat!r}"
                                        ),
                                        rule_id=id,
                                        rationale=rationale,
                                        fix_hint=fix_hint,
                                    )
                                )
                                break
                if any(
                    k in data
                    for k in (
                        "dependencies",
                        "pypi-dependencies",
                        "feature",
                        "environments",
                        "target",
                    )
                ):
                    for section, pkg in _iter_pixi_deps(data, ignored_envs):
                        _check_dep(entry.rel_path, section, pkg, diags)

        return diags

    return Rule(
        id=id,
        code=code,
        description=description
        or "Enforce dependency policy across pyproject.toml and pixi.toml manifests.",
        requires=("structured.toml",),
        fn=check,
        scope="file",
        rationale=rationale,
        fix_hint=fix_hint,
    )


def make_entry_points_rule(
    id: str,
    code: str,
    *,
    description: str = "",
    rationale: str = "",
    fix_hint: str = "",
    group: str,
    include_globs: Sequence[str] = ("**/pyproject.toml",),
    exclude_globs: Sequence[str] = (),
    under: str | None = None,
    forbid_in_globs: Sequence[str] = (),
    name_pattern: str | None = None,
    prefix_from_parent_dir: bool = False,
    require_unique: bool = True,
    target_pattern: str = r"^[^:\s]+:[^:\s]+$",
) -> Rule:
    """Create a rule validating Python entry-point registrations across pyproject.toml files."""
    if not isinstance(group, str) or not group.strip():
        raise PlumbConfigError("group must be a non-empty string")
    norm_group = group.strip()
    inc_globs = tuple(include_globs) if include_globs else ("**/pyproject.toml",)
    exc_globs = tuple(exclude_globs)
    forbid_globs = tuple(forbid_in_globs)
    compiled_name = (
        _compile_regex(name_pattern, param_name="name_pattern")
        if name_pattern is not None
        else None
    )
    compiled_target = (
        _compile_regex(target_pattern, param_name="target_pattern") if target_pattern else None
    )

    def check(store: FactStore) -> list[Diagnostic]:
        diags: list[Diagnostic] = []
        seen_names: dict[str, str] = {}

        for entry, raw_fact in store.facts(
            "structured.toml",
            include_globs=inc_globs,
            exclude_globs=exc_globs,
            under=under,
        ):
            fact: TomlFact = raw_fact
            if fact.error is not None or fact.data is None:
                diags.append(
                    Diagnostic(
                        code=code,
                        path=entry.rel_path,
                        message=f"failed to parse TOML: {fact.error}",
                        rule_id=id,
                        rationale=rationale,
                        fix_hint=fix_hint,
                    )
                )
                continue

            data = fact.data
            project = data.get("project")
            ep_root = project.get("entry-points") if isinstance(project, Mapping) else None
            group_table = _lookup_group_table(ep_root, norm_group)

            tool = data.get("tool")
            poetry = tool.get("poetry") if isinstance(tool, Mapping) else None
            poetry_plugins = poetry.get("plugins") if isinstance(poetry, Mapping) else None
            poetry_group = _lookup_group_table(poetry_plugins, norm_group)

            if forbid_globs and any(match_posix_glob(entry.rel_path, pat) for pat in forbid_globs):
                if group_table is not None:
                    diags.append(
                        Diagnostic(
                            code=code,
                            path=entry.rel_path,
                            message=(
                                f"entry-point group {norm_group!r} is forbidden in "
                                f"{entry.rel_path!r} ([project.entry-points.{norm_group}])"
                            ),
                            rule_id=id,
                            rationale=rationale,
                            fix_hint=fix_hint,
                        )
                    )
                if poetry_group is not None:
                    diags.append(
                        Diagnostic(
                            code=code,
                            path=entry.rel_path,
                            message=(
                                f"entry-point group {norm_group!r} is forbidden in "
                                f"{entry.rel_path!r} ([tool.poetry.plugins.{norm_group}])"
                            ),
                            rule_id=id,
                            rationale=rationale,
                            fix_hint=fix_hint,
                        )
                    )
                continue

            if group_table is None:
                continue

            if not isinstance(group_table, Mapping):
                diags.append(
                    Diagnostic(
                        code=code,
                        path=entry.rel_path,
                        message=f"[project.entry-points.{norm_group}] must be a table",
                        rule_id=id,
                        rationale=rationale,
                        fix_hint=fix_hint,
                    )
                )
                continue

            parent_dir = PurePosixPath(entry.rel_path).parent.name

            for ep_name, ep_target in sorted(group_table.items()):
                if compiled_name is not None and not compiled_name.search(ep_name):
                    diags.append(
                        Diagnostic(
                            code=code,
                            path=entry.rel_path,
                            message=(
                                f"entry point {ep_name!r} in group {norm_group!r} does not "
                                f"match name_pattern {name_pattern!r}"
                            ),
                            rule_id=id,
                            rationale=rationale,
                            fix_hint=fix_hint,
                        )
                    )

                if prefix_from_parent_dir:
                    if not parent_dir:
                        diags.append(
                            Diagnostic(
                                code=code,
                                path=entry.rel_path,
                                message=(
                                    f"entry point {ep_name!r} in group {norm_group!r} cannot "
                                    "satisfy prefix_from_parent_dir at repository root"
                                ),
                                rule_id=id,
                                rationale=rationale,
                                fix_hint=fix_hint,
                            )
                        )
                    else:
                        expected_prefix = f"{parent_dir}_"
                        if not ep_name.startswith(expected_prefix):
                            diags.append(
                                Diagnostic(
                                    code=code,
                                    path=entry.rel_path,
                                    message=(
                                        f"entry point {ep_name!r} in group {norm_group!r} must "
                                        f"start with parent directory prefix {expected_prefix!r}"
                                    ),
                                    rule_id=id,
                                    rationale=rationale,
                                    fix_hint=fix_hint,
                                )
                            )

                if not isinstance(ep_target, str):
                    diags.append(
                        Diagnostic(
                            code=code,
                            path=entry.rel_path,
                            message=(
                                f"entry point {ep_name!r} in group {norm_group!r} target must be "
                                f"a string, got {type(ep_target).__name__}"
                            ),
                            rule_id=id,
                            rationale=rationale,
                            fix_hint=fix_hint,
                        )
                    )
                elif compiled_target is not None and not compiled_target.search(ep_target):
                    diags.append(
                        Diagnostic(
                            code=code,
                            path=entry.rel_path,
                            message=(
                                f"entry point {ep_name!r} in group {norm_group!r} has invalid "
                                f"target {ep_target!r} (expected pattern {target_pattern!r})"
                            ),
                            rule_id=id,
                            rationale=rationale,
                            fix_hint=fix_hint,
                        )
                    )

                if require_unique:
                    first_path = seen_names.get(ep_name)
                    if first_path is not None:
                        diags.append(
                            Diagnostic(
                                code=code,
                                path=entry.rel_path,
                                message=(
                                    f"duplicate entry point {ep_name!r} in group {norm_group!r} "
                                    f"(already registered in {first_path!r})"
                                ),
                                rule_id=id,
                                rationale=rationale,
                                fix_hint=fix_hint,
                            )
                        )
                    else:
                        seen_names[ep_name] = entry.rel_path

        return diags

    return Rule(
        id=id,
        code=code,
        description=description
        or f"Validate Python entry points registered under group {norm_group!r}.",
        requires=("structured.toml",),
        fn=check,
        scope="repo",
        rationale=rationale,
        fix_hint=fix_hint,
    )


RULE_FACTORIES: dict[str, Callable[..., Rule]] = {
    "config.dep_policy": make_dep_policy_rule,
    "config.entry_points": make_entry_points_rule,
}
