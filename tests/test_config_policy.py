"""Unit tests for optional YAML extractor and config policy rules."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from plumb.core.engine import FactStore, PlumbConfigError, run_rules
from plumb.core.scanner import scan_repo
from plumb.extractors import structured
from plumb.extractors.structured import (
    TOML_EXTRACTOR,
    YAML_EXTRACTOR,
    YamlFact,
    YamlParseError,
    parse_yaml_stdlib,
)
from plumb.rules.config_policy import (
    RULE_FACTORIES,
    make_dep_policy_rule,
    make_entry_points_rule,
    normalize_dep_name,
)
from plumb.testing import assert_diagnostics, make_repo


def _yaml_store(root: Path) -> FactStore:
    inv = scan_repo(root)
    return FactStore(inv, {YAML_EXTRACTOR.id: YAML_EXTRACTOR}, {})


def test_parse_yaml_stdlib_full_subset() -> None:
    doc = """\
---
# Top-level comment
service:
  name: "worker-1" # trailing comment
  url: https://packages.example.com/simple
  enabled: true
  disabled: False
  retries: 3
  offset: -7
  mask: 0x10
  mode: 0o75
  ratio: 1.5
  sci: 2.5e-2
  inf_val: .inf
  empty_null: null
  tilde_null: ~
  blank_null:
  escaped: "line1\\nline2\\t\\"ok\\"\\u0021"
  single_q: 'can''t # not a comment'
  inline_list: [1, "two, 2", true, null, [3, 4]]
  inline_map: {a: 1, b: [x, y], empty: {}}
  empty_list: []
items:
- id: 1
  label: first
- id: 2
  tags:
    - alpha
    - beta
bare_items:
  -
    nested_key: ok
  -
...
"""
    parsed = parse_yaml_stdlib(doc)
    assert parsed["service"]["name"] == "worker-1"
    assert parsed["service"]["url"] == "https://packages.example.com/simple"
    assert parsed["service"]["enabled"] is True
    assert parsed["service"]["disabled"] is False
    assert parsed["service"]["retries"] == 3
    assert parsed["service"]["offset"] == -7
    assert parsed["service"]["mask"] == 16
    assert parsed["service"]["mode"] == 61
    assert parsed["service"]["ratio"] == 1.5
    assert parsed["service"]["sci"] == pytest.approx(0.025)
    assert math.isinf(parsed["service"]["inf_val"])
    assert parsed["service"]["empty_null"] is None
    assert parsed["service"]["tilde_null"] is None
    assert parsed["service"]["blank_null"] is None
    assert parsed["service"]["escaped"] == 'line1\nline2\t"ok"!'
    assert parsed["service"]["single_q"] == "can't # not a comment"
    assert parsed["service"]["inline_list"] == [1, "two, 2", True, None, [3, 4]]
    assert parsed["service"]["inline_map"] == {"a": 1, "b": ["x", "y"], "empty": {}}
    assert parsed["service"]["empty_list"] == []
    assert parsed["items"] == [
        {"id": 1, "label": "first"},
        {"id": 2, "tags": ["alpha", "beta"]},
    ]
    assert parsed["bare_items"] == [{"nested_key": "ok"}, None]


def test_parse_yaml_stdlib_empty_and_root_scalars() -> None:
    assert parse_yaml_stdlib("") is None
    assert parse_yaml_stdlib("# only comments\n\n") is None
    assert parse_yaml_stdlib("[1, 2, 3]\n") == [1, 2, 3]
    assert parse_yaml_stdlib("{k: v}\n") == {"k": "v"}


@pytest.mark.parametrize(
    ("bad_yaml", "expected_substr"),
    [
        ("root:\n\tchild: 1\n", "tab"),
        ('name: "unterminated\n', "unterminated"),
        ("items: [1, 2\n", "unterminated"),
        ("obj: {a: 1\n", "unterminated"),
        ("a: 1\n  bad_indent: 2\n", "unexpected indentation"),
        ("anchor: &a\n", "unsupported"),
        ("alias: *a\n", "unsupported"),
        ("text: |\n  hello\n", "block scalar"),
        ("<<: *base\n", "merge key"),
        ("a: 1\n---\nb: 2\n", "multi-document"),
    ],
)
def test_parse_yaml_stdlib_errors(bad_yaml: str, expected_substr: str) -> None:
    with pytest.raises(YamlParseError, match=expected_substr):
        parse_yaml_stdlib(bad_yaml)


def test_yaml_extractor_forced_stdlib_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(structured, "_import_pyyaml", lambda: None)
    root = make_repo(
        tmp_path,
        {
            "config.yaml": "name: acme\nports: [8080, 9090]\n",
            "bad.yml": "root:\n\tchild: 1\n",
            "bad_utf8.yaml": b"\xff\xfeinvalid",
        },
    )
    store = _yaml_store(root)

    good: YamlFact = store.fact("structured.yaml", "config.yaml")
    assert good.parser_backend == "stdlib"
    assert good.error is None
    assert good.data == {"name": "acme", "ports": [8080, 9090]}

    bad: YamlFact = store.fact("structured.yaml", "bad.yml")
    assert bad.parser_backend == "stdlib"
    assert bad.data is None
    assert bad.error is not None
    assert "tab" in bad.error.lower()

    bad_utf8: YamlFact = store.fact("structured.yaml", "bad_utf8.yaml")
    assert bad_utf8.parser_backend == "stdlib"
    assert bad_utf8.data is None
    assert bad_utf8.error is not None


def test_yaml_extractor_default_backend_smoke(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "ok.yml": "env: sim\ncount: 2\n",
            "broken.yaml": "key: [1, 2\n",
        },
    )
    store = _yaml_store(root)

    ok: YamlFact = store.fact("structured.yaml", "ok.yml")
    assert ok.parser_backend in ("pyyaml", "stdlib")
    assert ok.error is None
    assert ok.data == {"env": "sim", "count": 2}

    broken: YamlFact = store.fact("structured.yaml", "broken.yaml")
    assert broken.parser_backend in ("pyyaml", "stdlib")
    assert broken.data is None
    assert broken.error is not None


def test_normalize_dep_name_pep508_and_pep503() -> None:
    assert normalize_dep_name("numpy>=1.24,<2") == "numpy"
    assert normalize_dep_name("Acme_API[grpc,dev]>=0.1; python_version >= '3.12'") == ("acme-api")
    assert normalize_dep_name("  my.pkg__name @ git+https://example.com/repo.git ") == (
        "my-pkg-name"
    )
    assert normalize_dep_name("PyYAML==6.0.1") == "pyyaml"
    assert normalize_dep_name("torch!=2.0") == "torch"
    assert normalize_dep_name("ruff~=0.14") == "ruff"
    assert normalize_dep_name("") == ""


def test_dep_policy_pyproject_forbidden_and_workspace_members(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "pyproject.toml": (
                "[project]\n"
                'name = "root-ws"\n'
                'dependencies = ["numpy>=1.26", "Acme_Runtime[sim]>=0.1"]\n'
                "\n"
                "[project.optional-dependencies]\n"
                'gpu = ["torch>=2.3; sys_platform == \'linux\'", "pillow>=10"]\n'
                "\n"
                "[dependency-groups]\n"
                'dev = [{include-group = "lint"}, "rclpy>=3.0", "pytest>=8"]\n'
                "\n"
                "[tool.uv.workspace]\n"
                'members = ["packages/core", "services/vlm_oip_service", "packages/cli"]\n'
            ),
            "packages/core/pyproject.toml": (
                '[project]\nname = "core"\ndependencies = ["pydantic>=2"]\n'
            ),
        },
    )

    rule = make_dep_policy_rule(
        "policy.deps",
        "DEP001",
        forbidden_deps=("acme-runtime", "torch", "rclpy"),
        forbid_workspace_member_patterns=(r"^services/",),
    )
    result = run_rules(root, [rule], extractors=[TOML_EXTRACTOR])
    assert_diagnostics(
        result,
        [
            ("DEP001", "pyproject.toml", "forbidden dependency 'acme-runtime'"),
            ("DEP001", "pyproject.toml", "forbidden dependency 'torch'"),
            ("DEP001", "pyproject.toml", "forbidden dependency 'rclpy'"),
            (
                "DEP001",
                "pyproject.toml",
                "forbidden uv workspace member 'services/vlm_oip_service'",
            ),
        ],
    )


def test_dep_policy_pyproject_allowlist_mode(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "clean/pyproject.toml": (
                '[project]\nname = "clean"\ndependencies = ["acme_api>=0.1", "protobuf>=5"]\n'
            ),
            "dirty/pyproject.toml": (
                '[project]\nname = "dirty"\ndependencies = ["acme-api>=0.1", "requests>=2"]\n'
            ),
        },
    )
    rule = make_dep_policy_rule(
        "policy.allowlist",
        "DEP002",
        allowed_deps=("acme.api", "protobuf"),
    )
    result = run_rules(root, [rule], extractors=[TOML_EXTRACTOR])
    assert_diagnostics(
        result,
        [("DEP002", "dirty/pyproject.toml", "dependency 'requests' in [project].dependencies")],
    )


def test_dep_policy_pixi_features_targets_and_ignored_environments(tmp_path: Path) -> None:
    pixi_toml = """\
[dependencies]
python = "3.12.*"

[pypi-dependencies]
acme_api = ">=0.1"

[target.linux-64.dependencies]
cuda-toolkit = "*"

[feature.sim.dependencies]
mujoco = ">=3.0"

[feature.sim.target.linux-64.pypi-dependencies]
torch = ">=2.3"

[feature.legacy-ros.dependencies]
rclpy = "*"

[feature.legacy-ros.pypi-dependencies]
ros_bridge = "*"

[environments]
default = ["sim"]
ros = { features = ["legacy-ros"], no-default-feature = true }
"""
    root = make_repo(tmp_path, {"pixi.toml": pixi_toml})

    # Ignoring "ros" skips legacy-ros feature, while default + sim (and their targets) are checked.
    rule_ignore_ros = make_dep_policy_rule(
        "policy.pixi_ignore_ros",
        "DEP003",
        forbidden_deps=("rclpy", "ros-bridge", "torch", "cuda-toolkit"),
        ignore_pixi_environments=("ros",),
    )
    res_ignore_ros = run_rules(root, [rule_ignore_ros], extractors=[TOML_EXTRACTOR])
    assert_diagnostics(
        res_ignore_ros,
        [
            ("DEP003", "pixi.toml", "forbidden dependency 'cuda-toolkit'"),
            ("DEP003", "pixi.toml", "forbidden dependency 'torch'"),
        ],
    )

    # Ignoring "default" leaves only "ros" (no-default-feature = true), so default/sim deps are skipped.
    rule_ignore_default = make_dep_policy_rule(
        "policy.pixi_ignore_default",
        "DEP004",
        forbidden_deps=("rclpy", "ros-bridge", "torch", "cuda-toolkit"),
        ignore_pixi_environments=("default",),
    )
    res_ignore_default = run_rules(root, [rule_ignore_default], extractors=[TOML_EXTRACTOR])
    assert_diagnostics(
        res_ignore_default,
        [
            ("DEP004", "pixi.toml", "forbidden dependency 'rclpy'"),
            ("DEP004", "pixi.toml", "forbidden dependency 'ros-bridge'"),
        ],
    )


def test_dep_policy_clean_repo_passes(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "pyproject.toml": (
                '[project]\nname = "ok"\ndependencies = ["pydantic>=2"]\n'
                '[tool.uv.workspace]\nmembers = ["packages/a"]\n'
            ),
            "pixi.toml": '[dependencies]\npython = "3.12.*"\n',
        },
    )
    rule = make_dep_policy_rule(
        "policy.clean",
        "DEP001",
        forbidden_deps=("torch", "rclpy"),
        forbid_workspace_member_patterns=(r"^services/",),
    )
    result = run_rules(root, [rule], extractors=[TOML_EXTRACTOR])
    assert result.ok
    assert result.diagnostics == ()


def test_entry_points_forbid_prefix_target_and_uniqueness(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "pyproject.toml": (
                '[project]\nname = "root"\n'
                '[project.entry-points."acme.scene_hooks"]\n'
                'root_hook = "root.hooks:setup"\n'
            ),
            "eval/pyproject.toml": (
                '[tool.poetry.plugins."acme.scene_hooks"]\neval_hook = "eval.hooks:setup"\n'
            ),
            "tasks/pick_place/pyproject.toml": (
                '[project]\nname = "pick-place"\n'
                '[project.entry-points."acme.scene_hooks"]\n'
                'pick_place_reset = "pick_place.hooks:on_reset"\n'
                'bad_prefix = "pick_place.hooks:bad_prefix"\n'
                'pick_place_bad_target = "pick_place.hooks.missing_colon"\n'
            ),
            "tasks/stack_blocks/pyproject.toml": (
                '[project]\nname = "stack-blocks"\n'
                '[project.entry-points."acme.scene_hooks"]\n'
                'stack_blocks_step = "stack_blocks.hooks:on_step"\n'
                'pick_place_reset = "stack_blocks.hooks:dup"\n'
            ),
        },
    )

    rule = make_entry_points_rule(
        "hooks.policy",
        "EP001",
        group="acme.scene_hooks",
        forbid_in_globs=("pyproject.toml", "eval/pyproject.toml"),
        name_pattern=r"^[a-z][a-z0-9_]*$",
        prefix_from_parent_dir=True,
        require_unique=True,
    )
    result = run_rules(root, [rule], extractors=[TOML_EXTRACTOR])
    assert_diagnostics(
        result,
        [
            ("EP001", "pyproject.toml", "is forbidden in 'pyproject.toml'"),
            ("EP001", "eval/pyproject.toml", "is forbidden in 'eval/pyproject.toml'"),
            (
                "EP001",
                "tasks/pick_place/pyproject.toml",
                "must start with parent directory prefix 'pick_place_'",
            ),
            (
                "EP001",
                "tasks/pick_place/pyproject.toml",
                "has invalid target 'pick_place.hooks.missing_colon'",
            ),
            (
                "EP001",
                "tasks/stack_blocks/pyproject.toml",
                "must start with parent directory prefix 'stack_blocks_'",
            ),
            (
                "EP001",
                "tasks/stack_blocks/pyproject.toml",
                "duplicate entry point 'pick_place_reset'",
            ),
        ],
    )


def test_entry_points_name_pattern_and_clean_repo(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "pyproject.toml": '[project]\nname = "root"\n',
            "tasks/open_drawer/pyproject.toml": (
                '[project]\nname = "open-drawer"\n'
                '[project.entry-points."acme.scene_hooks"]\n'
                'open_drawer_init = "open_drawer.hooks:init"\n'
            ),
            "tasks/close_drawer/pyproject.toml": (
                '[project]\nname = "close-drawer"\n'
                '[project.entry-points."acme.scene_hooks"]\n'
                'close_drawer_BadCase = "close_drawer.hooks:init"\n'
            ),
        },
    )

    rule = make_entry_points_rule(
        "hooks.naming",
        "EP002",
        group="acme.scene_hooks",
        forbid_in_globs=("pyproject.toml",),
        name_pattern=r"^[a-z][a-z0-9_]*$",
        prefix_from_parent_dir=True,
        require_unique=True,
    )
    result = run_rules(root, [rule], extractors=[TOML_EXTRACTOR])
    assert_diagnostics(
        result,
        [
            (
                "EP002",
                "tasks/close_drawer/pyproject.toml",
                "does not match name_pattern",
            ),
        ],
    )


def test_entry_points_clean_repo_passes(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "pyproject.toml": '[project]\nname = "root"\n',
            "tasks/task_a/pyproject.toml": (
                '[project]\nname = "task-a"\n'
                '[project.entry-points."acme.scene_hooks"]\n'
                'task_a_hook = "task_a.hooks:register"\n'
            ),
            "tasks/task_b/pyproject.toml": (
                '[project]\nname = "task-b"\n'
                '[project.entry-points."acme.scene_hooks"]\n'
                'task_b_hook = "task_b.hooks:register"\n'
            ),
        },
    )
    rule = make_entry_points_rule(
        "hooks.clean",
        "EP001",
        group="acme.scene_hooks",
        forbid_in_globs=("pyproject.toml", "eval/pyproject.toml"),
        prefix_from_parent_dir=True,
        require_unique=True,
    )
    result = run_rules(root, [rule], extractors=[TOML_EXTRACTOR])
    assert result.ok
    assert result.diagnostics == ()


def test_config_policy_invalid_regex_raises_config_error() -> None:
    with pytest.raises(PlumbConfigError, match="forbid_workspace_member_patterns"):
        make_dep_policy_rule("r.bad", "DEP999", forbid_workspace_member_patterns=("[unclosed",))
    with pytest.raises(PlumbConfigError, match="name_pattern"):
        make_entry_points_rule("r.bad_name", "EP999", group="g", name_pattern="[unclosed")
    with pytest.raises(PlumbConfigError, match="target_pattern"):
        make_entry_points_rule("r.bad_target", "EP998", group="g", target_pattern="[unclosed")


def test_config_policy_rule_factories_export() -> None:
    assert set(RULE_FACTORIES) == {"config.dep_policy", "config.entry_points"}
    r1 = RULE_FACTORIES["config.dep_policy"]("r1", "DEP001")
    r2 = RULE_FACTORIES["config.entry_points"]("r2", "EP001", group="my.hooks")
    assert r1.code == "DEP001"
    assert r1.requires == ("structured.toml",)
    assert r2.code == "EP001"
    assert r2.requires == ("structured.toml",)
