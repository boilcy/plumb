"""Unit tests for fs.stat extractor, fs_layout rules, and integrity rules."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from plumb.core.engine import FactStore, PlumbEngine, run_rules
from plumb.extractors.fs import FS_STAT_EXTRACTOR, LFS_POINTER_HEADER, FileStatFact
from plumb.rules import fs_layout, integrity
from plumb.rules.fs_layout import (
    make_asset_budget_rule,
    make_forbid_paths_rule,
    make_require_files_rule,
)
from plumb.rules.integrity import (
    make_manifest_integrity_rule,
    make_no_lfs_pointers_rule,
)
from plumb.core.scanner import scan_repo
from plumb.testing import assert_diagnostics, make_repo

SAMPLE_LFS_POINTER = (
    LFS_POINTER_HEADER
    + b"oid sha256:4d7a214614ab2935c943f9e0ff69d22eadbb8f32b1258daaa5e2ca24d17e2393\n"
    + b"size 12345\n"
)

SAMPLE_LFS_POINTER_CRLF = SAMPLE_LFS_POINTER.replace(b"\n", b"\r\n")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TestFsStatExtractor:
    def test_detects_lfs_pointers_and_skips_reading_large_binaries(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        large_payload = LFS_POINTER_HEADER + (b"\x00" * 2048)
        repo = make_repo(
            tmp_path,
            {
                "assets/pointer_lf.stl": SAMPLE_LFS_POINTER,
                "assets/pointer_crlf.obj": SAMPLE_LFS_POINTER_CRLF,
                "assets/small.txt": "hello world\n",
                "assets/empty.bin": b"",
                "assets/large.glb": large_payload,
            },
        )
        inv = scan_repo(repo)
        store = FactStore(inv, {FS_STAT_EXTRACTOR.id: FS_STAT_EXTRACTOR}, {})

        opened_paths: list[Path] = []
        orig_open = Path.open

        def tracking_open(self: Path, *args: object, **kwargs: object) -> object:
            opened_paths.append(self)
            return orig_open(self, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(Path, "open", tracking_open)

        lf_fact: FileStatFact = store.fact("fs.stat", "assets/pointer_lf.stl")
        crlf_fact: FileStatFact = store.fact("fs.stat", "assets/pointer_crlf.obj")
        small_fact: FileStatFact = store.fact("fs.stat", "assets/small.txt")
        empty_fact: FileStatFact = store.fact("fs.stat", "assets/empty.bin")
        large_fact: FileStatFact = store.fact("fs.stat", "assets/large.glb")

        assert lf_fact == FileStatFact(
            rel_path="assets/pointer_lf.stl",
            size=len(SAMPLE_LFS_POINTER),
            suffix=".stl",
            is_lfs_pointer=True,
        )
        assert crlf_fact.is_lfs_pointer is True
        assert small_fact.is_lfs_pointer is False
        assert empty_fact.is_lfs_pointer is False
        assert large_fact == FileStatFact(
            rel_path="assets/large.glb",
            size=len(large_payload),
            suffix=".glb",
            is_lfs_pointer=False,
        )
        # Large binary (>1024 bytes) and empty file must never be opened.
        assert (repo / "assets/large.glb") not in opened_paths
        assert (repo / "assets/empty.bin") not in opened_paths


class TestForbidPathsRule:
    def test_forbids_duplicate_pb2_outside_allow_under(self, tmp_path: Path) -> None:
        repo = make_repo(
            tmp_path,
            {
                "packages/acme_api/gen/api_pb2.py": "# generated\n",
                "packages/other/api_pb2.py": "# duplicate\n",
                "packages/other/ignored/tmp_pb2.py": "# excluded\n",
                "packages/other/model.URDF": "<robot/>\n",
                "packages/other/Thumbs.db": b"\x00",
                "packages/other/clean.py": "x = 1\n",
            },
        )
        rule = make_forbid_paths_rule(
            "fs.no_stray_generated",
            "FS001",
            forbidden_globs=("**/*_pb2.py",),
            forbidden_suffixes=(".urdf",),
            forbidden_names=("Thumbs.db",),
            allow_under=("packages/acme_api/gen",),
            exclude_globs=("**/ignored/**",),
        )
        result = run_rules(repo, [rule])
        assert not result.ok
        assert_diagnostics(
            result,
            [
                ("FS001", "packages/other/api_pb2.py", "forbidden glob"),
                ("FS001", "packages/other/model.URDF", "forbidden suffix"),
                ("FS001", "packages/other/Thumbs.db", "forbidden filename"),
            ],
        )

    def test_clean_repo_and_custom_message_with_under(self, tmp_path: Path) -> None:
        repo = make_repo(
            tmp_path,
            {
                "outside/bad_pb2.py": "# outside scope\n",
                "src/gen/ok_pb2.py": "# allowed\n",
                "src/app/stray_pb2.py": "# flagged\n",
            },
        )
        rule = make_forbid_paths_rule(
            "fs.no_pb2",
            "FS002",
            forbidden_suffixes=("_pb2.py",),
            allow_under=("src/gen",),
            under="src",
            message="protobuf stubs must live under src/gen",
        )
        result = run_rules(repo, [rule])
        assert_diagnostics(
            result,
            [("FS002", "src/app/stray_pb2.py", "protobuf stubs must live under src/gen")],
        )

        clean_repo = make_repo(tmp_path / "clean", {"src/gen/ok_pb2.py": "# ok\n"})
        clean_res = run_rules(clean_repo, [rule])
        assert clean_res.ok
        assert_diagnostics(clean_res, [])


class TestRequireFilesRule:
    def test_requires_files_and_ignores_prefixed_and_named_dirs(self, tmp_path: Path) -> None:
        repo = make_repo(
            tmp_path,
            {
                "tasks/pick_cube/OWNER.yaml": "owner: team\n",
                "tasks/pick_cube/scene.yaml": "scene: cube\n",
                "tasks/place_mug/OWNER.yaml": "owner: team\n",
                "tasks/_template/README.md": "template\n",
                "tasks/.hidden/README.md": "hidden\n",
                "tasks/shared/utils.py": "pass\n",
            },
        )
        # Also test an empty child directory under tasks/.
        (repo / "tasks/empty_task").mkdir(parents=True)

        rule = make_require_files_rule(
            "fs.task_layout",
            "FS010",
            parent_dir="tasks",
            required_files=("OWNER.yaml", "scene.yaml"),
            ignore_dirs=("shared",),
        )
        result = run_rules(repo, [rule])
        assert not result.ok
        assert_diagnostics(
            result,
            [
                ("FS010", "tasks/empty_task/OWNER.yaml", "missing required file 'OWNER.yaml'"),
                ("FS010", "tasks/empty_task/scene.yaml", "missing required file 'scene.yaml'"),
                ("FS010", "tasks/place_mug/scene.yaml", "missing required file 'scene.yaml'"),
            ],
        )

    def test_respects_sparse_checkout(self, tmp_path: Path) -> None:
        repo = make_repo(
            tmp_path,
            {
                "tasks/task_a/OWNER.yaml": "owner: a\n",
                "tasks/task_a/scene.yaml": "scene: a\n",
                "tasks/task_b/partial.txt": "not checked out in sparse cone\n",
                "tasks/task_c/OWNER.yaml": "owner: c\n",
            },
        )
        rule = make_require_files_rule(
            "fs.task_layout",
            "FS010",
            parent_dir="tasks",
            required_files=("OWNER.yaml", "scene.yaml"),
        )
        engine = PlumbEngine()
        engine.register_rule(rule)

        # Only task_a is in sparse_roots -> task_b and task_c are skipped cleanly.
        sparse_inv_a = scan_repo(repo, sparse_roots=("tasks/task_a",))
        res_a = engine.run(repo, inventory=sparse_inv_a)
        assert res_a.ok
        assert_diagnostics(res_a, [])

        # task_a and task_c checked out -> task_c missing scene.yaml is flagged, task_b skipped.
        sparse_inv_ac = scan_repo(repo, sparse_roots=("tasks/task_a", "tasks/task_c"))
        res_ac = engine.run(repo, inventory=sparse_inv_ac)
        assert not res_ac.ok
        assert_diagnostics(
            res_ac,
            [("FS010", "tasks/task_c/scene.yaml", "missing required file 'scene.yaml'")],
        )


class TestAssetBudgetRule:
    def test_per_file_per_dir_and_exemptions(self, tmp_path: Path) -> None:
        repo = make_repo(
            tmp_path,
            {
                "tasks/README.md": b"x" * 500,  # direct file under tasks/, not in a child dir
                "tasks/small_task/a.bin": b"a" * 100,
                "tasks/small_task/b.bin": b"b" * 100,
                "tasks/big_file_task/ok.bin": b"a" * 50,
                "tasks/big_file_task/too_big.bin": b"a" * 150,
                "tasks/exempt_file_task/approved.bin": b"a" * 150,
                "tasks/over_dir_task/sub/p1.bin": b"a" * 90,
                "tasks/over_dir_task/sub/p2.bin": b"a" * 90,
                "tasks/over_dir_task/sub/p3.bin": b"a" * 90,
                "tasks/excluded_task/huge.tmp": b"a" * 500,
            },
        )
        rule = make_asset_budget_rule(
            "fs.task_budget",
            "FS020",
            under="tasks",
            group_parent_dir="tasks",
            max_file_bytes=100,
            max_dir_bytes=250,
            exclude_globs=("**/*.tmp", "tasks/README.md"),
            exempt_paths=("tasks/exempt_file_task/approved.bin",),
        )
        result = run_rules(repo, [rule])
        assert not result.ok
        assert_diagnostics(
            result,
            [
                ("FS020", "tasks/big_file_task/too_big.bin", "150 bytes exceeds budget of 100"),
                ("FS020", "tasks/over_dir_task", "270 bytes exceeds budget of 250"),
            ],
        )

    def test_clean_within_exact_budget_boundaries(self, tmp_path: Path) -> None:
        repo = make_repo(
            tmp_path,
            {
                "tasks/t1/a.bin": b"a" * 100,
                "tasks/t1/b.bin": b"b" * 100,
            },
        )
        rule = make_asset_budget_rule(
            "fs.task_budget",
            "FS020",
            under="tasks",
            group_parent_dir="tasks",
            max_file_bytes=100,
            max_dir_bytes=200,
        )
        result = run_rules(repo, [rule])
        assert result.ok
        assert_diagnostics(result, [])


class TestManifestIntegrityRule:
    def test_clean_manifest_passes_and_ignores_bytecode(self, tmp_path: Path) -> None:
        mod_a = b"def a(): return 1\n"
        mod_b = b"def b(): return 2\n"
        manifest = {
            "upstream": "example/pkg",
            "sha256": {
                "a.py": _sha256(mod_a),
                "sub/b.py": _sha256(mod_b),
            },
        }
        repo = make_repo(
            tmp_path,
            {
                "vendor/pkg/SOURCE.json": json.dumps(manifest),
                "vendor/pkg/a.py": mod_a,
                "vendor/pkg/a.pyc": b"bytecode",
                "vendor/pkg/sub/b.py": mod_b,
                "vendor/pkg/sub/b.pyo": b"bytecode",
            },
        )
        rule = make_manifest_integrity_rule("integrity.vendor", "INT001")
        result = run_rules(repo, [rule])
        assert result.ok
        assert_diagnostics(result, [])

    def test_detects_missing_modified_and_untracked_files(self, tmp_path: Path) -> None:
        good_bytes = b"clean\n"
        orig_bytes = b"original\n"
        manifest = {
            "sha256": {
                "good.py": _sha256(good_bytes),
                "modified.py": _sha256(orig_bytes),
                "missing.py": _sha256(b"gone\n"),
            }
        }
        repo = make_repo(
            tmp_path,
            {
                "vendor/lib/SOURCE.json": json.dumps(manifest),
                "vendor/lib/good.py": good_bytes,
                "vendor/lib/modified.py": b"tampered\n",
                "vendor/lib/extra.py": b"untracked\n",
            },
        )
        rule = make_manifest_integrity_rule("integrity.vendor", "INT001")
        result = run_rules(repo, [rule])
        assert not result.ok
        assert_diagnostics(
            result,
            [
                ("INT001", "vendor/lib/extra.py", "untracked file"),
                ("INT001", "vendor/lib/missing.py", "missing file"),
                ("INT001", "vendor/lib/modified.py", "sha256 mismatch"),
            ],
        )

    def test_detects_malformed_manifest_json(self, tmp_path: Path) -> None:
        repo = make_repo(
            tmp_path,
            {
                "vendor/broken/SOURCE.json": "{not valid json",
            },
        )
        rule = make_manifest_integrity_rule("integrity.vendor", "INT001")
        result = run_rules(repo, [rule])
        assert not result.ok
        assert_diagnostics(
            result,
            [("INT001", "vendor/broken/SOURCE.json", "failed to parse manifest JSON")],
        )


class TestNoLfsPointersRule:
    def test_flags_lfs_pointers_and_passes_hydrated_files(self, tmp_path: Path) -> None:
        repo = make_repo(
            tmp_path,
            {
                "assets/mesh.stl": SAMPLE_LFS_POINTER,
                "assets/hydrated.stl": b"solid cube\n" + b"0" * 2048,
                "docs/note.md": SAMPLE_LFS_POINTER,  # excluded by include_globs
            },
        )
        rule = make_no_lfs_pointers_rule(
            "integrity.lfs",
            "INT002",
            include_globs=("**/*.stl", "**/*.obj"),
            under="assets",
        )
        assert rule.requires == ("fs.stat",)

        result = run_rules(repo, [rule], extractors=[FS_STAT_EXTRACTOR])
        assert not result.ok
        assert_diagnostics(
            result,
            [("INT002", "assets/mesh.stl", "unhydrated Git LFS pointer")],
        )

        clean_repo = make_repo(
            tmp_path / "clean",
            {"assets/hydrated.stl": b"solid cube\n" + b"0" * 2048},
        )
        clean_res = run_rules(clean_repo, [rule], extractors=[FS_STAT_EXTRACTOR])
        assert clean_res.ok
        assert_diagnostics(clean_res, [])


def test_rule_factories_exports() -> None:
    assert set(fs_layout.RULE_FACTORIES) == {
        "fs.forbid_paths",
        "fs.require_files",
        "fs.asset_budget",
    }
    assert set(integrity.RULE_FACTORIES) == {
        "integrity.manifest_sha256",
        "integrity.no_lfs_pointers",
    }
