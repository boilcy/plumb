"""Unit tests for Markdown, Justfile, TOML/JSON extractors and built-in docs rules."""

from __future__ import annotations

from pathlib import Path

import pytest

from plumb.core.engine import FactStore, PlumbConfigError, PlumbEngine, run_rules
from plumb.extractors.justfile import JUSTFILE_EXTRACTOR, JustfileFact
from plumb.extractors.markdown import (
    MARKDOWN_EXTRACTOR,
    MarkdownFact,
    MarkdownJustCommand,
    MarkdownLink,
    iter_markdown_lines,
)
from plumb.extractors.structured import JSON_EXTRACTOR, TOML_EXTRACTOR, JsonFact, TomlFact
from plumb.rules.docs import (
    RULE_FACTORIES,
    make_docs_broken_links_rule,
    make_docs_forbidden_patterns_rule,
    make_docs_unknown_just_recipes_rule,
)
from plumb.core.scanner import scan_repo
from plumb.testing import assert_diagnostics, make_repo


def _store_for(root: Path) -> FactStore:
    inv = scan_repo(root)
    extractors = {
        MARKDOWN_EXTRACTOR.id: MARKDOWN_EXTRACTOR,
        JUSTFILE_EXTRACTOR.id: JUSTFILE_EXTRACTOR,
        TOML_EXTRACTOR.id: TOML_EXTRACTOR,
        JSON_EXTRACTOR.id: JSON_EXTRACTOR,
    }
    return FactStore(inv, extractors, {})


def test_markdown_extractor_links_fences_and_just_commands(tmp_path: Path) -> None:
    md_text = (
        "# Title\n"
        'See [guide](docs/guide.md "Guide") and ![arch](img/arch.png).\n'
        "Also ![](img/icon.svg) and `just build` and `just --list`.\n"
        "```bash\n"
        "[ignored](not-a-link.md)\n"
        "just test\n"
        "  cd app && just quality-check arg; just deploy || just fallback\n"
        "echo ok | just piped\n"
        "just --list\n"
        "just -l\n"
        "# just commented\n"
        "echo just kidding\n"
        "```\n"
        "````markdown\n"
        "```bash\n"
        "just inside-outer-fence\n"
        "```\n"
        "[still-in-fence](ignored.md)\n"
        "````\n"
        "After fence: [real](ok.md) and `just verify`.\n"
    )
    root = make_repo(tmp_path, {"README.md": md_text})
    store = _store_for(root)
    fact: MarkdownFact = store.fact("markdown.doc", "README.md")

    assert fact.rel_path == "README.md"
    assert len(fact.lines) == len(md_text.splitlines())
    assert fact.links == (
        MarkdownLink(line=2, raw_target="docs/guide.md", is_image=False),
        MarkdownLink(line=2, raw_target="img/arch.png", is_image=True),
        MarkdownLink(line=3, raw_target="img/icon.svg", is_image=True),
        MarkdownLink(line=20, raw_target="ok.md", is_image=False),
    )
    assert fact.just_commands == (
        MarkdownJustCommand(line=3, recipe="build", in_fence=False),
        MarkdownJustCommand(line=6, recipe="test", in_fence=True),
        MarkdownJustCommand(line=7, recipe="quality-check", in_fence=True),
        MarkdownJustCommand(line=7, recipe="deploy", in_fence=True),
        MarkdownJustCommand(line=7, recipe="fallback", in_fence=True),
        MarkdownJustCommand(line=8, recipe="piped", in_fence=True),
        MarkdownJustCommand(line=16, recipe="inside-outer-fence", in_fence=True),
        MarkdownJustCommand(line=20, recipe="verify", in_fence=False),
    )


def test_justfile_extractor_parses_recipes_and_ignores_non_recipes(tmp_path: Path) -> None:
    justfile_text = (
        'set shell := ["bash", "-cu"]\n'
        'export FOO := "bar"\n'
        "alias b := build\n"
        "alias check-all := quality-check\n"
        "# commented-recipe:\n"
        "[private]\n"
        "[group('ci')]\n"
        "build:\n"
        "    echo not-a-recipe:\n"
        "\techo also-indented:\n"
        "\n"
        "@quiet-run:\n"
        "    echo shh\n"
        "quality-check *args: build\n"
        "    ruff check .\n"
        'deploy env="prod":\n'
        "    echo deploying\n"
        "test_unit:\n"
        "    pytest\n"
    )
    root = make_repo(tmp_path, {"justfile": justfile_text})
    store = _store_for(root)
    fact: JustfileFact = store.fact("justfile.recipes", "justfile")

    assert fact.rel_path == "justfile"
    assert fact.recipes == frozenset(
        {"b", "check-all", "build", "quiet-run", "quality-check", "deploy", "test_unit"}
    )


def test_structured_toml_and_json_extractors_valid_and_error_cases(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "good.toml": '[project]\nname = "plumb"\nversion = "0.1.0"\n',
            "bad.toml": "[project\nname = unclosed\n",
            "bad_utf8.toml": b"\xff\xfeinvalid",
            "good.json": '{"name": "plumb", "items": [1, 2, 3]}',
            "null.json": "null",
            "bad.json": '{"broken": }',
            "bad_utf8.json": b"\x80\x81",
        },
    )
    store = _store_for(root)

    good_toml: TomlFact = store.fact("structured.toml", "good.toml")
    assert good_toml.error is None
    assert good_toml.data == {"project": {"name": "plumb", "version": "0.1.0"}}

    bad_toml: TomlFact = store.fact("structured.toml", "bad.toml")
    assert bad_toml.data is None
    assert bad_toml.error is not None

    bad_utf8_toml: TomlFact = store.fact("structured.toml", "bad_utf8.toml")
    assert bad_utf8_toml.data is None
    assert bad_utf8_toml.error is not None

    good_json: JsonFact = store.fact("structured.json", "good.json")
    assert good_json.error is None
    assert good_json.data == {"name": "plumb", "items": [1, 2, 3]}

    null_json: JsonFact = store.fact("structured.json", "null.json")
    assert null_json.error is None
    assert null_json.data is None

    bad_json: JsonFact = store.fact("structured.json", "bad.json")
    assert bad_json.data is None
    assert bad_json.error is not None

    bad_utf8_json: JsonFact = store.fact("structured.json", "bad_utf8.json")
    assert bad_utf8_json.data is None
    assert bad_utf8_json.error is not None


def test_docs_broken_links_rule_positive_and_negative(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "README.md": (
                "# Root\n"
                "Valid: [guide](docs/guide.md#intro) [dir](docs/) ![ok](docs/pic.png)\n"
                "Skipped: [anchor](#top) [web](https://example.com) "
                "[http](http://example.com) [mail](mailto:a@b.c) [file](file:///tmp/x)\n"
                "Broken link: [missing](docs/nope.md#sec)\n"
                "Broken image: ![diagram](docs/missing.png)\n"
                "```md\n"
                "[in-fence](does-not-exist.md)\n"
                "```\n"
            ),
            "docs/guide.md": "Back to [root](../README.md#root) and [bad](gone.txt).\n",
            "docs/pic.png": b"PNG",
            "docs/adr/0001-old.md": "Historical [broken](old/removed.md).\n",
        },
    )

    rule = make_docs_broken_links_rule(
        "docs.links",
        exclude_globs=("docs/adr/**",),
        rationale="Keep local docs links valid.",
        fix_hint="Update or remove the broken link.",
    )
    result = run_rules(root, [rule], extractors=[MARKDOWN_EXTRACTOR])

    assert_diagnostics(
        result,
        [
            ("DOC001", "README.md:4", "docs/nope.md#sec"),
            ("DOC001", "README.md:5", "docs/missing.png"),
            ("DOC001", "docs/guide.md:1", "gone.txt"),
        ],
    )
    assert all(d.rationale == "Keep local docs links valid." for d in result.diagnostics)


def test_docs_broken_links_rule_clean_repo_passes(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "README.md": "See [notes](notes.md#part-1) and ![logo](logo.png).\n",
            "notes.md": "# Notes\n",
            "logo.png": b"IMG",
        },
    )
    rule = make_docs_broken_links_rule("docs.links")
    result = run_rules(root, [rule], extractors=[MARKDOWN_EXTRACTOR])
    assert result.ok
    assert result.diagnostics == ()


def test_docs_unknown_just_recipes_rule_inline_and_fenced(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "justfile": ("build:\n    echo build\nquality-check:\n    echo ok\n"),
            "README.md": (
                "# Demo\n"
                "Run `just build`, `just --list`, or `just nope`.\n"
                "```bash\n"
                "just quality-check\n"
                "echo start && just ghost-chained\n"
                "just ghost-task arg\n"
                "just -l\n"
                "```\n"
            ),
            "docs/adr/0002-legacy.md": "Historical `just deleted-recipe`.\n",
        },
    )

    rule = make_docs_unknown_just_recipes_rule(
        "docs.just",
        exclude_globs=("docs/adr/**",),
    )
    result = run_rules(
        root,
        [rule],
        extractors=[MARKDOWN_EXTRACTOR, JUSTFILE_EXTRACTOR],
    )
    assert_diagnostics(
        result,
        [
            ("DOC002", "README.md:2", "just nope"),
            ("DOC002", "README.md:5", "just ghost-chained"),
            ("DOC002", "README.md:6", "just ghost-task"),
        ],
    )


def test_docs_unknown_just_recipes_rule_skips_when_no_justfile(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {"README.md": "Run `just anything`.\n```bash\njust other\n```\n"},
    )
    rule = make_docs_unknown_just_recipes_rule("docs.just")
    result = run_rules(
        root,
        [rule],
        extractors=[MARKDOWN_EXTRACTOR, JUSTFILE_EXTRACTOR],
    )
    assert result.ok
    assert result.diagnostics == ()


def test_docs_forbidden_patterns_allow_captures_and_adr_exclusion(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "README.md": (
                "# Commands\n"
                "Run `pixi run test` and `pixi run lint`.\n"
                "Mixed line: `pixi run test` then `pixi run legacy-build`.\n"
                "```bash\n"
                "pixi run obsolete\n"
                "```\n"
            ),
            "docs/adr/0003-pixi.md": "Old ADR mentioning `pixi run obsolete`.\n",
        },
    )

    rule = make_docs_forbidden_patterns_rule(
        "docs.pixi_tasks",
        pattern=r"\bpixi\s+run\s+([a-zA-Z0-9_-]+)",
        capture_group=1,
        allow_captures=("test", "lint"),
        message="unknown pixi run task",
        exclude_globs=("docs/adr/**",),
    )
    result = run_rules(root, [rule], extractors=[MARKDOWN_EXTRACTOR])
    assert_diagnostics(
        result,
        [
            ("DOC003", "README.md:3", "unknown pixi run task: 'legacy-build'"),
            ("DOC003", "README.md:5", "unknown pixi run task: 'obsolete'"),
        ],
    )


def test_docs_forbidden_patterns_skip_fences(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "docs/guide.md": ("Avoid legacy_api in prose.\n```python\nimport legacy_api\n```\n"),
        },
    )

    with_fences = make_docs_forbidden_patterns_rule(
        "docs.no_legacy_all",
        pattern=r"\blegacy_api\b",
        skip_fences=False,
    )
    res_all = run_rules(root, [with_fences], extractors=[MARKDOWN_EXTRACTOR])
    assert_diagnostics(
        res_all,
        [
            ("DOC003", "docs/guide.md:1", "legacy_api"),
            ("DOC003", "docs/guide.md:3", "legacy_api"),
        ],
    )

    prose_only = make_docs_forbidden_patterns_rule(
        "docs.no_legacy_prose",
        pattern=r"\blegacy_api\b",
        skip_fences=True,
    )
    res_prose = run_rules(root, [prose_only], extractors=[MARKDOWN_EXTRACTOR])
    assert_diagnostics(
        res_prose,
        [
            ("DOC003", "docs/guide.md:1", "legacy_api"),
        ],
    )


def test_markdown_ignores_links_inside_inline_code_spans(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "README.md": (
                "Syntax example: `[label](missing.md)` and `![img](nope.png)`.\n"
                "Real broken link: [bad](still_missing.md)\n"
            ),
        },
    )
    rule = make_docs_broken_links_rule("docs.links")
    result = run_rules(root, [rule], extractors=[MARKDOWN_EXTRACTOR])
    assert_diagnostics(result, [("DOC001", "README.md:2", "still_missing.md")])


def test_markdown_tilde_fences_and_mixed_nesting(tmp_path: Path) -> None:
    lines = [
        "Prose [real](ok.md)",
        "~~~bash",
        "[ignored-in-tilde](missing.md)",
        "just inside-tilde",
        "```",
        "[still-in-tilde](also-missing.md)",
        "~~~",
        "After tilde [real2](ok2.md)",
        "~~~~markdown",
        "~~~",
        "[still-in-four-tildes](nope.md)",
        "~~~~",
    ]
    parsed = list(iter_markdown_lines(lines))
    assert parsed[0][2:] == (False, False)
    assert parsed[1][2:] == (True, True)
    assert parsed[4][2:] == (True, False)  # ``` does not close ~~~
    assert parsed[6][2:] == (True, True)
    assert parsed[7][2:] == (False, False)
    assert parsed[9][2:] == (True, False)  # ~~~ does not close ~~~~
    assert parsed[11][2:] == (True, True)

    root = make_repo(tmp_path, {"README.md": "\n".join(lines) + "\n"})
    store = _store_for(root)
    fact: MarkdownFact = store.fact("markdown.doc", "README.md")
    assert [link.raw_target for link in fact.links] == ["ok.md", "ok2.md"]
    assert fact.just_commands == (
        MarkdownJustCommand(line=4, recipe="inside-tilde", in_fence=True),
    )


def test_docs_broken_links_respects_sparse_checkout(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "README.md": (
                "Checked-out ok: [ok](tasks/t1/doc.md)\n"
                "Checked-out missing: [bad](tasks/t1/missing.md)\n"
                "Unchecked-out sparse target: [sparse](tasks/t2/doc.md)\n"
            ),
            "tasks/t1/doc.md": "# t1\n",
        },
    )
    rule = make_docs_broken_links_rule("docs.links")
    engine = PlumbEngine()
    engine.register_extractor(MARKDOWN_EXTRACTOR)
    engine.register_rule(rule)

    sparse_inv = scan_repo(root, sparse_roots=("tasks/t1",))
    res = engine.run(root, inventory=sparse_inv)
    assert_diagnostics(res, [("DOC001", "README.md:2", "tasks/t1/missing.md")])


def test_docs_unknown_just_recipes_accepts_quiet_and_alias_recipes(tmp_path: Path) -> None:
    root = make_repo(
        tmp_path,
        {
            "justfile": ("alias t := test\n@quiet:\n    echo ok\ntest:\n    pytest\n"),
            "README.md": "Run `just t`, `just quiet`, `just test`, or `just missing`.\n",
        },
    )
    rule = make_docs_unknown_just_recipes_rule("docs.just")
    res = run_rules(root, [rule], extractors=[MARKDOWN_EXTRACTOR, JUSTFILE_EXTRACTOR])
    assert_diagnostics(res, [("DOC002", "README.md:1", "just missing")])


def test_docs_forbidden_patterns_invalid_regex_raises_config_error() -> None:
    with pytest.raises(PlumbConfigError, match="pattern"):
        make_docs_forbidden_patterns_rule("docs.bad_re", pattern="[unclosed")


def test_rule_factories_export_expected_keys() -> None:
    assert set(RULE_FACTORIES) == {
        "docs.broken_links",
        "docs.unknown_just_recipes",
        "docs.forbidden_patterns",
    }
    assert RULE_FACTORIES["docs.broken_links"]("r1").code == "DOC001"
    assert RULE_FACTORIES["docs.unknown_just_recipes"]("r2").code == "DOC002"
    assert RULE_FACTORIES["docs.forbidden_patterns"]("r3", pattern="foo").code == "DOC003"
