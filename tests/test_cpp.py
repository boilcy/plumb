"""Tests for C/C++ extractor (tree-sitter + lexical fallback) and C++ boundary rules."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from plumb.core.engine import PlumbConfigError, run_rules
from plumb.extractors.cpp import (
    CPP_MODULE_EXTRACTOR,
    CPP_SUFFIXES,
    CppClass,
    CppInclude,
    CppModuleFact,
    _load_tree_sitter_parser,
    _sanitize_cpp,
    extract_cpp_lexical,
    extract_cpp_with_tree_sitter,
    sanitize_cpp,
)
from plumb.rules.cpp_boundaries import (
    RULE_FACTORIES,
    make_cpp_forbid_base_classes_rule,
    make_cpp_forbid_includes_rule,
)
from plumb.testing import assert_diagnostics, make_repo


def test_lexical_ignores_commented_out_includes_and_classes() -> None:
    source = """\
// #include <rclcpp/rclcpp.hpp>
/*
#include "forbidden/header.hpp"
class CommentedClass : public ForbiddenBase {
};
*/
// line-continued comment \\
#include <sneaky/header.hpp>
// class SingleLineCommented : public ForbiddenBase {
#include <vector> // trailing comment
#include /* inline comment */ "local/real.hpp"

const char *kDoc = R"DOC(
#include <raw_string/fake.hpp>
class RawStringFake : public ForbiddenBase {
};
)DOC";

const char *kNormal = "#include <string/fake.hpp> class Fake : public Bad {};";
int digit_sep = 1'000'000;

class RealClass : public AllowedBase {
};
"""
    includes, classes = extract_cpp_lexical(source)

    assert includes == (
        CppInclude(line=10, header="vector", is_system=True),
        CppInclude(line=11, header="local/real.hpp", is_system=False),
    )
    assert classes == (CppClass(line=22, name="RealClass", bases=("AllowedBase",)),)


def test_lexical_multiline_namespaces_templates_and_forward_decls() -> None:
    source = """\
class ForwardOnly;
struct ForwardStruct;
template <typename T>
class ForwardTemplate;

enum class Mode : uint8_t {
  Idle,
  Active,
};

void inspect(struct stat *s) {
  (void)s;
}

template <class T, class U = int>
class CONTROLLER_INTERFACE_PUBLIC ArmController final
    : public controller_interface::ChainableControllerInterface,
      virtual private ns::Mixin<A, std::pair<B, C>>,
      /* inline comment */
      protected ::global_ns::Base3
{
 public:
  friend class SomeFriend;

  struct InnerHelper : BaseA, public virtual BaseB<T, U> {
    int value;
  };
};

struct PlainStruct {
  int x;
};
"""
    includes, classes = extract_cpp_lexical(source)

    assert includes == ()
    assert classes == (
        CppClass(
            line=16,
            name="ArmController",
            bases=(
                "controller_interface::ChainableControllerInterface",
                "ns::Mixin<A, std::pair<B, C>>",
                "::global_ns::Base3",
            ),
        ),
        CppClass(
            line=25,
            name="InnerHelper",
            bases=("BaseA", "BaseB<T, U>"),
        ),
        CppClass(line=30, name="PlainStruct", bases=()),
    )


def test_tree_sitter_backend_fallback_and_mocked_ast(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = """\
#include <rclcpp/rclcpp.hpp>
#include "pkg/local.hpp"

class ForwardOnly;

class MyNode : public rclcpp::Node, virtual private ns::Helper<int, double> {
};
"""
    # Force ImportError path so we verify clean fallback regardless of host environment.
    _load_tree_sitter_parser.cache_clear()
    try:
        monkeypatch.setitem(sys.modules, "tree_sitter", None)
        monkeypatch.setitem(sys.modules, "tree_sitter_cpp", None)
        assert extract_cpp_with_tree_sitter(source) is None

        repo = make_repo(tmp_path, {"src/node.cpp": source})
        from plumb.core.engine import FactStore
        from plumb.core.scanner import scan_repo

        inv = scan_repo(repo)
        store = FactStore(inv, {CPP_MODULE_EXTRACTOR.id: CPP_MODULE_EXTRACTOR}, {})
        fact = store.fact("cpp.module", "src/node.cpp")
        assert isinstance(fact, CppModuleFact)
        assert fact.parser_backend == "lexical"
        assert fact.includes == (
            CppInclude(line=1, header="rclcpp/rclcpp.hpp", is_system=True),
            CppInclude(line=2, header="pkg/local.hpp", is_system=False),
        )
        assert fact.classes == (
            CppClass(
                line=6,
                name="MyNode",
                bases=("rclcpp::Node", "ns::Helper<int, double>"),
            ),
        )

        # Now exercise the tree-sitter AST extraction path with a minimal mock node tree.
        class FakeNode:
            def __init__(
                self,
                node_type: str,
                text: bytes,
                start_row: int,
                children: list[FakeNode] | None = None,
                fields: dict[str, FakeNode] | None = None,
            ) -> None:
                self.type = node_type
                self.text = text
                self.start_point = (start_row, 0)
                self.children = children or []
                self._fields = fields or {}

            def child_by_field_name(self, name: str) -> FakeNode | None:
                return self._fields.get(name)

        inc1_path = FakeNode("system_lib_string", b"<rclcpp/rclcpp.hpp>", 0)
        inc1 = FakeNode(
            "preproc_include", b"#include <rclcpp/rclcpp.hpp>", 0, fields={"path": inc1_path}
        )

        inc2_path = FakeNode("string_literal", b'"pkg/local.hpp"', 1)
        inc2 = FakeNode(
            "preproc_include", b'#include "pkg/local.hpp"', 1, fields={"path": inc2_path}
        )

        fwd_name = FakeNode("type_identifier", b"ForwardOnly", 3)
        fwd = FakeNode("class_specifier", b"class ForwardOnly", 3, fields={"name": fwd_name})

        cls_name = FakeNode("type_identifier", b"MyNode", 5)
        cls_bases = FakeNode(
            "base_class_clause",
            b": public rclcpp::Node, virtual private ns::Helper<int, double>",
            5,
        )
        cls_body = FakeNode("field_declaration_list", b"{}", 5)
        cls = FakeNode(
            "class_specifier",
            b"class MyNode : ... {}",
            5,
            children=[cls_name, cls_bases, cls_body],
            fields={"name": cls_name, "body": cls_body},
        )

        root = FakeNode(
            "translation_unit", source.encode("utf-8"), 0, children=[inc1, inc2, fwd, cls]
        )

        parser_inits = 0

        class FakeParser:
            def __init__(self, _lang: Any) -> None:
                nonlocal parser_inits
                parser_inits += 1

            def parse(self, _data: bytes) -> Any:
                return SimpleNamespace(root_node=root)

        fake_ts = SimpleNamespace(Language=lambda cap: cap, Parser=FakeParser)
        fake_ts_cpp = SimpleNamespace(language=lambda: object())
        monkeypatch.setitem(sys.modules, "tree_sitter", fake_ts)
        monkeypatch.setitem(sys.modules, "tree_sitter_cpp", fake_ts_cpp)
        _load_tree_sitter_parser.cache_clear()

        ts_res = extract_cpp_with_tree_sitter(source)
        assert ts_res is not None
        ts_includes, ts_classes = ts_res
        assert ts_includes == fact.includes
        assert ts_classes == fact.classes

        store_ts = FactStore(inv, {CPP_MODULE_EXTRACTOR.id: CPP_MODULE_EXTRACTOR}, {})
        ts_fact = store_ts.fact("cpp.module", "src/node.cpp")
        assert isinstance(ts_fact, CppModuleFact)
        assert ts_fact.parser_backend == "tree-sitter"
        # Parser instance must be cached across repeated extractions.
        assert parser_inits == 1
    finally:
        _load_tree_sitter_parser.cache_clear()


def test_cpp_forbid_includes_prefixes_and_patterns(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "libs/core/include/math.hpp": """\
#include <vector>
// #include <rclcpp/rclcpp.hpp>
/* #include "ros2_control/bad.hpp" */
#include <rclcpp/node.hpp>
#include <rclcpp_lifecycle/node.hpp>
#include "acme/internal/secret_v1.hpp"
""",
            "libs/core/tests/math_test.cpp": """\
#include <rclcpp/node.hpp>
""",
        },
    )

    rule = make_cpp_forbid_includes_rule(
        "cpp.no_ros_in_core",
        "CPP001",
        under="libs/core",
        exclude_globs=("libs/core/tests/**",),
        forbidden_prefixes=("rclcpp/", "ros2_control"),
        forbidden_patterns=(r"/secret_v\d+\.hpp$",),
    )

    result = run_rules(repo, [rule], extractors=[CPP_MODULE_EXTRACTOR])
    assert_diagnostics(
        result,
        [
            ("CPP001", "libs/core/include/math.hpp:4", "rclcpp/node.hpp"),
            ("CPP001", "libs/core/include/math.hpp:6", "acme/internal/secret_v1.hpp"),
        ],
    )


def test_cpp_forbid_base_classes_matching_and_allow_window(tmp_path: Path) -> None:
    repo = make_repo(
        tmp_path,
        {
            "src/controllers.hpp": """\
// class CommentedOut : public controller_interface::ControllerInterface {};

class ForwardDecl;

class BadExact : public controller_interface::ControllerInterface {
};

class BadTemplateAndRoot
    : public ::controller_interface::ControllerInterface<double, int>,
      private ns::LegacyMixin<int>
{
};

// plumb:allow-non-chainable (justified hardware adapter)
class AllowedWithinWindow : public controller_interface::ControllerInterface {
};

class AllowedInline : public controller_interface::ControllerInterface { // plumb:allow-non-chainable
};

// plumb:allow-non-chainable
// line 1 between
// line 2 between
// line 3 between (outside window=2)
class OutsideAllowWindow : public controller_interface::ControllerInterface {
};

class GoodController : public controller_interface::ChainableControllerInterface {
};
""",
        },
    )

    rule = make_cpp_forbid_base_classes_rule(
        "cpp.require_chainable",
        "CPP002",
        under="src",
        forbidden_bases=(
            "controller_interface::ControllerInterface",
            "re:LegacyMixin$",
        ),
        allow_comment_marker="plumb:allow-non-chainable",
        allow_comment_window_lines=2,
    )

    result = run_rules(repo, [rule], extractors=[CPP_MODULE_EXTRACTOR])
    assert_diagnostics(
        result,
        [
            ("CPP002", "src/controllers.hpp:5", "BadExact"),
            ("CPP002", "src/controllers.hpp:8", "ControllerInterface<double, int>"),
            ("CPP002", "src/controllers.hpp:8", "ns::LegacyMixin<int>"),
            ("CPP002", "src/controllers.hpp:25", "OutsideAllowWindow"),
        ],
    )


def test_exports_and_extractor_metadata() -> None:
    assert CPP_MODULE_EXTRACTOR.id == "cpp.module"
    assert CPP_MODULE_EXTRACTOR.version == "1"
    assert CPP_MODULE_EXTRACTOR.suffixes == CPP_SUFFIXES
    assert {".ipp", ".inl", ".tpp"}.issubset(set(CPP_SUFFIXES))
    assert _sanitize_cpp is sanitize_cpp
    assert set(RULE_FACTORIES) == {"cpp.forbid_includes", "cpp.forbid_base_classes"}


def test_lexical_line_continuations_digraphs_and_template_suffixes(tmp_path: Path) -> None:
    source = """\
#inc\\
lude "pkg/spliced_kw.hpp"
#include \\
  <rclcpp/spliced_hdr.hpp>
%:include <digraph/sys.hpp>
%:  include "digraph/local.hpp"
class \\
SplicedClass : public \\
SplicedBase {
};
"""
    sanitized = sanitize_cpp(source)
    assert len(sanitized.splitlines()) == len(source.splitlines())

    includes, classes = extract_cpp_lexical(source)
    assert includes == (
        CppInclude(line=1, header="pkg/spliced_kw.hpp", is_system=False),
        CppInclude(line=3, header="rclcpp/spliced_hdr.hpp", is_system=True),
        CppInclude(line=5, header="digraph/sys.hpp", is_system=True),
        CppInclude(line=6, header="digraph/local.hpp", is_system=False),
    )
    assert classes == (CppClass(line=7, name="SplicedClass", bases=("SplicedBase",)),)

    repo = make_repo(
        tmp_path,
        {
            "include/a.ipp": '#include "forbidden/a.hpp"\n',
            "include/b.inl": "%:include <forbidden/b.hpp>\n",
            "include/c.tpp": "#include \\\n  <forbidden/c.hpp>\n",
        },
    )
    rule = make_cpp_forbid_includes_rule(
        "cpp.no_forbidden",
        "CPP003",
        forbidden_prefixes=("forbidden/",),
    )
    res = run_rules(repo, [rule], extractors=[CPP_MODULE_EXTRACTOR])
    assert_diagnostics(
        res,
        [
            ("CPP003", "include/a.ipp:1", "forbidden/a.hpp"),
            ("CPP003", "include/b.inl:1", "forbidden/b.hpp"),
            ("CPP003", "include/c.tpp:1", "forbidden/c.hpp"),
        ],
    )


def test_cpp_rules_invalid_regex_raises_config_error() -> None:
    with pytest.raises(PlumbConfigError, match="forbidden_patterns"):
        make_cpp_forbid_includes_rule("r.bad_inc", "CPP999", forbidden_patterns=("[unclosed",))
    with pytest.raises(PlumbConfigError, match="forbidden_bases"):
        make_cpp_forbid_base_classes_rule("r.bad_base", "CPP998", forbidden_bases=("re:[unclosed",))


def test_sanitize_cpp_resets_include_state_after_multiline_block_comment() -> None:
    source = '#include <v> /*\n*/ const char* s = "class Fake : public Bad {};";\n'
    includes, classes = extract_cpp_lexical(source)
    assert includes == (CppInclude(line=1, header="v", is_system=True),)
    assert classes == ()
