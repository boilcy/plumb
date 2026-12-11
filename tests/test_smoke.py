"""Smoke tests for the plumb package and CLI scaffold."""

from __future__ import annotations

import pytest

import plumb
from plumb.app.cli import main


def test_version_is_defined() -> None:
    assert plumb.__version__ == "0.2.0"


def test_cli_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"plumb {plumb.__version__}"
