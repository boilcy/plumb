"""Allow invoking `python -m plumb`."""

from __future__ import annotations

from plumb.app.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
