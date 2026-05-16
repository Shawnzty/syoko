from __future__ import annotations

import os
import re
import sys
from typing import TextIO


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_COLOR_ENABLED = False

_CODES = {
    "reset": "0",
    "bold": "1",
    "dim": "2",
    "red": "31",
    "green": "32",
    "yellow": "33",
    "blue": "34",
    "magenta": "35",
    "cyan": "36",
}


def configure_color(mode: str = "auto", stream: TextIO | None = None) -> None:
    global _COLOR_ENABLED
    stream = stream or sys.stdout
    if mode == "always":
        _COLOR_ENABLED = True
    elif mode == "never":
        _COLOR_ENABLED = False
    elif mode == "auto":
        _COLOR_ENABLED = not os.environ.get("NO_COLOR") and stream.isatty()
    else:
        raise ValueError("color mode must be auto, always, or never")


def color_enabled() -> bool:
    return _COLOR_ENABLED


def paint(text: object, *styles: str) -> str:
    value = str(text)
    if not _COLOR_ENABLED or not styles:
        return value
    codes = [_CODES[style] for style in styles if style in _CODES]
    if not codes:
        return value
    return f"\x1b[{';'.join(codes)}m{value}\x1b[0m"


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def path_text(path: object) -> str:
    return paint(path, "dim")


def paper_text(paper_id: object) -> str:
    return paint(paper_id, "cyan")


def ok_text(text: object = "OK") -> str:
    return paint(text, "green", "bold")


def warn_text(text: object = "WARN") -> str:
    return paint(text, "yellow", "bold")


def fail_text(text: object = "FAIL") -> str:
    return paint(text, "red", "bold")
