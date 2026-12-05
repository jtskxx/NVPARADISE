"""Full-screen, in-place redraw for the interactive menu on a real terminal.

Only an interactive terminal on both stdout and stderr uses this mode. Piped,
redirected or scripted sessions keep the plain scrolling output unchanged.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager

from ..branding import render_banner, supports_color

ALTERNATE_SCREEN_ON = "\x1b[?1049h"
ALTERNATE_SCREEN_OFF = "\x1b[?1049l"
CLEAR = "\x1b[H\x1b[2J"

_live = False


def available() -> bool:
    try:
        return (
            sys.stdout.isatty()
            and sys.stderr.isatty()
            and os.environ.get("TERM", "") not in {"", "dumb"}
        )
    except (AttributeError, OSError, ValueError):
        return False


def live() -> bool:
    return _live


@contextmanager
def session():
    """Draw the menu on the alternate screen and always restore the terminal."""
    global _live
    if _live or not available():
        yield False
        return
    sys.stderr.write(ALTERNATE_SCREEN_ON)
    sys.stderr.flush()
    _live = True
    try:
        clear()
        yield True
    finally:
        _live = False
        sys.stdout.flush()
        sys.stderr.write(ALTERNATE_SCREEN_OFF)
        sys.stderr.flush()


def clear() -> None:
    """Start a fresh frame; a no-op outside a live session."""
    if not _live:
        return
    sys.stdout.flush()
    sys.stderr.write(CLEAR)
    sys.stderr.flush()


def banner() -> str:
    """The banner heads the home screen of a live session."""
    return render_banner(color=supports_color(sys.stderr)) + "\n" if _live else ""
