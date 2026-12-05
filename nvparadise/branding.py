"""NVParadise banner, menu layout and public console output."""

from __future__ import annotations

import os
import sys
import textwrap
from typing import TextIO

from .console.panels import DIM, GREEN, PINK, PURPLE, RESET
from .console.results import render_result
from .operations import safe_text

_FONT = {
    "N": ("█   █", "██  █", "█ █ █", "█  ██", "█   █"),
    "V": ("█   █", "█   █", "█   █", " █ █ ", "  █  "),
    "P": ("████ ", "█   █", "████ ", "█    ", "█    "),
    "A": (" ███ ", "█   █", "█████", "█   █", "█   █"),
    "R": ("████ ", "█   █", "████ ", "█  █ ", "█   █"),
    "D": ("████ ", "█   █", "█   █", "█   █", "████ "),
    "I": ("█████", "  █  ", "  █  ", "  █  ", "█████"),
    "S": (" ████", "█    ", " ███ ", "    █", "████ "),
    "E": ("█████", "█    ", "████ ", "█    ", "█████"),
}


def _word_rows(word: str) -> list[str]:
    return [" ".join(_FONT[letter][row] for letter in word) for row in range(5)]


def render_banner(*, color: bool) -> str:
    nv = _word_rows("NV")
    paradise = _word_rows("PARADISE")
    chip = (
        "╭─────────╮",
        "│ ■ ■ ■ ■ │",
        "│ ■ ■ · ■ │",
        "│ ■ ■ ■ ■ │",
        "│ · ■ ■ ■ │",
        "╰─────────╯",
    )
    lines: list[str] = []
    for row in range(5):
        chip_part = chip[row]
        if color:
            chip_part = f"{DIM}{chip_part.replace('■', f'{GREEN}■{DIM}')}"
            nv_part = f"{GREEN}{nv[row]}"
            paradise_part = f"{PURPLE}{paradise[row]}{RESET}"
        else:
            nv_part = nv[row]
            paradise_part = paradise[row]
        lines.append(f"{chip_part}  {nv_part} {paradise_part}")
    lines.append(f"{DIM}{chip[5]}{RESET}" if color else chip[5])
    return "\n".join(lines)


def supports_color(stream: TextIO) -> bool:
    return (
        hasattr(stream, "isatty")
        and stream.isatty()
        and "NO_COLOR" not in os.environ
        and os.environ.get("TERM", "") != "dumb"
    )


def print_banner(stream: TextIO | None = None) -> None:
    if stream is None:
        stream = sys.stderr
    print(render_banner(color=supports_color(stream)), file=stream)


def print_result(document: dict | list) -> None:
    print(render_result(document, color=supports_color(sys.stdout)))


def render_action_menu(
    options: tuple[tuple[str, str], ...],
    *,
    color: bool,
    title: str = "NVPARADISE",
    exit_label: str = "Exit",
    disabled: dict[str, str] | None = None,
) -> str:
    """Render a numbered menu without disturbing box alignment."""
    title = f" {safe_text(title).strip()} "
    options = tuple((key, safe_text(label)) for key, label in options)
    disabled = {key: safe_text(value) for key, value in (disabled or {}).items()}
    hint = " Choose an option and press Return "
    width = max(
        56,
        len(title),
        len(hint),
        len(exit_label) + 7,
        *(len(key) + len(label) + 7 for key, label in options),
    )

    def row(plain: str, styled: str | None = None) -> str:
        return f"│{styled or plain}{' ' * (width - len(plain))}│"

    lines = [f"╭{'─' * width}╮"]
    centered_title = title.center(width)
    styled_title = None
    if color:
        styled_title = f"{PURPLE}{centered_title}{RESET}"
    lines.append(row(centered_title, styled_title))
    lines.append(f"├{'─' * width}┤")
    for key, label in options:
        plain = f"  [{key}]  {label}"
        unavailable = disabled.get(key)
        styled = (
            (
                f"{DIM}{plain}{RESET}"
                if unavailable
                else f"  {GREEN}[{key}]{RESET}  {label}"
            )
            if color
            else None
        )
        lines.append(row(plain, styled))
        if unavailable:
            for reason in textwrap.wrap("Unavailable: " + unavailable, width=width - 9):
                plain_reason = "       " + reason
                lines.append(
                    row(plain_reason, f"{DIM}{plain_reason}{RESET}" if color else None)
                )
    lines.append(f"├{'─' * width}┤")
    plain_exit = f"  [0]  {exit_label}"
    styled_exit = f"  {PINK}[0]{RESET}  {exit_label}" if color else None
    lines.append(row(plain_exit, styled_exit))
    centered_hint = hint.center(width)
    lines.append(row(centered_hint, f"{DIM}{centered_hint}{RESET}" if color else None))
    lines.append(f"╰{'─' * width}╯")
    return "\n".join(lines)
