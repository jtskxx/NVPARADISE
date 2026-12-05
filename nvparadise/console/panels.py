"""Shared terminal colors and result-panel layout."""

from __future__ import annotations

import textwrap

from ..operations import safe_text

RESET = "\x1b[0m"
GREEN = "\x1b[38;2;118;185;0m"
PURPLE = "\x1b[38;2;216;166;255m"
PINK = "\x1b[38;2;255;94;196m"
DIM = "\x1b[38;2;82;74;96m"


def render_panel(
    title: str,
    details: list[tuple[str, str]],
    warnings: list[str],
    steps: list[str],
    *,
    color: bool,
) -> str:
    """Shared privacy filtering and layout for action and per-GPU panels."""
    title = safe_text(title)
    details = [(safe_text(label), safe_text(value)) for label, value in details]
    warnings = list(dict.fromkeys(safe_text(value) for value in warnings))
    steps = list(dict.fromkeys(safe_text(value) for value in steps))
    width = 78
    inner = width - 2

    def row(plain: str, styled: str | None = None) -> str:
        return f"│{styled or plain}{' ' * (inner - len(plain))}│"

    def wrapped_rows(prefix: str, value: str) -> list[str]:
        # Keep the same two-column margin on the right as on the left.
        available = inner - len(prefix) - 2
        chunks = textwrap.wrap(value, width=max(20, available)) or [""]
        rows = [row(prefix + chunks[0])]
        rows.extend(row(" " * len(prefix) + chunk) for chunk in chunks[1:])
        return rows

    title_plain = f"  {title}"
    title_styled = f"  {GREEN}{title}{RESET}" if color else None
    lines = [f"╭{'─' * inner}╮", row(title_plain, title_styled)]
    if details:
        lines.append(f"├{'─' * inner}┤")
        label_width = min(18, max(len(label) for label, _value in details))
        for label, value in details:
            lines.extend(wrapped_rows(f"  {label:<{label_width}}  ", value))
    if warnings:
        lines.append(f"├{'─' * inner}┤")
        for warning in warnings:
            plain_prefix = "  !  "
            warning_rows = wrapped_rows(plain_prefix, warning)
            if color and warning_rows:
                warning_rows[0] = warning_rows[0].replace("!", f"{PINK}!{RESET}", 1)
            lines.extend(warning_rows)
    if steps:
        lines.append(f"├{'─' * inner}┤")
        lines.append(row("  NEXT"))
        for index, step in enumerate(steps, 1):
            lines.extend(wrapped_rows(f"  {index}. ", step))
    lines.append(f"╰{'─' * inner}╯")
    return "\n".join(lines)
