"""Short console progress. No diagnostic files or command-output recording."""

import ipaddress
import os
import re
import sys
import threading
import unicodedata
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

_current = ContextVar("nvparadise_operation", default=None)


def safe_text(value) -> str:
    """Remove common private identifiers and terminal controls from display text.

    Raw subprocess output and command arguments never enter the console through
    this module. This filter also covers errors from filesystem and GPU helpers.
    It does not change the underlying result or recovery data.
    """
    text = str(value)
    text = re.sub(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)", "", text)
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)
    # Hide the complete credential-bearing value, including quoted values.
    text = re.sub(
        r"""(?ix)\b(authorization|api[ _-]?key|access[_-]?token|token|password|passwd|secret|credential)\b
                      ["']?[\s:=]+(?:bearer\s+)?(?:"[^"\n]*"|'[^'\n]*'|[^\s,;]+)""",
        r"\1=[hidden]",
        text,
    )
    text = re.sub(r"(?i)\bbearer\s+\S+", "Bearer [hidden]", text)
    text = re.sub(r"\bsk-[A-Za-z0-9_-]{12,}\b", "[hidden]", text)
    text = re.sub(
        r"(?i)\b(?:https?|ftp|ssh|stratum(?:\+tcp|\+ssl)?)://[^\s<>]+",
        "[address]",
        text,
    )
    text = re.sub(r"[\w.+-]+@[\w.-]+", "[address]", text)
    text = re.sub(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])", "[address]", text)

    def ipv6(match):
        try:
            ipaddress.IPv6Address(match.group())
        except ValueError:
            return match.group()
        return "[address]"

    text = re.sub(
        r"(?i)(?<![\w:])(?:[0-9a-f]{0,4}:){2,}[0-9a-f:.]+(?:%[\w.-]+)?", ipv6, text
    )
    text = re.sub(r"(?i)\bGPU-[0-9a-f-]{20,}\b", "[GPU identifier]", text)
    text = re.sub(
        r"(?i)\b(hostname|username|serial(?: number)?)\s*[:=]\s*\S+",
        r"\1=[hidden]",
        text,
    )
    text = re.sub(
        r"""(['"])/(?:home/[^/\s'"]+|root|Users/[^/\s'"]+)(?:/.*?)?\1""",
        "[private path]",
        text,
    )
    text = re.sub(
        r"/(?:home/[^/\s]+|root|Users/[^/\s]+)(?:/[^\s\"'<>]*)?", "[private path]", text
    )
    text = re.sub(r"/hive/miners/[^\s\"'<>]+", "[workload files]", text)
    # Legacy recovery reports can contain old workload/backend names. Keep
    # their evidence intact while using neutral labels in the console.
    for pattern, label in (
        (r"JETSKIPOOL\.AI", "NVParadise"),
        (r"JETSKI(?:-Miner)?", "workload"),
        (r"PearlHash", "workload"),
        (r"(?<![/\w])cmpunlocker(?![/\w])", "CMP driver"),
    ):
        text = re.sub(pattern, label, text, flags=re.I)
    return text


def _say(message, stream=None):
    try:
        print(
            safe_text(message),
            file=stream if stream is not None else sys.stderr,
            flush=True,
        )
    except (OSError, UnicodeError, ValueError):
        pass


def progress_frame(
    message: str, animation: str, frame: int, *, color=False, width=80
) -> str:
    """Render activity only: no percentages, hardware counts or success claims."""
    index = frame % 8
    if animation == "tensor":
        cells = [
            "■" if position in {index, (index + 3) % 8} else "·"
            for position in range(8)
        ]
        icon = "[" + "".join(cells[:4]) + "][" + "".join(cells[4:]) + "]"
    elif animation == "p2p":
        link = ["─"] * 4
        link[index % 4] = "●"
        icon = "[GPU] " + "".join(link) + "→ [GPU]"
    elif animation == "ecc":
        icon = "[" + ("◇", "◈", "◆", "◈")[frame % 4] + "]"
    else:
        icon = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[frame % 10]
    label = {"tensor": "Tensor", "driver": "Driver", "p2p": "P2P", "ecc": "ECC"}.get(
        animation, ""
    )
    prefix = f"{label}  {icon}  " if label else icon + "  "
    plain = prefix + " ".join(safe_text(message).split())
    # Leave the last terminal column free to prevent automatic line wrapping.
    limit = max(0, width - 1)
    result, used = "", 0
    for char in plain:
        size = (
            0
            if unicodedata.combining(char)
            else 2
            if unicodedata.east_asian_width(char) in "WF"
            else 1
        )
        if used + size > limit:
            break
        result += char
        used += size
    if color:
        split = min(len(prefix), len(result))
        return "\x1b[38;2;118;185;0m" + result[:split] + "\x1b[0m" + result[split:]
    return result


def _interactive(stream) -> bool:
    try:
        return bool(stream.isatty()) and os.environ.get("TERM") != "dumb"
    except (AttributeError, OSError, ValueError):
        return False


class _Animation:
    """One replaceable terminal line; never owns files or changes operation state."""

    def __init__(self, message, animation, stream, interval, transient):
        self.message, self.animation, self.stream = message, animation, stream
        self.interval = max(0.04, interval)
        self.transient = transient
        self.stop = threading.Event()
        self.worker = None

    def _draw(self, frame):
        try:
            try:
                width = os.get_terminal_size(self.stream.fileno()).columns
            except (AttributeError, OSError, ValueError):
                width = 80
            text = progress_frame(
                self.message,
                self.animation,
                frame,
                color="NO_COLOR" not in os.environ,
                width=width,
            )
            encoding = getattr(self.stream, "encoding", None) or "utf-8"
            text = text.encode(encoding, errors="replace").decode(encoding)
            self.stream.write("\r\x1b[2K" + text)
            self.stream.flush()
        except (OSError, UnicodeError, ValueError, LookupError):
            self.stop.set()

    def _run(self):
        frame = 1
        while not self.stop.wait(self.interval):
            self._draw(frame)
            frame += 1

    def start(self):
        self._draw(0)
        if self.stop.is_set():
            return
        worker = threading.Thread(
            target=self._run, name="nvparadise-progress", daemon=True
        )
        try:
            worker.start()
            self.worker = worker
        except RuntimeError:
            self.stop.set()

    def close(self):
        self.stop.set()
        if self.worker is not None:
            self.worker.join()
        try:
            self.stream.write("\r\x1b[2K")
            self.stream.flush()
        except (OSError, UnicodeError, ValueError):
            pass
        if not self.transient:
            _say(self.message + "...", self.stream)


def _finish_animation(progress):
    animation = progress["animation"]
    progress["animation"] = None
    if animation is not None:
        animation.close()


def active() -> bool:
    return _current.get() is not None


@contextmanager
def session():
    """Group progress for one action without opening or creating any files."""
    if active():
        yield
        return
    progress = {"last": None, "failed": False, "animation": None, "style": None}
    token = _current.set(progress)
    try:
        yield
    finally:
        try:
            _finish_animation(progress)
        finally:
            _current.reset(token)


@contextmanager
def stage(
    message: str, *, animation=None, stream=None, interval_seconds=0.12, transient=False
):
    progress = _current.get()
    if progress is None:
        yield
        return
    stream = stream if stream is not None else sys.stderr
    previous_style = progress["style"]
    progress["style"] = animation or previous_style
    current = None
    try:
        if progress["last"] != message:
            _finish_animation(progress)
            progress["last"] = message
            if progress["style"] and _interactive(stream):
                current = _Animation(
                    message, progress["style"], stream, interval_seconds, transient
                )
                progress["animation"] = current
                current.start()
            elif not transient:
                _say(message + "...", stream)
        yield
    except BaseException:
        _finish_animation(progress)
        if not progress["failed"]:
            _say("Failed: " + message + ".", stream)
            progress["failed"] = True
        raise
    finally:
        if current is not None and progress["animation"] is current:
            _finish_animation(progress)
        progress["style"] = previous_style


def staged(message: str, *, animation=None):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with stage(message, animation=animation):
                return function(*args, **kwargs)

        return wrapped

    return decorate
