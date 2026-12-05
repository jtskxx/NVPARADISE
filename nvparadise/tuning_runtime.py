"""Run installed tuning tools with time to clean up interrupted changes."""

from __future__ import annotations

import math
import os
import signal
import stat
import subprocess
import threading
import time
from pathlib import Path

from .cmp_driver import trusted
from .host import HostError

CLEANUP_TIMEOUT = 15.0


def trusted_executable(path: Path | str) -> Path:
    """Require an executable and its parents to be controlled by root."""
    path = Path(path)
    trusted(path)
    try:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or not info.st_mode & 0o111:
            raise HostError(f"tuning tool is not an executable file: {path}")
        return path.resolve(strict=True)
    except OSError as error:
        raise HostError(f"tuning executable is unavailable: {path}") from error


def _signal_group(process: subprocess.Popen, sig: signal.Signals) -> None:
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def run(
    command: list[str], *, timeout: float = 120, env: dict[str, str] | None = None
) -> dict:
    """Preserve tool results and distinguish cleanup exits from completed work."""
    if not command or isinstance(command, (str, bytes)):
        raise HostError("tuning command must contain an executable and its arguments")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise HostError("tuning timeout must be positive")
    result = {"timed_out": False, "interrupted": False, "forced_kill": False}
    previous_handlers = (
        {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
        if threading.current_thread() is threading.main_thread()
        else {}
    )
    waiting = False

    def interrupt(_signal, _frame):
        result["interrupted"] = True
        # A signal during Popen is handled as soon as we own the child process.
        if waiting:
            raise KeyboardInterrupt

    def communicate(timeout=None):
        nonlocal waiting
        try:
            waiting = True
            return process.communicate(timeout=timeout)
        finally:
            waiting = False

    def finish_interrupted():
        _signal_group(process, signal.SIGTERM)
        deadline = time.monotonic() + CLEANUP_TIMEOUT
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                return communicate(timeout=remaining)
            except KeyboardInterrupt:
                result["interrupted"] = True
            except subprocess.TimeoutExpired:
                break
        result["forced_kill"] = True
        _signal_group(process, signal.SIGKILL)
        while True:
            try:
                return communicate()
            except KeyboardInterrupt:
                result["interrupted"] = True

    try:
        for sig in previous_handlers:
            signal.signal(sig, interrupt)
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
                env=env,
            )
        except (OSError, ValueError) as error:
            raise HostError("cannot launch tuning tool") from error
        try:
            if result["interrupted"]:
                raise KeyboardInterrupt
            stdout, stderr = communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            result["timed_out"] = True
            stdout, stderr = finish_interrupted()
        except KeyboardInterrupt:
            result["interrupted"] = True
            stdout, stderr = finish_interrupted()
        result.update(returncode=process.returncode, stdout=stdout, stderr=stderr)
        return result
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
