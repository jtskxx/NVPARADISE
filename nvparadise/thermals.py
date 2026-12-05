"""Read VRAM temperatures already exported through the Linux hwmon interface."""

from __future__ import annotations

import re
from pathlib import Path

from .host import normalize_bdf


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return None


def vram_temperatures(
    pci: str, *, sysfs: Path = Path("/sys/bus/pci/devices")
) -> list[dict]:
    """Read this PCI device's optional ``vram`` hwmon channels in Celsius."""
    root = sysfs / normalize_bdf(pci) / "hwmon"
    try:
        monitors = sorted(root.glob("hwmon*"))
    except OSError:
        return []
    readings = []
    for monitor in monitors:
        if _read(monitor / "name") != "vram":
            continue
        try:
            inputs = sorted(monitor.glob("temp*_input"))
        except OSError:
            continue
        for path in inputs:
            match = re.fullmatch(r"(temp[1-9][0-9]*)_input", path.name)
            if match is None:
                continue
            channel = match.group(1)
            if _read(monitor / f"{channel}_enable") not in (None, "1") or _read(
                monitor / f"{channel}_fault"
            ) not in (None, "0"):
                continue
            try:
                celsius = int(_read(path)) / 1000
            except (TypeError, ValueError, OverflowError):
                continue
            readings.append(
                {
                    "label": _read(monitor / f"{channel}_label") or channel,
                    "celsius": celsius,
                    "channel": channel,
                    "hwmon": monitor.name,
                }
            )
    return readings
