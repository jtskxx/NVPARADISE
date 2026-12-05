"""Measure host-transfer bandwidth on an idle CMP 90HX without changing settings."""

from __future__ import annotations

import json
import math
import sys
from importlib import resources
from pathlib import Path

from . import linkcheck
from .cmp_profiles import CMP_BY_KEY
from .host import (
    HostError,
    normalize_bdf,
    require_no_gpu_workloads,
    require_root,
    run,
)
from .host_transfer_worker import BYTES_PER_COPY, REPEATS


def _observe(pci: str) -> tuple[dict, dict, str | None]:
    profile = CMP_BY_KEY["cmp90hx"]
    inventory = linkcheck.inspect()["devices"]
    matches = [
        row
        for row in inventory
        if row["pci"] == pci
        and row["vendor"] == "10de"
        and row["device"] == profile.device
        and row["subsystem"] in profile.subsystems
    ]
    if len(matches) != 1 or matches[0]["driver"] != "nvidia":
        raise HostError(
            f"{pci}: select a supported CMP 90HX with the NVIDIA driver loaded"
        )
    row = matches[0]
    identity = {
        key: row[key]
        for key in ("pci", "vendor", "device", "subsystem", "driver", "name")
    }
    link = {
        key: row.get(key)
        for key in (
            "current_link_speed",
            "current_link_width",
            "max_link_speed",
            "max_link_width",
        )
    }
    try:
        version = Path("/sys/module/nvidia/version").read_text().strip() or None
    except OSError:
        version = None
    return identity, link, version


def measure(pci: str) -> dict:
    """Call under the operation lock. CUDA allocations are private to the worker."""
    pci = normalize_bdf(pci)
    require_root()
    device, before, version = _observe(pci)
    worker = resources.files("nvparadise").joinpath("host_transfer_worker.py")
    with resources.as_file(worker) as path:
        # Shared check: ignores nvidia-persistenced and brief nvidia-smi queries.
        require_no_gpu_workloads("measuring host-transfer bandwidth")
        process = run([sys.executable, "-I", str(path), pci], check=False, timeout=45)
    if process.returncode:
        reason = (
            process.stderr.strip() or f"worker exited with status {process.returncode}"
        )
        raise HostError(f"CUDA host-transfer measurement failed: {reason}")
    require_no_gpu_workloads("measuring host-transfer bandwidth")
    current, after, current_version = _observe(pci)
    if current != device or current_version != version:
        raise HostError(
            "GPU or driver identity changed during host-transfer measurement"
        )
    try:
        result = json.loads(process.stdout)
        if (
            not isinstance(result, dict)
            or result.get("pci") != pci
            or result.get("bytes_per_copy") != BYTES_PER_COPY
            or result.get("repeats") != REPEATS
            or result.get("integrity_verified") is not True
            or not all(
                type(result.get(key)) in (float, int)
                and math.isfinite(result[key])
                and result[key] > 0
                for key in ("host_to_device_gbps", "device_to_host_gbps")
            )
        ):
            raise ValueError
    except (ValueError, OverflowError) as error:
        raise HostError("Incomplete CUDA host-transfer results") from error
    return {
        **result,
        "status": "links-bandwidth",
        "passed": True,
        "device": device,
        "driver_version": version,
        "link_before": before,
        "link_after": after,
    }
