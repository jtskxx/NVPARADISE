"""Observe PCIe/BAR1 and qualify existing peer access without changing policy."""

from __future__ import annotations

import datetime as dt
import hashlib
import tempfile
import time
from importlib import resources
from pathlib import Path

from . import cmp_driver, thermals
from . import qualification as q
from .files import read_json, write_json
from .gpu_profiles import nvidia_devices
from .gpus.catalog import PEER_IDS
from .host import HostError, boot_id, gpu_client_processes, normalize_bdf, require_root

SCHEMA = "nvparadise.linkcheck.v1"
ROOT = Path("/var/lib/nvparadise/link-checks")


def inspect(
    devices: list[dict] | None = None, *, sysfs: Path = Path("/sys/bus/pci/devices")
) -> dict:
    rows = []
    for device in nvidia_devices() if devices is None else devices:
        pci = normalize_bdf(device["pci"])
        path = sysfs / pci
        row = {
            **device,
            "peer_candidate": device.get("vendor") == "10de"
            and device.get("device") in PEER_IDS,
        }
        for name in (
            "current_link_speed",
            "current_link_width",
            "max_link_speed",
            "max_link_width",
        ):
            try:
                row[name] = (path / name).read_text().strip()
            except OSError:
                row[name] = None
        row["bar1_bytes"] = None
        try:
            fields = (path / "resource").read_text().splitlines()[1].split()
            if len(fields) != 3:
                raise ValueError("invalid resource row")
            start, end, flags = (int(value, 16) for value in fields)
            if start > 0 and end >= start and flags & 0x200:
                row["bar1_bytes"] = end - start + 1
        except (OSError, ValueError, IndexError):
            pass
        temperatures = thermals.vram_temperatures(pci, sysfs=sysfs)
        if temperatures:
            row["vram_temperatures"] = temperatures
        rows.append(row)
    return {
        "status": "links-inventory",
        "devices": rows,
        "note": "BAR1 is an assigned PCIe address window, not VRAM capacity. Link speed is an idle-time snapshot. No settings changed.",
    }


def _devices(pci: str, peer: str) -> dict:
    devices = {row["pci"]: row for row in nvidia_devices()}
    selected = {}
    for card in (pci, peer):
        row = devices.get(card, {})
        if (
            row.get("vendor") != "10de"
            or row.get("device") not in PEER_IDS
            or row.get("driver") != "nvidia"
        ):
            raise HostError(
                f"{card}: select a listed diagnostic GPU with an already loaded NVIDIA driver"
            )
        selected[card] = row
    return selected


def run(pci: str, peer: str, *, timeout: int = 300, root: Path = ROOT) -> dict:
    """Call under operation_lock. Never enable P2P or change IOMMU/ACS policy."""
    require_root()
    pci, peer = normalize_bdf(pci), normalize_bdf(peer)
    if pci == peer:
        raise HostError("Peer checks require two different GPUs")
    if type(timeout) is not int or not 30 <= timeout <= 1800:
        raise HostError("Peer-check timeout must be 30..1800 seconds")
    selected = _devices(pci, peer)
    clients = [
        client
        for client in gpu_client_processes()
        if not q._is_verified_nvidia_persistenced(
            Path("/proc") / str(client["pid"]), str(client.get("command", ""))
        )
    ]
    if clients:
        raise HostError("Stop GPU workloads before peer checks")
    directory = Path(root) / pci
    cmp_driver.mkdir(directory)
    deadline = time.monotonic() + timeout
    report = {
        "schema": SCHEMA,
        "status": "incomplete",
        "passed": False,
        "pci": pci,
        "peer": peer,
        "devices": selected,
        "boot_id": boot_id(),
        "time": dt.datetime.now(dt.timezone.utc).isoformat(),
        "checks": {},
        "observations": inspect(list(selected.values())),
        "limitations": [
            "Passing checks establish bounded peer data integrity, not long-term stability or the physical transport used.",
            "No driver, IOMMU, ACS, PCIe, BAR1, clock or fuse settings are changed.",
        ],
    }
    report["result_file"] = str(directory / f"{time.time_ns()}.json")
    try:
        report["identities_before"] = {
            card: q._identity(card, deadline) for card in selected
        }
        report["driver_before"] = q._driver_identity()
        before = q._kernel_log(deadline)
        payload = (
            resources.files("nvparadise").joinpath("assets/p2p_probe.c").read_bytes()
        )
        report["source_sha256"] = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory(prefix="peer-", dir=directory) as temporary:
            work = Path(temporary)
            (work / "p2p_probe.c").write_bytes(payload)
            report["checks"]["peer"] = q._peer(
                pci, peer, work, deadline, report["identities_before"]
            )
        after = q._kernel_log(deadline)
        faults = q.new_faults(before, after)
        continuity = bool(
            before.splitlines() and before.splitlines()[-1] in after.splitlines()
        )
        report["checks"]["kernel_faults"] = {
            "passed": not faults and continuity,
            "status": "passed" if not faults and continuity else "failed",
            "new_faults": faults,
            "log_continuity": continuity,
        }
        report["identities_after"] = {
            card: q._identity(card, deadline) for card in selected
        }
        report["driver_after"] = q._driver_identity()
        unchanged = (
            report["identities_before"] == report["identities_after"]
            and report["driver_before"] == report["driver_after"]
            and _devices(pci, peer) == selected
            and bool(report["boot_id"])
            and boot_id() == report["boot_id"]
        )
        report["checks"]["identity"] = {
            "passed": unchanged,
            "status": "passed" if unchanged else "failed",
        }
        if report["checks"]["peer"].get("passed") is True:
            q.validate_peer(report["checks"]["peer"], pci, peer, require_writes=True)
    except (HostError, OSError, ValueError, TypeError) as error:
        report["checks"]["execution"] = {
            "passed": False,
            "status": "failed",
            "reason": str(error),
        }
    except (KeyboardInterrupt, SystemExit):
        report["checks"]["execution"] = {
            "passed": False,
            "status": "failed",
            "reason": "Interrupted",
        }
        raise
    finally:
        report["requested_checks"] = ["peer", "kernel_faults", "identity"]
        for check in report["requested_checks"]:
            report["checks"].setdefault(
                check, {"passed": False, "status": "not_tested"}
            )
        q._finish(report)
        report["elapsed_seconds"] = timeout - max(0, deadline - time.monotonic())
        for path in (Path(report["result_file"]), directory / "latest.json"):
            cmp_driver.trusted(path)
            write_json(path, report, mode=0o644)
    return report


def show(pci: str, *, root: Path = ROOT) -> dict:
    pci = normalize_bdf(pci)
    document = read_json(Path(root) / pci / "latest.json")
    try:
        if (
            not isinstance(document, dict)
            or document.get("schema") != SCHEMA
            or document.get("pci") != pci
            or document.get("requested_checks") != ["peer", "kernel_faults", "identity"]
            or not isinstance(document.get("checks"), dict)
            or any(not isinstance(row, dict) for row in document["checks"].values())
        ):
            raise ValueError("invalid saved peer check")
        previous = document.get("passed"), document.get("status")
        q._finish(document)
        if previous != (document["passed"], document["status"]):
            raise ValueError("saved outcome contradicts its checks")
        if document["passed"]:
            q.validate_peer(
                document["checks"]["peer"], pci, document["peer"], require_writes=True
            )
    except (ValueError, KeyError, TypeError) as error:
        raise HostError(f"Missing or invalid saved peer evidence: {error}") from error
    return document
