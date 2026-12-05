"""Managed, default-off CMP50 early Gen2 retrain for PEX8747 downstream ports."""

from __future__ import annotations

import re
from pathlib import Path

from . import cmp_driver as driver
from . import operations
from .cmp_profiles import CMP_BY_KEY, select_profile
from .gpu_profiles import nvidia_devices
from .host import HostError, boot_id, require_secure_boot_disabled, run

PARAMETER = "NVreg_NVParadiseCmp50PlxGen2"
VERSION = "610.43.03"
PROFILE = "cmp50hx"
SYSFS = Path("/sys/bus/pci/devices")
PCI_ADDRESS = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")


def inventory(devices: list[dict] | None = None, sysfs: Path = SYSFS) -> list[dict]:
    """Read endpoint and immediate-parent identities; never change PCI config."""
    rows = []
    profile = CMP_BY_KEY[PROFILE]
    for card in nvidia_devices() if devices is None else devices:
        if card.get("device") != profile.device:
            continue
        row = {
            "pci": card["pci"],
            "subsystem": card.get("subsystem", "unknown"),
            "eligible": False,
            "upstream": "unknown",
            "link_speed": "unknown",
            "link_width": "unknown",
        }
        rows.append(row)
        if not PCI_ADDRESS.fullmatch(card["pci"]):
            continue
        try:
            endpoint = (sysfs / card["pci"]).resolve(strict=True)
            parent = endpoint.parent
            if not PCI_ADDRESS.fullmatch(parent.name):
                continue
            row["upstream"] = parent.name
            vendor = (parent / "vendor").read_text().strip().lower()
            device = (parent / "device").read_text().strip().lower()
            bridge_class = (parent / "class").read_text().strip().lower()
            row["upstream_device"] = (
                vendor.removeprefix("0x") + ":" + device.removeprefix("0x")
            )
            row["eligible"] = card.get("subsystem") in profile.subsystems and (
                vendor,
                device,
                bridge_class,
            ) == ("0x10b5", "0x8747", "0x060400")
            for key, name in (
                ("link_speed", "current_link_speed"),
                ("link_width", "current_link_width"),
            ):
                try:
                    row[key] = (endpoint / name).read_text().strip()
                except OSError:
                    pass
        except (OSError, RuntimeError):
            pass
    return rows


def available(paths: driver.DriverPaths = driver.PATHS) -> bool:
    state = driver.load_state(paths)
    return (
        state.get("profile") == PROFILE
        and state.get("version") == VERSION
        and bool(state["kernels"])
        and all(
            item.get("pcie_plx_gen2") == "available-default-off"
            and item.get("profile") == PROFILE
            and item.get("version") == VERSION
            for item in state["kernels"].values()
        )
    )


def _options() -> list[str]:
    return [
        line.strip()
        for line in run(["modprobe", "--showconfig"]).stdout.splitlines()
        if "NVParadiseCmp50PlxGen2" in line
    ]


@operations.staged("Updating CMP50 PLX Gen2 setting", animation="driver")
def set_enabled(enabled: bool, paths: driver.DriverPaths = driver.PATHS) -> dict:
    driver.preflight(paths)
    driver.recover(paths)
    state = driver.load_state(paths)
    cards = []
    if enabled:
        devices = nvidia_devices()
        select_profile(PROFILE, devices)
        cards = [row["pci"] for row in inventory(devices) if row["eligible"]]
        if not cards:
            raise HostError(
                "PLX Gen2 requires a supported CMP50 board behind an immediate PEX8747 bridge"
            )
        if not available(paths):
            raise HostError(
                "install/rebuild the maintained CMP50 610.43.03 driver with PLX Gen2 support first"
            )
        driver.installed_version({"sources": {VERSION: {}}})
        report = driver.status(paths)
        if report["changed_files"] or report["pending_recovery"]:
            raise HostError(
                "repair the maintained driver installation before enabling PLX Gen2"
            )
        if set(driver.boot_kernels()) - set(state["kernels"]):
            raise HostError(
                "install the PLX-capable driver for every boot kernel first"
            )
        require_secure_boot_disabled()
    line = f"options nvidia {PARAMETER}=1"
    matching = _options()
    owned = str(paths.pcie_config) in state["files"] and paths.pcie_config.is_file()
    if (
        len(matching) > 1
        or any(option != line for option in matching)
        or matching
        and not owned
    ):
        raise HostError(
            "PLX Gen2 options exist outside this managed setting; reconcile them first"
        )
    if (
        not enabled
        and not state.get("pcie_plx_gen2")
        and not paths.pcie_config.exists()
    ):
        return {"status": "pcie-disabled", "setting": "PLX Gen2 is already disabled"}
    state.update(pcie_plx_gen2=enabled, pcie_boot_id=boot_id(), pcie_cards=cards)
    payload = (
        "# NVParadise optional early retrain; supported CMP50 boards and PEX8747 only.\n"
        + line
        + "\n"
    ).encode()

    def verify():
        if _options() != ([line] if enabled else []):
            raise HostError("PLX Gen2 module configuration readback failed")

    driver.commit(
        {paths.pcie_config: (payload, 0o644) if enabled else None},
        state,
        sorted(state["kernels"]),
        paths,
        verify=verify,
    )
    return {
        "status": "pcie-enabled" if enabled else "pcie-disabled",
        "setting": "Enabled for next cold boot"
        if enabled
        else "Disabled for next cold boot",
        "cards": cards,
        "hardware_qualified": False,
        "reboot_required": True,
        "next": "Power off and on, then check nvparadise pcie status and verify link stability.",
    }


def live_requested() -> bool:
    return driver.module_option_live(PARAMETER, "NVParadiseCmp50PlxGen2")


def status(paths: driver.DriverPaths = driver.PATHS) -> dict:
    state = driver.load_state(paths)
    report = driver.status(paths)
    live = live_requested()
    return {
        "status": "pcie-status",
        "setting": "Enabled for boot"
        if state.get("pcie_plx_gen2")
        else "Disabled for boot",
        "live_requested": live,
        "available": available(paths),
        "cards": inventory(),
        "reboot_required": report["reboot_required"]
        or bool(state.get("pcie_plx_gen2")) != live
        or state.get("pcie_boot_id") == boot_id(),
        "pending_recovery": report["pending_recovery"],
        "changed_files": report["changed_files"],
        "hardware_qualified": False,
        "next": "Observed link speed does not establish workload stability.",
    }
