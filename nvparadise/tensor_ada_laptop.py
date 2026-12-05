"""Manual platform qualification for reported AD106 RTX 4070 laptops."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

from .gpu_profiles import (
    ADA_LAPTOP_PLATFORMS,
    ADA_LAPTOP_PROFILE,
    DMI_FIELDS,
    PROFILES_BY_KEY,
    ada_laptop_candidate,
    dmi_identity,
)
from .host import HostError, run
from .tensor_mobile import POWER_OPTION, power_option_disabled

PROFILE = ADA_LAPTOP_PROFILE
EVIDENCE = PROFILES_BY_KEY[PROFILE].evidence


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def validate_record(record: dict, device: str | None = None) -> None:
    if (
        not isinstance(record, dict)
        or set(record) != {"device", "subsystem", "vbios", "dmi"}
        or record.get("device") not in ADA_LAPTOP_PLATFORMS
        or (device is not None and record["device"] != device)
        or not isinstance(record.get("subsystem"), str)
        or not isinstance(record.get("vbios"), str)
        or not isinstance(record.get("dmi"), dict)
        or set(record["dmi"]) != set(DMI_FIELDS)
        or not ada_laptop_candidate(
            record["device"], record["subsystem"], record["dmi"]
        )
        or re.fullmatch(r"[0-9A-F]{2}(?:\.[0-9A-F]{2}){4}", record["vbios"]) is None
        or (
            "vbios" in ADA_LAPTOP_PLATFORMS[record["device"]]
            and record["vbios"] != ADA_LAPTOP_PLATFORMS[record["device"]]["vbios"]
        )
    ):
        raise HostError("invalid RTX 4070 Laptop Tensor platform identity")


def qualify(
    device: dict,
    *,
    dmi_root: Path = Path("/sys/class/dmi/id"),
    proc_root: Path = Path("/proc"),
    sys_root: Path = Path("/sys"),
) -> dict:
    dmi = dmi_identity(dmi_root)
    pci_id = device.get("device")
    subsystem = device.get("subsystem")
    if not ada_laptop_candidate(pci_id, subsystem, dmi):
        raise HostError("RTX 4070 Laptop requires a reported MSI or ASUS platform")
    if device.get("driver") != "nvidia":
        raise HostError(
            "load the NVIDIA driver to verify laptop firmware and power policy"
        )
    result = run(
        [
            "nvidia-smi",
            "-i",
            device["pci"],
            "--query-gpu=vbios_version",
            "--format=csv,noheader,nounits",
        ]
    )
    vbios = result.stdout.strip().upper()
    record = {"device": pci_id, "subsystem": subsystem, "vbios": vbios, "dmi": dmi}
    validate_record(record, pci_id)
    if not power_option_disabled(_read(proc_root / "cmdline")):
        raise HostError(
            "RTX 4070 Laptop requires persistent boot option "
            + POWER_OPTION
            + "; reboot before enabling"
        )
    power = _read(proc_root / "driver/nvidia/gpus" / device["pci"] / "power")
    if re.search(r"^Runtime D3 status:\s*Disabled\s*$", power, re.M) is None:
        raise HostError("RTX 4070 Laptop requires NVIDIA Runtime D3 status Disabled")
    mains = [
        supply
        for supply in (sys_root / "class/power_supply").glob("*")
        if _read(supply / "type") == "Mains"
    ]
    if not any(_read(supply / "online") == "1" for supply in mains):
        raise HostError("RTX 4070 Laptop requires connected AC power")
    return record


def boot_guard(pci: str, record: dict) -> str:
    """Verify the saved PCI and system identity before the laptop module loads."""
    validate_record(record)
    device = record["device"]
    subsystem_vendor, subsystem_device = record["subsystem"].split(":")
    checks = [
        f'[ "$(cat /sys/bus/pci/devices/{pci}/subsystem_vendor 2>/dev/null)" = 0x{subsystem_vendor} ]',
        f'[ "$(cat /sys/bus/pci/devices/{pci}/subsystem_device 2>/dev/null)" = 0x{subsystem_device} ]',
    ]
    checks.extend(
        f'{{ laptop_dmi=""; read -r laptop_dmi 2>/dev/null < /sys/class/dmi/id/{field}; '
        f'[ "$laptop_dmi" = {shlex.quote(record["dmi"][field])} ]; }}'
        for field in DMI_FIELDS
    )
    return (
        "laptop_ok=1\n"
        + "\n".join(check + " || laptop_ok=0" for check in checks)
        + '''
laptop_power_options=""
for option in $(cat /proc/cmdline); do
    case "$option" in nvidia.NVreg_DynamicPowerManagement=*)
        laptop_power_options="${laptop_power_options}${option} ";;
    esac
done
[ "$laptop_power_options" = "'''
        + POWER_OPTION
        + """ " ] || laptop_ok=0
laptop_ac=0
for supply in /sys/class/power_supply/*; do
    [ "$(cat "$supply/type" 2>/dev/null)" = Mains ] || continue
    [ "$(cat "$supply/online" 2>/dev/null)" = 1 ] && laptop_ac=1
done
[ "$laptop_ac" = 1 ] || laptop_ok=0
if [ "$laptop_ok" = 1 ]; then
    add_card """
        + pci
        + " "
        + device
        + """
else
    echo "nvparadise_tensor: """
        + pci
        + """ laptop identity or power prerequisites changed; skipped" > /dev/kmsg
fi
"""
    )
