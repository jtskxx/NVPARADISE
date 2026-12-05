"""Exact, manually selected laptop qualification for the existing GA104 recipe.

The public report identifies the GPU subsystem and VBIOS, but does not publish
the machine's DMI/BIOS strings. Record those from the selected machine instead
of inventing a system BIOS allowlist. They must remain unchanged at every boot.
No power policy is installed or changed by this module.
VBIOS is checked with the running NVIDIA driver at arming/status; it cannot be
requeried by this pre-driver boot helper. Requalify after GPU firmware changes.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from .gpu_profiles import DMI_FIELDS, dmi_identity
from .gpu_profiles import OMEN_DEVICE as DEVICE
from .gpu_profiles import OMEN_EVIDENCE as EVIDENCE
from .gpu_profiles import OMEN_PROFILE as PROFILE
from .gpu_profiles import OMEN_SUBSYSTEM as SUBSYSTEM
from .gpu_profiles import OMEN_VBIOS as VBIOS
from .gpu_profiles import omen_candidate as matches
from .host import HostError, run
from .tensor_source import allowlist, namespace, replace_exactly_once

if TYPE_CHECKING:
    from .tensor import TensorPaths


__all__ = ["PROFILE", "EVIDENCE"]

POWER_OPTION = "nvidia.NVreg_DynamicPowerManagement=0x00"
REVISION = "4189b17711bd487d9ea4a8ff0055e6d58d19d6d3"
SOURCE_NAME = "gpu-unlock-4189b17.tar.gz"
SOURCE_SHA256 = "f6f3d6078d3f041fa5f8907084d0ce877de73b9536e5ade377e3e6d6ab5f0dbf"
MODULE = "nvparadise_omen_unlock"
PACKAGE = "nvparadise-omen-unlock"
VERSION = "1.0.0.nvp1"
FIRMWARE_PREFIX = "nvparadise-omen-unlock/610.43.03"
KERNEL_PREFIX = "kernel/gpu_unlock/"
OPTIONS_BY_ID = {}
MIN_KERNEL = (6, 1)


def backend_paths(paths: TensorPaths) -> TensorPaths:
    return replace(
        paths,
        backend=paths.backend_mobile,
        cache=paths.cache_mobile,
        source=paths.source_mobile,
        firmware=paths.firmware_mobile,
    )


def adapt(members: dict[str, bytes]) -> dict[str, bytes]:
    """Reuse the reviewed v1.0.0 GA104 recipe with narrower admission/lifecycle."""
    result = dict(members)
    name = KERNEL_PREFIX + "main.c"
    main = allowlist(result[name], (DEVICE,))
    substitutions = {
        b"static bool resume = true;": b"static const bool resume = false;",
        b"module_param(resume, bool, 0644);\n": b"",
        b'MODULE_PARM_DESC(resume, "Unlock the cards again after resume from suspend, which powers them off (default: on)");\n': b"/* Laptop suspend/resume has not been qualified; cold boot is required. */\n",
        b"if (pdev->device == supported_ids[i])": b"if (pdev->device == supported_ids[i] &&\n"
        b"\t\t\t    pdev->subsystem_vendor == 0x103c && pdev->subsystem_device == 0x8a4c)",
        b'all = !strcmp(targets, "all");': b'if (!strcmp(targets, "all"))\n\t\treturn -EINVAL;\n\tall = false;',
    }
    for old, new in substitutions.items():
        main = replace_exactly_once(
            main, old, new, "pinned HP Omen source adaptation mismatch"
        )
    result[name] = main
    return namespace(
        result,
        prefix=KERNEL_PREFIX,
        original="gpu_unlock",
        module=MODULE,
        package=PACKAGE,
        version=VERSION,
        firmware=FIRMWARE_PREFIX,
    )


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def validate_record(record: dict, device: str | None = None) -> None:
    if (
        not isinstance(record, dict)
        or set(record) != {"subsystem", "vbios", "dmi"}
        or record.get("vbios") != VBIOS
        or (device is not None and device != DEVICE)
        or not matches(DEVICE, record.get("subsystem"), record.get("dmi"))
        or set(record["dmi"]) != set(DMI_FIELDS)
    ):
        raise HostError("invalid HP Omen Tensor platform identity")


def power_option_disabled(cmdline: str) -> bool:
    # A duplicate can override the expected value; require one unambiguous token.
    return [
        word
        for word in cmdline.split()
        if word.startswith("nvidia.NVreg_DynamicPowerManagement=")
    ] == [POWER_OPTION]


def qualify(
    device: dict,
    *,
    dmi_root: Path = Path("/sys/class/dmi/id"),
    proc_root: Path = Path("/proc"),
    sys_root: Path = Path("/sys"),
) -> dict:
    """Read-only qualification before installing or arming the laptop target."""
    dmi = dmi_identity(dmi_root)
    if not matches(device.get("device"), device.get("subsystem"), dmi):
        raise HostError(
            "HP Omen Tensor requires the reviewed 24e0/103c:8a4c HP OMEN 16-k platform"
        )
    if device.get("driver") != "nvidia":
        raise HostError(
            "load the NVIDIA driver to verify the laptop VBIOS and Runtime D3 policy first"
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
    if result.stdout.strip().upper() != VBIOS:
        raise HostError("HP Omen Tensor requires reviewed VBIOS " + VBIOS)
    if not power_option_disabled(_read(proc_root / "cmdline")):
        raise HostError(
            "HP Omen Tensor requires persistent boot option "
            + POWER_OPTION
            + "; reboot before enabling"
        )
    power = _read(proc_root / "driver/nvidia/gpus" / device["pci"] / "power")
    if not re.search(r"^Runtime D3 status:\s*Disabled\s*$", power, re.M):
        raise HostError("HP Omen Tensor requires NVIDIA Runtime D3 status Disabled")
    if _read(sys_root / "firmware/acpi/platform_profile") != "performance":
        raise HostError("HP Omen Tensor requires the performance platform profile")
    mains = [
        supply
        for supply in (sys_root / "class/power_supply").glob("*")
        if _read(supply / "type") == "Mains"
    ]
    if not any(_read(supply / "online") == "1" for supply in mains):
        raise HostError("HP Omen Tensor requires connected AC power")
    return {"subsystem": SUBSYSTEM, "vbios": VBIOS, "dmi": dmi}


def boot_guard(pci: str, record: dict) -> str:
    """Fail closed before adding the BDF; no driver, PCI or power writes."""
    validate_record(record)
    checks = [
        f'[ "$(cat /sys/bus/pci/devices/{pci}/subsystem_vendor 2>/dev/null)" = 0x103c ]',
        f'[ "$(cat /sys/bus/pci/devices/{pci}/subsystem_device 2>/dev/null)" = 0x8a4c ]',
    ]
    # read trims surrounding blanks, matching str.strip() in dmi_identity().
    checks.extend(
        f'{{ mobile_dmi=""; read -r mobile_dmi 2>/dev/null < /sys/class/dmi/id/{field}; '
        f'[ "$mobile_dmi" = {shlex.quote(record["dmi"][field])} ]; }}'
        for field in DMI_FIELDS
    )
    # ACPI power supplies may not be exposed this early. In that case skip the
    # target rather than assume AC is connected. Users can inspect the boot log.
    return (
        """mobile_ok=1
"""
        + "\n".join(check + " || mobile_ok=0" for check in checks)
        + '''
mobile_power_options=""
for option in $(cat /proc/cmdline); do
    case "$option" in nvidia.NVreg_DynamicPowerManagement=*)
        mobile_power_options="${mobile_power_options}${option} ";;
    esac
done
[ "$mobile_power_options" = "'''
        + POWER_OPTION
        + """ " ] || mobile_ok=0
[ "$(cat /sys/firmware/acpi/platform_profile 2>/dev/null)" = performance ] || mobile_ok=0
mobile_ac=0
for supply in /sys/class/power_supply/*; do
    [ "$(cat "$supply/type" 2>/dev/null)" = Mains ] || continue
    [ "$(cat "$supply/online" 2>/dev/null)" = 1 ] && mobile_ac=1
done
[ "$mobile_ac" = 1 ] || mobile_ok=0
if [ "$mobile_ok" = 1 ]; then
    add_card """
        + pci
        + " "
        + DEVICE
        + """
else
    echo "nvparadise_tensor: """
        + pci
        + """ mobile identity or power prerequisites changed; skipped" > /dev/kmsg
fi
"""
    )
