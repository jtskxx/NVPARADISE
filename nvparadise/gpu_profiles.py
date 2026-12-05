"""GPU discovery and compatibility exports for the GPU model catalog."""

from __future__ import annotations

import re
from pathlib import Path

from .gpus.catalog import (
    ADA_LAPTOP_PLATFORMS,
    BENCHMARK_PLATFORMS,
    CMP_NAMES_BY_ID,
    OMEN_SUBSYSTEM,
    OMEN_VBIOS,
    PROFILES_BY_ID,
    PROFILES_BY_KEY,
    TENSOR_PROFILES,
)
from .gpus.models import ADA_LAPTOP_PROFILE, OMEN_PROFILE, GPUProfile

DMI_FIELDS = ("sys_vendor", "product_name", "board_name", "bios_version")
(OMEN_DEVICE,) = PROFILES_BY_KEY[OMEN_PROFILE].device_ids
OMEN_EVIDENCE = PROFILES_BY_KEY[OMEN_PROFILE].evidence

__all__ = [
    "GPUProfile",
    "TENSOR_PROFILES",
    "PROFILES_BY_KEY",
    "PROFILES_BY_ID",
    "OMEN_PROFILE",
    "OMEN_DEVICE",
    "OMEN_SUBSYSTEM",
    "OMEN_VBIOS",
    "OMEN_EVIDENCE",
    "ADA_LAPTOP_PROFILE",
    "ADA_LAPTOP_PLATFORMS",
    "DMI_FIELDS",
    "dmi_identity",
    "omen_candidate",
    "nvidia_devices",
    "tensor_devices",
]


def dmi_identity(root: Path = Path("/sys/class/dmi/id")) -> dict[str, str]:
    result = {}
    for field in DMI_FIELDS:
        try:
            result[field] = (root / field).read_text().strip()
        except OSError:
            result[field] = ""
    return result


def omen_candidate(device: str, subsystem: str, dmi: dict) -> bool:
    """Read-only candidate identification; retail model still needs manual selection."""
    return (
        device == OMEN_DEVICE
        and subsystem == OMEN_SUBSYSTEM
        and isinstance(dmi, dict)
        and dmi.get("sys_vendor") == "HP"
        and isinstance(dmi.get("product_name"), str)
        and "omen" in dmi["product_name"].lower()
        and re.search(r"\b16-k", dmi["product_name"], re.I) is not None
        and all(
            isinstance(dmi.get(field), str)
            and 0 < len(dmi[field]) <= 128
            and all(32 <= ord(char) < 127 for char in dmi[field])
            for field in DMI_FIELDS
        )
    )


def ada_laptop_candidate(device: str, subsystem: str, dmi: dict) -> bool:
    """Recognize the two reported RTX 4070 Laptop platforms for manual setup."""
    platform = ADA_LAPTOP_PLATFORMS.get(device)
    if platform is None or not isinstance(subsystem, str) or not isinstance(dmi, dict):
        return False
    if not all(
        isinstance(dmi.get(field), str)
        and 0 < len(dmi[field]) <= 128
        and all(32 <= ord(char) < 127 for char in dmi[field])
        for field in DMI_FIELDS
    ):
        return False
    if device == "2820":
        return (
            re.search(r"micro-star|\bmsi\b", dmi["sys_vendor"], re.I) is not None
            and "katana 15 b13vgk" in dmi["product_name"].lower()
            and re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{4}", subsystem) is not None
        )
    return (
        subsystem == platform["subsystem"]
        and re.search(r"asus|asustek", dmi["sys_vendor"], re.I) is not None
        and "ga605wi" in dmi["product_name"].lower()
    )


def nvidia_devices(
    sysfs_root: Path = Path("/sys/bus/pci/devices"),
    *,
    dmi_root: Path = Path("/sys/class/dmi/id"),
) -> list[dict[str, str]]:
    """Discover GPUs for measurement without extending any unlock allowlist."""
    devices = []
    if not sysfs_root.is_dir():
        return devices
    for path in sorted(sysfs_root.iterdir()):
        try:
            vendor = (path / "vendor").read_text().strip().lower().removeprefix("0x")
            device_id = (path / "device").read_text().strip().lower().removeprefix("0x")
            device_class = int((path / "class").read_text().strip(), 16)
        except (OSError, ValueError):
            continue
        profile = PROFILES_BY_ID.get(device_id)
        if vendor != "10de" or device_class >> 16 != 3:
            continue
        driver = path / "driver"
        try:
            subsystem = ":".join(
                (path / part).read_text().strip().lower().removeprefix("0x")
                for part in ("subsystem_vendor", "subsystem_device")
            )
        except OSError:
            subsystem = "unknown"
        dmi = dmi_identity(dmi_root) if profile is None else {}
        if (
            profile is None
            and device_id == OMEN_DEVICE
            and omen_candidate(device_id, subsystem, dmi)
        ):
            profile = PROFILES_BY_KEY[OMEN_PROFILE]
        if profile is None and ada_laptop_candidate(device_id, subsystem, dmi):
            profile = PROFILES_BY_KEY[ADA_LAPTOP_PROFILE]
        name = CMP_NAMES_BY_ID.get(device_id, f"NVIDIA GPU (10de:{device_id})")
        platform = BENCHMARK_PLATFORMS.get((device_id, subsystem))
        if platform and dmi:
            vendors = {
                vendor.casefold().rstrip(".") for vendor in platform["dmi_vendors"]
            }
            model_tokens = re.findall(r"[a-z0-9]+", dmi["product_name"].casefold())
            if (
                dmi["sys_vendor"].casefold().rstrip(".") in vendors
                and platform["dmi_model"].casefold() in model_tokens
            ):
                name = platform["name"]
        devices.append(
            {
                "pci": path.name.lower(),
                "vendor": vendor,
                "device": device_id,
                "subsystem": subsystem,
                "profile": profile.key if profile else "",
                "name": profile.name if profile else name,
                "evidence": profile.evidence
                if profile
                else "Benchmark compatibility requires CUDA detection; unlock support is separate",
                "driver": driver.resolve().name if driver.is_symlink() else "unbound",
            }
        )
    return devices


def tensor_devices(
    sysfs_root: Path = Path("/sys/bus/pci/devices"),
    *,
    dmi_root: Path = Path("/sys/class/dmi/id"),
) -> list[dict[str, str]]:
    return [
        device
        for device in nvidia_devices(sysfs_root, dmi_root=dmi_root)
        if device["profile"]
    ]
