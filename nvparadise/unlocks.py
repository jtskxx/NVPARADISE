"""Read-only inventory of implemented Tensor/CMP controls and their limits."""

from __future__ import annotations

from . import cmp100
from .cmp_profiles import CMP_BY_ID, CMP_PROFILES, select_profile
from .gpu_profiles import (
    PROFILES_BY_ID,
    PROFILES_BY_KEY,
    TENSOR_PROFILES,
    nvidia_devices,
)
from .gpus.catalog import RESEARCH_MODELS
from .host import HostError

RESEARCH = (
    *RESEARCH_MODELS,
    {
        "name": "Unlisted/mobile GPUs and RTX 50-series",
        "device_ids": [],
        "installable": False,
        "reason": "No reviewed Tensor unlock backend in this release; do not reuse a different GPU profile",
    },
)


def catalog(devices: list[dict] | None = None, *, include_all: bool = False) -> dict:
    devices = nvidia_devices() if devices is None else devices
    result = {"status": "unlock-catalog", "scope": "Tensor and CMP", "devices": []}
    for device in devices:
        item = {
            "pci": device["pci"],
            "name": device["name"],
            "device": device["device"],
            "subsystem": device.get("subsystem", "unknown"),
            "installable": False,
        }
        tensor = PROFILES_BY_ID.get(device["device"])
        candidate = PROFILES_BY_KEY.get(device.get("profile"))
        if (
            tensor is None
            and candidate
            and candidate.manual_only
            and device["device"] in candidate.device_ids
        ):
            tensor = candidate
        cmp = CMP_BY_ID.get(device["device"])
        if tensor:
            item.update(
                installable=True,
                profile=tensor.key,
                evidence=tensor.evidence,
                control=f"nvparadise tensor enable --gpu {tensor.key} --pci {device['pci']}",
                features=(
                    ["FP16 Tensor issue rate"]
                    if tensor.backend == "turing"
                    else ["FP16/BF16/TF32 Tensor issue rate"]
                    + (
                        ["FP8 Tensor issue rate"]
                        if tensor.key.startswith("rtx40")
                        else []
                    )
                ),
                note="Exact PCI targets are selected independently on multi-GPU rigs. INT8 gain is not promised; benchmark before and after.",
            )
            if tensor.manual_only:
                item.update(
                    manual_only=True,
                    note="Explicit laptop selection; model-specific PCI, firmware, saved DMI, AC and persistent Runtime D3 checks apply before arming",
                )
        elif device["device"] in cmp100.IDS:
            item.update(
                profile="cmp100",
                features=[
                    "Tensor issue rate",
                    "PCIe Gen2 (default)",
                    "PCIe Gen3 (optional, fuse-dependent)",
                ],
                driver_versions=[cmp100.DRIVER],
                evidence="Hardware qualification pending",
                note=f"Dedicated CMP100 NVIDIA rig; kernel {cmp100.KERNEL}, reviewed VBIOS and stock GV100 firmware required",
                benchmark="Volta is not supported by the built-in benchmark; use an external SM70 workload",
            )
            try:
                cmp100.select(devices)
                item.update(installable=True, control="nvparadise cmp100 enable")
            except HostError as error:
                item["reason"] = str(error)
        elif cmp:
            item.update(
                profile=cmp.key,
                evidence=cmp.evidence,
                features=list(cmp.features),
                driver_versions=list(cmp.versions),
                benchmark="FP16/BF16/INT8"
                if cmp.key in {"cmp90hx", "cmp170hx"}
                else "FP16/INT8 on SM75 Turing",
            )
            try:
                select_profile(cmp.key, devices)
                item.update(
                    installable=True,
                    control=f"nvparadise driver install --gpu {cmp.key}",
                )
            except HostError as error:
                item["reason"] = str(error)
            if cmp.key == "cmp170hx":
                item["note"] = (
                    "ECC is a separate opt-in: nvparadise ecc enable. Correction has not been tested."
                )
        else:
            research = next(
                (p for p in RESEARCH if device["device"] in p["device_ids"]), None
            )
            item["reason"] = (
                research["reason"]
                if research
                else "No reviewed Tensor/CMP unlock for this exact PCI ID"
            )
        result["devices"].append(item)
    if include_all:
        result["tensor_profiles"] = [
            {
                "profile": p.key,
                "name": p.name,
                "device_ids": list(p.device_ids),
                "backend": p.backend,
                "evidence": p.evidence,
            }
            for p in TENSOR_PROFILES
        ]
        result["cmp_profiles"] = [
            {
                "profile": p.key,
                "name": p.name,
                "device_ids": [p.device],
                "subsystems": list(p.subsystems),
                "driver_versions": list(p.versions),
                "features": list(p.features),
                "evidence": p.evidence,
            }
            for p in CMP_PROFILES
        ]
        result["cmp_profiles"].append(
            {
                "profile": "cmp100",
                "name": "CMP 100-210",
                "device_ids": list(cmp100.IDS),
                "driver_versions": [cmp100.DRIVER],
                "features": ["Tensor", "Gen2 default", "Gen3 optional"],
                "evidence": "Dedicated CMP100 rig, reviewed VBIOS and kernel 6.8.0-138-generic required",
            }
        )
        result["research_only"] = list(RESEARCH)
    result["note"] = (
        "Installable means a matching control exists; installation still checks host prerequisites. "
        "Cold boot and workload validation are required; driver presence does not prove an unlock."
    )
    return result
