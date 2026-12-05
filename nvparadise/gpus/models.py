"""Shared profile records for the GPU model catalog."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GPUProfile:
    key: str
    name: str
    device_ids: tuple[str, ...]
    evidence: str
    backend: str = "ampere"
    manual_only: bool = False


@dataclass(frozen=True)
class CMPProfile:
    key: str
    name: str
    device: str
    versions: tuple[str, ...]
    subsystems: tuple[str, ...]
    features: tuple[str, ...]
    markers: tuple[bytes, ...]
    evidence: str


# Keep supported Tensor and CMP driver targets explicit and in public catalog order.
OMEN_PROFILE = "rtx3070ti_laptop_hp_omen"
ADA_LAPTOP_PROFILE = "rtx4070_laptop"
TENSOR_KEYS_BY_SERIES = {
    "rtx20": ("rtx2080ti", "rtx2080", "rtx2070super", "rtx2070"),
    "rtx30": (
        "rtx3090ti",
        "rtx3090",
        "rtx3080ti",
        "rtx3080",
        "rtx3070ti",
        OMEN_PROFILE,
        "rtx3070",
        "rtx3060ti",
        "rtx3060",
        "rtx3050",
        "rtx3050_6gb",
    ),
    "rtx40": (
        "rtx4090d",
        "rtx4080",
        "rtx4070ti",
        "rtx4070super",
        "rtx4070",
        ADA_LAPTOP_PROFILE,
        "rtx4060ti",
        "rtx4060",
        "rtx4090",
        "rtx4070tisuper",
        "rtx4080super",
    ),
}
CMP_DRIVER_KEYS = ("cmp170hx", "cmp40hx", "cmp50hx", "cmp90hx")

# Inventory, EFI, research and diagnostic cards also have a model file.
MODEL_KEYS_BY_SERIES = {
    "rtx20": (
        *TENSOR_KEYS_BY_SERIES["rtx20"],
        "rtx2080super",
        "rtx2060_12gb",
        "rtx2060_ko",
    ),
    "rtx30": (*TENSOR_KEYS_BY_SERIES["rtx30"], "rtx3050_laptop_4gb"),
    "rtx40": (*TENSOR_KEYS_BY_SERIES["rtx40"], "rtx4060_laptop_asus_zenbook"),
    "cmp": (*CMP_DRIVER_KEYS, "cmp170hx_8gb", "cmp100", "cmp30hx"),
    "pascal": ("p104",),
    "datacenter": ("a100",),
}
