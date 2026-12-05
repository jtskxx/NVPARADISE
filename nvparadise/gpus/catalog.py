"""Load the shipped GPU records and build the command and diagnostic lookups."""

from __future__ import annotations

import json
from importlib.resources import files

from .models import (
    ADA_LAPTOP_PROFILE,
    CMP_DRIVER_KEYS,
    MODEL_KEYS_BY_SERIES,
    OMEN_PROFILE,
    TENSOR_KEYS_BY_SERIES,
    CMPProfile,
    GPUProfile,
)

_ROOT = files(__package__)
_MODELS = {
    key: json.loads((_ROOT / series / key / "profile.json").read_text(encoding="utf-8"))
    for series, keys in MODEL_KEYS_BY_SERIES.items()
    for key in keys
}


def _tensor_profile(key: str) -> GPUProfile:
    data = _MODELS[key]["tensor"]
    return GPUProfile(
        key=key,
        name=data["name"],
        device_ids=tuple(data["device_ids"]),
        evidence=data["evidence"],
        backend=data["backend"],
        manual_only=data.get("manual_only", False),
    )


def _cmp_profile(key: str) -> CMPProfile:
    data = _MODELS[key]["cmp_driver"]
    return CMPProfile(
        key=key,
        name=data["name"],
        device=data["device"],
        versions=tuple(data["versions"]),
        subsystems=tuple(data["subsystems"]),
        features=tuple(data["features"]),
        markers=tuple(marker.encode("ascii") for marker in data["markers"]),
        evidence=data["evidence"],
    )


TENSOR_PROFILES = tuple(
    _tensor_profile(key) for keys in TENSOR_KEYS_BY_SERIES.values() for key in keys
)
PROFILES_BY_KEY = {profile.key: profile for profile in TENSOR_PROFILES}
# Manual laptop qualification must never enter the automatic PCI allowlist.
PROFILES_BY_ID = {
    device_id: profile
    for profile in TENSOR_PROFILES
    if not profile.manual_only
    for device_id in profile.device_ids
}
OMEN_SUBSYSTEM = _MODELS[OMEN_PROFILE]["platform"]["subsystem"]
OMEN_VBIOS = _MODELS[OMEN_PROFILE]["platform"]["vbios"]
ADA_LAPTOP_PLATFORMS = _MODELS[ADA_LAPTOP_PROFILE]["platforms"]
BENCHMARK_PLATFORMS = {
    (platform["device"], platform["subsystem"]): platform
    for model in _MODELS.values()
    if (platform := model.get("benchmark_platform"))
}

CMP_PROFILES = tuple(_cmp_profile(key) for key in CMP_DRIVER_KEYS)
CMP_BY_KEY = {profile.key: profile for profile in CMP_PROFILES}
CMP_BY_ID = {profile.device: profile for profile in CMP_PROFILES}
CMP_NAMES_BY_ID = {
    **{profile.device: profile.name for profile in CMP_PROFILES},
    **{
        device: name
        for model in _MODELS.values()
        for device, name in model.get("inventory_names", {}).items()
    },
}
CMP100_DEVICE_IDS = tuple(_MODELS["cmp100"]["cmp100"]["device_ids"])
CMP100_VBIOS = _MODELS["cmp100"]["cmp100"]["vbios"]
RESEARCH_MODELS = tuple(
    model["research"] for model in _MODELS.values() if "research" in model
)

# The EFI status listing has its own published order, including both RTX 3080 variants.
_EFI_DISPLAY_ORDER = (
    "1e81",
    "1f03",
    "1e89",
    "2206",
    "2204",
    "2208",
    "2216",
    "2482",
    "2489",
    "2684",
    "2702",
    "2704",
    "2705",
    "2709",
    "2783",
    "2803",
    "2805",
    "2882",
    "25a2",
)
_efi = {
    device: entry
    for model in _MODELS.values()
    for device, entry in model.get("efi", {}).items()
}
EFI_PROFILES = {device: _efi[device] for device in _EFI_DISPLAY_ORDER}

GA100_IDS = frozenset(
    device for model in _MODELS.values() for device in model.get("ga100_ids", ())
)
PEER_IDS = GA100_IDS.union(
    device for model in _MODELS.values() for device in model.get("peer_ids", ())
)
