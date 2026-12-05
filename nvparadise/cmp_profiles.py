"""Exact CMP driver targets; independent of consumer Tensor and SM tuning."""

from __future__ import annotations

from .gpu_profiles import nvidia_devices
from .gpus.catalog import CMP_BY_ID, CMP_BY_KEY, CMP_PROFILES
from .gpus.models import CMPProfile
from .host import HostError

__all__ = ["CMPProfile", "CMP_PROFILES", "CMP_BY_KEY", "CMP_BY_ID", "select_profile"]


def select_profile(key: str | None = None, devices: list[dict] | None = None) -> str:
    """One system-wide NVIDIA module set; never silently mix CMP patch families."""
    if key is not None and key not in CMP_BY_KEY:
        raise HostError(f"unknown CMP driver profile: {key}")
    devices = nvidia_devices() if devices is None else devices
    cards = [d for d in devices if d.get("device") in CMP_BY_ID]
    families = {CMP_BY_ID[d["device"]].key for d in cards}
    if len(families) > 1:
        raise HostError(
            "mixed CMP driver families are not qualified; one profile per host is supported"
        )
    if not families or (key is not None and key not in families):
        raise HostError("no supported CMP GPU detected")
    selected = key or next(iter(families))
    profile = CMP_BY_KEY[selected]
    for card in cards:
        if profile.subsystems and card.get("subsystem") not in profile.subsystems:
            raise HostError(
                f"{profile.name} board {card['pci']} has unsupported subsystem "
                f"{card.get('subsystem', 'unknown')}; expected {', '.join(profile.subsystems)}"
            )
    return selected
