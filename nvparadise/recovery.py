"""Block automatic tuning while a native-topology baseline is staged."""

from __future__ import annotations

from .host import HostError


def native_baseline_hold(state: dict, current_boot: str | None) -> dict | None:
    """A staged baseline must never silently resume tuning or forced arming."""
    if "native_baseline" not in state:
        return None
    baseline = state["native_baseline"]
    if (
        not isinstance(baseline, dict)
        or baseline.get("schema") != "nvparadise.native-baseline.v1"
    ):
        raise HostError(
            "invalid native-baseline recovery state; automatic changes are blocked"
        )
    if baseline.get("driver_sm_recovery_disabled") is not True:
        return {
            "status": "native-baseline-incomplete",
            "baseline_pci": baseline.get("pci"),
            "next": (
                "The boot helper was removed, but driver-side SM recovery was not "
                "disabled for this GPU. This is not a native baseline. Correct the "
                "per-device recovery setting before a cold power cycle; automatic "
                "tuning and forced arming remain paused."
            ),
        }
    new_boot = bool(
        current_boot
        and baseline.get("armed_boot_id")
        and current_boot != baseline["armed_boot_id"]
    )
    return {
        "status": "native-baseline-verification-required"
        if new_boot
        else "native-baseline-armed",
        "baseline_pci": baseline.get("pci"),
        "expected_native_sm": baseline.get("expected_native_sm"),
        "targets_by_pci": baseline.get("retained_peer_targets", {}),
        "next": (
            "A new boot was detected; this does not prove a cold power cycle. "
            "Verify the selected GPU's native topology, then run its isolated "
            "CUDA reliability test. Automatic tuning and forced arming remain paused."
            if new_boot
            else "The selected GPU's topology override is removed for the next cold boot; "
            "its live topology has not changed yet. Fully power off and remove GPU "
            "power, then boot and reconnect for the isolated native-baseline test. "
            "Other GPUs retain their recorded live targets, not a new qualification."
        ),
    }
