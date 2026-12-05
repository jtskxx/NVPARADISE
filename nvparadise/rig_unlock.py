"""Discover and stage compatible Tensor/CMP unlocks for a whole rig."""

from __future__ import annotations

import copy
import hashlib
import json

from . import cmp100, cmp_driver, ecc, p2p, tensor, unlocks
from .cmp_profiles import CMP_BY_ID, CMP_BY_KEY, select_profile
from .files import FileError
from .gpu_profiles import PROFILES_BY_ID, PROFILES_BY_KEY, nvidia_devices
from .host import HostError

POWER_CYCLE = "Power off and on after applying unlocks."
SM_TUNING_AFTER_POWER_CYCLE = (
    "Then run this same command again: SM tuning continues automatically."
)

# Steps of the one-command CMP 170HX flow, in order.
STAGE = "stage"
POWER_CYCLE_FIRST = "power-cycle"
TUNE = "tune"
COMPLETE = "complete"


def campaign_booted(state: dict, current_boot: str | None) -> bool:
    """True when an SM campaign was armed on an earlier boot and is unfinished.

    An armed campaign leaves the NVIDIA module unloaded until ``start`` loads it
    after the power cycle, so a missing module must not read as "still waiting
    for the maintained driver to boot".
    """
    campaign = state.get("auto_tune")
    armed = state.get("armed_boot_id")
    return (
        isinstance(campaign, dict)
        and campaign.get("complete") is not True
        and isinstance(armed, str)
        and bool(current_boot)
        and armed != current_boot
    )


def tuning_phase(
    driver: dict,
    campaign: dict | None,
    plan_result: dict,
    *,
    booted_since_armed: bool = False,
) -> str:
    """Where the one-command CMP 170HX flow stands for this rig.

    ``driver`` is ``cmp_driver.status()`` and ``campaign`` the saved automatic SM
    tuning campaign. The maintained driver (and anything else the plan still has
    to stage) comes first, then the power cycle that loads it, then SM tuning.
    ``booted_since_armed`` says an unfinished campaign was armed on an earlier
    boot: the unloaded module is then expected and tuning continues.
    """
    if (
        plan_result.get("pending_stage")
        or driver.get("profile") != "cmp170hx"
        or driver.get("changed_files")
        or driver.get("pending_recovery")
    ):
        return STAGE
    if driver.get("reboot_required") and not booted_since_armed:
        return POWER_CYCLE_FIRST
    if isinstance(campaign, dict) and campaign.get("complete") is True:
        return COMPLETE
    return TUNE


def plan(
    devices: list[dict] | None = None,
    *,
    tensor_paths=tensor.PATHS,
    driver_paths=cmp_driver.PATHS,
    cmp100_paths=cmp100.PATHS,
    enable_ecc=False,
) -> dict:
    """Read-only plan. Host build prerequisites are checked when applying it."""
    devices = nvidia_devices() if devices is None else devices
    devices = sorted(devices, key=lambda item: item["pci"])
    tensor_state = tensor.load_state(tensor_paths)
    driver_state = cmp_driver.load_state(driver_paths)
    cmp100_state = cmp100.load_state(cmp100_paths)
    result = {
        "cmp100_targets": [],
        "ecc": bool(enable_ecc),
        "p2p": False,
        "pending_stage": False,
        "sm_tuning": None,
        "status": "rig-unlock-plan",
        "devices": [],
        "tensor_targets": [],
        "cmp_profile": None,
        "blockers": [],
        "notes": [],
    }
    cards = copy.deepcopy(tensor_state["cards"])
    # P2P joins the CMP 170HX driver unlock once the rig has a pair of cards.
    p2p_pair = sum(d["device"] == "2082" for d in devices) >= 2
    stage_p2p = p2p_pair and not driver_state.get("p2p")
    if tensor_paths.journal.exists():
        result["blockers"].append(
            "Tensor recovery is pending; complete tensor disable before applying a rig plan"
        )
    if driver_paths.journal.exists():
        result["blockers"].append(
            "CMP driver recovery is pending; complete driver rollback before applying a rig plan"
        )
    if cmp100_paths.journal.exists() or (cmp100_paths.runtime / "in-progress").exists():
        result["blockers"].append(
            "CMP100 recovery is pending; restore firmware/configuration before applying a rig plan"
        )
    for device in devices:
        pci, device_id = device["pci"], device["device"]
        row = {
            "pci": pci,
            "name": device["name"],
            "device": device_id,
            "subsystem": device.get("subsystem", "unknown"),
            "action": "skip",
        }
        profile = PROFILES_BY_ID.get(device_id)
        cmp = CMP_BY_ID.get(device_id)
        existing = cards.get(pci)
        if existing and existing["device"] != device_id:
            result["blockers"].append(
                f"{pci}: GPU identity differs from the configured Tensor target; remove its old setting first"
            )
        if profile:
            target = {"pci": pci, "device": device_id, "profile": profile.key}
            result["tensor_targets"].append(target)
            row.update(
                action="tensor",
                profile=profile.key,
                evidence=profile.evidence,
                reason="Keep existing Tensor target"
                if existing
                else "Enable Tensor unlock at next cold boot",
            )
            cards.setdefault(pci, {"device": device_id, "profile": profile.key})
        elif device_id in cmp100.IDS:
            result["cmp100_targets"].append(
                {
                    "pci": pci,
                    "device": device_id,
                    "subsystem": device.get("subsystem", "unknown"),
                }
            )
            row.update(
                action="cmp100",
                profile="cmp100",
                reason="Enable Tensor and PCIe Gen2; requires driver 550.163.01",
            )
        elif cmp:
            row.update(
                action="cmp",
                profile=cmp.key,
                evidence=cmp.evidence,
                reason="Stage the shared "
                + cmp.name
                + " driver: "
                + ", ".join(cmp.features),
            )
            if cmp.key == "cmp170hx":
                row["reason"] = (
                    "Enable compute, memory and P2P"
                    if stage_p2p
                    else "Enable compute and memory; P2P is already on"
                    if p2p_pair
                    else "Enable compute and memory"
                )
        else:
            research = next(
                (p for p in unlocks.RESEARCH if device_id in p["device_ids"]), None
            )
            row["reason"] = (
                research["reason"]
                if research
                else "No supported Tensor/CMP unlock for this PCI ID"
            )
            manual = PROFILES_BY_KEY.get(device.get("profile"))
            if manual and manual.manual_only:
                row.update(
                    profile=manual.key,
                    reason="Exact laptop profile requires explicit per-card Tensor enable and platform/power qualification",
                )
        result["devices"].append(row)
    try:
        tensor.card_backends(cards)
    except HostError as error:
        result["blockers"].append(str(error))
    if any(row["action"] == "cmp" for row in result["devices"]):
        unreviewed = [
            row["pci"]
            for row in result["devices"]
            if row["action"] in {"skip", "cmp100"}
        ]
        if unreviewed:
            result["blockers"].append(
                "The CMP driver replaces the system-wide NVIDIA stack; driver compatibility "
                "is unreviewed for companion GPUs at " + ", ".join(unreviewed)
            )
        try:
            result["cmp_profile"] = select_profile(devices=devices)
            if (
                driver_state["files"]
                and driver_state.get("profile", "cmp170hx") != result["cmp_profile"]
            ):
                result["blockers"].append(
                    "Roll back the installed CMP driver before selecting a different family"
                )
        except HostError as error:
            result["blockers"].append(str(error))
        result["p2p"] = result["cmp_profile"] == "cmp170hx" and stage_p2p
    if result["cmp100_targets"]:
        try:
            cmp100.select(devices)
        except HostError as error:
            result["blockers"].append(str(error))
        if driver_state["files"] or tensor_state["cards"]:
            result["blockers"].append(
                "Remove the existing Tensor/open-driver configuration before using the separate CMP100 workflow"
            )
    elif cmp100_state["enabled"]:
        result["blockers"].append(
            "Disable the existing CMP100 boot workflow before staging other GPU backends"
        )
    if enable_ecc:
        if result["cmp_profile"] != "cmp170hx":
            result["blockers"].append(
                "--ecc requires the maintained CMP170 10 GB profile"
            )
        result["notes"].append("ECC correction has not been tested")
    retained = sorted(set(tensor_state["cards"]) - {d["pci"] for d in devices})
    if retained:
        result["notes"].append(
            "Existing settings for absent GPUs are retained: " + ", ".join(retained)
        )
    if result["cmp_profile"]:
        *earlier, last = CMP_BY_KEY[result["cmp_profile"]].versions
        result["notes"].append(
            "Needs NVIDIA userspace and firmware "
            + (", ".join(earlier) + " or " if earlier else "")
            + last
        )
    result["pending_stage"] = bool(
        any(
            target["pci"] not in tensor_state["cards"]
            for target in result["tensor_targets"]
        )
        or result["p2p"]
        or (enable_ecc and not driver_state.get("ecc"))
    )
    result["notes"].append(POWER_CYCLE)
    if result["cmp_profile"] == "cmp170hx":
        result["sm_tuning"] = (
            "Included: after the power cycle, permanent DSOV repair records and "
            "automatic SM tuning (confirmed once, now)"
        )
        if result["p2p"]:
            result["notes"].append("Then verify P2P: sudo nvparadise p2p verify")
        result["notes"].append(SM_TUNING_AFTER_POWER_CYCLE)
    result["fingerprint"] = hashlib.sha256(
        json.dumps(
            {
                "inventory": [
                    (d["pci"], d["device"], d.get("subsystem", "unknown"))
                    for d in devices
                ],
                "tensor_state": tensor_state,
                "driver_state": driver_state,
                "cmp100_state": cmp100_state,
                "ecc": bool(enable_ecc),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    return result


def apply(
    expected: dict,
    *,
    tensor_paths=tensor.PATHS,
    driver_paths=cmp_driver.PATHS,
    cmp100_paths=cmp100.PATHS,
) -> dict:
    """Caller holds operation_lock; each published component keeps its own journal."""
    current = plan(
        tensor_paths=tensor_paths,
        driver_paths=driver_paths,
        cmp100_paths=cmp100_paths,
        enable_ecc=expected.get("ecc", False),
    )
    if current["fingerprint"] != expected["fingerprint"]:
        raise HostError(
            "GPU inventory or unlock configuration changed after the preview; detect the rig again"
        )
    if current["blockers"]:
        raise HostError(
            "Automatic unlock is blocked: " + "; ".join(current["blockers"])
        )
    result = {
        **current,
        "status": "rig-unlock-result",
        "completed": [],
        "failed": None,
        "reboot_required": False,
    }
    if (
        not current["tensor_targets"]
        and not current["cmp_profile"]
        and not current["cmp100_targets"]
    ):
        result["notes"].append("No compatible GPUs to unlock; no changes made")
        return result
    phase = "preparation"
    try:
        # Check both host environments before either expensive preparation starts.
        if current["cmp_profile"]:
            cmp_driver.preflight(driver_paths, building=True)
        if current["tensor_targets"]:
            tensor._preflight(tensor_paths, enabling=True)
        volta = (
            cmp100.prepare(paths=cmp100_paths) if current["cmp100_targets"] else None
        )
        driver = (
            cmp_driver.prepare_install(
                paths=driver_paths, profile=current["cmp_profile"]
            )
            if current["cmp_profile"]
            else None
        )
        targets = (
            tensor.prepare_enable_many(current["tensor_targets"], tensor_paths)
            if current["tensor_targets"]
            else None
        )
        # Detect hot-plug or configuration edits during long module builds.
        fresh = plan(
            tensor_paths=tensor_paths,
            driver_paths=driver_paths,
            cmp100_paths=cmp100_paths,
            enable_ecc=expected.get("ecc", False),
        )
        if fresh["fingerprint"] != current["fingerprint"] or fresh["blockers"]:
            raise HostError(
                "GPU inventory or configuration changed during preparation; detect the rig again"
            )
        if volta:
            phase = "CMP100 boot configuration"
            cmp100.publish(volta)
            result["completed"].append("CMP100 Tensor + Gen2")
            result["reboot_required"] = True
        if driver:
            phase = "CMP driver publication"
            cmp_driver.publish_install(driver)
            result["completed"].append("CMP driver: " + current["cmp_profile"])
            result["reboot_required"] = True
        if current["p2p"]:
            phase = "CMP170 P2P configuration"
            p2p.set_enabled(True, driver_paths)
            result["completed"].append("CMP170 P2P")
        if targets:
            phase = "Tensor boot configuration"
            tensor.publish_enable_many(targets)
            result["completed"].append(
                f"Tensor targets: {len(current['tensor_targets'])}"
            )
            result["reboot_required"] = True
        if current["ecc"]:
            phase = "CMP170 ECC configuration"
            ecc.set_enabled(True, driver_paths)
            result["completed"].append("CMP170 ECC")
            result["reboot_required"] = True
    except (HostError, FileError, OSError, ValueError, KeyboardInterrupt) as error:
        result["failed"] = f"{phase}: {str(error) or 'Interrupted'}"
        result["notes"].append("Completed settings are retained.")
        result["notes"].append(
            "Check status and finish pending recovery before powering off."
        )
        return result
    # Follow-up steps for CMP 170HX stay after the power cycle they depend on.
    notes = result["notes"]
    notes.insert(notes.index(POWER_CYCLE) + 1, "Check GPU status after power-on.")
    return result
