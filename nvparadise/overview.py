"""Read-only per-GPU readiness, boot observations and saved performance evidence."""

from __future__ import annotations

import platform
import shutil
from pathlib import Path

from . import (
    benchmark,
    cmp100,
    cmp_driver,
    rig_unlock,
    tensor,
    thermals,
    unlocks,
    workflow,
)
from .cmp_profiles import CMP_BY_ID, CMP_BY_KEY
from .constants import DEFAULT_STATE_PATH
from .files import FileError, read_json
from .gpu_profiles import PROFILES_BY_ID, PROFILES_BY_KEY, nvidia_devices
from .host import HostError, boot_id, normalize_bdf

_ERRORS = (HostError, FileError, OSError, ValueError)


def _label(code: str, label: str) -> dict:
    return {"code": code, "label": label}


def _secure_boot(root: Path = Path("/sys/firmware/efi")) -> dict:
    try:
        if not root.exists():
            return {
                "key": "secure_boot",
                "state": "passed",
                "detail": "Legacy boot; EFI Secure Boot is not active.",
            }
        variables = list((root / "efivars").glob("SecureBoot-*"))
        values = [path.read_bytes() for path in variables]
        if not values or any(len(value) < 5 for value in values):
            raise HostError("EFI Secure Boot state is unavailable")
        if any(value[4] != 0 for value in values):
            return {
                "key": "secure_boot",
                "state": "blocked",
                "detail": "Secure Boot is enabled; managed module signing is unavailable.",
            }
    except _ERRORS as error:
        return {"key": "secure_boot", "state": "unknown", "detail": str(error)}
    return {
        "key": "secure_boot",
        "state": "passed",
        "detail": "Secure Boot is disabled.",
    }


def _host_checks(kind: str) -> list[dict]:
    """Inspect build prerequisites; never invoke a mutating/root-only preflight."""
    checks = [
        {
            "key": "architecture",
            "state": "passed" if platform.machine() == "x86_64" else "blocked",
            "detail": "Managed boot setup requires Linux x86_64.",
        }
    ]
    commands = ["update-initramfs", "unmkinitramfs", "depmod", "modinfo", "modprobe"]
    commands += (
        ["make", "cc", "dkms", "zstd"]
        if kind == "tensor"
        else ["make", "gcc", "systemctl", "busybox", "setpci", "fuser", "nvidia-smi"]
        if kind == "cmp100"
        else ["patch", "make", "gcc", "g++", "ldconfig"]
    )
    missing = [command for command in commands if shutil.which(command) is None]
    checks.append(
        {
            "key": "tools",
            "state": "blocked" if missing else "passed",
            "detail": "Missing tools: " + ", ".join(missing)
            if missing
            else "Required boot/build tools are available.",
        }
    )
    checks.append(_secure_boot())
    try:
        kernels = (
            tensor._boot_kernels() if kind == "tensor" else cmp_driver.boot_kernels()
        )
        missing = [
            kernel
            for kernel in kernels
            if not (Path("/lib/modules") / kernel / "build").is_dir()
        ]
        checks.append(
            {
                "key": "headers",
                "state": "blocked" if missing else "passed",
                "detail": "Missing kernel headers: " + ", ".join(missing)
                if missing
                else "Headers are available for all boot kernels.",
            }
        )
    except _ERRORS as error:
        checks.append({"key": "boot_kernels", "state": "blocked", "detail": str(error)})
    if kind == "tensor":
        available = Path("/usr/share/initramfs-tools/scripts/init-top/udev").is_file()
        checks.append(
            {
                "key": "boot_order",
                "state": "passed" if available else "blocked",
                "detail": "initramfs-tools udev ordering is available."
                if available
                else "The initramfs-tools udev boot script is missing.",
            }
        )
    return checks


def _benchmark_summary(device: dict, supported: bool, *, root: Path) -> dict:
    mode = "unlock" if device.get("profile") in PROFILES_BY_KEY else "configuration"
    result = {
        "mode": mode,
        "baseline": "missing",
        "baseline_label": "No saved baseline",
        "comparison": "missing",
        "comparison_label": "No saved before/after comparison",
        "metrics": [],
        "reasons": [],
    }
    if device["device"] in cmp100.IDS:
        result.update(
            baseline="unsupported",
            baseline_label="External SM70 workload required",
            comparison="unsupported",
            comparison_label="Built-in benchmark does not support Volta",
        )
        return result
    directory = benchmark.comparison_directory(device["pci"], root, mode)
    try:
        before = read_json(directory / "before.json", {})
        after = read_json(directory / "after.json", {})
        if before:
            benchmark.validate_report(before)
            if (
                before["pci"] != device["pci"]
                or before["pci_device"] != device["device"]
                or before["phase"] != "before"
                or before.get("comparison_mode", "unlock") != mode
            ):
                raise ValueError(
                    "Saved baseline belongs to a different GPU or comparison mode"
                )
            issue = benchmark.baseline_issue(
                device["pci"], device["device"], mode=mode, root=root
            )
            result.update(
                baseline="invalid" if issue else "valid",
                baseline_label=issue or "Valid saved baseline",
            )
            if after:
                compared = benchmark.compare(before, after)
                result.update(
                    comparison="comparable"
                    if compared["comparable"]
                    else "incomparable",
                    comparison_label="Saved comparison available"
                    if compared["comparable"]
                    else "Saved results are not comparable",
                    metrics=compared["metrics"],
                    reasons=compared["reasons"],
                    warnings=compared.get("warnings", []),
                )
        elif after:
            result.update(
                comparison="incomplete",
                comparison_label="Saved after result has no baseline",
            )
    except _ERRORS as error:
        result.update(
            baseline="unknown",
            baseline_label="Saved benchmark evidence is unreadable or invalid",
            comparison="unknown",
            comparison_label="Comparison could not be validated",
            reasons=[str(error)],
        )
    if not supported:
        result["note"] = "Benchmark compatibility does not establish unlock support."
    return result


def _tensor_row(row: dict, state: dict | None, report: dict | None) -> None:
    pci = row["pci"]
    card = state["cards"].get(pci) if state is not None else None
    row["configured"] = card is not None if state is not None else None
    if card and card["device"] != row["device"]:
        row["boot_state"] = _label(
            "identity_changed", "Configured GPU identity differs from the detected GPU"
        )
        row["blockers"].append(
            "Resolve the previous Tensor setting before using the replacement GPU."
        )
        row["next"] = f"sudo nvparadise tensor disable --pci {pci}"
        return
    if state is None or report is None:
        row["blockers"].append(
            "Tensor boot/configuration status could not be verified."
        )
        row["next"] = f"nvparadise tensor status --pci {pci}"
        return
    observed = next((item for item in report["gpus"] if item["pci"] == pci), None)
    if report["pending_recovery"]:
        row["boot_state"] = _label("recovery_pending", "Tensor recovery is pending")
        row["blockers"].append(
            "Complete Tensor transaction recovery before continuing."
        )
        row["next"] = f"sudo nvparadise tensor disable --pci {pci}"
    elif observed is None:
        row["blockers"].append(
            "No authoritative Tensor status was returned for this GPU."
        )
        row["next"] = f"nvparadise tensor status --pci {pci}"
    else:
        text = observed["observed"]
        if (
            observed["setting"] == "Enabled for boot"
            and text == "Boot unlock confirmed"
        ):
            row["boot_state"] = _label(
                "confirmed", "Tensor boot unlock confirmed; performance is separate"
            )
        elif text.startswith("Awaiting cold boot"):
            row["boot_state"] = _label("awaiting_cold_boot", text)
        elif (
            observed["setting"] == "Disabled"
            and text == "No successful unlock receipt this boot"
        ):
            row["boot_state"] = _label(
                "disabled", "Disabled; no successful unlock receipt this boot"
            )
        else:
            row["boot_state"] = _label("unverified", text)
            row["blockers"].append(
                "Resolve the unverified Tensor boot state before an unlock comparison."
            )
            row["next"] = f"nvparadise tensor status --pci {pci}"


def _tuning_state(state_path: Path | None = None) -> dict | None:
    """Read the saved SM tuning state quietly; absence is normal, not an error.

    The state file is root-owned, so a non-root overview simply continues
    without campaign hints; ``advanced status`` remains the authoritative view.
    """
    try:
        state = read_json(state_path or DEFAULT_STATE_PATH, None)
    except _ERRORS:
        return None
    return state if isinstance(state, dict) else None


def _campaign_pcis(state: dict) -> set[str]:
    devices = state.get("devices")
    if not isinstance(devices, list):
        return set()
    return {
        entry["pci"]
        for entry in devices
        if isinstance(entry, dict) and isinstance(entry.get("pci"), str)
    }


def _sm_tuning_phase(row: dict, report: dict, tuning_state: dict | None) -> str | None:
    """Where the one-command CMP 170HX flow stands, mirroring ``unlock --all``.

    ``report`` is ``cmp_driver.status()`` and ``tuning_state`` the saved SM
    tuning state. Returns the ``rig_unlock`` phase for this card, or None
    when no campaign applies to it. The power cycle that follows arming
    leaves the NVIDIA module unloaded until tuning loads it, so an unfinished
    campaign armed on an earlier boot must not read as "still waiting for
    the maintained driver to boot".
    """
    if row["profile"] != "cmp170hx" or not isinstance(tuning_state, dict):
        return None
    campaign = tuning_state.get("auto_tune")
    if not isinstance(campaign, dict):
        return None
    pcis = _campaign_pcis(tuning_state)
    if pcis and row["pci"] not in pcis:
        return None
    return rig_unlock.tuning_phase(
        report,
        campaign,
        {"pending_stage": not row["configured"]},
        booted_since_armed=rig_unlock.campaign_booted(tuning_state, boot_id()),
    )


def _cmp_row(
    row: dict,
    state: dict | None,
    report: dict | None,
    tuning_state: dict | None = None,
) -> None:
    row["configured"] = (
        bool(state["kernels"]) and state.get("profile", "cmp170hx") == row["profile"]
        if state is not None
        else None
    )
    row["next"] = "nvparadise driver status"
    if state is None or report is None:
        row["blockers"].append("Maintained driver status could not be verified.")
        return
    row["settings"] = {
        key: bool(report.get(key)) for key in ("p2p", "ecc", "pcie_plx_gen2")
    }
    phase = _sm_tuning_phase(row, report, tuning_state)
    campaign = tuning_state.get("auto_tune") if isinstance(tuning_state, dict) else None
    unfinished = isinstance(campaign, dict) and campaign.get("complete") is not True
    if report["pending_recovery"]:
        row["boot_state"] = _label(
            "recovery_pending", "Driver transaction recovery is pending"
        )
        row["blockers"].append("Complete driver recovery before continuing.")
        row["next"] = "sudo nvparadise driver rollback"
    elif report["changed_files"]:
        row["boot_state"] = _label(
            "configuration_changed", "Managed driver files are missing or changed"
        )
        row["blockers"].append("Reconcile changed driver files before continuing.")
    elif report.get("profile") and report["profile"] != row["profile"]:
        row["boot_state"] = _label(
            "profile_conflict", "A different maintained CMP driver profile is installed"
        )
        row["blockers"].append(
            "Restore the previous driver before changing CMP families."
        )
    elif row["configured"] and phase == rig_unlock.POWER_CYCLE_FIRST:
        row["sm_tuning"] = "armed" if unfinished else "complete"
        row["boot_state"] = _label(
            "awaiting_cold_boot",
            "SM topology armed; fully power off and on to apply it"
            if unfinished
            else "The installed driver is not the running driver",
        )
    elif row["configured"] and phase == rig_unlock.TUNE:
        row["sm_tuning"] = "due"
        row["boot_state"] = _label(
            "sm_tuning_due",
            "The armed SM topology is ready; SM tuning has not finished",
        )
    elif row["configured"] and report["reboot_required"]:
        row["boot_state"] = _label(
            "awaiting_cold_boot", "The installed driver is not the running driver"
        )
    elif row["configured"] and row.get("driver") == "nvidia":
        if phase == rig_unlock.COMPLETE:
            row["sm_tuning"] = "complete"
        row["boot_state"] = _label(
            "driver_active",
            "Maintained driver is active; hardware unlock and stability remain unqualified",
        )
    elif row["configured"]:
        row["boot_state"] = _label(
            "unverified", "Managed driver is installed but NVIDIA is not bound"
        )
        row["blockers"].append("The selected GPU is not using the NVIDIA driver.")
    else:
        row["boot_state"] = _label(
            "not_configured", "Maintained driver is not configured for this GPU"
        )


def _cmp100_row(row: dict, state: dict | None, report: dict | None) -> None:
    row["configured"] = (
        bool(state["enabled"])
        and any(card["pci"] == row["pci"] for card in state["cards"])
        if state is not None
        else None
    )
    row["next"] = "nvparadise cmp100 status"
    if state is None or report is None:
        row["blockers"].append(
            "CMP100 boot/configuration status could not be verified."
        )
    elif report["pending_recovery"]:
        row["boot_state"] = _label("recovery_pending", "CMP100 recovery is pending")
        row["blockers"].append(
            "Restore CMP100 firmware/configuration before continuing."
        )
        row["next"] = "sudo nvparadise cmp100 recover"
    elif report["changed_files"]:
        row["boot_state"] = _label(
            "configuration_changed", "Managed CMP100 files are missing or changed"
        )
        row["blockers"].append("Reconcile changed CMP100 files before continuing.")
    elif row["configured"]:
        confirmed = (
            report["observed"] == "Boot unlock confirmed; performance not tested"
        )
        row["boot_state"] = _label(
            "confirmed" if confirmed else "unverified", report["observed"]
        )
        row["next"] = (
            "Use an external SM70 workload to measure this CMP100 GPU."
            if confirmed
            else "Check nvparadise cmp100 status before continuing."
        )
    else:
        row["boot_state"] = _label("disabled", "CMP100 boot unlock is disabled")
        row["next"] = "sudo nvparadise cmp100 enable"


def _next_measurement(row: dict) -> None:
    pci, saved = row["pci"], row["benchmark"]
    mode_flag = " --mode configuration" if saved["mode"] == "configuration" else ""
    boot = row["boot_state"]["code"]
    if boot == "sm_tuning_due":
        row["next"] = "sudo nvparadise unlock --all"
        return
    if boot == "awaiting_cold_boot":
        row["next"] = (
            "Fully power off and restore GPU power, then run sudo nvparadise unlock --all."
            if row.get("sm_tuning") == "armed"
            else f"Fully power off and restore GPU power, then run nvparadise overview --pci {pci}."
        )
    elif row["blockers"] or row["configured"] is None:
        return
    elif saved["comparison"] == "comparable":
        row["next"] = f"nvparadise benchmark compare --pci {pci}{mode_flag}"
    elif boot in {"confirmed", "driver_active"} and saved["baseline"] == "valid":
        row["next"] = f"sudo nvparadise benchmark after --pci {pci}{mode_flag}"
    elif boot == "confirmed":
        row["next"] = (
            f"For a new baseline, disable the unlock and power-cycle: sudo nvparadise tensor disable --pci {pci}"
        )
    elif boot == "driver_active":
        row["next"] = (
            "For a new baseline, restore the previous driver (sudo nvparadise driver rollback) and power-cycle."
        )
    elif row["profile"] == "cmp170hx" and row["configured"] is False:
        # The one-command flow is the primary action for a fresh 170HX; guided
        # before/after evidence remains available from Tools.
        row["next"] = "sudo nvparadise unlock --all"
    elif row["workflow_supported"]:
        row["next"] = f"sudo nvparadise workflow start --pci {pci}"


def _attach_workflow(row: dict, saved: dict, *, preserve_next: bool = False) -> None:
    """Use the workflow's validated evidence, never infer success from its stage."""
    row["workflow"] = saved
    matches_id = (
        saved["device"] == row["device"] and saved.get("identity_match") is not False
    )
    if matches_id:
        evidence = row["benchmark"]
        verified = saved.get("baseline_verified")
        evidence.update(
            source="guided_workflow",
            mode=saved["benchmark_mode"],
            baseline="valid"
            if verified is True
            else "invalid"
            if verified is False
            else "missing",
            baseline_label="Verified saved workflow baseline"
            if verified is True
            else saved.get("baseline_error") or "No verified workflow baseline yet",
            comparison="missing",
            comparison_label="Workflow after comparison not complete",
            metrics=[],
            reasons=[],
        )
        compared = saved.get("comparison")
        if isinstance(compared, dict):
            evidence.update(
                comparison="comparable" if compared["comparable"] else "incomparable",
                comparison_label="Saved workflow comparison available"
                if compared["comparable"]
                else "Workflow results are not comparable",
                metrics=compared["metrics"],
                reasons=compared["reasons"],
                warnings=compared.get("warnings", []),
            )
        evidence["note"] = (
            "Saved workflow evidence describes its recorded GPU; completed results do not recheck the current GPU identity."
        )
    else:
        row["blockers"].append(
            "The saved workflow belongs to a different GPU identity; its historical results are separate."
        )
    row["blockers"].extend(saved["blockers"])
    priority = preserve_next or row["boot_state"]["code"] in {
        "recovery_pending",
        "configuration_changed",
        "identity_changed",
        "sm_tuning_due",
    }
    if not priority:
        row["next"] = saved["next"]


def inspect(pci: str | None = None, *, benchmark_root: Path | None = None) -> dict:
    """Aggregate safe observations without changing state or launching GPU work."""
    selected = normalize_bdf(pci) if pci else None
    errors = []

    def observe(label, function):
        try:
            return function()
        except _ERRORS as error:
            errors.append(f"{label}: {error}")
            return None

    inventory = observe("GPU inventory", nvidia_devices)
    devices = {device["pci"]: dict(device, present=True) for device in inventory or []}
    states = {
        "tensor": observe("Tensor state", tensor.load_state),
        "cmp": observe("Driver state", cmp_driver.load_state),
        "cmp100": observe("CMP100 state", cmp100.load_state),
    }
    for address, card in (states["tensor"] or {}).get("cards", {}).items():
        if address not in devices:
            profile = PROFILES_BY_KEY[card["profile"]]
            devices[address] = {
                "pci": address,
                "name": profile.name,
                "device": card["device"],
                "profile": card["profile"],
                "present": False if inventory is not None else None,
                "driver": "unavailable",
            }
    for card in (states["cmp100"] or {}).get("cards", []):
        if card["pci"] not in devices:
            devices[card["pci"]] = {
                **card,
                "name": "CMP 100-210",
                "profile": "cmp100",
                "present": False if inventory is not None else None,
                "driver": "unavailable",
            }
    saved_workflows = observe("Guided workflow status", workflow.status) or {
        "workflows": [],
        "errors": [],
    }
    errors.extend("Guided workflow: " + error for error in saved_workflows["errors"])
    workflows = {saved["pci"]: saved for saved in saved_workflows["workflows"]}
    for address, saved in workflows.items():
        if address not in devices:
            devices[address] = {
                "pci": address,
                "name": saved["gpu"],
                "device": saved["device"],
                "profile": saved["profile"],
                "present": False if inventory is not None else None,
                "driver": "unavailable",
            }
    reports = {}
    if any(
        device.get("profile") in PROFILES_BY_KEY
        or address in (states["tensor"] or {}).get("cards", {})
        for address, device in devices.items()
    ):
        reports["tensor"] = observe("Tensor status", tensor.status)
    if any(device["device"] in CMP_BY_ID for device in devices.values()):
        reports["cmp"] = observe("Driver status", cmp_driver.status)
    if any(device["device"] in cmp100.IDS for device in devices.values()):
        reports["cmp100"] = observe("CMP100 status", cmp100.status)
    catalog = observe(
        "Supported controls", lambda: unlocks.catalog(inventory or [])
    ) or {"devices": []}
    entries = {item["pci"]: item for item in catalog["devices"]}
    tuning_state = _tuning_state()
    checks, rows = {}, []
    for address, device in sorted(devices.items()):
        if selected and address != selected:
            continue
        entry = entries.get(address, {})
        profile = entry.get("profile") or device.get("profile") or None
        kind = (
            "tensor"
            if profile in PROFILES_BY_KEY
            else "cmp"
            if profile in CMP_BY_KEY
            else "cmp100"
            if device["device"] in cmp100.IDS
            else None
        )
        supported = bool(entry.get("installable"))
        row = {
            **device,
            "profile": profile,
            "features": entry.get("features", []),
            "support": {
                "code": "supported"
                if supported
                else "restricted"
                if kind
                else "unsupported",
                "label": "Matching control available"
                if supported
                else entry.get(
                    "reason",
                    "No matching live GPU"
                    if not device["present"]
                    else "No reviewed unlock for this GPU",
                ),
                "evidence": entry.get(
                    "evidence", "Hardware qualification not established"
                ),
            },
            "configured": False,
            "boot_state": _label("unknown", "Boot state is unknown"),
            "prerequisites": [],
            "blockers": [],
            "next": "nvparadise supported",
            "workflow_supported": supported and kind in {"tensor", "cmp"},
        }
        if kind == "tensor" or address in (states["tensor"] or {}).get("cards", {}):
            _tensor_row(row, states["tensor"], reports.get("tensor"))
        elif kind == "cmp":
            _cmp_row(row, states["cmp"], reports.get("cmp"), tuning_state)
        elif kind == "cmp100":
            _cmp100_row(row, states["cmp100"], reports.get("cmp100"))
        else:
            row["boot_state"] = _label(
                "unsupported", "No managed unlock state for this GPU"
            )
        if kind and not supported and device["present"]:
            row["blockers"].append(row["support"]["label"])
        if kind in {"tensor", "cmp"} and (states["cmp100"] or {}).get("enabled"):
            row["blockers"].append(
                "Disable the separate CMP100 workflow before configuring this backend."
            )
        if kind in {"tensor", "cmp"} and states["cmp100"] is None:
            row["blockers"].append(
                "Cannot rule out an incompatible CMP100 configuration until its state can be read."
            )
        if kind == "cmp100" and (
            (states["tensor"] or {}).get("cards") or (states["cmp"] or {}).get("files")
        ):
            row["blockers"].append(
                "Remove the Tensor/open CMP driver configuration before configuring CMP100."
            )
        if kind == "cmp100" and (states["tensor"] is None or states["cmp"] is None):
            row["blockers"].append(
                "Read the Tensor/open-driver configuration to rule out a conflicting backend."
            )
        # While SM tuning is due, the unloaded module is expected: tuning
        # loads it. Do not report it as a guided-measurement problem.
        if (
            row["workflow_supported"]
            and device["present"]
            and device.get("driver") != "nvidia"
            and row["boot_state"]["code"] != "sm_tuning_due"
        ):
            row["blockers"].append(
                "Load the NVIDIA driver before starting guided measurements."
            )
        if kind == "cmp":
            companions = [
                d["pci"]
                for d in inventory or []
                if d["device"] not in CMP_BY_ID and d["device"] not in PROFILES_BY_ID
            ]
            if companions:
                row["blockers"].append(
                    "The shared CMP driver is unreviewed for companion GPUs at "
                    + ", ".join(companions)
                )
                row["workflow_supported"] = False
        if kind and row["configured"] is False and device["present"]:
            if kind not in checks:
                checks[kind] = observe(
                    "Host prerequisites", lambda: _host_checks(kind)
                ) or [
                    {
                        "key": "host",
                        "state": "unknown",
                        "detail": "Host prerequisites could not be read.",
                    }
                ]
            row["prerequisites"] = list(checks[kind])
            row["blockers"].extend(
                check["detail"] for check in checks[kind] if check["state"] != "passed"
            )
            if kind in {"cmp", "cmp100"}:
                try:
                    if kind == "cmp":
                        version = cmp_driver.installed_version(
                            {"sources": dict.fromkeys(CMP_BY_KEY[profile].versions)}
                        )
                        detail = f"Installed NVIDIA userspace {version} matches the maintained profile."
                    else:
                        cmp100.check_driver([device], cmp_driver.boot_kernels())
                        detail = "Reviewed CMP100 kernel, proprietary driver and VBIOS match."
                    row["prerequisites"].append(
                        {"key": "driver_stack", "state": "passed", "detail": detail}
                    )
                except _ERRORS as error:
                    row["prerequisites"].append(
                        {
                            "key": "driver_stack",
                            "state": "blocked",
                            "detail": str(error),
                        }
                    )
                    row["blockers"].append(str(error))
        if (
            kind == "tensor"
            and profile
            and PROFILES_BY_KEY[profile].manual_only
            and device["present"]
        ):
            try:
                tensor.MANUAL_ADAPTERS[profile].qualify(device)
                row["prerequisites"].append(
                    {
                        "key": "mobile_platform",
                        "state": "passed",
                        "detail": "Exact laptop identity and power prerequisites match.",
                    }
                )
            except _ERRORS as error:
                row["prerequisites"].append(
                    {"key": "mobile_platform", "state": "blocked", "detail": str(error)}
                )
                row["blockers"].append(str(error))
        row["benchmark"] = _benchmark_summary(
            row,
            supported,
            root=benchmark.ROOT if benchmark_root is None else benchmark_root,
        )
        _next_measurement(row)
        recovery_required = row["boot_state"]["code"] in {
            "recovery_pending",
            "configuration_changed",
            "identity_changed",
        }
        if device["present"] is not True:
            row["blockers"].append(
                "Configured GPU is absent."
                if device["present"] is False
                else "GPU presence could not be verified."
            )
            row["boot_state"] = _label(
                "absent" if device["present"] is False else "unknown",
                row["blockers"][-1],
            )
            if not recovery_required:
                row["next"] = (
                    f"Check the GPU connection; retained Tensor setting: sudo nvparadise tensor disable --pci {address}"
                    if kind == "tensor"
                    else "Check GPU connections and nvparadise "
                    + ("driver" if kind == "cmp" else "cmp100")
                    + " status."
                )
        if address in workflows:
            _attach_workflow(row, workflows[address], preserve_next=recovery_required)
        row["blockers"] = list(dict.fromkeys(row["blockers"]))
        if row["configured"] is None:
            row["readiness"] = _label(
                "unknown", "Configuration could not be read; readiness is unknown"
            )
        elif row["blockers"]:
            row["readiness"] = _label(
                "blocked", "Resolve the listed blockers before continuing"
            )
        elif not supported:
            row["readiness"] = _label("unsupported", "No applicable managed unlock")
        elif row["boot_state"]["code"] == "awaiting_cold_boot":
            row["readiness"] = _label("awaiting_cold_boot", "Full power cycle required")
        elif row["boot_state"]["code"] == "sm_tuning_due":
            row["readiness"] = _label(
                "sm_tuning_due", "Configured; continue SM tuning with unlock --all"
            )
        elif row["configured"]:
            row["readiness"] = _label(
                "configured",
                "Configured; boot and performance evidence shown separately",
            )
        else:
            row["readiness"] = _label(
                "ready",
                "Read-only prerequisites passed; action rechecks full preflight",
            )
        if row["blockers"] and row["next"] == "nvparadise supported":
            row["next"] = (
                f"Fix the issues above, then run nvparadise overview --pci {address}."
            )
        if device["present"] is True:
            temperatures = thermals.vram_temperatures(address)
            if temperatures:
                row["vram_temperatures"] = temperatures
        rows.append(row)
    if selected and not rows:
        errors.append(f"No detected or configured GPU at {selected}")
    notes = [
        "Read-only inspection; no driver, boot settings or GPU workloads were changed.",
        "A matching control, configured setting, boot receipt and measured performance are separate evidence.",
        "Build/identity checks are advisory; action-time validation remains authoritative. Saved benchmarks describe their recorded GPU and configuration.",
    ]
    warnings = []
    if (
        (states["cmp"] or {}).get("kernels")
        and not any(row["device"] in CMP_BY_ID for row in rows)
        and not selected
    ):
        warnings.append(
            "A maintained CMP driver remains installed, but no matching CMP GPU is detected; inspect nvparadise driver status."
        )
    return {
        "status": "gpu-overview",
        "devices": rows,
        "errors": errors,
        "warnings": warnings,
        "notes": notes,
    }
