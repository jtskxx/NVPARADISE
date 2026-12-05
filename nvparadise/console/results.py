"""Render action and diagnostic results for the console."""

from __future__ import annotations

import re

from .overview import (
    comparison_details,
    render_gpu_overview,
    render_guided_workflow,
    render_saved_workflows,
)
from .panels import render_panel
from .status import render_status


def render_result(document: dict | list, *, color: bool) -> str:
    """Render human-readable action results without exposing internal JSON."""
    if not isinstance(document, dict):
        return render_status(document, color=color)
    status = document.get("status", "")
    if status == "gpu-overview":
        return render_gpu_overview(document, color=color)
    if status == "guided-workflow":
        return render_guided_workflow(document, color=color)
    if status == "guided-workflows":
        return render_saved_workflows(document, color=color)
    if status.startswith("rig-unlock-"):
        return _rig_unlock(document, color=color)
    if status == "unlock-catalog":
        return _unlock_catalog(document, color=color)
    if status.startswith("efi-"):
        return _efi(document, color=color)
    if status.startswith("userspace-"):
        return _userspace(document, color=color)
    if status.startswith("tuning-"):
        return _tuning(document, color=color)
    if status == "links-inventory":
        return _links_inventory(document, color=color)
    if status == "links-bandwidth":
        return _links_bandwidth(document, color=color)
    if status.startswith("pcie-"):
        return _pcie(document, color=color)
    if status == "qualification-inventory":
        return _qualification_inventory(document, color=color)
    if document.get("schema") in {
        "nvparadise.qualification.v1",
        "nvparadise.linkcheck.v1",
    }:
        return _diagnostic_report(document, color=color)
    if status.startswith("benchmark-"):
        return _benchmark(document, color=color)
    if status.startswith(("cmp100-", "ecc-")):
        return _cmp100_or_ecc(document, color=color)
    if status.startswith(("driver-", "p2p-")):
        return _driver_or_p2p(document, color=color)
    if status.startswith("tensor-"):
        return _tensor(document, color=color)
    return render_status(document, color=color)


def _rig_unlock(document: dict, *, color: bool) -> str:
    kind = document["status"].rsplit("-", 1)[-1]
    title = "Automatic rig unlock — " + {"plan": "Plan", "status": "Status"}.get(
        kind, "Result"
    )
    state_label = "State" if kind == "status" else "Plan"
    details = []
    for gpu in document["devices"]:
        details.append((gpu["pci"], gpu["name"] + " (10de:" + gpu["device"] + ")"))
        details.append(
            ("Skip" if gpu["action"] == "skip" else state_label, gpu["reason"])
        )
    if not document["devices"]:
        details.append(("Detected GPUs", "No NVIDIA GPUs found; no changes to apply"))
    if document.get("sm_tuning"):
        details.append(("SM tuning", document["sm_tuning"]))
    for completed in document.get("completed", []):
        details.append(("Staged", completed))
    if document.get("failed"):
        details.append(("Failed", document["failed"]))
    if document.get("reboot_required") and not document.get("failed"):
        details.append(
            ("Power cycle", "Required; this command does not power off the rig")
        )
    warnings = list(document["blockers"])
    if document["blockers"]:
        warnings.append(
            "Resolve these conflicts before applying this plan; no changes made."
        )
    steps = list(document["notes"])
    return render_panel(title, details, warnings, steps, color=color)


def _unlock_catalog(document: dict, *, color: bool) -> str:
    title = "Tensor and CMP unlocks"
    details = []
    for gpu in document["devices"]:
        details.append(
            (
                gpu["pci"],
                f"{gpu['name']} (10de:{gpu['device']}, {gpu['subsystem']})",
            )
        )
        details.append(
            ("Control", gpu.get("control", gpu.get("reason", "Unavailable")))
        )
        if gpu.get("features"):
            details.append(("Features", ", ".join(gpu["features"])))
        for key, label in (
            ("evidence", "Evidence"),
            ("note", "Note"),
            ("benchmark", "Benchmark"),
        ):
            if gpu.get(key):
                details.append((label, gpu[key]))
        if gpu.get("driver_versions"):
            details.append(("NVIDIA versions", ", ".join(gpu["driver_versions"])))
    if not document["devices"]:
        details.append(("Detected GPUs", "No NVIDIA display/compute GPU found"))
    for group in ("tensor_profiles", "cmp_profiles"):
        for profile in document.get(group, []):
            details.append(("Profile", profile["name"] + " — " + profile["profile"]))
            details.append(
                (
                    "PCI IDs",
                    ", ".join("10de:" + pci for pci in profile["device_ids"]),
                )
            )
            if profile.get("subsystems"):
                details.append(("Board IDs", ", ".join(profile["subsystems"])))
            if profile.get("driver_versions"):
                details.append(
                    ("NVIDIA versions", ", ".join(profile["driver_versions"]))
                )
                details.append(("Features", ", ".join(profile["features"])))
            details.append(("Evidence", profile["evidence"]))
    for profile in document.get("research_only", []):
        details.append(("Unavailable", profile["name"] + ": " + profile["reason"]))
    warnings = []
    steps = [document["note"]]
    return render_panel(title, details, warnings, steps, color=color)


def _efi(document: dict, *, color: bool) -> str:
    title = "EFI boot media — " + document["status"].removeprefix("efi-").title()
    details = [
        (label, str(document[key]))
        for key, label in (
            ("release", "Upstream release"),
            ("destination", "Staging directory"),
            ("files", "Verified files"),
        )
        if key in document
    ]
    for profile in document.get("profiles", []):
        details.append(("Profile", f"{profile['name']} · 10de:{profile['device']}"))
        if profile.get("platform_profile"):
            details.append(("Required platform", profile["platform_profile"]))
    for gpu in document.get("devices", []):
        details.append(
            (
                gpu["pci"],
                gpu["name"]
                + (" · EFI candidate" if gpu["candidate"] else " · No EFI profile"),
            )
        )
    if document["status"] == "efi-catalog" and not document.get("devices"):
        details.append(("Detected GPUs", "No NVIDIA GPU found"))
    if document.get("target"):
        target = document["target"]
        details.append(("Selected GPU", f"{target['pci']} · 10de:{target['device']}"))
    if "ready" in document:
        details.append(("Preparation", "Ready" if document["ready"] else "Blocked"))
    warnings = list(document.get("blockers", []))
    steps = list(document.get("notes", []))
    if document["status"] != "efi-removed":
        warnings.append(
            "Experimental EFI support; staged-file verification does not prove a hardware unlock."
        )
    if document["status"] == "efi-prepared":
        steps.insert(
            0,
            "Read NVPARADISE-BOOT.txt in the staging directory for boot-volume copying, benchmarking and recovery.",
        )
    if document.get("recovery"):
        steps.append(document["recovery"])
    if document["status"] == "efi-removed":
        steps.append(
            "The managed staging directory was removed. Boot configuration was not changed."
        )
    return render_panel(title, details, warnings, steps, color=color)


def _userspace(document: dict, *, color: bool) -> str:
    title = (
        "Local NVIDIA libraries — "
        + document["status"].removeprefix("userspace-").title()
    )
    details = []
    for feature in document.get("features", []):
        details.append((feature["feature"], feature["title"]))
        versions = feature["driver_versions"]
        details.append(
            (
                "Driver versions",
                ", ".join(versions[-8:])
                + (
                    f"; {len(versions)} exact versions in total"
                    if len(versions) > 8
                    else ""
                ),
            )
        )
        details.append(("Evidence", feature["qualification"]))
    for key, label in (
        ("feature", "Feature"),
        ("driver_version", "Driver version"),
        ("destination", "Local directory"),
    ):
        if key in document:
            details.append((label, str(document[key])))
    if "verified" in document:
        details.append(
            ("File integrity", "Verified" if document["verified"] else "Failed")
        )
    warnings = [document["reason"]] if document.get("reason") else []
    if document.get("driver_matches") is False:
        warnings.append(
            "The loaded driver differs from this library version. Prepare a matching copy before use."
        )
    steps = list(document.get("notes", []))
    if document.get("command_prefix") and document.get("driver_matches") is not False:
        # Absolute home paths are intentionally redacted by safe_text. A
        # directory-relative command stays usable without exposing them.
        steps.append(
            "From the prepared directory, launch the intended application with: "
            'env LD_LIBRARY_PATH="$PWD/lib" <application>'
        )
    if document["status"] != "userspace-removed":
        steps.append(
            "System libraries are unchanged. Stop using the launch prefix to return to the original libraries."
        )
    return render_panel(title, details, warnings, steps, color=color)


def _tuning(document: dict, *, color: bool) -> str:
    details = [
        (label, str(document[key]))
        for key, label in (
            ("tool", "Tool"),
            ("version", "Version"),
            ("action", "Action"),
            ("pci", "GPU"),
            ("state", "Result"),
            ("path", "Installed at"),
        )
        if key in document
    ]
    if document.get("output"):
        details.append(("Tool output", document["output"]))
    warnings = []
    recovery = document.get("recovery")
    if isinstance(recovery, dict):
        if recovery.get("passed"):
            details.append(("Recovery", "Restored stock settings"))
        else:
            warnings.append(
                "Stock restoration was not confirmed. Review recovery output before using the GPU."
            )
        if recovery.get("output"):
            details.append(("Recovery output", recovery["output"]))
        if recovery.get("error"):
            warnings.append(recovery["error"])
    elif recovery:
        warnings.append(recovery)
    if document.get("hardware_qualified") is False:
        warnings.append("Hardware and workload qualification is pending.")
    steps = list(document.get("notes", []))
    return render_panel(
        "GPU clock and memory tuning", details, warnings, steps, color=color
    )


def _links_inventory(document: dict, *, color: bool) -> str:
    title = "PCIe and BAR1 observations"
    details = []
    for gpu in document.get("devices", []):
        details.append((gpu["pci"], gpu["name"]))
        speed, width = gpu.get("current_link_speed"), gpu.get("current_link_width")
        details.append(
            ("Current link", f"{speed or 'Unknown speed'} · x{width or '?'}")
        )
        aperture = gpu.get("bar1_bytes")
        details.append(
            (
                "Assigned BAR1",
                f"{aperture / 1024**3:g} GiB" if aperture else "Unavailable",
            )
        )
        for sensor in gpu.get("vram_temperatures", []):
            details.append((f"VRAM {sensor['label']}", f"{sensor['celsius']:g} °C"))
    if not details:
        details.append(("Detected GPUs", "No NVIDIA GPU found"))
    warnings = []
    steps = [document["note"]]
    return render_panel(title, details, warnings, steps, color=color)


def _links_bandwidth(document: dict, *, color: bool) -> str:
    details = [("PCI address", document["pci"])]
    device = document.get("device", {})
    if device.get("name"):
        details.append(("GPU", device["name"]))
    if document.get("driver_version"):
        details.append(("Driver", document["driver_version"]))
    for label, key in (("Link before", "link_before"), ("Link after", "link_after")):
        link = document.get(key, {})
        speed = link.get("current_link_speed") or "Unknown speed"
        width = link.get("current_link_width") or "?"
        details.append((label, f"{speed} · x{width}"))
    for label, key in (
        ("Host to GPU", "host_to_device_gbps"),
        ("GPU to host", "device_to_host_gbps"),
    ):
        if key in document:
            details.append((label, f"{document[key]:.2f} GB/s"))
    details.append(
        (
            "Data integrity",
            "Verified" if document.get("integrity_verified") else "Failed",
        )
    )
    steps = ["Compare measurements on the same card before and after a link change."]
    return render_panel("Host transfer bandwidth", details, [], steps, color=color)


def _pcie(document: dict, *, color: bool) -> str:
    title = "CMP50 PLX Gen2"
    details = [("Setting", document.get("setting", "Unknown"))]
    if "live_requested" in document:
        details.append(
            (
                "Loaded request",
                "Enabled" if document["live_requested"] else "Disabled",
            )
        )
    for card in document.get("cards", []):
        if isinstance(card, str):
            details.append(("GPU", card))
        else:
            details.append(
                (
                    card["pci"],
                    f"{card.get('link_speed', 'Unknown speed')} · x{card.get('link_width', '?')}",
                )
            )
            details.append(("Switch", card.get("upstream_device", "Unknown")))
    warnings = []
    if document.get("changed_files") or document.get("pending_recovery"):
        warnings.append(
            "Repair or recover the maintained driver configuration before the next boot."
        )
    if document.get("reboot_required"):
        warnings.append("A full power-off and power-on is required.")
    steps = [document["next"]] if document.get("next") else []
    return render_panel(title, details, warnings, steps, color=color)


def _qualification_inventory(document: dict, *, color: bool) -> str:
    title = "GA100 qualification — Inventory"
    details = [
        (gpu["pci"], f"10de:{gpu['device']} · {gpu['qualification_scope']}")
        for gpu in document["devices"]
    ]
    if not details:
        details.append(("Detected GPUs", "No NVIDIA GPU found"))
    warnings = []
    steps = [document["note"]]
    return render_panel(title, details, warnings, steps, color=color)


def _diagnostic_report(document: dict, *, color: bool) -> str:
    title = (
        (
            "GPU peer checks"
            if document["schema"] == "nvparadise.linkcheck.v1"
            else "GA100 qualification"
        )
        + " — "
        + document["status"].title()
    )
    details = [("PCI address", document["pci"])]
    if document.get("time"):
        details.append(("Recorded", document["time"]))
    if document.get("peer"):
        details.append(("Peer", document["peer"]))
    warnings = []
    for name, check in document["checks"].items():
        details.append(
            (
                name.replace("_", " ").title(),
                check.get("status", "unknown").replace("_", " "),
            )
        )
        if check.get("reason"):
            warnings.append(name + ": " + check["reason"])
        coverage = check.get("coverage", {})
        if coverage:
            allocated, total = (
                coverage.get("allocated_bytes", 0),
                coverage.get("cuda_total_bytes", 0),
            )
            details.append(
                (
                    "Memory tested",
                    f"{allocated / 1024**3:.2f} / {total / 1024**3:.2f} GiB CUDA-visible VRAM",
                )
            )
            details.append(
                (
                    "Reserved memory",
                    f"{coverage.get('reserve_bytes', 0) / 1024**2:.0f} MiB",
                )
            )
        if name == "peer":
            details.append(("Peer transport", "NVLink use not proven"))
            for direction in check.get("directions", []):
                details.append(
                    (
                        f"{direction['source']} → {direction['target']}",
                        "Passed" if direction.get("passed") else "Failed",
                    )
                )
                if direction.get("sm_writes_verified") is True:
                    details.append(("Direct SM access", "Reads and writes verified"))
        if check.get("new_faults"):
            warnings.append(
                "New kernel faults were recorded; inspect the saved result."
            )
    if document.get("result_file"):
        details.append(("Evidence file", document["result_file"]))
    steps = list(document.get("limitations", []))
    return render_panel(title, details, warnings, steps, color=color)


def _benchmark(document: dict, *, color: bool) -> str:
    title = "Tensor benchmark — " + document.get("phase", "comparison").title()
    details = [("PCI address", document["pci"])]
    if document.get("gpu"):
        details.append(("GPU", document["gpu"]))
    if document.get("pci_subsystem"):
        details.append(("Subsystem", document["pci_subsystem"]))
    if document.get("comparison_mode") == "configuration":
        details.append(("Experiment", "Configuration change; no unlock attribution"))
    if "passed" in document:
        details.append(("Correctness", "Passed" if document["passed"] else "Failed"))
    for kind, metric in document.get("metrics", {}).items():
        rate = metric.get("median_rate", metric.get("median_tflops"))
        unit = metric.get("unit", "TFLOP/s")
        accumulator = metric.get("accumulator", "fp32").upper()
        details.append(
            (
                kind.upper() + " → " + accumulator,
                f"{rate:.2f} {unit}; variation {metric['cv_percent']:.2f}%",
            )
        )
    comparison = document.get("comparison", {})
    compared, comparison_warnings = comparison_details(comparison)
    details.extend(compared)
    warnings = (
        [document["error"]] if document.get("error") else []
    ) + comparison_warnings
    if document.get("protocol", {}).get("version") == 3:
        steps = [
            "Historical SM120 report; its MXFP8 workload has been removed from current benchmarks. Use matched before/after results for each precision to assess throughput changes."
        ]
    elif document.get("protocol", {}).get("version") == 4:
        steps = [
            "Measures dense SM120 Tensor instructions: FP16/BF16 → FP32, INT8 → INT32 and plain FP8 → FP32. Compare the same precision before and after a change; RTX 50 unlock support remains under research."
        ]
    elif document.get("protocol", {}).get("version") == 5:
        modes = ", ".join(document.get("metrics", {})).upper()
        steps = [
            f"Dense Tensor throughput for {modes}. Real application gains may differ."
        ]
    else:
        steps = [
            "Dense Tensor throughput: FP16/BF16 → FP32 and INT8 → INT32. Real application gains may differ."
        ]
    if document.get("phase") == "before" and document.get("passed"):
        if document.get("comparison_mode") == "configuration":
            steps.append(
                "Make your change, power-cycle if needed, then run benchmark after --mode configuration."
            )
        else:
            steps.append("Enable the unlock, power-cycle, then run benchmark after.")
    return render_panel(title, details, warnings, steps, color=color)


def _cmp100_or_ecc(document: dict, *, color: bool) -> str:
    is_ecc = document["status"].startswith("ecc-")
    title = "CMP170 ECC" if is_ecc else "CMP 100-210 boot unlock"
    details = [
        (label, str(document[key]))
        for key, label in (("setting", "Setting"), ("observed", "Observation"))
        if key in document
    ]
    if "live_requested" in document:
        details.append(
            ("Live ECC request", "Yes" if document["live_requested"] else "No")
        )
    if "pcie" in document:
        details.append(
            (
                "PCIe request",
                "Tensor only"
                if document["pcie"] == 0
                else "Gen" + str(document["pcie"]),
            )
        )
    for card in document.get("cards", []):
        if isinstance(card, str):
            details.append(("GPU", card))
        else:
            details.append(("GPU", card["pci"]))
            if is_ecc:
                report = card.get("driver_report", "")
                for label in ("Current", "Pending"):
                    mode = re.search(
                        r"(?m)^\s*" + label + r"\s*:\s*(Enabled|Disabled|N/A)\s*$",
                        report,
                    )
                    details.append(
                        (label + " ECC", mode.group(1) if mode else "Unavailable")
                    )
    warnings = []
    if document.get("pending_recovery"):
        warnings.append(
            "Recovery is pending; inspect the status and recovery instructions before the next unlock boot."
        )
    if document.get("changed_files"):
        warnings.append(
            "Managed files are missing or changed: "
            + ", ".join(document["changed_files"])
        )
    if document.get("reboot_required"):
        warnings.append("A full power-off and power-on is required.")
    steps = [document["next"]] if document.get("next") else []
    if is_ecc:
        details.append(("Correction test", "Not tested"))
    return render_panel(title, details, warnings, steps, color=color)


def _driver_or_p2p(document: dict, *, color: bool) -> str:
    title = (
        "Maintained CMP driver"
        if document["status"].startswith("driver-")
        else "CMP peer-to-peer transfers"
    )
    details = [
        (label, str(document[key]))
        for key, label in (
            ("driver_version", "Driver"),
            ("profile", "GPU profile"),
            ("setting", "Setting"),
            ("observed", "Observation"),
        )
        if key in document
    ]
    if document.get("kernels"):
        details.append(("Kernels", ", ".join(document["kernels"])))
    if "live_enabled" in document:
        details.append(
            ("Live P2P", "Enabled" if document["live_enabled"] else "Disabled")
        )
    if "passed" in document:
        details.append(
            ("Transfer verification", "Passed" if document["passed"] else "Failed")
        )
    for pair in document.get("pairs", []):
        details.append(
            (
                f"{pair['source']} → {pair['target']}",
                f"Passed; {pair.get('copy_gbps', 0):.2f} GB/s"
                if pair["passed"]
                else f"Failed: {pair.get('stage', 'unknown')}",
            )
        )
    warnings = []
    if document.get("pending_recovery"):
        warnings.append(
            "Driver recovery is pending. Run nvparadise driver rollback before rebooting."
        )
    if document.get("changed_files"):
        warnings.append(
            "Managed driver files are missing or changed: "
            + ", ".join(document["changed_files"])
        )
    if document.get("reboot_required"):
        warnings.append("The staged driver is not running; a cold boot is required.")
    steps = [document["next"]] if document.get("next") else []
    return render_panel(title, details, warnings, steps, color=color)


def _tensor(document: dict, *, color: bool) -> str:
    title = "Tensor Core unlock"
    details = [
        (label, str(document[key]))
        for key, label in (
            ("gpu", "GPU"),
            ("pci", "PCI address"),
            ("setting", "Setting"),
        )
        if key in document
    ]
    for gpu in document.get("gpus", []):
        details.append(
            (gpu["pci"], f"{gpu['gpu']}: {gpu['setting']}. {gpu['observed']}")
        )
    if document.get("status") == "tensor-status" and not document.get("gpus"):
        details.append(("GPUs", "No matching consumer GPU detected or configured"))
    warnings = (
        [
            "An interrupted boot configuration change needs recovery; run tensor disable before rebooting."
        ]
        if document.get("pending_recovery")
        else []
    )
    steps = [document["next"]] if document.get("next") else []
    return render_panel(title, details, warnings, steps, color=color)
