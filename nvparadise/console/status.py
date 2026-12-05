"""Status and next steps for installation, tuning and stress results."""

from __future__ import annotations

from .panels import render_panel

_RESULT_TITLES = {
    "auto-tune-diagnostics-required": "Automatic tuning stopped — diagnosis required",
    "native-baseline-armed": "Native baseline staged — cold power cycle required",
    "native-baseline-incomplete": "Native baseline incomplete — recovery still enabled",
    "native-baseline-verification-required": "Native baseline — verification required",
    "per-gpu-isolated-retest-required": "Targets retained — isolated retest required",
    "dsov-repair-records-armed": "DSOV repair records armed",
    "dsov-repair-records-already-armed": "DSOV repair records already armed",
    "auto-tune-baseline-armed": "Automatic tuning is ready",
    "auto-tune-first-candidate-armed": "Automatic tuning is ready",
    "auto-tune-recovery-armed": "Interrupted tuning campaign recovered",
    "runtime-refreshed-rearmed": "NVParadise updated — candidate rearmed",
    "forced-target-armed": "Forced topology is armed",
    "candidate-armed": "Tuning candidate is armed",
    "candidate-passed-next-armed": "Candidate passed",
    "candidate-failed-recovery-armed": "Candidate failed — recovery armed",
    "candidate-failed-fallback-armed": "Candidate failed — stable fallback armed",
    "candidate-failed-last-stable-armed": "Candidate failed — last stable count armed",
    "candidate-failed-lower-armed": "Candidate failed — lower topology armed",
    "per-gpu-candidates-armed": "Per-GPU candidates armed",
    "per-gpu-topology-variants-armed": "Per-GPU topology variants armed",
    "topology-variant-cold-cycle-required": "Topology variant awaiting cold boot",
    "candidate-cold-cycle-retry-armed": "Cold power cycle incomplete — candidate rearmed",
    "first-candidate-failed-native-topology-restored": (
        "First candidate failed — native topology restored"
    ),
    "native-baseline-failed-original-configuration-restored": (
        "Native baseline failed — original configuration restored"
    ),
    "selected-topology-rearmed": "Stable topology rearmed",
    "auto-tune-complete": "Automatic tuning complete",
    "no-stable-candidate": "No stable candidate found",
    "no-stable-candidate-hook-removed": "No stable candidate — hook removed",
    "sm-topology-hook-removed": "Original boot configuration restored",
}


def _result_next_steps(status: str, document: dict) -> list[str]:
    if status in {
        "native-baseline-armed",
        "native-baseline-verification-required",
        "native-baseline-incomplete",
        "auto-tune-diagnostics-required",
        "per-gpu-isolated-retest-required",
    }:
        return [document["next"]] if isinstance(document.get("next"), str) else []
    if status == "auto-tune-complete":
        return ["No further action is required. Run: sudo nvparadise status"]
    if status == "no-stable-candidate":
        return ["Review the failed reliability results before trying another profile."]
    if status == "sm-topology-hook-removed":
        return [
            "Fully power off the host; do not use a warm reboot.",
            "Restore power and boot with the original configuration.",
        ]
    if status == "no-stable-candidate-hook-removed":
        return [
            "Fully power off the host; do not use a warm reboot.",
            "Restore power and boot with the pre-NVParadise configuration.",
            "Review the saved reliability results before trying another profile.",
        ]
    if status in {
        "first-candidate-failed-native-topology-restored",
        "native-baseline-failed-original-configuration-restored",
    }:
        return [
            "Fully power off the host; do not use a warm reboot.",
            "Restore power and boot with the card's native topology.",
            "Run: sudo nvparadise status",
        ]
    if "next" not in document:
        return []
    final_command = document.get("after_boot") or (
        "Run: sudo nvparadise status"
        if status == "forced-target-armed"
        else "Run: sudo nvparadise start"
    )
    return [
        "Fully power off the host; do not use a warm reboot.",
        "Wait until the GPU has completely lost power, then restore power and boot.",
        final_command,
    ]


def _compact_result_details(document: dict) -> list[tuple[str, str]]:
    details: list[tuple[str, str]] = []
    if isinstance(document.get("baseline_pci"), str):
        details.append(("Native test GPU", document["baseline_pci"]))
    if type(document.get("expected_native_sm")) is int:
        details.append(
            (
                "Expected native",
                f"{document['expected_native_sm']} SM — must verify live",
            )
        )
    fields = (
        ("target_sm", "Armed topology", lambda value: f"{value} SM"),
        ("stable_sm", "Qualified", lambda value: f"{value} SM"),
        ("selected_sm", "Selected", lambda value: f"{value} SM"),
        ("failed_sm", "Failed", lambda value: f"{value} SM"),
        ("next_candidate_sm", "Next candidate", lambda value: f"{value} SM"),
        ("fallback_sm", "Fallback", lambda value: f"{value} SM"),
        ("recovery_floor_sm", "Recovery floor", lambda value: f"{value} SM"),
        ("runtime_assets", "Runtime", lambda value: f"{value} verified assets"),
    )
    for key, label, formatter in fields:
        value = document.get(key)
        if isinstance(value, int):
            details.append((label, formatter(value)))
    targets_by_pci = document.get("targets_by_pci")
    mapping_variants = document.get("mapping_variants_by_pci")
    outcomes = document.get("outcomes")
    lowered = document.get("lowered")
    remapped = document.get("remapped")
    repeated = document.get("repeated_failures", {})
    if isinstance(targets_by_pci, dict):
        for pci, value in targets_by_pci.items():
            if not isinstance(pci, str) or not isinstance(value, int):
                continue
            outcome = outcomes.get(pci) if isinstance(outcomes, dict) else None
            reduction = lowered.get(pci) if isinstance(lowered, dict) else None
            remap = remapped.get(pci) if isinstance(remapped, dict) else None
            failed_sm = (
                reduction.get("failed_sm") if isinstance(reduction, dict) else None
            )
            if isinstance(remap, dict) and type(remap.get("mapping_variant")) is int:
                fault_gpcs = remap.get("fault_gpcs")
                hint = (
                    " — fault hint " + ", ".join(f"GPC{gpc}" for gpc in fault_gpcs)
                    if isinstance(fault_gpcs, list) and fault_gpcs
                    else ""
                )
                result = f"{value} SM mapping {remap['mapping_variant']} armed{hint}"
            elif pci in repeated:
                result = f"{value} SM armed, unqualified — diagnosis required"
            elif document.get("status") == "auto-tune-diagnostics-required":
                result = f"{value} SM retained — no changes made"
            elif isinstance(failed_sm, int):
                result = f"{failed_sm} SM failed → {value} SM armed"
            elif outcome == "inconclusive":
                result = f"{value} SM retained — isolated retest required"
            elif outcome == "passed":
                result = f"{value} SM qualified"
            elif outcome == "failed":
                result = f"{value} SM failed"
            else:
                variant = (
                    mapping_variants.get(pci)
                    if isinstance(mapping_variants, dict)
                    else None
                )
                result = (
                    f"{value} SM — mapping {variant}"
                    if type(variant) is int and variant > 0
                    else f"{value} SM"
                )
            details.append((pci, result))
    if isinstance(repeated, dict):
        for pci, values in repeated.items():
            if isinstance(values, list):
                details.append((f"{pci} failed", ", ".join(map(str, values)) + " SM"))
    tested = document.get("tested_sms")
    if isinstance(tested, list) and all(isinstance(value, int) for value in tested):
        details.append(("Tested", ", ".join(f"{value} SM" for value in tested)))
    pcis = document.get("pcis")
    if isinstance(pcis, list) and all(isinstance(value, str) for value in pcis):
        details.append(("GPU" if len(pcis) == 1 else "GPUs", ", ".join(pcis)))
    elif isinstance(document.get("devices"), list):
        device_pcis = [
            entry.get("pci")
            for entry in document["devices"]
            if isinstance(entry, dict) and isinstance(entry.get("pci"), str)
        ]
        if device_pcis:
            details.append(
                ("GPU" if len(device_pcis) == 1 else "GPUs", ", ".join(device_pcis))
            )
        elif isinstance(document.get("gpu_count"), int):
            details.append(("GPUs", str(document["gpu_count"])))
    elif isinstance(document.get("gpu_count"), int):
        details.append(("GPUs", str(document["gpu_count"])))
    stress = document.get("stress")
    if isinstance(stress, dict) and isinstance(stress.get("passed"), bool):
        details.append(("Reliability", "PASS" if stress["passed"] else "FAIL"))
        checks = stress.get("checks")
        workload = (
            checks.get("representative_workload") if isinstance(checks, dict) else None
        )
        if isinstance(workload, dict) and workload.get("configured") is True:
            failure = (
                "FAIL — repair driver/memory unlock"
                if document.get("status")
                == "native-baseline-failed-original-configuration-restored"
                else "FAIL — reduce SM"
            )
            details.append(
                ("Workload", "PASS" if workload.get("passed") is True else failure)
            )
    return details


def _status_details(document: dict) -> tuple[str, list[tuple[str, str]], list[str]]:
    details: list[tuple[str, str]] = []
    errors = document.get("errors")
    errors = [str(error) for error in errors] if isinstance(errors, list) else []
    gpus = document.get("gpus")
    if isinstance(gpus, list):
        for gpu in gpus:
            if not isinstance(gpu, dict):
                continue
            pci = str(gpu.get("pci", "unknown GPU"))
            count = gpu.get("cuda_reported_sms")
            outcome = "verified" if gpu.get("passed") is True else "not verified"
            value = f"{count} SM — {outcome}" if isinstance(count, int) else outcome
            details.append((pci, value))
    state = document.get("state")
    if isinstance(state, dict):
        target = state.get("target_sm")
        stable = state.get("last_stable_sm")
        if isinstance(target, int):
            details.append(("Armed topology", f"{target} SM"))
        if isinstance(stable, int):
            details.append(("Last stable", f"{stable} SM"))
        campaign = state.get("auto_tune")
        if isinstance(campaign, dict):
            if campaign.get("complete") is True:
                tuning = "complete"
            else:
                tuning = str(campaign.get("phase", "in progress"))
            details.append(("Tuning", tuning))
    cmpunlocker = document.get("cmpunlocker")
    if isinstance(cmpunlocker, dict):
        version = cmpunlocker.get("driver_version")
        value = "ready"
        if isinstance(version, str):
            value += f" — driver {version}"
        details.append(("CMP driver", value))
    return (
        "System status" if not errors else "System status needs attention",
        details,
        errors,
    )


def _stress_details(document: dict) -> tuple[str, list[tuple[str, str]], list[str]]:
    passed = document.get("passed") is True
    title = "Reliability test passed" if passed else "Reliability test failed"
    details: list[tuple[str, str]] = []
    target = document.get("target_sm")
    if isinstance(target, int):
        details.append(("Topology", f"{target} SM"))
    pci = document.get("pci")
    if isinstance(pci, str):
        details.append(("GPU", pci))
    gpu_count = document.get("gpu_count")
    if isinstance(gpu_count, int):
        details.append(("GPUs", str(gpu_count)))
    checks = document.get("checks")
    warnings: list[str] = []
    if isinstance(checks, dict):
        memory = checks.get("memory_hash_mix")
        if isinstance(memory, dict) and isinstance(memory.get("passed"), bool):
            details.append(
                ("Offline memory/hash mix", "PASS" if memory["passed"] else "FAIL")
            )
        vram = checks.get("vram_sweep")
        if isinstance(vram, dict) and isinstance(vram.get("passed"), bool):
            coverage = vram.get("advertised_coverage_percent")
            value = "PASS" if vram["passed"] else "FAIL — memory unlock is unreliable"
            if isinstance(coverage, (int, float)):
                value += f" ({coverage:.1f}% of advertised VRAM)"
            details.append(("Full VRAM sweep", value))
        workload = checks.get("representative_workload")
        if isinstance(workload, dict) and workload.get("configured") is True:
            details.append(
                ("Workload", "PASS" if workload.get("passed") is True else "FAIL")
            )
            recommendation = workload.get("recommendation")
            if isinstance(recommendation, str):
                warnings.append(recommendation)
        post_checks = (
            checks.get("post_qualification_sm_execution"),
            checks.get("post_qualification_scalar_fp32"),
            checks.get("post_qualification_tensor_core"),
            checks.get("post_qualification_memory_hash_mix"),
        )
        if all(isinstance(check, dict) for check in post_checks):
            details.append(
                (
                    "Post-workload CUDA recheck",
                    "PASS"
                    if all(check.get("passed") is True for check in post_checks)
                    else "FAIL",
                )
            )
    return title, details, warnings


def render_status(document: dict | list, *, color: bool) -> str:
    """Render tuning, installation and stress summaries or the generic result."""
    if isinstance(document, dict) and isinstance(document.get("status"), str):
        status = document["status"]
        title = _RESULT_TITLES.get(status, status.replace("-", " ").title())
        details = _compact_result_details(document)
        warnings: list[str] = []
        steps = _result_next_steps(status, document)
    elif isinstance(document, dict) and "gpus" in document and "state" in document:
        title, details, warnings = _status_details(document)
        steps = []
    elif isinstance(document, dict) and isinstance(document.get("passed"), bool):
        title, details, warnings = _stress_details(document)
        steps = []
    else:
        title = "Result"
        details = [("Information", "No summary available")]
        warnings = []
        steps = []

    return render_panel(title, details, warnings, steps, color=color)
