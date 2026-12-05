"""Render GPU overviews, saved workflows and benchmark comparisons."""

from __future__ import annotations

import math

from .panels import render_panel


def comparison_details(comparison: dict) -> tuple[list[tuple[str, str]], list[str]]:
    """Only show rates from an explicitly comparable, well-formed result."""
    if not comparison:
        return [], []
    comparable = comparison.get("comparable") is True
    warnings = list(comparison.get("reasons", [])) + list(
        comparison.get("warnings", [])
    )
    metrics = []
    if comparable:
        for metric in comparison.get("metrics", []):
            first = (
                metric.get("before_rate", metric.get("before_tflops"))
                if isinstance(metric, dict)
                else None
            )
            second = (
                metric.get("after_rate", metric.get("after_tflops"))
                if isinstance(metric, dict)
                else None
            )
            values = (
                [first, second, metric.get("ratio"), metric.get("percent_change")]
                if isinstance(metric, dict)
                else []
            )
            if (
                len(values) != 4
                or any(
                    type(value) not in (int, float) or not math.isfinite(value)
                    for value in values
                )
                or min(values[:3]) <= 0
                or not isinstance(metric.get("kind"), str)
            ):
                comparable = False
                warnings.append(
                    "Comparison contains invalid metric data; rates withheld."
                )
                break
            metrics.append(
                (
                    metric["kind"].upper(),
                    f"{first:.2f} → {second:.2f} {metric.get('unit', 'TFLOP/s')}; "
                    f"{metric['ratio']:.2f}× ({metric['percent_change']:+.1f}%)",
                )
            )
    details = [
        (
            "Comparison",
            "Comparable runs"
            if comparable
            else "Conditions differ; comparison withheld",
        )
    ]
    return details + (metrics if comparable else []), warnings


def _compact_gpu_status(gpu: dict) -> str:
    """Describe the observation without turning a configured setting into success."""
    if gpu.get("present") is False:
        return "Not detected; saved information retained"
    if gpu.get("present") is not True:
        return "GPU presence unknown"
    if gpu.get("configured") is None:
        return "Setup status unknown"
    boot = gpu.get("boot_state", {})
    code = boot.get("code")
    if code in {
        "recovery_pending",
        "configuration_changed",
        "identity_changed",
        "profile_conflict",
    }:
        return "Needs recovery or configuration review"
    if code in {"awaiting_cold_boot", "awaiting_boot"}:
        return "Set up; full power cycle needed"
    if code == "sm_tuning_due":
        return "SM tuning due"
    if code == "confirmed":
        if gpu.get("configured") is not True:
            return "Boot state needs review"
        return (
            "Boot confirmed; needs attention"
            if gpu.get("blockers")
            else "Unlock confirmed this boot"
        )
    if code == "driver_active":
        return "Driver running; hardware unlock unverified"
    if code == "unsupported" or gpu.get("support", {}).get("code") == "unsupported":
        return "No supported unlock"
    if gpu.get("configured"):
        return "Set up; boot not confirmed"
    if gpu.get("blockers"):
        return "Not enabled; needs attention"
    if code == "disabled":
        return "Not enabled"
    return boot.get("label", "Boot state unknown")


def _compact_workflow_stage(document: dict) -> str:
    stage = document.get("stage")
    blocked = bool(document.get("blockers")) or document.get("next_action") == "blocked"
    if stage == "cold_boot":
        if blocked:
            return "Boot check needs attention"
        if document.get("reboot_required") is True:
            return "Waiting for power cycle"
        if (
            document.get("reboot_required") is False
            and document.get("next_action") == "verify_boot"
        ):
            return "Ready to verify boot"
        return "Boot check needs attention"
    if blocked:
        return {
            "baseline": "Baseline needs attention",
            "apply": "Enable needs attention",
            "applying": "Previous enable needs attention",
            "after": "After benchmark needs attention",
            "complete": "Saved results need attention",
        }.get(stage, "Setup needs attention")
    return {
        "baseline": "Before benchmark",
        "apply": "Ready to enable",
        "applying": "Check previous enable attempt",
        "after": "After benchmark",
        "complete": "Results saved",
    }.get(stage, document.get("stage_label", "Progress unavailable"))


def _overview_comparison(benchmark: dict) -> dict:
    """Read both nested comparison records and flattened overview summaries."""
    comparison = benchmark.get("comparison")
    if isinstance(comparison, dict):
        return comparison
    return {
        "comparable": comparison is True or comparison == "comparable",
        "metrics": benchmark.get("metrics", []),
        "reasons": benchmark.get("reasons", []),
        "warnings": benchmark.get("warnings", []),
    }


def _render_compact_overview(document: dict, *, color: bool) -> str:
    devices = document.get("devices", [])
    panels = [
        render_panel(
            "My GPUs",
            [
                (
                    "GPUs",
                    str(len(devices))
                    if devices
                    else "No NVIDIA GPUs detected or saved",
                )
            ],
            list(document.get("errors", [])) + list(document.get("warnings", [])),
            [],
            color=color,
        )
    ]
    for gpu in devices:
        details = [
            ("GPU", gpu.get("name", "Unknown GPU")),
            ("Status", _compact_gpu_status(gpu)),
        ]
        temperatures = gpu.get("vram_temperatures", [])
        if temperatures:
            hottest = max(sensor["celsius"] for sensor in temperatures)
            details.append(("VRAM hottest", f"{hottest:g} °C"))
        warnings = list(gpu.get("blockers", []))
        for prerequisite in gpu.get("prerequisites", []):
            if prerequisite.get("state") not in {"passed", "ready", "available"}:
                warnings.append(
                    prerequisite.get(
                        "detail",
                        prerequisite.get("key", "Prerequisite could not be checked"),
                    )
                )
        saved = gpu.get("workflow")
        if isinstance(saved, dict):
            details.append(("Progress", _compact_workflow_stage(saved)))
            if saved.get("error"):
                warnings.append(saved["error"])
        benchmark = gpu.get("benchmark", {})
        compared = _overview_comparison(benchmark)
        if compared.get("comparable") is True:
            rows, issues = comparison_details(compared)
            details.extend(rows)
            warnings.extend(issues)
            details.append(
                ("Recorded result", "Saved measurements; current GPU not checked")
            )
        else:
            if benchmark.get("baseline") == "valid" and benchmark.get("comparison") in (
                "missing",
                "not_recorded",
            ):
                result = "Baseline saved; after result pending"
            else:
                result = benchmark.get("comparison_label", "No saved comparison")
            details.append(("Results", result))
            warnings.extend(compared.get("reasons", []))
            warnings.extend(compared.get("warnings", []))
            if benchmark.get("baseline") in {"invalid", "unknown"}:
                warnings.append(
                    benchmark.get("baseline_label", "Baseline could not be verified")
                )
        if benchmark.get("mode") == "configuration":
            details.append(
                ("Measured change", "Configuration only; no unlock attribution")
            )
        panels.append(
            render_panel(
                "GPU · " + gpu.get("pci", "Unknown PCI address"),
                details,
                warnings,
                [gpu["next"]] if gpu.get("next") else [],
                color=color,
            )
        )
    return "\n\n".join(panels)


def render_gpu_overview(document: dict, *, color: bool) -> str:
    if not document.get("detailed"):
        return _render_compact_overview(document, color=color)
    devices = document.get("devices", [])
    panels = [
        render_panel(
            "GPU overview",
            [
                (
                    "GPUs",
                    str(len(devices))
                    if devices
                    else "No NVIDIA GPUs detected or configured",
                )
            ],
            list(document.get("errors", [])) + list(document.get("warnings", [])),
            list(document.get("notes", [])),
            color=color,
        )
    ]
    for gpu in devices:
        support = gpu.get("support", {})
        configured = gpu.get("configured")
        present = gpu.get("present")
        details = [
            ("GPU", gpu.get("name", "Unknown GPU")),
            ("PCI identity", "10de:" + gpu.get("device", "unknown")),
            (
                "Presence",
                "Detected"
                if present is True
                else "Not detected"
                if present is False
                else "Unknown",
            ),
            ("Support", support.get("label", "Unknown")),
            (
                "Configured",
                "Enabled / staged"
                if configured is True
                else "Not configured"
                if configured is False
                else "Unknown",
            ),
            ("Boot evidence", gpu.get("boot_state", {}).get("label", "Unknown")),
            ("Readiness", gpu.get("readiness", {}).get("label", "Unknown")),
        ]
        if gpu.get("features"):
            details.insert(4, ("Features", ", ".join(gpu["features"])))
        for sensor in gpu.get("vram_temperatures", []):
            details.append((f"VRAM {sensor['label']}", f"{sensor['celsius']:g} °C"))
        if support.get("evidence"):
            details.append(("Qualification", support["evidence"]))
        saved_workflow = gpu.get("workflow")
        if isinstance(saved_workflow, dict):
            details.append(
                (
                    "Saved workflow",
                    saved_workflow.get("stage_label", "Progress unavailable"),
                )
            )
            if saved_workflow.get("evidence_note"):
                details.append(("Workflow evidence", saved_workflow["evidence_note"]))
        for prerequisite in gpu.get("prerequisites", []):
            if prerequisite.get("state") not in {"passed", "ready", "available"}:
                state = str(prerequisite.get("state", "unknown")).replace("_", " ")
                details.append(
                    (
                        "Prerequisite",
                        state.title()
                        + ": "
                        + prerequisite.get(
                            "detail", prerequisite.get("key", "Unknown")
                        ),
                    )
                )
        benchmark = gpu.get("benchmark", {})
        details.extend(
            (
                ("Baseline", benchmark.get("baseline_label", "Not recorded")),
                ("Comparison", benchmark.get("comparison_label", "Not recorded")),
            )
        )
        comparison_data = _overview_comparison(benchmark)
        warnings = list(gpu.get("blockers", []))
        if isinstance(saved_workflow, dict) and saved_workflow.get("error"):
            warnings.append(saved_workflow["error"])
        if comparison_data.get("comparable") is True:
            compared, comparison_warnings = comparison_details(comparison_data)
            details[-1] = compared[0]
            details.extend(compared[1:])
            warnings.extend(comparison_warnings)
        else:
            warnings.extend(comparison_data.get("reasons", []))
            warnings.extend(comparison_data.get("warnings", []))
        if benchmark.get("mode") == "configuration":
            details.append(
                ("Experiment", "Configuration change; no unlock attribution")
            )
        if benchmark.get("note"):
            details.append(("Measurement", benchmark["note"]))
        if present is False:
            warnings.append(
                "GPU not currently detected; saved configuration and evidence remain available."
            )
        elif present is not True:
            warnings.append(
                "GPU presence could not be verified; saved configuration and evidence remain available."
            )
        panels.append(
            render_panel(
                "GPU · " + gpu.get("pci", "Unknown PCI address"),
                details,
                warnings,
                [gpu["next"]] if gpu.get("next") else [],
                color=color,
            )
        )
    return "\n\n".join(panels)


def render_guided_workflow(document: dict, *, color: bool) -> str:
    detailed = document.get("detailed") is True
    details = [
        ("GPU", document.get("gpu", "Unknown GPU")),
        ("PCI address", document.get("pci", "Unknown")),
        (
            "Progress",
            document.get("stage_label", "Unknown")
            if detailed
            else _compact_workflow_stage(document),
        ),
    ]
    warnings = list(document.get("blockers", []))
    if document.get("error"):
        warnings.append(document["error"])
    if document.get("reboot_required"):
        details.append(
            ("Power cycle", "Required; fully power off and restore GPU power")
        )
    if document.get("benchmark_mode") == "configuration":
        details.append(("Experiment", "Configuration change; no unlock attribution"))
    if detailed and document.get("evidence_note"):
        details.append(("Evidence", document["evidence_note"]))
    comparison = document.get("comparison")
    if isinstance(comparison, dict):
        compared, comparison_warnings = comparison_details(comparison)
        details.extend(compared)
        warnings.extend(comparison_warnings)
        if not detailed and document.get("stage") == "complete":
            details.append(
                ("Recorded result", "Saved measurements; current GPU not checked")
            )
    steps = [document["next"]] if document.get("next") else []
    return render_panel("Guided setup", details, warnings, steps, color=color)


def render_saved_workflows(document: dict, *, color: bool) -> str:
    workflows = document.get("workflows", [])
    panels = [
        render_panel(
            "Saved guided workflows",
            [
                (
                    "Workflows",
                    str(len(workflows)) if workflows else "No saved workflows",
                )
            ],
            list(document.get("errors", [])),
            [],
            color=color,
        )
    ]
    panels.extend(
        render_guided_workflow(
            {**workflow, "detailed": document.get("detailed", False)}, color=color
        )
        for workflow in workflows
    )
    return "\n\n".join(panels)
