"""Persist comparable before/after Tensor measurements for one physical GPU."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import platform
import re
import statistics
import sys
import time
from importlib import resources
from pathlib import Path

from . import tensor
from .benchmark_report import SCHEMA, validate_report
from .files import FileError, atomic_write, read_json, write_json
from .gpu_profiles import nvidia_devices
from .host import HostError, boot_id, normalize_bdf, require_root, run

ROOT = Path("/var/lib/nvparadise/benchmarks")
CACHE = Path("/var/cache/nvparadise/benchmark")


def kernel_log() -> str:
    for command in (
        ["dmesg", "--color=never"],
        ["journalctl", "-k", "-b", "--no-pager", "-o", "short-monotonic"],
    ):
        try:
            result = run(command, check=False, timeout=15)
        except HostError:
            continue
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout
    raise HostError("readable kernel logs are required to check benchmark GPU faults")


def new_faults(before: str, after: str) -> list[str]:
    old = set(before.splitlines())
    return [
        line
        for line in after.splitlines()
        if line not in old
        and re.search(
            r"NVRM:.*(?:Xid|fallen off|RmInitAdapter)|GPU.*(?:fallen off|reset failed)",
            line,
            re.I,
        )
    ]


def compare(before: dict, after: dict) -> dict:
    reasons, warnings, rows = [], [], []
    for label, document in (("Before", before), ("After", after)):
        try:
            validate_report(document)
        except ValueError as error:
            reasons.append(f"{label}: {error}.")
    if reasons:
        return {"comparable": False, "reasons": reasons, "metrics": [], "warnings": []}
    mode = before.get("comparison_mode", "unlock")
    configuration = mode == "configuration"
    if mode not in {"unlock", "configuration"} or mode != after.get(
        "comparison_mode", "unlock"
    ):
        reasons.append("Comparison modes differ or are not a before/after experiment.")
    if before.get("protocol", {}).get("version") in (3, 4) and not configuration:
        reasons.append(
            "SM120 has no verified Tensor unlock; use configuration mode for research measurements."
        )
    if reasons:
        return {"comparable": False, "reasons": reasons, "metrics": [], "warnings": []}
    if configuration:
        warnings.append(
            "Configuration comparison: measured changes are not attributed to a verified Tensor unlock."
        )
    for field in ("source_sha256", "protocol", "pci", "pci_device"):
        if before.get(field) != after.get(field):
            reasons.append(f"Changed benchmark condition: {field}.")
    if before.get("kernel") != after.get("kernel"):
        (warnings if configuration else reasons).append(
            f"Kernel changed: {before.get('kernel')} → {after.get('kernel')}."
        )
    for field in ("uuid", "compute_capability"):
        if before["device"].get(field) != after["device"].get(field):
            reasons.append(f"Changed GPU identity/configuration: {field}.")
    for field in ("sms", "driver_api"):
        first, second = (document["device"].get(field) for document in (before, after))
        if first != second:
            (warnings if configuration else reasons).append(
                f"GPU {field} changed: {first} → {second}."
            )
    if before.get("phase") != "before" or after.get("phase") != "after":
        reasons.append("A saved before/after pair is required.")
    if not configuration:
        baseline_status, unlocked_status = (
            before.get("unlock_status"),
            after.get("unlock_status"),
        )
        if (
            before.get("unlock_confirmed") is not False
            or not isinstance(baseline_status, dict)
            or baseline_status.get("setting") != "Disabled"
            or baseline_status.get("observed")
            != "No successful unlock receipt this boot"
        ):
            reasons.append("A clean, disabled-unlock baseline is required.")
        if (
            after.get("unlock_confirmed") is not True
            or not isinstance(unlocked_status, dict)
            or unlocked_status.get("setting") != "Enabled for boot"
            or unlocked_status.get("observed") != "Boot unlock confirmed"
        ):
            reasons.append("A confirmed post-unlock run is required.")
    if not configuration and before.get("boot_id") == after.get("boot_id"):
        reasons.append("The before and after runs belong to the same boot.")
    if (
        not before.get("result_file")
        or after.get("baseline_file") != before["result_file"]
    ):
        reasons.append(
            "The after run belongs to a different saved baseline; run benchmark after again."
        )
    kinds = set(before["metrics"])
    allowed = {"fp16", "bf16", "int8", "tf32", "fp8", "mxfp8"}
    if kinds != set(after["metrics"]) or not kinds or kinds - allowed:
        reasons.append(
            "Benchmark workloads differ; record a new before/after pair with the same version."
        )
        return {"comparable": False, "reasons": reasons, "metrics": [], "warnings": []}
    for kind in (
        name
        for name in ("fp16", "bf16", "int8", "tf32", "fp8", "mxfp8")
        if name in kinds
    ):
        first, second = before["metrics"][kind], after["metrics"][kind]
        unit = "TOP/s" if kind == "int8" else "TFLOP/s"
        if (
            first.get("unit", "TFLOP/s") != unit
            or second.get("unit", "TFLOP/s") != unit
        ):
            reasons.append(f"{kind}: throughput units do not match the workload.")
        if first["ptx_sha256"] != second["ptx_sha256"]:
            reasons.append(f"{kind}: benchmark kernel changed.")
        if first["cv_percent"] > 5 or second["cv_percent"] > 5:
            reasons.append(
                f"{kind}: sample variation exceeds 5%; repeat on an idle GPU."
            )
        telemetry = [
            sample[point]
            for result in (first, second)
            for sample in result["samples"]
            for point in ("before", "after")
        ]
        for result in (first, second):
            readings = [
                sample[point]
                for sample in result["samples"]
                for point in ("before", "after")
            ]
            if (
                len({row["driver_version"] for row in readings}) != 1
                or max(row["power.limit"] for row in readings)
                - min(row["power.limit"] for row in readings)
                > 0.5
            ):
                reasons.append(
                    f"{kind}: driver or power limit changed within a run; repeat under stable settings."
                )
        if len({row["driver_version"] for row in telemetry}) != 1:
            versions = sorted({row["driver_version"] for row in telemetry})
            (warnings if configuration else reasons).append(
                f"{kind}: NVIDIA driver versions differ: {', '.join(versions)}."
            )
        if (
            max(row["power.limit"] for row in telemetry)
            - min(row["power.limit"] for row in telemetry)
            > 0.5
        ):
            limits = sorted({row["power.limit"] for row in telemetry})
            (warnings if configuration else reasons).append(
                f"{kind}: power limits differ: {limits} W."
            )
        clocks = [
            statistics.median(
                sample["after"]["clocks.current.sm"] for sample in result["samples"]
            )
            for result in (first, second)
        ]
        temperatures = [
            statistics.median(
                sample["after"]["temperature.gpu"] for sample in result["samples"]
            )
            for result in (first, second)
        ]
        if min(clocks) <= 0:
            reasons.append(f"{kind}: invalid SM clock measurement.")
        elif (configuration and clocks[0] != clocks[1]) or abs(
            clocks[1] / clocks[0] - 1
        ) > 0.05:
            warnings.append(
                f"{kind}: median SM clocks changed from {clocks[0]:.0f} to {clocks[1]:.0f} MHz; performance includes that effect."
            )
        memory_clocks = [
            statistics.median(
                sample["after"].get("clocks.current.memory", 0)
                for sample in result["samples"]
            )
            for result in (first, second)
        ]
        if memory_clocks[0] != memory_clocks[1]:
            warnings.append(
                f"{kind}: median memory clocks changed from {memory_clocks[0]:.0f} to {memory_clocks[1]:.0f} MHz."
            )
        if abs(temperatures[1] - temperatures[0]) > 10:
            warnings.append(f"{kind}: GPU temperatures differ by more than 10 C.")
        rates = [
            result.get("median_rate", result.get("median_tflops"))
            for result in (first, second)
        ]
        if any(
            not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
            for value in rates
        ):
            reasons.append(f"{kind}: invalid throughput measurement.")
            continue
        rows.append(
            {
                "kind": kind,
                "before_rate": rates[0],
                "after_rate": rates[1],
                "unit": unit,
                "ratio": rates[1] / rates[0],
                "percent_change": (rates[1] / rates[0] - 1) * 100,
                "before_sm_mhz": clocks[0],
                "after_sm_mhz": clocks[1],
            }
        )
    return {
        "comparable": not reasons,
        "reasons": list(dict.fromkeys(reasons)),
        "warnings": warnings,
        "metrics": rows if not reasons else [],
    }


def comparison_directory(pci: str, root: Path, mode: str) -> Path:
    if mode not in {"unlock", "configuration"}:
        raise HostError("choose comparison mode unlock or configuration")
    directory = root / normalize_bdf(pci)
    return directory / "configuration" if mode == "configuration" else directory


def saved_pairs(
    *,
    mode: str | None = None,
    device_ids: tuple[str, ...] | None = None,
    root: Path | None = None,
) -> list[dict]:
    """Index recorded pairs without probing, binding or requiring a live GPU."""
    root = ROOT if root is None else root
    if root.is_symlink():
        raise HostError("benchmark result directory must not be a symlink")
    if not root.is_dir():
        return []
    pairs = []
    for directory in sorted(root.iterdir()):
        if directory.is_symlink() or not directory.is_dir():
            continue
        try:
            pci = normalize_bdf(directory.name)
        except HostError:
            continue
        if pci != directory.name:
            continue
        for selected_mode in (mode,) if mode else ("unlock", "configuration"):
            path = comparison_directory(pci, root, selected_mode)
            if path.is_symlink():
                continue
            try:
                before, after = (
                    read_json(path / (phase + ".json"), {})
                    for phase in ("before", "after")
                )
                for phase, report in (("before", before), ("after", after)):
                    validate_report(report)
                    if (
                        report["phase"] != phase
                        or normalize_bdf(report["pci"]) != pci
                        or report.get("comparison_mode", "unlock") != selected_mode
                    ):
                        raise ValueError("record does not belong to this saved pair")
            except (FileError, ValueError, HostError):
                continue
            if device_ids is not None and before["pci_device"] not in device_ids:
                continue
            name = "".join(c for c in before["device"]["name"] if c.isprintable())[:80]
            pairs.append(
                {
                    "pci": pci,
                    "gpu": name,
                    "pci_device": before["pci_device"],
                    "mode": selected_mode,
                }
            )
    return pairs


def baseline_issue(
    pci: str, device_id: str, *, mode: str = "unlock", root: Path | None = None
) -> str | None:
    """Read-only menu hint; measure() independently repeats all evidence checks."""
    root = ROOT if root is None else root
    try:
        before = read_json(comparison_directory(pci, root, mode) / "before.json", {})
        if not before:
            return "Record a before benchmark first."
        validate_report(before)
        if (
            before["phase"] != "before"
            or before["pci"] != normalize_bdf(pci)
            or before["pci_device"] != device_id
            or before.get("comparison_mode", "unlock") != mode
        ):
            return "The saved baseline belongs to a different GPU or comparison mode."
        current = (
            resources.files("nvparadise")
            .joinpath("assets/tensor_bench.py")
            .read_bytes()
        )
        if before["source_sha256"] != hashlib.sha256(current).hexdigest():
            return "The benchmark changed; record a new before benchmark."
    except (FileError, ValueError, HostError, OSError):
        return "The saved baseline is unreadable or invalid; record it again."
    return None


def saved_comparison(
    pci: str, root: Path = ROOT, *, mode: str = "unlock", profile: str | None = None
) -> dict:
    directory = comparison_directory(pci, root, mode)
    before, after = (
        read_json(directory / (phase + ".json"), {}) for phase in ("before", "after")
    )
    if not before or not after:
        raise HostError(
            "record both benchmark before and benchmark after for this PCI address first"
        )
    result = compare(before, after)
    if result["comparable"]:
        if (
            before["pci"] != normalize_bdf(pci)
            or before.get("comparison_mode", "unlock") != mode
        ):
            result.update(comparable=False, metrics=[])
            result["reasons"].append(
                "Saved records do not belong to the selected PCI address and comparison mode."
            )
        if profile is not None:
            from .gpu_profiles import PROFILES_BY_KEY

            selected = PROFILES_BY_KEY.get(profile)
            if selected is None or before["pci_device"] not in selected.device_ids:
                result.update(comparable=False, metrics=[])
                result["reasons"].append("Saved GPU does not match --gpu.")
    return {
        "status": "benchmark-comparison",
        "pci": normalize_bdf(pci),
        "comparison_mode": mode,
        "before_file": before.get("result_file") if isinstance(before, dict) else None,
        "after_file": after.get("result_file") if isinstance(after, dict) else None,
        "comparison": result,
    }


def measure(
    phase: str,
    pci: str,
    profile: str | None = None,
    root: Path = ROOT,
    cache: Path = CACHE,
    *,
    mode: str = "unlock",
) -> dict:
    require_root()
    if phase not in {"before", "after", "run"}:
        raise HostError("choose benchmark before, after or run")
    pci = normalize_bdf(pci)
    directory = comparison_directory(pci, root, mode)
    if phase == "run":
        directory = comparison_directory(pci, root, "unlock")
    device = next((item for item in nvidia_devices() if item["pci"] == pci), None)
    if device is None or (profile is not None and device.get("profile") != profile):
        raise HostError("selected NVIDIA GPU was not found or does not match --gpu")
    if device["driver"] != "nvidia":
        raise HostError("the NVIDIA driver must be bound before benchmarking")
    row, unlocked = None, None
    if device.get("profile"):
        status = tensor.status(pci)
        if status["pending_recovery"] or len(status["gpus"]) != 1:
            raise HostError("resolve Tensor configuration recovery before benchmarking")
        row = status["gpus"][0]
        unlocked = (
            row["setting"] == "Enabled for boot"
            and row["observed"] == "Boot unlock confirmed"
        )
    if phase != "run" and mode == "unlock":
        if row is None:
            raise HostError(
                "consumer unlock comparisons require an eligible GeForce; use --mode configuration for CMP/other GPUs"
            )
        if phase == "before" and (
            row["setting"] != "Disabled"
            or row["observed"] != "No successful unlock receipt this boot"
        ):
            raise HostError(
                "baseline requires a disabled unlock with no unlock receipt this boot; disable and cold boot first"
            )
        if phase == "after" and not unlocked:
            raise HostError(
                "after benchmark requires a successful unlock receipt from a new boot; check tensor status"
            )
    tensor._mkdir(directory)
    before = {}
    if phase == "after":
        before = read_json(directory / "before.json", {})
        try:
            validate_report(before)
        except ValueError as error:
            raise HostError(
                f"a valid passing benchmark before result is required: {error}"
            ) from error
        if (
            before["phase"] != "before"
            or before["pci"] != pci
            or before["pci_device"] != device["device"]
            or before.get("comparison_mode", "unlock") != mode
        ):
            raise HostError(
                "saved baseline belongs to a different GPU, phase or comparison mode; record before again"
            )
    source = (
        resources.files("nvparadise").joinpath("assets/tensor_bench.py").read_bytes()
    )
    if before and before["source_sha256"] != hashlib.sha256(source).hexdigest():
        raise HostError("benchmark code changed; record a fresh before result first")
    tensor._mkdir(cache)
    script = cache / "tensor_bench.py"
    tensor._trusted(script)
    atomic_write(script, source)
    log_before = kernel_log()
    try:
        completed = run(
            [sys.executable, str(script), "--pci", pci], check=False, timeout=180
        )
        report = json.loads(completed.stdout)
        if not isinstance(report, dict):
            raise ValueError("benchmark did not return an object")
        report["passed"] = report.get("passed") is True and completed.returncode == 0
    except (HostError, ValueError) as error:
        report = {"passed": False, "error": str(error)}
    continuous = False
    try:
        log_after = kernel_log()
        continuous = (
            bool(log_before.splitlines())
            and log_before.splitlines()[-1] in log_after.splitlines()
        )
        faults = new_faults(log_before, log_after)
        if not continuous:
            report.update(
                passed=False,
                error="Cannot verify post-benchmark kernel faults: kernel log was truncated or rotated",
            )
    except HostError as error:
        faults = []
        report.update(
            passed=False, error=f"Cannot verify post-benchmark kernel faults: {error}"
        )
    report.update(
        {
            "status": "benchmark-result",
            "schema": SCHEMA,
            "phase": phase,
            "pci": pci,
            "pci_device": device["device"],
            "pci_subsystem": device.get("subsystem", "unknown"),
            "gpu": device["name"],
            "boot_id": boot_id(),
            "kernel": platform.release(),
            "source_sha256": hashlib.sha256(source).hexdigest(),
            "unlock_confirmed": unlocked,
            "unlock_status": row,
            "comparison_mode": "standalone" if phase == "run" else mode,
            "time": dt.datetime.now(dt.timezone.utc).isoformat(),
            "kernel_faults": faults,
            "kernel_log_continuous": continuous,
        }
    )
    if faults:
        report["passed"] = False
        report["error"] = "New NVIDIA kernel faults occurred during the benchmark"
    path = directory / f"{time.time_ns()}-{phase}.json"
    report["result_file"] = str(path)
    if report["passed"]:
        try:
            validate_report(report)
            if report["protocol"]["version"] not in (4, 5):
                raise ValueError("current worker must return protocol 4 or 5")
        except ValueError as error:
            report.update(passed=False, error=f"Invalid benchmark report: {error}")
    if not report["passed"]:
        # Unexpected worker output must not reach the success renderer or aliases.
        report.pop("metrics", None)
        report.pop("comparison", None)
    if report["passed"] and phase == "after":
        report["baseline_file"] = before["result_file"]
        report["comparison"] = compare(before, report)
    for target in (path, directory / f"{phase}.json"):
        tensor._trusted(target)
    write_json(path, report, mode=0o644)
    # Failed attempts remain in history and never replace a passing baseline.
    if report["passed"]:
        write_json(directory / f"{phase}.json", report, mode=0o644)
    return report
