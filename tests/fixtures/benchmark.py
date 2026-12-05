"""Synthetic benchmark reports shared by measurement, menu and workflow tests."""

import copy
import hashlib
from pathlib import Path

from nvparadise import benchmark
from nvparadise.assets import tensor_bench as probe


def fixture(version=1):
    telemetry = {
        "uuid": "GPU-test",
        "pci.bus_id": "00000000:02:00.0",
        "driver_version": "535.171.04",
        "power.limit": 170.0,
        "power.draw": 100.0,
        "clocks.current.sm": 1500.0,
        "clocks.current.memory": 5001.0,
        "temperature.gpu": 40.0,
        "utilization.gpu": 100.0,
        "pstate": "P0",
    }
    protocol = (
        copy.deepcopy(probe.PROTOCOL)
        if version == 2
        else {
            "version": 1,
            "threads": 128,
            "blocks_per_sm": 4,
            "chains": 4,
            "unroll": 8,
            "iterations": 1024,
            "samples": 7,
            "warmup_seconds": 3,
            "sample_ms": 500,
            "matrix": [16, 8, 16],
            "accumulator": "fp32",
        }
    )
    before = {
        "schema": benchmark.SCHEMA,
        "passed": True,
        "phase": "before",
        "boot_id": "boot-a",
        "result_file": "/saved/before.json",
        "source_sha256": hashlib.sha256(Path(probe.__file__).read_bytes()).hexdigest(),
        "protocol": protocol,
        "kernel": "kernel",
        "pci": "0000:02:00.0",
        "pci_device": "2206",
        "device": {
            "uuid": "GPU-test",
            "name": "Test GPU",
            "pci": "0000:02:00.0",
            "sms": 68,
            "compute_capability": [8, 6],
            "driver_api": 12020,
        },
        "initial": copy.deepcopy(telemetry),
        "kernel_faults": [],
        "unlock_confirmed": False,
        "unlock_status": {
            "setting": "Disabled",
            "observed": "No successful unlock receipt this boot",
        },
        "metrics": {},
    }
    for kind in ("fp16", "bf16") if version == 1 else probe.KINDS:
        key = "tflops" if version == 1 else "rate"
        rate = 208.0 if kind == "int8" else 52.0
        operations = probe.operations_per_launch(68, kind)
        metric = {
            "passed": True,
            "median_" + key: rate,
            "min_" + key: rate,
            "max_" + key: rate,
            "cv_percent": 0.0,
            "ptx_sha256": hashlib.sha256(probe.make_ptx(kind)).hexdigest(),
            "flops_per_launch" if version == 1 else "operations_per_launch": operations,
            "samples": [
                {
                    key: rate,
                    "launches": 100,
                    "elapsed_ms": operations * 100 / (rate * 1e9),
                    "checked_values": 68 * 4 * 128 * 16,
                    "negative_pattern": bool(index % 2),
                    "before": copy.deepcopy(telemetry),
                    "after": copy.deepcopy(telemetry),
                }
                for index in range(7)
            ],
        }
        if version == 2:
            metric.update(
                unit="TOP/s" if kind == "int8" else "TFLOP/s",
                accumulator="int32" if kind == "int8" else "fp32",
            )
        before["metrics"][kind] = metric
    after = copy.deepcopy(before)
    after.update(
        phase="after",
        boot_id="boot-b",
        result_file="/saved/after.json",
        unlock_confirmed=True,
        baseline_file=before["result_file"],
        unlock_status={
            "setting": "Enabled for boot",
            "observed": "Boot unlock confirmed",
        },
    )
    for kind, metric in after["metrics"].items():
        if kind != "int8":
            for prefix in ("median_", "min_", "max_"):
                metric[prefix + key] *= 2
            for sample in metric["samples"]:
                sample[key] *= 2
                sample["elapsed_ms"] /= 2
    return before, after


def native_fixture(capability=(8, 6)):
    """Current protocol reports; historical fixtures remain frozen for compatibility."""
    reports = fixture(2)
    for document in reports:
        document["device"]["compute_capability"] = list(capability)
        document["protocol"] = probe.native_protocol(capability)
        metrics = document["metrics"]
        template = copy.deepcopy(metrics["fp16"])
        for kind in tuple(metrics):
            if kind not in document["protocol"]["workloads"]:
                del metrics[kind]
        for kind, workload in document["protocol"]["workloads"].items():
            metric = metrics.setdefault(kind, copy.deepcopy(template))
            metric["operations_per_launch"] = probe.native_operations_per_launch(
                68, capability, kind
            )
            metric["ptx_sha256"] = hashlib.sha256(
                probe.make_native_ptx(capability, kind)
            ).hexdigest()
            metric["function_attributes"] = {
                "local_bytes": 0,
                "virtual_architecture": capability[0] * 10 + capability[1],
                "binary_architecture": capability[0] * 10 + capability[1],
                "registers_per_thread": 32,
            }
            m, n, _ = workload["matrix"]
            for sample in metric["samples"]:
                sample["elapsed_ms"] = (
                    metric["operations_per_launch"]
                    * sample["launches"]
                    / (sample["rate"] * 1e9)
                )
                sample["checked_values"] = 68 * 4 * 128 * 4 * (m * n // 32)
    return reports
