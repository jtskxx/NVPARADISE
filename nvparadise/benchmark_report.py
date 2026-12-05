"""Validate benchmark evidence before saving a success or comparing rates."""

from __future__ import annotations

import math
import re
import statistics

SCHEMA = "nvparadise.tensor-benchmark.v1"
COMMON = {
    "threads": 128,
    "blocks_per_sm": 4,
    "chains": 4,
    "unroll": 8,
    "iterations": 1024,
    "samples": 7,
    "warmup_seconds": 3,
    "sample_ms": 500,
}
BLACKWELL_KINDS = ("fp16", "bf16", "int8", "fp8")
# Protocol 3 remains readable for historical reports only.
LEGACY_BLACKWELL_KINDS = (*BLACKWELL_KINDS, "mxfp8")
BLACKWELL_COMMON = {
    "threads": 256,
    "blocks_per_sm": 4,
    "chains": 8,
    "unroll": 8,
    "iterations": 1024,
    "samples": 5,
    "warmup_seconds": 1,
    "sample_ms": 250,
}


def native_protocol(capability):
    """Frozen protocol-5 contract, independent of the generated worker code."""
    turing = capability == [7, 5]
    workloads = {
        "fp16": {
            "matrix": [16, 8, 8 if turing else 16],
            "input": "fp16",
            "accumulator": "fp32",
        }
    }
    if not turing:
        workloads["bf16"] = {
            "matrix": [16, 8, 16],
            "input": "bf16",
            "accumulator": "fp32",
        }
    workloads["int8"] = {
        "matrix": [8, 8, 16] if turing else [16, 8, 32],
        "input": "int8",
        "accumulator": "int32",
    }
    if not turing:
        workloads["tf32"] = {
            "matrix": [16, 8, 8],
            "input": "tf32",
            "accumulator": "fp32",
        }
    if capability == [8, 9]:
        workloads["fp8"] = {
            "matrix": [16, 8, 32],
            "input": "e4m3",
            "accumulator": "fp32",
            "promotion_interval": 32,
        }
    return {
        **COMMON,
        "version": 5,
        "architecture": "sm" + "".join(map(str, capability)),
        "sparse": False,
        "operations_per_mac": 2,
        "validation": "all outputs per thread after every timed batch",
        "workloads": workloads,
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _number(value, *, positive: bool = False) -> bool:
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and (value > 0 if positive else value >= 0)
    )


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _pci(value) -> str:
    _require(isinstance(value, str), "missing PCI identity")
    match = re.fullmatch(
        r"([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7])", value
    )
    _require(match is not None and int(match[1], 16) <= 0xFFFF, "invalid PCI identity")
    return f"{int(match[1], 16):04x}:{match[2].lower()}"


def validate_report(document: dict, *, saved: bool = True) -> None:
    """Raise ValueError for incomplete, inconsistent or failed evidence.

    Historical protocols 1–4 remain readable. Protocol 5 describes native
    Turing/Ampere/Ada kernels; SM120 continues to use protocol 4.
    Summary statistics and operation counts must agree with the raw samples.
    """
    try:
        _validate_report(document, saved=saved)
    except (KeyError, TypeError, IndexError, OverflowError) as error:
        raise ValueError(
            f"incomplete or malformed benchmark evidence ({error})"
        ) from error


def _validate_report(document: dict, *, saved: bool) -> None:
    _require(
        isinstance(document, dict) and document.get("passed") is True,
        "benchmark did not pass correctness and kernel-fault checks",
    )
    device, protocol, metrics = (
        document[key] for key in ("device", "protocol", "metrics")
    )
    _require(
        all(isinstance(value, dict) for value in (device, protocol, metrics)),
        "malformed benchmark sections",
    )
    _require(_text(device["uuid"]) and _text(device["name"]), "missing GPU identity")
    pci = _pci(device["pci"])
    sms = device["sms"]
    capability = device["compute_capability"]
    _require(
        capability in ([7, 5], [8, 0], [8, 6], [8, 9], [12, 0]),
        "unsupported CUDA capability",
    )
    sm_limit = (
        72
        if capability == [7, 5]
        else 256
        if capability == [12, 0]
        else 144
        if capability == [8, 9]
        else 128
    )
    _require(type(sms) is int and 1 <= sms <= sm_limit, "invalid SM count")
    _require(
        type(device["driver_api"]) is int and device["driver_api"] > 0,
        "invalid CUDA driver version",
    )
    version = protocol["version"]
    _require(
        type(version) is int and version in (1, 2, 3, 4, 5),
        "unsupported benchmark protocol",
    )
    kinds = {
        1: ("fp16", "bf16"),
        2: ("fp16", "bf16", "int8"),
        3: LEGACY_BLACKWELL_KINDS,
        4: BLACKWELL_KINDS,
        5: tuple(native_protocol(capability)["workloads"]),
    }[version]
    blackwell = version in (3, 4)
    expected = {**(BLACKWELL_COMMON if blackwell else COMMON), "version": version}
    if version == 5:
        expected = native_protocol(capability)
    elif version == 1:
        expected.update(accumulator="fp32", matrix=[16, 8, 16])
    elif version == 2:
        expected.update(
            operations_per_mac=2,
            sparse=False,
            workloads={
                kind: {
                    "matrix": [16, 8, 32 if kind == "int8" else 16],
                    "accumulator": "int32" if kind == "int8" else "fp32",
                }
                for kind in kinds
            },
        )
    else:
        expected.update(
            architecture="sm120",
            operations_per_mac=2,
            sparse=False,
            validation="all 32 outputs per thread after every timed batch",
            workloads={
                "fp16": {
                    "matrix": [16, 8, 16],
                    "input": "fp16",
                    "accumulator": "fp32",
                    "block_scale": None,
                },
                "bf16": {
                    "matrix": [16, 8, 16],
                    "input": "bf16",
                    "accumulator": "fp32",
                    "block_scale": None,
                },
                "int8": {
                    "matrix": [16, 8, 32],
                    "input": "int8",
                    "accumulator": "int32",
                    "block_scale": None,
                },
                "fp8": {
                    "matrix": [16, 8, 32],
                    "input": "e4m3",
                    "accumulator": "fp32",
                    "block_scale": None,
                },
            },
        )
        if version == 3:
            expected["workloads"]["mxfp8"] = {
                "matrix": [16, 8, 32],
                "input": "e4m3",
                "accumulator": "fp32",
                "block_scale": "ue8m0",
            }
    _require(protocol == expected, "benchmark protocol parameters are invalid")
    _require(
        blackwell == (capability == [12, 0]) and (capability != [7, 5] or version == 5),
        "benchmark protocol does not match CUDA capability",
    )
    _require(
        set(metrics) == set(kinds),
        "benchmark workloads differ from the recorded protocol",
    )
    if saved:
        _require(
            document["schema"] == SCHEMA and document["kernel_faults"] == [],
            "invalid schema or recorded kernel faults",
        )
        _require(
            document.get("kernel_log_continuous", True) is True,
            "kernel log continuity was not established",
        )
        _require(
            document["phase"] in ("before", "after", "run"), "invalid benchmark phase"
        )
        _require(
            document.get("comparison_mode", "unlock")
            in ("unlock", "configuration", "standalone"),
            "invalid comparison mode",
        )
        _require(
            _pci(document["pci"]) == pci and _text(document["pci_device"]),
            "PCI identity does not match CUDA device",
        )
        _require(
            all(_text(document[key]) for key in ("boot_id", "kernel", "result_file")),
            "missing boot, kernel or result identity",
        )
        _require(
            isinstance(document["source_sha256"], str)
            and re.fullmatch(r"[0-9a-f]{64}", document["source_sha256"]) is not None,
            "invalid benchmark source checksum",
        )
    telemetry = [document["initial"]]
    for kind in kinds:
        metric = metrics[kind]
        _require(
            isinstance(metric, dict) and metric.get("passed") is True,
            f"{kind}: precision did not pass",
        )
        _require(
            isinstance(metric["ptx_sha256"], str)
            and re.fullmatch(r"[0-9a-f]{64}", metric["ptx_sha256"]) is not None,
            f"{kind}: invalid PTX checksum",
        )
        if version != 1:
            _require(
                metric["unit"] == ("TOP/s" if kind == "int8" else "TFLOP/s")
                and metric["accumulator"] == ("int32" if kind == "int8" else "fp32"),
                f"{kind}: invalid throughput units or accumulator",
            )
        matrix = (
            protocol["workloads"][kind]["matrix"]
            if version == 5
            else [16, 8, 32 if kind in ("int8", "fp8", "mxfp8") else 16]
        )
        m, n, depth = matrix
        operations = (
            sms
            * protocol["blocks_per_sm"]
            * (protocol["threads"] // 32)
            * protocol["chains"]
            * protocol["unroll"]
            * protocol["iterations"]
            * 2
            * m
            * n
            * depth
        )
        op_key = "flops_per_launch" if version == 1 else "operations_per_launch"
        rate_key = "tflops" if version == 1 else "rate"
        _require(
            type(metric[op_key]) is int and metric[op_key] == operations,
            f"{kind}: invalid operation count",
        )
        samples = metric["samples"]
        _require(
            isinstance(samples, list) and len(samples) == protocol["samples"],
            f"{kind}: expected {protocol['samples']} complete samples",
        )
        rates = []
        for index, sample in enumerate(samples):
            _require(isinstance(sample, dict), f"{kind}: malformed sample")
            launches, elapsed, rate = (
                sample[key] for key in ("launches", "elapsed_ms", rate_key)
            )
            _require(
                type(launches) is int
                and 1 <= launches <= 2048
                and _number(elapsed, positive=True)
                and _number(rate, positive=True),
                f"{kind}: invalid sample timing or rate",
            )
            _require(
                math.isclose(
                    rate, operations * launches / (elapsed * 1e9), rel_tol=1e-9
                ),
                f"{kind}: rate disagrees with timing",
            )
            checked = (
                sms
                * protocol["blocks_per_sm"]
                * protocol["threads"]
                * protocol["chains"]
                * (m * n // 32)
            )
            _require(
                type(sample["checked_values"]) is int
                and sample["checked_values"] == checked,
                f"{kind}: incomplete output checks",
            )
            _require(
                sample["negative_pattern"] is bool(index % 2),
                f"{kind}: missing signed input checks",
            )
            rates.append(rate)
            telemetry.extend((sample["before"], sample["after"]))
        summaries = {
            "median_" + rate_key: statistics.median(rates),
            "min_" + rate_key: min(rates),
            "max_" + rate_key: max(rates),
            "cv_percent": statistics.pstdev(rates) / statistics.mean(rates) * 100,
        }
        for key, expected_value in summaries.items():
            _require(
                _number(metric[key])
                and math.isclose(
                    metric[key], expected_value, rel_tol=1e-9, abs_tol=1e-9
                ),
                f"{kind}: invalid or inconsistent {key}",
            )
        if blackwell or version == 5:
            target = capability[0] * 10 + capability[1]
            attributes = metric["function_attributes"]
            _require(
                isinstance(attributes, dict)
                and attributes.get("local_bytes") == 0
                and attributes.get("virtual_architecture") == target
                and attributes.get("binary_architecture") == target
                and type(attributes.get("registers_per_thread")) is int
                and 1 <= attributes["registers_per_thread"] <= 255,
                f"{kind}: invalid native SM{target} function attributes",
            )
    for row in telemetry:
        _require(isinstance(row, dict), "malformed GPU telemetry")
        _require(
            row["uuid"] == device["uuid"] and _pci(row["pci.bus_id"]) == pci,
            "telemetry belongs to a different GPU",
        )
        _require(_text(row["driver_version"]), "missing NVIDIA driver version")
        for key in ("clocks.current.sm", "clocks.current.memory", "power.limit"):
            _require(_number(row[key], positive=True), f"invalid telemetry: {key}")
        _require(
            _number(row["power.draw"])
            and _number(row["utilization.gpu"])
            and row["utilization.gpu"] <= 100,
            "invalid power/utilization telemetry",
        )
        _require(
            _number(row["temperature.gpu"]) and row["temperature.gpu"] < 85,
            "invalid or unsafe temperature telemetry",
        )
    _require(
        len({row["driver_version"] for row in telemetry}) == 1
        and max(row["power.limit"] for row in telemetry)
        - min(row["power.limit"] for row in telemetry)
        <= 0.5,
        "driver or power limit changed within a run",
    )
