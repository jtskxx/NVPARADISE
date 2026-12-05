"""Exercise host-copy timings and failure paths without CUDA hardware."""

import ctypes as C
import json
import subprocess
import unittest
from unittest.mock import patch

from nvparadise import host_transfer as transfer
from nvparadise import host_transfer_worker as worker
from nvparadise.host import HostError

PCI = "0000:01:00.0"
CARD = {
    "pci": PCI,
    "vendor": "10de",
    "device": "220d",
    "subsystem": "10de:1555",
    "name": "CMP 90HX",
    "driver": "nvidia",
    "current_link_speed": "2.5 GT/s PCIe",
}


class MemoryCUDA:
    """Implement just the CUDA calls used by the worker with two CPU buffers."""

    def __init__(self, corrupt=False):
        self.corrupt = corrupt
        self.allocations = []
        self.freed = []

    def call(self, name, *args):
        if name == "cuDeviceGetPCIBusId":
            args[0].value = PCI.encode()
        elif name in ("cuMemAlloc_v2", "cuMemHostAlloc"):
            memory = C.create_string_buffer(args[1])
            self.allocations.append(memory)
            pointer = C.c_uint64 if name == "cuMemAlloc_v2" else C.c_void_p
            C.cast(args[0], C.POINTER(pointer))[0] = C.addressof(memory)
        elif name in ("cuMemcpyHtoD_v2", "cuMemcpyDtoH_v2"):
            dest, src, size = args
            C.memmove(dest.value, src.value, size)
            if self.corrupt and name == "cuMemcpyDtoH_v2":
                C.memset(dest.value, 0, size)
        elif name in ("cuMemFreeHost", "cuMemFree_v2", "cuCtxDestroy_v2"):
            self.freed.append(name)


class HostTransferTests(unittest.TestCase):
    def test_directional_timing_omits_warmup_and_checks_bytes(self):
        # First sample is slow. Timed samples each take 2 ns up and 4 ns down.
        timestamps = [0, 100, 100, 200, 200, 202, 202, 206, 206, 208, 208, 212]
        with (
            patch.object(worker, "BYTES_PER_COPY", 16),
            patch.object(worker, "REPEATS", 2),
            patch.object(worker.time, "perf_counter_ns", side_effect=timestamps),
        ):
            cuda = MemoryCUDA()
            result = worker.transfer(cuda, PCI)
            self.assertTrue(result["integrity_verified"])
            self.assertEqual(result["host_to_device_gbps"], 8)
            self.assertEqual(result["device_to_host_gbps"], 4)
            self.assertEqual(
                cuda.freed, ["cuMemFreeHost", "cuMemFree_v2", "cuCtxDestroy_v2"]
            )

    def test_corrupt_round_trip_releases_both_buffers_and_context(self):
        cuda = MemoryCUDA(corrupt=True)
        with (
            patch.object(worker, "BYTES_PER_COPY", 32),
            self.assertRaisesRegex(RuntimeError, "data mismatch"),
        ):
            worker.transfer(cuda, PCI)
        self.assertEqual(len(cuda.freed), 3)

    def test_wrong_board_and_busy_gpu_never_start_worker(self):
        busy = HostError("stop GPU workloads before measuring: 123:workload")
        for override, idle, reason in (
            ({"subsystem": "ffff:ffff"}, None, "select a supported"),
            ({}, busy, "stop GPU workloads"),
        ):
            with (
                self.subTest(override=override),
                patch.object(transfer, "require_root"),
                patch.object(
                    transfer.linkcheck,
                    "inspect",
                    return_value={"devices": [{**CARD, **override}]},
                ),
                patch.object(transfer, "require_no_gpu_workloads", side_effect=idle),
                patch.object(transfer, "run") as run,
                self.assertRaisesRegex(HostError, reason),
            ):
                transfer.measure(PCI)
            run.assert_not_called()

    def test_success_records_both_link_snapshots_and_missing_cuda_is_reported(self):
        result = {
            "pci": PCI,
            "bytes_per_copy": worker.BYTES_PER_COPY,
            "repeats": worker.REPEATS,
            "integrity_verified": True,
            "host_to_device_gbps": 1.5,
            "device_to_host_gbps": 1.4,
        }
        after = {**CARD, "current_link_speed": "5.0 GT/s PCIe"}
        with (
            patch.object(transfer, "require_root"),
            patch.object(transfer, "require_no_gpu_workloads") as idle,
            patch.object(
                transfer.linkcheck,
                "inspect",
                side_effect=[{"devices": [r]} for r in (CARD, after, CARD)],
            ),
            patch.object(
                transfer,
                "run",
                side_effect=[
                    subprocess.CompletedProcess([], 0, json.dumps(result), ""),
                    subprocess.CompletedProcess([], 1, "", "libcuda.so.1 unavailable"),
                ],
            ),
        ):
            report = transfer.measure("01:00.0")
            # Idle before the worker starts and again before the result is trusted.
            self.assertEqual(idle.call_count, 2)
            self.assertEqual(
                report["link_before"]["current_link_speed"], CARD["current_link_speed"]
            )
            self.assertEqual(
                report["link_after"]["current_link_speed"], after["current_link_speed"]
            )
            with self.assertRaisesRegex(HostError, "libcuda.so.1 unavailable"):
                transfer.measure(PCI)
