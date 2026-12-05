from __future__ import annotations

import copy
import ctypes as C
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from nvparadise import qualification as q
from nvparadise.host import HostError
from tests import PROJECT_ROOT

ASSETS = PROJECT_ROOT / "nvparadise/assets"
with patch.object(sys, "path", [str(ASSETS), *sys.path]):
    spec = importlib.util.spec_from_file_location(
        "qualification_worker", ASSETS / "qualification_worker.py"
    )
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)

PCI, PEER = "0000:01:00.0", "0000:02:00.0"
UUID = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
DEVICE = {
    "pci": PCI,
    "vendor": "10de",
    "device": "2082",
    "subsystem": "10de:0000",
    "name": "CMP",
    "driver": "nvidia",
}
IDENTITY = {"uuid": UUID, "driver_version": "test-fixture"}
INFO = {
    "pci": PCI,
    "uuid": UUID,
    "context": "primary",
    "compute_capability": [8, 0],
    "reported_sms": 80,
    "driver_api_version": 13000,
}


class FakeCUDA:
    """Sparse logical memory model: aliasing overwrites another region's pattern."""

    def __init__(self, *, aliases=False, allocation_error=0, cleanup_error=False):
        self.lib = self
        self.aliases, self.allocation_error, self.cleanup_error = (
            aliases,
            allocation_error,
            cleanup_error,
        )
        self.address = 0x10000
        self.blocks, self.physical, self.overrides = {}, {}, {}
        self.counter, self.errors, self.regions = 0, 0, 0
        self.launches, self.calls = [], []

    def cuMemAlloc_v2(self, pointer, size):
        if size != 8 and self.allocation_error:
            return self.allocation_error
        self.address += 2 * 1024**3
        pointer._obj.value = self.address
        if size == 8:
            self.errors = self.address
        else:
            self.regions += 1
            key = 1 if self.aliases and self.regions <= 2 else self.regions
            self.blocks[self.address] = (size, key)
        return 0

    def error_name(self, code):
        return f"CUDA_FAKE_ERROR_{code}"

    def call(self, name, *args):
        self.calls.append(name)
        if name in {
            "cuDevicePrimaryCtxRetain",
            "cuModuleLoadData",
            "cuModuleGetFunction",
        }:
            args[0]._obj.value = 123
        elif name == "cuMemAlloc_v2":
            code = self.cuMemAlloc_v2(*args)
            if code:
                raise RuntimeError("allocation failed")
        elif name == "cuMemGetInfo_v2":
            args[0]._obj.value = args[1]._obj.value = 4 * 1024**3
        elif name == "cuMemsetD8_v2":
            self.counter = 0
        elif name == "cuLaunchKernel":
            params = args[9]
            pointer, words, offset, salt = [
                C.cast(params[i], C.POINTER(C.c_uint64)).contents.value
                for i in range(4)
            ]
            verify = C.cast(params[4], C.POINTER(C.c_uint)).contents.value
            key = self.blocks[pointer][1]
            self.launches.append((bool(verify), pointer, words))
            if not verify:
                self.physical[key] = (offset, salt)
                self.overrides[key] = {}
            else:
                self.counter += (
                    words
                    if self.physical[key] != (offset, salt)
                    else sum(
                        value != worker.pattern_word(offset + index, salt)
                        for index, value in self.overrides[key].items()
                        if index < words
                    )
                )
        elif name == "cuMemcpyHtoD_v2":
            key = self.blocks[args[0].value][1]
            self.overrides[key][0] = args[1]._obj.value
        elif name == "cuMemcpyDtoH_v2":
            address = args[1].value if isinstance(args[1], C.c_uint64) else args[1]
            if address == self.errors:
                args[0]._obj.value = self.counter
            else:
                base = next(
                    base
                    for base, (size, _) in self.blocks.items()
                    if base <= address < base + size
                )
                key = self.blocks[base][1]
                offset, salt = self.physical[key]
                index = (address - base) // 8
                args[0]._obj.value = self.overrides[key].get(
                    index, worker.pattern_word(offset + index, salt)
                )
        elif name == "cuMemFree_v2" and self.cleanup_error:
            raise RuntimeError("fake cleanup failure")


def success_worker(check="memory"):
    cuda = FakeCUDA()
    result = worker.memory_check(cuda, C.c_int(0), INFO, 2)
    result.update(schema=q.WORKER_SCHEMA, check=check, worker_sha256="hash")
    return result


class WorkerTests(unittest.TestCase):
    def test_distinct_addresses_and_complement_do_not_repeat_above_four_gib(self):
        indices = [0, 1, 2**29, 2**32, 2**33]
        words = [worker.pattern_word(index, worker.SALT) for index in indices]
        self.assertEqual(len(words), len(set(words)))
        for index, value in zip(indices, words):
            self.assertEqual(
                worker.pattern_word(index, worker.SALT ^ worker.MASK),
                value ^ worker.MASK,
            )

    def test_full_fill_precedes_verify_and_uses_primary_context(self):
        cuda = FakeCUDA()
        result = worker.memory_check(cuda, C.c_int(0), INFO, 2)
        self.assertTrue(result["passed"])
        self.assertTrue(result["verifier_self_test"])
        self.assertEqual(result["coverage"]["allocated_bytes"], 3840 * q.MIB)
        count = result["allocation_count"]
        for start in (2, 2 + count * 2):  # initial two launches are verifier self-test
            self.assertEqual(
                [item[0] for item in cuda.launches[start : start + 2 * count]],
                [False] * count + [True] * count,
            )
        self.assertIn("cuDevicePrimaryCtxRetain", cuda.calls)
        self.assertIn("cuDevicePrimaryCtxRelease_v2", cuda.calls)
        self.assertNotIn("cuCtxCreate_v2", cuda.calls)

    def test_aliasing_between_simultaneously_allocated_regions_fails(self):
        result = worker.memory_check(FakeCUDA(aliases=True), C.c_int(0), INFO, 2)
        self.assertFalse(result["passed"])
        self.assertGreater(result["passes"][0]["mismatched_words"], 0)
        self.assertIn("aliasing", result["reason"])

    def test_non_oom_allocation_error_and_cleanup_errors_fail(self):
        for cuda, reason in (
            (FakeCUDA(allocation_error=999), "CUDA_FAKE_ERROR"),
            (FakeCUDA(cleanup_error=True), "cleanup_errors"),
        ):
            with self.subTest(reason=reason):
                result = worker.memory_check(cuda, C.c_int(0), INFO, 2)
                self.assertFalse(result["passed"])
                self.assertIn(reason, json.dumps(result))

    def test_low_free_memory_cannot_claim_full_coverage(self):
        result = worker.coverage(
            1024 * q.MIB, 1024 * q.MIB, 1280 * q.MIB, 8192 * q.MIB, 256 * q.MIB
        )
        self.assertFalse(result["sufficient"])

    def test_missing_torch_is_not_tested(self):
        with patch.dict(sys.modules, {"torch": None}):
            result = worker.torch_check(FakeCUDA(), C.c_int(0), INFO, 2)
        self.assertEqual(result["status"], "not_tested")
        self.assertFalse(result["passed"])

    def test_contradictory_success_metadata_is_rejected(self):
        report = success_worker()
        q.validate_worker(report, "memory", PCI, IDENTITY, "hash", 2)
        mutations = [
            lambda r: r["device"].update(uuid="GPU-other"),
            lambda r: r.update(worker_sha256="other"),
            lambda r: r["coverage"].update(allocated_bytes=1024),
            lambda r: r["passes"][1].update(salt=r["passes"][0]["salt"]),
            lambda r: r["passes"][0].update(mismatched_words=1),
            lambda r: r.update(verifier_self_test=False),
        ]
        for mutate in mutations:
            changed = copy.deepcopy(report)
            mutate(changed)
            with self.assertRaises(ValueError):
                q.validate_worker(changed, "memory", PCI, IDENTITY, "hash", 2)

    def test_subprocess_timeout_and_nonzero_success_are_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            args = (
                "memory",
                PCI,
                IDENTITY,
                Path(directory),
                {q.ASSETS[0]: "hash"},
                2,
                time.monotonic() + 100,
                sys.executable,
            )
            with patch.object(
                q, "run_command", side_effect=HostError("Command timed out")
            ):
                self.assertFalse(q._worker(*args)["passed"])
            completed = subprocess.CompletedProcess(
                [], 3, json.dumps(success_worker()), "failed late"
            )
            with patch.object(q, "run_command", return_value=completed):
                result = q._worker(*args)
                self.assertFalse(result["passed"])
                self.assertEqual(result["returncode"], 3)

    def test_malformed_worker_sections_are_persistable_failures(self):
        mutations = [
            lambda r: r.update(device=[]),
            lambda r: r["device"].update(uuid=123),
            lambda r: r.update(coverage=[]),
        ]
        with tempfile.TemporaryDirectory() as directory:
            args = (
                "memory",
                PCI,
                IDENTITY,
                Path(directory),
                {q.ASSETS[0]: "hash"},
                2,
                time.monotonic() + 100,
                sys.executable,
            )
            for mutate in mutations:
                report = copy.deepcopy(success_worker())
                mutate(report)
                with self.subTest(report=report), self.assertRaises(ValueError):
                    q.validate_worker(report, "memory", PCI, IDENTITY, "hash", 2)
                with patch.object(
                    q,
                    "run_command",
                    return_value=subprocess.CompletedProcess(
                        [], 0, json.dumps(report), ""
                    ),
                ):
                    self.assertFalse(q._worker(*args)["passed"])


class QualificationTests(unittest.TestCase):
    def harness(self, directory):
        stack = ExitStack()
        stack.enter_context(patch.object(q, "require_root"))
        stack.enter_context(patch.object(q.cmp_driver, "trusted"))
        stack.enter_context(patch.object(q, "gpu_client_processes", return_value=[]))
        stack.enter_context(
            patch.object(
                q, "nvidia_devices", return_value=[DEVICE, {**DEVICE, "pci": PEER}]
            )
        )
        stack.enter_context(patch.object(q, "_identity", return_value=IDENTITY))
        stack.enter_context(
            patch.object(q, "_kernel_log", return_value="baseline kernel log\n")
        )
        stack.enter_context(patch.object(q, "boot_id", return_value="fixture-boot"))
        return stack

    def test_inventory_includes_provisioned_identity_without_unlock_support(self):
        with patch.object(
            q,
            "run_command",
            side_effect=AssertionError("inventory must not execute workers"),
        ):
            result = q.inspect(
                [{**DEVICE, "device": "20b5"}, {**DEVICE, "device": "ffff"}]
            )
        self.assertTrue(result["devices"][0]["qualification_candidate"])
        self.assertIn("Not inferred", result["devices"][0]["origin"])
        self.assertFalse(result["devices"][1]["qualification_candidate"])

    def test_missing_optional_torch_never_becomes_overall_success(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            self.harness(directory),
            patch.object(
                q,
                "_worker",
                side_effect=[
                    {"status": "passed", "passed": True},
                    {
                        "status": "not_tested",
                        "passed": False,
                        "reason": "missing torch",
                    },
                ],
            ),
        ):
            result = q.run(PCI, torch=True, root=Path(directory))
            self.assertFalse(result["passed"])
            self.assertEqual(result["status"], "incomplete")
            with patch.object(
                q,
                "nvidia_devices",
                side_effect=AssertionError("show must use saved evidence"),
            ):
                self.assertEqual(q.show(PCI, Path(directory)), result)
            self.assertEqual(len(list((Path(directory) / PCI).glob("*.json"))), 2)

    def test_memory_failure_skips_optional_gpu_work_and_is_persisted(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            self.harness(directory),
            patch.object(
                q,
                "_worker",
                return_value={"status": "failed", "passed": False, "reason": "timeout"},
            ) as run_worker,
            patch.object(q, "_peer") as peer_worker,
        ):
            result = q.run(PCI, peer=PEER, torch=True, root=Path(directory))
            self.assertFalse(result["passed"])
            self.assertEqual(result["checks"]["peer"]["status"], "not_tested")
            run_worker.assert_called_once()
            peer_worker.assert_not_called()
            self.assertTrue(Path(result["result_file"]).is_file())

    def test_xid_and_log_rotation_fail_an_otherwise_passing_run(self):
        for after in (
            "baseline kernel log\nNVRM: Xid (PCI:0000:01:00): 31\n",
            "rotated log\n",
        ):
            with (
                self.subTest(after=after),
                tempfile.TemporaryDirectory() as directory,
                self.harness(directory),
                patch.object(
                    q, "_worker", return_value={"status": "passed", "passed": True}
                ),
                patch.object(
                    q, "_kernel_log", side_effect=["baseline kernel log\n", after]
                ),
            ):
                result = q.run(PCI, root=Path(directory))
                self.assertFalse(result["passed"])
                self.assertEqual(result["checks"]["kernel_faults"]["status"], "failed")

    def test_interruption_saves_incomplete_evidence_and_propagates(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            self.harness(directory),
            patch.object(q, "_worker", side_effect=KeyboardInterrupt),
        ):
            with self.assertRaises(KeyboardInterrupt):
                q.run(PCI, root=Path(directory))
            result = q.show(PCI, Path(directory))
            self.assertFalse(result["passed"])
            self.assertEqual(result["checks"]["execution"]["status"], "failed")

    def test_missing_compiler_and_asymmetric_peer_failure(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(q, "_snapshot", return_value={"status": "unavailable"}),
        ):
            work = Path(directory)
            with patch.object(q.shutil, "which", return_value=None):
                self.assertEqual(
                    q._peer(PCI, PEER, work, time.monotonic() + 100)["status"],
                    "not_tested",
                )
            (work / "qualification-peer").write_bytes(b"fake native binary")
            passing = {
                "passed": True,
                "stage": "complete",
                "cuda_error": 0,
                "bytes": 16 * q.MIB,
                "copy_gbps": 10.0,
                "protocol": 2,
                "sm_reads_verified": True,
                "sm_writes_verified": True,
            }
            responses = [
                subprocess.CompletedProcess([], 0, "", ""),
                subprocess.CompletedProcess([], 0, json.dumps(passing), ""),
                subprocess.CompletedProcess(
                    [], 1, json.dumps({**passing, "passed": False}), ""
                ),
            ]
            with (
                patch.object(q.shutil, "which", return_value="/usr/bin/cc"),
                patch.object(q, "run_command", side_effect=responses),
            ):
                result = q._peer(PCI, PEER, work, time.monotonic() + 100)
            self.assertFalse(result["passed"])
            self.assertEqual(
                [(row["source"], row["target"]) for row in result["directions"]],
                [(PCI, PEER), (PEER, PCI)],
            )
            self.assertEqual(result["nvlink_exercised"], "not_proven")

            responses = [
                subprocess.CompletedProcess([], 0, "", ""),
                subprocess.CompletedProcess([], 1, json.dumps({"passed": False}), ""),
            ]
            with (
                patch.object(q.shutil, "which", return_value="/usr/bin/cc"),
                patch.object(q, "run_command", side_effect=responses) as commands,
            ):
                result = q._peer(PCI, PEER, work, time.monotonic() + 100)
            self.assertFalse(result["passed"])
            self.assertEqual(len(result["directions"]), 1)
            self.assertEqual(commands.call_count, 2)  # Build and first direction only.

    def test_observed_nvlink_topology_is_separate_from_transfer_route(self):
        snapshot = {
            "stdout": "        GPU0 GPU1 CPU Affinity\nGPU0    X    NV4  0-31\nGPU1    NV4  X    0-31\n"
        }
        self.assertEqual(
            q._topology_link(snapshot, "0", "1"),
            {"observed_topology": "NVLink", "topology_link": "NV4"},
        )
        snapshot["stdout"] = snapshot["stdout"].replace("NV4", "PHB")
        self.assertEqual(
            q._topology_link(snapshot, "1", "0")["observed_topology"], "PCIe"
        )

    def test_saved_peer_success_requires_both_directions_and_cleanup_evidence(self):
        direction = {
            "passed": True,
            "stage": "complete",
            "cuda_error": 0,
            "returncode": 0,
            "bytes": 16 * q.MIB,
            "copy_gbps": 10.0,
        }
        peer_result = {
            "passed": True,
            "status": "passed",
            "binary_sha256": "a" * 64,
            "transport": "unproven",
            "nvlink_exercised": "not_proven",
            "directions": [
                {**direction, "source": PCI, "target": PEER},
                {**direction, "source": PEER, "target": PCI},
            ],
        }
        checks = {
            "memory": success_worker(),
            "identity": {"status": "passed", "passed": True},
            "kernel_faults": {"status": "passed", "passed": True},
            "peer": peer_result,
        }
        report = {
            "schema": q.SCHEMA,
            "status": "passed",
            "passed": True,
            "pci": PCI,
            "peer": PEER,
            "checks": checks,
            "requested_checks": list(checks),
            "repeats": 2,
            "identities_before": {PCI: IDENTITY},
            "source_sha256": {q.ASSETS[0]: "hash"},
        }
        mutations = [
            lambda r: r.update(directions=[]),
            lambda r: r["directions"].pop(),
            lambda r: r["directions"].__setitem__(1, copy.deepcopy(r["directions"][0])),
            lambda r: r["directions"][1].update(
                cuda_error=999, stage="cleanup_cuMemFree"
            ),
            lambda r: r["directions"][0].update(returncode=1),
            lambda r: r.update(binary_sha256="missing"),
            lambda r: r.update(nvlink_exercised=True),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(json.dumps(report))
            self.assertTrue(q.load(path)["passed"])
            for mutation in mutations:
                changed = copy.deepcopy(report)
                mutation(changed["checks"]["peer"])
                path.write_text(json.dumps(changed))
                with self.assertRaisesRegex(HostError, "worker evidence"):
                    q.load(path)

    def test_saved_success_without_worker_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            checks = {
                name: {"passed": True, "status": "passed"}
                for name in ("memory", "identity", "kernel_faults")
            }
            path.write_text(
                json.dumps(
                    {
                        "schema": q.SCHEMA,
                        "passed": True,
                        "status": "passed",
                        "checks": checks,
                        "requested_checks": list(checks),
                    }
                )
            )
            with self.assertRaisesRegex(HostError, "worker evidence"):
                q.load(path)

    def test_saved_malformed_worker_and_identity_have_a_controlled_error(self):
        checks = {
            "memory": success_worker(),
            "identity": {"status": "passed", "passed": True},
            "kernel_faults": {"status": "passed", "passed": True},
        }
        report = {
            "schema": q.SCHEMA,
            "status": "passed",
            "passed": True,
            "pci": PCI,
            "checks": checks,
            "requested_checks": list(checks),
            "repeats": 2,
            "identities_before": {PCI: IDENTITY},
            "source_sha256": {q.ASSETS[0]: "hash"},
        }
        mutations = [
            lambda r: r["checks"]["memory"].update(device=[]),
            lambda r: r["checks"]["memory"].update(coverage=[]),
            lambda r: r["identities_before"].update({PCI: []}),
            lambda r: r.update(repeats=True),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            for mutate in mutations:
                changed = copy.deepcopy(report)
                mutate(changed)
                path.write_text(json.dumps(changed))
                with self.assertRaisesRegex(HostError, "worker evidence"):
                    q.load(path)

    def test_saved_claim_cannot_contradict_requested_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(
                json.dumps(
                    {
                        "schema": q.SCHEMA,
                        "passed": True,
                        "status": "passed",
                        "checks": {},
                        "requested_checks": [
                            "memory",
                            "kernel_faults",
                            "identity",
                            "torch",
                        ],
                    }
                )
            )
            with self.assertRaises(HostError):
                q.load(path)

    def test_active_clients_rejected_without_attempting_worker(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            self.harness(directory),
            patch.object(
                q,
                "gpu_client_processes",
                return_value=[{"pid": 555, "command": "miner"}],
            ),
            patch.object(q, "_worker") as run_worker,
        ):
            with self.assertRaisesRegex(HostError, "Stop active GPU clients"):
                q.run(PCI, root=Path(directory))
            run_worker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
