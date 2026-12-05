import contextlib
import copy
import hashlib
import io
import json
import statistics
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nvparadise import benchmark
from nvparadise.assets import tensor_bench as probe
from nvparadise.benchmark_report import validate_report
from nvparadise.branding import render_result
from nvparadise.cli import build_parser, interactive_argv
from nvparadise.console.menu import _tensor_profile_argv
from nvparadise.files import FileError
from nvparadise.gpu_profiles import nvidia_devices, tensor_devices
from nvparadise.host import HostError
from tests import FIXTURES
from tests.fixtures.benchmark import fixture, native_fixture


def blackwell_fixture():
    sms = 70
    telemetry = {
        "uuid": "GPU-blackwell",
        "pci.bus_id": "00000000:01:00.0",
        "driver_version": "610.43.02",
        "power.limit": 250.0,
        "power.draw": 90.0,
        "clocks.current.sm": 2497.0,
        "clocks.current.memory": 17001.0,
        "temperature.gpu": 45.0,
        "utilization.gpu": 100.0,
        "pstate": "P0",
    }
    before = {
        "schema": benchmark.SCHEMA,
        "passed": True,
        "phase": "before",
        "boot_id": "boot-a",
        "result_file": "/saved/blackwell-before.json",
        "source_sha256": hashlib.sha256(Path(probe.__file__).read_bytes()).hexdigest(),
        "protocol": copy.deepcopy(probe.BLACKWELL_PROTOCOL),
        "kernel": "kernel",
        "pci": "0000:01:00.0",
        "pci_device": "2c05",
        "device": {
            "uuid": "GPU-blackwell",
            "name": "NVIDIA GeForce RTX 5070 Ti",
            "pci": "0000:01:00.0",
            "sms": sms,
            "compute_capability": [12, 0],
            "driver_api": 13030,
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
    for kind in probe.BLACKWELL_KINDS:
        rate = 357.0 if kind == "int8" else 178.0 if kind == "fp8" else 89.0
        operations = probe.blackwell_operations_per_launch(sms, kind)
        samples = [
            {
                "rate": rate,
                "launches": 100,
                "elapsed_ms": operations * 100 / (rate * 1e9),
                "checked_values": sms
                * probe.BLACKWELL_BLOCKS_PER_SM
                * probe.BLACKWELL_THREADS
                * probe.BLACKWELL_CHAINS
                * 4,
                "negative_pattern": bool(index % 2),
                "before": copy.deepcopy(telemetry),
                "after": copy.deepcopy(telemetry),
            }
            for index in range(probe.BLACKWELL_SAMPLES)
        ]
        before["metrics"][kind] = {
            "passed": True,
            "median_rate": rate,
            "min_rate": rate,
            "max_rate": rate,
            "cv_percent": 0.0,
            "ptx_sha256": hashlib.sha256(probe.make_blackwell_ptx(kind)).hexdigest(),
            "operations_per_launch": operations,
            "samples": samples,
            "unit": "TOP/s" if kind == "int8" else "TFLOP/s",
            "accumulator": "int32" if kind == "int8" else "fp32",
            "function_attributes": {
                "local_bytes": 0,
                "registers_per_thread": 48,
                "virtual_architecture": 120,
                "binary_architecture": 120,
            },
        }
    after = copy.deepcopy(before)
    after.update(
        phase="after",
        boot_id="boot-b",
        result_file="/saved/blackwell-after.json",
        baseline_file=before["result_file"],
        unlock_confirmed=True,
        unlock_status={
            "setting": "Enabled for boot",
            "observed": "Boot unlock confirmed",
        },
    )
    for document in (before, after):
        document.update(comparison_mode="configuration", unlock_confirmed=None)
    return before, after


def legacy_blackwell_fixture():
    path = FIXTURES / "blackwell-protocol-v3.json"
    fixture = json.loads(path.read_text())
    before, _ = blackwell_fixture()
    before.update(fixture["report"])
    before["source_sha256"] = fixture["source_sha256"]
    after = copy.deepcopy(before)
    after.update(
        phase="after",
        result_file="/saved/blackwell-after.json",
        baseline_file=before["result_file"],
    )
    return before, after


def change_sms(document, sms):
    document["device"]["sms"] = sms
    for kind, metric in document["metrics"].items():
        key = "tflops" if document["protocol"]["version"] == 1 else "rate"
        operations = probe.operations_per_launch(sms, kind)
        metric["flops_per_launch" if key == "tflops" else "operations_per_launch"] = (
            operations
        )
        for sample in metric["samples"]:
            sample["checked_values"] = sms * 4 * 128 * 16
            sample["elapsed_ms"] = operations * sample["launches"] / (sample[key] * 1e9)


class BenchmarkTests(unittest.TestCase):
    def test_ada_reports_accept_full_ad102_and_reject_invalid_capabilities(self):
        before, after = fixture(2)
        for document in (before, after):
            document["device"]["compute_capability"] = [8, 9]
            document["pci_device"] = "2684"
            change_sms(document, 144)
            validate_report(document)
        self.assertTrue(benchmark.compare(before, after)["comparable"])
        for capability, sms in (([8, 9], 145), ([8, 6], 144), ([12, 0], 170)):
            with self.subTest(capability=capability, sms=sms):
                invalid = copy.deepcopy(after)
                invalid["device"]["compute_capability"] = capability
                change_sms(invalid, sms)
                self.assertFalse(benchmark.compare(before, invalid)["comparable"])

    def test_cuda_identification_accepts_ada_and_sm120_blackwell(self):
        for sms, major, minor, accepted in (
            (72, 7, 5, True),
            (73, 7, 5, False),
            (128, 8, 9, True),
            (144, 8, 9, True),
            (145, 8, 9, False),
            (68, 8, 6, True),
            (170, 12, 0, True),
            (257, 12, 0, False),
            (120, 10, 0, False),
        ):
            cuda = probe.CUDA.__new__(probe.CUDA)

            def call(name, *args):
                if name == "cuDeviceGetAttribute":
                    args[0]._obj.value = {16: sms, 75: major, 76: minor}[args[1]]
                elif name == "cuDeviceGetName":
                    args[0].value = b"Test GPU"
                elif name == "cuDriverGetVersion":
                    args[0]._obj.value = 13020

            cuda.call = call
            if accepted:
                self.assertEqual(
                    cuda.identify("0000:02:00.0")[1]["compute_capability"],
                    [major, minor],
                )
            else:
                with self.assertRaisesRegex(
                    RuntimeError, "supported Turing, Ampere, Ada or SM120 Blackwell"
                ):
                    cuda.identify("0000:02:00.0")

    def test_blackwell_protocol_ptx_correctness_and_comparison(self):
        before, after = blackwell_fixture()
        validate_report(before)
        validate_report(after)
        result = benchmark.compare(before, after)
        self.assertTrue(result["comparable"], result)
        self.assertIn("not attributed", " ".join(result["warnings"]))
        self.assertEqual(
            [row["kind"] for row in result["metrics"]], list(probe.BLACKWELL_KINDS)
        )
        rendered = render_result(
            {
                "status": "benchmark-comparison",
                "pci": before["pci"],
                "comparison": result,
            },
            color=False,
        )
        self.assertIn("FP8", rendered)
        self.assertNotIn("MXFP8", rendered)
        self.assertEqual(probe.BLACKWELL_KINDS, ("fp16", "bf16", "int8", "fp8"))
        self.assertNotIn("MXFP8", render_result(before, color=False))
        with self.assertRaisesRegex(
            ValueError, "unsupported Blackwell Tensor data type"
        ):
            probe.make_blackwell_ptx("mxfp8")
        for kind in probe.BLACKWELL_KINDS:
            ptx = probe.make_blackwell_ptx(kind)
            self.assertEqual(
                probe.blackwell_report_accumulator(kind),
                "int32" if kind == "int8" else "fp32",
            )
            self.assertTrue(ptx.startswith(b".version 8.7\n.target sm_120a\n"))
            self.assertEqual(
                ptx.count(b"mma.sync"), probe.BLACKWELL_CHAINS * probe.BLACKWELL_UNROLL
            )
            self.assertNotIn(b"block_scale", ptx)
            self.assertEqual(
                probe.blackwell_operations_per_launch(70, kind),
                before["metrics"][kind]["operations_per_launch"],
            )
            _, _, _, _, _, _, _, increment = probe.blackwell_properties(kind)
            for negative in (False, True):
                total = (
                    (-1 if negative else 1)
                    * increment
                    * probe.BLACKWELL_UNROLL
                    * probe.BLACKWELL_ITERATIONS
                )
                fmt = "i" if kind == "int8" else "f"
                raw = b"".join(
                    struct.pack(
                        f"<32{fmt}", *((thread & 255) + i + total for i in range(32))
                    )
                    for thread in range(32)
                )
                self.assertEqual(
                    probe.check_blackwell_output(raw, 32, kind, negative), 0
                )
                corrupt = bytearray(raw)
                corrupt[-1] ^= 1
                self.assertEqual(
                    probe.check_blackwell_output(corrupt, 32, kind, negative), 1
                )
        invalid = copy.deepcopy(after)
        invalid["metrics"]["fp8"]["function_attributes"]["binary_architecture"] = 0
        self.assertFalse(benchmark.compare(before, invalid)["comparable"])
        claimed = copy.deepcopy(after)
        for document in (before, claimed):
            document["comparison_mode"] = "unlock"
        self.assertFalse(benchmark.compare(before, claimed)["comparable"])

    def test_blackwell_standalone_worker_report_is_accepted_without_unlock_profile(
        self,
    ):
        payload, _ = blackwell_fixture()
        device = {
            "pci": payload["pci"],
            "profile": "",
            "device": "2c05",
            "name": payload["device"]["name"],
            "driver": "nvidia",
        }
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(benchmark, "require_root"),
            patch.object(benchmark, "nvidia_devices", return_value=[device]),
            patch.object(benchmark.tensor, "_trusted"),
            patch.object(benchmark, "kernel_log", return_value="clean"),
            patch.object(benchmark, "boot_id", return_value="boot-a"),
            patch.object(
                benchmark,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], 0, json.dumps(payload), ""
                ),
            ),
        ):
            result = benchmark.measure(
                "run",
                device["pci"],
                root=Path(temporary) / "results",
                cache=Path(temporary) / "cache",
            )
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["protocol"]["version"], 4)
        self.assertEqual(set(result["metrics"]), set(probe.BLACKWELL_KINDS))

    def test_blackwell_worker_runs_only_retained_workloads(self):
        payload, _ = blackwell_fixture()
        with (
            patch.object(probe, "CUDA") as cuda_type,
            patch.object(probe, "telemetry", return_value=payload["initial"]),
            patch("sys.argv", ["tensor_bench.py", "--pci", payload["pci"]]),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            cuda = cuda_type.return_value
            cuda.identify.return_value = (0, payload["device"])
            cuda.measure_blackwell.side_effect = lambda device, metadata, kind: payload[
                "metrics"
            ][kind]
            self.assertEqual(probe.main(), 0)
        self.assertEqual(
            [call.args[2] for call in cuda.measure_blackwell.call_args_list],
            ["fp16", "bf16", "int8", "fp8"],
        )
        cuda.measure.assert_not_called()
        report = json.loads(output.getvalue())
        validate_report(report, saved=False)
        self.assertEqual(report["protocol"]["version"], 4)
        self.assertNotIn("mxfp8", report["metrics"])

    def test_historical_blackwell_pairs_remain_readable_but_cannot_mix_with_current(
        self,
    ):
        before, after = legacy_blackwell_fixture()
        validate_report(before)
        validate_report(after)
        result = benchmark.compare(before, after)
        self.assertTrue(result["comparable"], result)
        self.assertIn("mxfp8", [row["kind"] for row in result["metrics"]])
        current, _ = blackwell_fixture()
        current.update(phase="after", baseline_file=before["result_file"])
        self.assertFalse(benchmark.compare(before, current)["comparable"])
        for document in (before, after):
            document["comparison_mode"] = "unlock"
        self.assertFalse(benchmark.compare(before, after)["comparable"])
        invalid = copy.deepcopy(current)
        invalid["metrics"]["mxfp8"] = copy.deepcopy(before["metrics"]["mxfp8"])
        with self.assertRaisesRegex(ValueError, "workloads differ"):
            validate_report(invalid)
        invalid["protocol"]["workloads"]["mxfp8"] = copy.deepcopy(
            before["protocol"]["workloads"]["mxfp8"]
        )
        with self.assertRaisesRegex(ValueError, "protocol parameters"):
            validate_report(invalid)

    def test_current_measurement_rejects_retired_blackwell_worker_report(self):
        payload, _ = legacy_blackwell_fixture()
        device = {
            "pci": payload["pci"],
            "profile": "",
            "device": "2c05",
            "name": payload["device"]["name"],
            "driver": "nvidia",
        }
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(benchmark, "require_root"),
            patch.object(benchmark, "nvidia_devices", return_value=[device]),
            patch.object(benchmark.tensor, "_trusted"),
            patch.object(benchmark, "kernel_log", return_value="clean"),
            patch.object(benchmark, "boot_id", return_value="boot-a"),
            patch.object(
                benchmark,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], 0, json.dumps(payload), ""
                ),
            ),
        ):
            root = Path(temporary) / "results"
            result = benchmark.measure(
                "run", device["pci"], root=root, cache=Path(temporary) / "cache"
            )
            self.assertFalse((root / device["pci"] / "run.json").exists())
            self.assertTrue(Path(result["result_file"]).exists())
        self.assertFalse(result["passed"], result)
        self.assertIn("current worker must return protocol 4 or 5", result["error"])
        self.assertNotIn("metrics", result)

    def test_invalid_reports_never_crash_or_produce_a_comparison(self):
        before, after = fixture(2)
        mutations = [
            lambda d: d.pop("device"),
            lambda d: d.update(passed="false"),
            lambda d: d.update(kernel_faults=["new Xid"]),
            lambda d: d.update(boot_id=None),
            lambda d: d["metrics"]["int8"].update(passed=False),
            lambda d: d["metrics"]["int8"].update(samples=[]),
            lambda d: d["metrics"]["int8"].update(cv_percent=float("nan")),
            lambda d: d["metrics"]["int8"].update(median_rate=999.0),
            lambda d: d["metrics"]["int8"].update(operations_per_launch=42),
            lambda d: d["metrics"]["int8"]["samples"][0].update(checked_values=1),
            lambda d: d["metrics"]["int8"]["samples"][0].update(negative_pattern=True),
            lambda d: d["metrics"]["int8"]["samples"][0]["after"].update(uuid="wrong"),
            lambda d: d["metrics"]["int8"]["samples"][0]["after"].update(
                **{"clocks.current.sm": float("nan")}
            ),
        ]
        for mutate in mutations:
            candidate = copy.deepcopy(after)
            mutate(candidate)
            with self.subTest(mutation=mutate):
                result = benchmark.compare(before, candidate)
                self.assertFalse(result["comparable"])
                self.assertEqual(result["metrics"], [])
        for candidate in (None, [], {"passed": True}, "bad"):
            self.assertFalse(benchmark.compare(before, candidate)["comparable"])

    def test_unlocked_or_unverified_baseline_cannot_claim_unlock_gain(self):
        for mutate in (
            lambda d: d.update(unlock_confirmed=True),
            lambda d: d.pop("unlock_status"),
            lambda d: d["unlock_status"].update(observed="Kernel log unavailable"),
        ):
            before, after = fixture(2)
            mutate(before)
            self.assertFalse(benchmark.compare(before, after)["comparable"])

    def test_real_sample_variation_is_recomputed_and_excessive_variation_is_rejected(
        self,
    ):
        before, after = fixture(2)
        metric = after["metrics"]["int8"]
        rates = [100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0]
        for sample, rate in zip(metric["samples"], rates):
            sample["rate"] = rate
            sample["elapsed_ms"] = (
                metric["operations_per_launch"] * sample["launches"] / (rate * 1e9)
            )
        metric.update(
            median_rate=statistics.median(rates),
            min_rate=min(rates),
            max_rate=max(rates),
            cv_percent=statistics.pstdev(rates) / statistics.mean(rates) * 100,
        )
        validate_report(after)
        result = benchmark.compare(before, after)
        self.assertFalse(result["comparable"])
        self.assertTrue(
            any("variation exceeds" in reason for reason in result["reasons"])
        )

    def test_saved_comparison_checks_selected_gpu_mode_and_malformed_files(self):
        before, after = fixture(2)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / before["pci"]
            directory.mkdir()
            for name, document in (("before", before), ("after", after)):
                (directory / (name + ".json")).write_text(json.dumps(document))
            self.assertTrue(
                benchmark.saved_comparison(before["pci"], root, profile="rtx3080")[
                    "comparison"
                ]["comparable"]
            )
            self.assertFalse(
                benchmark.saved_comparison(before["pci"], root, profile="rtx3070")[
                    "comparison"
                ]["comparable"]
            )
            configuration = directory / "configuration"
            configuration.mkdir()
            for name in ("before", "after"):
                (configuration / (name + ".json")).write_bytes(
                    (directory / (name + ".json")).read_bytes()
                )
            self.assertFalse(
                benchmark.saved_comparison(before["pci"], root, mode="configuration")[
                    "comparison"
                ]["comparable"]
            )
            (directory / "before.json").write_text('{"passed": true}')
            self.assertFalse(
                benchmark.saved_comparison(before["pci"], root)["comparison"][
                    "comparable"
                ]
            )
            (directory / "before.json").write_bytes(b"\xff\xfe")
            with self.assertRaisesRegex(FileError, "cannot read"):
                benchmark.saved_comparison(before["pci"], root)

    def test_standalone_ignores_bad_baseline_and_bad_worker_cannot_replace_success(
        self,
    ):
        device = {
            "pci": "0000:02:00.0",
            "profile": "",
            "device": "2082",
            "name": "CMP",
            "driver": "nvidia",
        }
        payload, _ = native_fixture()
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(benchmark, "require_root"),
            patch.object(benchmark, "nvidia_devices", return_value=[device]),
            patch.object(benchmark.tensor, "_trusted"),
            patch.object(benchmark, "kernel_log", return_value="clean") as log,
            patch.object(benchmark, "boot_id", return_value="boot-a"),
            patch.object(
                benchmark,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], 0, json.dumps(payload), ""
                ),
            ) as worker,
        ):
            root, cache = Path(temporary) / "results", Path(temporary) / "cache"
            directory = root / device["pci"]
            directory.mkdir(parents=True)
            (directory / "before.json").write_text("{bad JSON")
            first = benchmark.measure("run", device["pci"], root=root, cache=cache)
            self.assertTrue(first["passed"])
            for output in (
                '{"passed": true}',
                '{"passed": true, "metrics": {"int8": null}}',
            ):
                worker.return_value = subprocess.CompletedProcess([], 0, output, "")
                failed = benchmark.measure("run", device["pci"], root=root, cache=cache)
                self.assertFalse(failed["passed"])
                self.assertIn("Invalid benchmark report", failed["error"])
                self.assertNotIn("metrics", failed)
                render_result(failed, color=False)
                self.assertEqual(
                    json.loads((directory / "run.json").read_text())["result_file"],
                    first["result_file"],
                )
            worker.return_value = subprocess.CompletedProcess(
                [], 0, json.dumps(payload), ""
            )
            for after_log in (HostError("kernel logs inaccessible"), "rotated log"):
                log.side_effect = ["clean", after_log]
                failed = benchmark.measure("run", device["pci"], root=root, cache=cache)
                self.assertFalse(failed["passed"])
                self.assertFalse(failed["kernel_log_continuous"])
                self.assertIn("Cannot verify", failed["error"])
                self.assertEqual(
                    json.loads((directory / "run.json").read_text())["result_file"],
                    first["result_file"],
                )

    def test_invalid_configuration_baseline_is_refused_before_gpu_work(self):
        device = {
            "pci": "0000:02:00.0",
            "profile": "",
            "device": "2082",
            "driver": "nvidia",
        }
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(benchmark, "require_root"),
            patch.object(benchmark, "nvidia_devices", return_value=[device]),
            patch.object(benchmark.tensor, "_trusted"),
            patch.object(benchmark, "run") as worker,
        ):
            root = Path(temporary)
            directory = root / device["pci"] / "configuration"
            directory.mkdir(parents=True)
            (directory / "before.json").write_text('{"passed": true}')
            with self.assertRaisesRegex(HostError, "valid passing"):
                benchmark.measure(
                    "after", device["pci"], root=root, mode="configuration"
                )
            worker.assert_not_called()

    def test_benchmark_detection_does_not_expand_unlock_allowlist(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = [
                ("2082", "10de", "030200"),
                ("20c2", "10de", "030200"),
                ("2206", "10de", "030000"),
                ("2235", "10de", "030200"),
                ("1234", "1002", "030000"),
                ("2082", "10de", "040300"),
            ]
            for index, (device, vendor, klass) in enumerate(rows):
                path = root / f"0000:{index:02x}:00.0"
                path.mkdir()
                for name, value in (
                    ("device", device),
                    ("vendor", vendor),
                    ("class", klass),
                ):
                    (path / name).write_text("0x" + value)
            self.assertEqual(
                [d["device"] for d in nvidia_devices(root)],
                ["2082", "20c2", "2206", "2235"],
            )
            self.assertEqual([d["device"] for d in tensor_devices(root)], ["2206"])

    def test_zenbook_benchmark_name_requires_matching_board_and_product(self):
        label = "ASUS Zenbook UX6404VV (RTX 4060 Laptop)"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dmi = root / "dmi"
            pci = root / "pci"
            card = pci / "0000:02:00.0"
            card.mkdir(parents=True)
            dmi.mkdir()
            (card / "vendor").write_text("0x10de")
            (card / "class").write_text("0x030200")
            for device, subsystem, vendor, product, matches in (
                (
                    "28a0",
                    "1043:3068",
                    "ASUSTeK COMPUTER INC.",
                    "Zenbook UX6404VV_UX6404VV",
                    True,
                ),
                ("28a0", "1043:3068", "ASUS", "UX6404VV", True),
                ("28a0", "1043:3068", "ASUS", "UX6404VVA", False),
                ("28a0", "1043:3068", "ASUS", "MUX6404VV", False),
                ("28a0", "1043:3068", "Acer", "UX6404VV", False),
                ("28a0", "1043:3068", "ASUS", "", False),
                ("28a0", "1043:ffff", "ASUS", "UX6404VV", False),
                ("28e0", "1043:3068", "ASUS", "UX6404VV", False),
            ):
                with self.subTest(
                    device=device, subsystem=subsystem, vendor=vendor, product=product
                ):
                    subsystem_vendor, subsystem_device = subsystem.split(":")
                    (card / "device").write_text("0x" + device)
                    (card / "subsystem_vendor").write_text("0x" + subsystem_vendor)
                    (card / "subsystem_device").write_text("0x" + subsystem_device)
                    (dmi / "sys_vendor").write_text(vendor)
                    (dmi / "product_name").write_text(product)
                    (found,) = nvidia_devices(pci, dmi_root=dmi)
                    self.assertEqual(
                        found["name"],
                        label if matches else f"NVIDIA GPU (10de:{device})",
                    )
                    self.assertEqual(found["profile"], "")
                    self.assertEqual(tensor_devices(pci, dmi_root=dmi), [])

    def test_zenbook_stock_benchmark_records_board_and_subsystem(self):
        board = {
            "pci": "0000:02:00.0",
            "device": "28a0",
            "subsystem": "1043:3068",
            "name": "ASUS Zenbook UX6404VV (RTX 4060 Laptop)",
            "driver": "nvidia",
            "profile": "",
        }
        payload, _ = native_fixture((8, 9))
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(benchmark, "nvidia_devices", return_value=[board]),
            patch.object(benchmark, "require_root"),
            patch.object(benchmark.tensor, "status") as status,
            patch.object(benchmark.tensor, "_trusted"),
            patch.object(benchmark, "kernel_log", return_value="clean"),
            patch.object(benchmark, "boot_id", return_value="test-boot"),
            patch.object(
                benchmark,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], 0, json.dumps(payload), ""
                ),
            ),
        ):
            root = Path(temporary)
            result = benchmark.measure(
                "run", board["pci"], root=root, cache=root / "cache"
            )
            self.assertTrue(result["passed"], result.get("error"))
            saved = json.loads(Path(result["result_file"]).read_text())
            self.assertEqual(saved["gpu"], board["name"])
            self.assertEqual(saved["pci_subsystem"], "1043:3068")
            self.assertIsNone(saved["unlock_confirmed"])
            self.assertEqual(saved["comparison_mode"], "standalone")
            status.assert_not_called()

    def test_configuration_comparison_allows_measured_sm_and_driver_changes_with_warnings(
        self,
    ):
        before, after = fixture()
        for document in (before, after):
            document.update(
                comparison_mode="configuration",
                unlock_confirmed=None,
                boot_id="same-boot",
            )
            change_sms(document, 78)
        change_sms(after, 126)
        after["device"].update(driver_api=13020)
        after["kernel"] = "other-kernel"
        after["initial"].update(driver_version="610.57.04", **{"power.limit": 220.0})
        for metric in after["metrics"].values():
            for sample in metric["samples"]:
                for point in ("before", "after"):
                    sample[point].update(
                        driver_version="610.57.04", **{"power.limit": 220.0}
                    )
        result = benchmark.compare(before, after)
        self.assertTrue(result["comparable"], result)
        warnings = " ".join(result["warnings"])
        for evidence in (
            "not attributed",
            "78 → 126",
            "610.57.04",
            "220.0",
            "Kernel changed",
        ):
            self.assertIn(evidence, warnings)
        rendered = render_result(
            {
                "status": "benchmark-comparison",
                "pci": before["pci"],
                "comparison_mode": "configuration",
                "comparison": result,
            },
            color=False,
        )
        self.assertIn("no unlock attribution", rendered)

    def test_configuration_comparison_still_rejects_different_gpu_protocol_or_mode(
        self,
    ):
        for mutate in (
            lambda d: d["device"].update(uuid="other-gpu"),
            lambda d: d.update(protocol={"version": 999}),
            lambda d: d.update(comparison_mode="unlock"),
            lambda d: d.update(baseline_file="other-baseline"),
            lambda d: d["metrics"]["fp16"].update(cv_percent=10),
        ):
            before, after = fixture()
            before["comparison_mode"] = after["comparison_mode"] = "configuration"
            mutate(after)
            self.assertFalse(benchmark.compare(before, after)["comparable"])

    def test_configuration_comparison_rejects_settings_changing_during_a_run(self):
        before, after = fixture()
        before["comparison_mode"] = after["comparison_mode"] = "configuration"
        sample = after["metrics"]["fp16"]["samples"][0]
        sample["after"] = {**sample["before"], "power.limit": 200.0}
        result = benchmark.compare(before, after)
        self.assertFalse(result["comparable"])
        self.assertTrue(any("within a run" in reason for reason in result["reasons"]))

    def test_cmp_runs_and_configuration_pairs_preserve_consumer_baseline_and_failed_history(
        self,
    ):
        device = {
            "pci": "0000:02:00.0",
            "profile": "",
            "device": "2082",
            "name": "CMP 170HX",
            "driver": "nvidia",
        }
        payload, _ = native_fixture()
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.object(benchmark, "require_root"),
            patch.object(benchmark, "nvidia_devices", return_value=[device]),
            patch.object(benchmark.tensor, "status") as status,
            patch.object(benchmark.tensor, "_trusted"),
            patch.object(benchmark, "kernel_log", return_value="clean"),
            patch.object(benchmark, "boot_id", return_value="same-boot"),
            patch.object(
                benchmark,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], 0, json.dumps(payload), ""
                ),
            ) as worker,
        ):
            root, cache = Path(temporary) / "results", Path(temporary) / "cache"
            consumer = root / device["pci"] / "before.json"
            consumer.parent.mkdir(parents=True)
            consumer.write_text('{"preserved": true}')
            before = benchmark.measure(
                "before", device["pci"], root=root, cache=cache, mode="configuration"
            )
            after = benchmark.measure(
                "after", device["pci"], root=root, cache=cache, mode="configuration"
            )
            standalone = benchmark.measure("run", device["pci"], root=root, cache=cache)
            self.assertTrue(after["comparison"]["comparable"])
            self.assertIsNone(after["unlock_confirmed"])
            self.assertEqual(after["baseline_file"], before["result_file"])
            self.assertEqual(standalone["comparison_mode"], "standalone")
            self.assertEqual(consumer.read_text(), '{"preserved": true}')
            self.assertTrue(
                benchmark.saved_comparison(device["pci"], root, mode="configuration")[
                    "comparison"
                ]["comparable"]
            )
            worker.return_value = subprocess.CompletedProcess(
                [], 1, '{"passed": false, "error": "unsupported GPU"}', ""
            )
            failed = benchmark.measure(
                "before", device["pci"], root=root, cache=cache, mode="configuration"
            )
            self.assertFalse(failed["passed"])
            self.assertTrue(Path(failed["result_file"]).is_file())
            self.assertEqual(
                json.loads((consumer.parent / "configuration/before.json").read_text())[
                    "result_file"
                ],
                before["result_file"],
            )
            status.assert_not_called()

    def test_cmp_cannot_use_consumer_unlock_mode_or_unbound_driver(self):
        device = {"pci": "0000:02:00.0", "profile": "", "driver": "nvidia"}
        with (
            patch.object(benchmark, "require_root"),
            patch.object(benchmark, "nvidia_devices", return_value=[device]),
            patch.object(benchmark, "run") as worker,
        ):
            with self.assertRaisesRegex(HostError, "mode configuration"):
                benchmark.measure("before", device["pci"])
            device["driver"] = "vfio-pci"
            with self.assertRaisesRegex(HostError, "NVIDIA driver must be bound"):
                benchmark.measure("run", device["pci"])
            worker.assert_not_called()

    def test_cmp_and_generic_menu_select_measurement_without_unlock_actions(self):
        device = {
            "pci": "0000:02:00.0",
            "name": "CMP 170HX",
            "device": "2082",
            "driver": "nvidia",
        }
        with patch.object(benchmark, "nvidia_devices", return_value=[device]):
            for answers in (["4", "1", "2", "2"], ["7", "2", "2"]):
                with patch("builtins.input", side_effect=answers):
                    argv = interactive_argv()
                args = build_parser().parse_args(argv)
                self.assertEqual(
                    (args.command, args.benchmark_action, args.mode, args.pci),
                    ("benchmark", "before", "configuration", device["pci"]),
                )
        errors = io.StringIO()
        with (
            patch.object(
                benchmark, "nvidia_devices", side_effect=OSError("PCI scan unavailable")
            ),
            patch("builtins.input", side_effect=["7", "2", "1", "0", "0", "0"]),
            contextlib.redirect_stderr(errors),
        ):
            self.assertIsNone(interactive_argv())
        self.assertIn("PCI scan unavailable", errors.getvalue())

    def test_int8_checks_signed_outputs_without_overflow_or_float_conversion(self):
        for negative in (False, True):
            a, b = probe.input_words("int8", negative)
            self.assertEqual(
                struct.unpack("4b", struct.pack("<I", a)),
                ((-1,) if negative else (1,)) * 4,
            )
            self.assertEqual(struct.unpack("4b", struct.pack("<I", b)), (2,) * 4)
            increment = probe.expected_increment(negative, "int8")
            self.assertEqual(increment, (-1 if negative else 1) * 524288)
            raw = b"".join(
                struct.pack("<16i", *(thread + i + increment for i in range(16)))
                for thread in range(32)
            )
            self.assertEqual(probe.check_output(raw, 32, negative, "int8"), 0)
            corrupt = bytearray(raw)
            corrupt[-1] ^= 1
            self.assertEqual(probe.check_output(corrupt, 32, negative, "int8"), 1)
            self.assertLess(
                abs(increment) + 128 * probe.BLOCKS_PER_SM * probe.THREADS + 16, 2**31
            )
        self.assertEqual(probe.operations_per_launch(68, "int8"), 292057776128)
        self.assertEqual(
            probe.operations_per_launch(68, "int8"),
            2 * probe.operations_per_launch(68, "fp16"),
        )

    def test_added_int8_workload_requires_fresh_baseline(self):
        before, after = fixture()
        after["metrics"]["int8"] = copy.deepcopy(after["metrics"]["fp16"])
        result = benchmark.compare(before, after)
        self.assertFalse(result["comparable"])
        self.assertEqual(result["metrics"], [])
        self.assertIn("workloads differ", result["reasons"][-1])

    def test_int8_comparison_uses_integer_units_and_handles_unchanged_rate(self):
        before, after = fixture(2)
        result = benchmark.compare(before, after)
        self.assertTrue(result["comparable"])
        integer = result["metrics"][-1]
        self.assertEqual(integer["ratio"], 1)
        self.assertEqual(integer["unit"], "TOP/s")
        rendered = render_result(
            {
                "status": "benchmark-comparison",
                "pci": "0000:02:00.0",
                "comparison": result,
            },
            color=False,
        )
        self.assertIn("208.00 → 208.00 TOP/s", rendered)
        after["metrics"]["int8"]["unit"] = "TFLOP/s"
        self.assertFalse(benchmark.compare(before, after)["comparable"])

    def test_run_action_measures_without_requiring_before_after_phase(self):
        args = build_parser().parse_args(["benchmark", "run", "--pci", "0000:02:00.0"])
        self.assertEqual(args.benchmark_action, "run")

    def test_correctness_checks_every_output_and_both_sign_patterns(self):
        for negative in (False, True):
            increment = probe.expected_increment(negative)
            raw = b"".join(
                struct.pack("<16f", *(thread + i + increment for i in range(16)))
                for thread in range(32)
            )
            self.assertEqual(probe.check_output(raw, 32, negative), 0)
            corrupt = bytearray(raw)
            corrupt[-4:] = struct.pack("<f", float("nan"))
            self.assertEqual(probe.check_output(corrupt, 32, negative), 1)
            with self.assertRaisesRegex(ValueError, "length mismatch"):
                probe.check_output(raw[:-4], 32, negative)

    def test_comparison_reports_ratio_only_for_matched_successful_runs(self):
        before, after = fixture()
        result = benchmark.compare(before, after)
        self.assertTrue(result["comparable"])
        self.assertEqual([row["ratio"] for row in result["metrics"]], [2.0, 2.0])
        after["passed"] = False
        self.assertFalse(benchmark.compare(before, after)["comparable"])

    def test_gpu_driver_protocol_power_and_boot_mismatches_withhold_gains(self):
        mutations = [
            lambda d: d["device"].update(uuid="another-gpu"),
            lambda d: d.update(baseline_file="older-baseline"),
            lambda d: d.update(boot_id="boot-a"),
            lambda d: d.update(source_sha256="different"),
            lambda d: d.update(unlock_confirmed=False),
            lambda d: d.update(protocol={"version": 2}),
            lambda d: d["metrics"]["fp16"].update(cv_percent=8),
            lambda d: d["metrics"]["bf16"]["samples"][0]["after"].update(
                **{"power.limit": 320}
            ),
            lambda d: d["metrics"]["bf16"]["samples"][0]["after"].update(
                driver_version="other"
            ),
        ]
        for mutate in mutations:
            before, after = fixture()
            mutate(after)
            result = benchmark.compare(before, after)
            self.assertFalse(result["comparable"])
            self.assertEqual(result["metrics"], [])

    def test_clock_changes_are_explained_in_comparison(self):
        before, after = fixture()
        for sample in after["metrics"]["fp16"]["samples"]:
            sample["after"]["clocks.current.sm"] = 1200.0
        result = benchmark.compare(before, after)
        self.assertTrue(result["comparable"])
        self.assertIn("1500 to 1200", result["warnings"][0])

    def test_fault_detection_ignores_old_xids_but_catches_new_ones(self):
        old = "[1] NVRM: Xid (PCI:0000:02:00): 31"
        new = "[100] NVRM: Xid (PCI:0000:02:00): 79"
        self.assertEqual(benchmark.new_faults(old, old + "\nnormal"), [])
        self.assertEqual(benchmark.new_faults(old, old + "\n" + new), [new])

    def test_kernel_log_uses_journal_after_dmesg_is_unavailable(self):
        with patch.object(
            benchmark,
            "run",
            side_effect=[
                HostError("command not found: dmesg"),
                subprocess.CompletedProcess([], 0, "journal kernel log", ""),
            ],
        ) as run:
            self.assertEqual(benchmark.kernel_log(), "journal kernel log")
        self.assertEqual(run.call_args.args[0][0], "journalctl")
        self.assertTrue(
            all(call.kwargs["timeout"] == 15 for call in run.call_args_list)
        )

    def test_saved_benchmark_with_failed_log_continuity_cannot_be_compared(self):
        before, after = fixture()
        after["kernel_log_continuous"] = False
        result = benchmark.compare(before, after)
        self.assertFalse(result["comparable"])
        self.assertIn("continuity", " ".join(result["reasons"]))

    def test_after_without_confirmed_unlock_is_refused_before_gpu_work(self):
        device = {"pci": "0000:02:00.0", "profile": "rtx3080", "driver": "nvidia"}
        status = {
            "pending_recovery": False,
            "gpus": [{"setting": "Enabled for boot", "observed": "Awaiting cold boot"}],
        }
        with (
            patch.object(benchmark, "require_root"),
            patch.object(benchmark, "nvidia_devices", return_value=[device]),
            patch.object(benchmark.tensor, "status", return_value=status),
            patch.object(benchmark, "run") as run,
        ):
            with self.assertRaisesRegex(HostError, "successful unlock receipt"):
                benchmark.measure("after", device["pci"])
        run.assert_not_called()

    def test_enabled_unlock_cannot_be_saved_as_clean_baseline(self):
        device = {"pci": "0000:02:00.0", "profile": "rtx3080", "driver": "nvidia"}
        status = {
            "pending_recovery": False,
            "gpus": [
                {"setting": "Enabled for boot", "observed": "Boot unlock confirmed"}
            ],
        }
        with (
            patch.object(benchmark, "require_root"),
            patch.object(benchmark, "nvidia_devices", return_value=[device]),
            patch.object(benchmark.tensor, "status", return_value=status),
            patch.object(benchmark, "run") as run,
        ):
            with self.assertRaisesRegex(HostError, "baseline requires"):
                benchmark.measure("before", device["pci"])
        run.assert_not_called()

    def test_cli_and_consumer_menu_offer_before_after_comparison(self):
        for number, phase in (
            ("1", "before"),
            ("2", "after"),
            ("3", "compare"),
            ("4", "run"),
        ):
            args = build_parser().parse_args(
                ["benchmark", phase, "--pci", "0000:02:00.0"]
            )
            self.assertEqual(args.benchmark_action, phase)
            device = {"pci": "0000:02:00.0", "profile": "rtx3080", "device": "2206"}
            choices = {
                action: {device["pci"]: device} for action in ("before", "after", "run")
            }
            with (
                patch("builtins.input", side_effect=["2", number]),
                patch("nvparadise.console.menu.tensor_devices", return_value=[device]),
                patch(
                    "nvparadise.console.menu_state.tensor_actions",
                    return_value=(choices, {}),
                ),
                patch.object(
                    benchmark,
                    "saved_pairs",
                    return_value=[
                        {
                            "pci": device["pci"],
                            "gpu": "RTX 3080",
                            "pci_device": "2206",
                            "mode": "unlock",
                        }
                    ],
                ),
            ):
                selected = build_parser().parse_args(_tensor_profile_argv("rtx3080"))
                self.assertEqual(
                    (
                        selected.command,
                        selected.benchmark_action,
                        selected.gpu,
                        selected.pci,
                        selected.mode,
                    ),
                    ("benchmark", phase, "rtx3080", device["pci"], "unlock"),
                )


if __name__ == "__main__":
    unittest.main()
