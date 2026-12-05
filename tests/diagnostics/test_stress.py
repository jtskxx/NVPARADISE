import copy
import ctypes as C
import json
import os
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nvparadise import stress
from nvparadise.assets.nvparadise_memory_mix import (
    CUDA,
    GIB,
    INPUT_WORD,
    expected_state,
    validation_indices,
    work_plan,
)
from nvparadise.host import HostError
from nvparadise.stress import (
    StressError,
    _benchmark_passed,
    _cuda_identity_matches,
    _hashrates,
    _vram_sweep_passed,
    discover_jetski_workload,
    gpu_telemetry,
    kernel_log,
    new_kernel_failures,
    run_builtin_soak,
    run_jetski_workload,
    run_stress,
)


class JetskiDiscoveryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.miner = self.root / "JETSKI-Miner"
        self.config = self.root / "jetski.json"
        self.runuser = self.root / "runuser"
        for executable in (self.miner, self.runuser):
            executable.write_text("#!/bin/sh\nexit 99\n")
            executable.chmod(0o755)

        # Exercise discovery without changing file ownership or launching a miner.
        original_stat = Path.stat

        def ownership(path, *args, **kwargs):
            info = original_stat(path, *args, **kwargs)
            if path not in (self.miner, self.runuser):
                return info
            fields = list(info)
            fields[4] = 1000 if path == self.miner else 0
            return os.stat_result(fields)

        metadata = patch.object(Path, "stat", autospec=True, side_effect=ownership)
        metadata.start()
        self.addCleanup(metadata.stop)
        account = patch(
            "nvparadise.stress.pwd.getpwuid",
            return_value=SimpleNamespace(pw_name="configured-miner"),
        )
        account.start()
        self.addCleanup(account.stop)

    def discover(self, arguments):
        self.config.write_text(
            json.dumps({"schema": 1, "algorithm": "pearlhash", "args": arguments})
        )
        self.config.chmod(0o600)
        return discover_jetski_workload(self.miner, self.config, (self.runuser,))

    def test_absent_hive_workload_remains_optional(self):
        self.assertIsNone(
            discover_jetski_workload(
                self.root / "absent-miner", self.root / "absent-config", ()
            )
        )

    def test_missing_account_requires_operator_configuration(self):
        with self.assertRaisesRegex(
            StressError, "configure your own wallet or account"
        ):
            self.discover(["-a", "pearlhash", "--pool", "pool.example.invalid"])

    def test_configured_account_and_arguments_are_preserved(self):
        options = ("-u", "--user", "--wallet", "--address", "-w")
        account = "operator-account.worker"
        forms = [[option, account] for option in options]
        forms.extend(
            [[f"{option}={account}"] for option in options if option.startswith("--")]
        )
        for form in forms:
            with self.subTest(form=form):
                arguments = ["-a", "pearlhash", *form, "--no-auto-update"]
                command = self.discover(arguments)
                self.assertEqual(
                    command,
                    [
                        str(self.runuser),
                        "-u",
                        "configured-miner",
                        "--",
                        str(self.miner),
                        *arguments,
                        "--no-telemetry",
                    ],
                )
                self.assertEqual(json.loads(self.config.read_text())["args"], arguments)

    def test_missing_or_empty_account_option_is_rejected(self):
        options = ("-u", "--user", "--wallet", "--address", "-w")
        for option in options:
            forms = [
                [option],
                [option, ""],
                [option, "   "],
                [option, "--no-telemetry"],
            ]
            if option.startswith("--"):
                forms.extend([[f"{option}="], [f"{option}=   "]])
            for form in forms:
                with (
                    self.subTest(form=form),
                    self.assertRaisesRegex(StressError, "jetski.json"),
                ):
                    self.discover(["-a", "pearlhash", *form])

    def test_valid_account_does_not_hide_later_empty_account_option(self):
        for form in (["--user"], ["--wallet="], ["-w", "   "]):
            with (
                self.subTest(form=form),
                self.assertRaisesRegex(StressError, "jetski.json"),
            ):
                self.discover(
                    ["-a", "pearlhash", "-u", "operator-account.worker", *form]
                )


class StressTests(unittest.TestCase):
    def test_hashrate_parser_counts_one_status_refresh_per_line(self) -> None:
        rates = _hashrates(
            "Total 0.00 h/s GPU[0] 0.00 h/s\nTotal 1.25 Mh/s GPU[0] 1.20 Mh/s\n"
        )
        self.assertEqual(rates, [0.0, 1_250_000.0])

    def test_pearlhash_stops_after_three_zero_progress_refreshes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            miner = Path(directory) / "JETSKI-Miner"
            miner.write_text(
                "#!/usr/bin/python3\n"
                "import time\n"
                "for _ in range(3):\n"
                "    print('Total 0.00 h/s GPU[0] 0.00 h/s', flush=True)\n"
                "    time.sleep(0.1)\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            miner.chmod(0o755)
            started = time.monotonic()
            report = run_jetski_workload(
                [str(miner)], timeout_seconds=10, cuda_ordinal=0
            )
        self.assertLess(time.monotonic() - started, 5)
        self.assertFalse(report["passed"])
        self.assertEqual(report["zero_hashrate_samples"], 3)
        self.assertIn("3 consecutive", report["early_failure"])
        self.assertIn("previous stable SM target", report["recommendation"])

    def test_pearlhash_positive_progress_passes_at_end_of_window(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            miner = Path(directory) / "JETSKI-Miner"
            miner.write_text(
                "#!/usr/bin/python3\n"
                "import time\n"
                "print('Total 2.50 Mh/s GPU[0] 2.50 Mh/s', flush=True)\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            miner.chmod(0o755)
            report = run_jetski_workload(
                [str(miner)], timeout_seconds=1, cuda_ordinal=0
            )
        self.assertTrue(report["passed"])
        self.assertEqual(report["positive_hashrate_samples"], 1)
        self.assertEqual(report["maximum_hashrate_hs"], 2_500_000.0)

    def test_pearlhash_accepts_a_final_status_without_newline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            miner = Path(directory) / "JETSKI-Miner"
            miner.write_text(
                "#!/usr/bin/python3\n"
                "import time\n"
                "print('Total 2.50 Mh/s GPU[0] 2.50 Mh/s', end='', flush=True)\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            miner.chmod(0o755)
            report = run_jetski_workload(
                [str(miner)], timeout_seconds=1, cuda_ordinal=0
            )
        self.assertTrue(report["passed"])
        self.assertEqual(report["positive_hashrate_samples"], 1)

    def test_pearlhash_forced_cleanup_is_not_a_workload_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            miner = Path(directory) / "JETSKI-Miner"
            miner.write_text(
                "#!/usr/bin/python3\n"
                "import time\n"
                "print('Total 2.50 Mh/s GPU[0] 2.50 Mh/s', flush=True)\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            miner.chmod(0o755)

            def force_cleanup(process, *, grace_seconds=20):
                os.killpg(process.pid, signal.SIGKILL)
                return process.wait(timeout=2), False

            with patch(
                "nvparadise.stress._stop_process_group",
                side_effect=force_cleanup,
            ):
                report = run_jetski_workload(
                    [str(miner)], timeout_seconds=1, cuda_ordinal=0
                )

        self.assertTrue(report["passed"])
        self.assertFalse(report["graceful_timeout_stop"])
        self.assertTrue(report["cleanup_forced"])
        self.assertIn("post-workload CUDA suite", report["shutdown_warning"])

    def test_pearlhash_stale_progress_fails_before_full_window(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            miner = Path(directory) / "JETSKI-Miner"
            miner.write_text(
                "#!/usr/bin/python3\n"
                "import time\n"
                "print('Total 2.50 Mh/s GPU[0] 2.50 Mh/s', flush=True)\n"
                "time.sleep(30)\n",
                encoding="utf-8",
            )
            miner.chmod(0o755)
            started = time.monotonic()
            with patch("nvparadise.stress.HASHRATE_STALE_SECONDS", 1):
                report = run_jetski_workload(
                    [str(miner)], timeout_seconds=10, cuda_ordinal=0
                )
        self.assertLess(time.monotonic() - started, 5)
        self.assertFalse(report["passed"])
        self.assertIn("stale", report["early_failure"])

    def test_pearlhash_no_status_fails_startup_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            miner = Path(directory) / "JETSKI-Miner"
            miner.write_text(
                "#!/usr/bin/python3\nimport time\ntime.sleep(30)\n",
                encoding="utf-8",
            )
            miner.chmod(0o755)
            started = time.monotonic()
            with patch("nvparadise.stress.HASHRATE_STARTUP_TIMEOUT_SECONDS", 1):
                report = run_jetski_workload(
                    [str(miner)], timeout_seconds=10, cuda_ordinal=0
                )
        self.assertLess(time.monotonic() - started, 5)
        self.assertFalse(report["passed"])
        self.assertIn("no hashrate status", report["early_failure"])

    def test_kernel_log_unavailable_fails_closed(self) -> None:
        with (
            patch("nvparadise.stress.run", side_effect=HostError("permission denied")),
            self.assertRaisesRegex(StressError, "kernel log is unavailable"),
        ):
            kernel_log()

    def test_empty_kernel_logs_cannot_establish_fault_monitoring(self) -> None:
        with (
            patch(
                "nvparadise.stress.run",
                return_value=subprocess.CompletedProcess([], 0, "", ""),
            ),
            self.assertRaisesRegex(StressError, "kernel log is unavailable"),
        ):
            kernel_log()

    def test_rotated_kernel_log_fails_even_without_a_visible_xid(self) -> None:
        failures = new_kernel_failures(["baseline entry"], ["rotated clean log"])
        self.assertEqual(len(failures), 1)
        self.assertIn("continuity", failures[0])

    def test_only_new_kernel_failures_are_reported(self) -> None:
        old = ["boot", "NVRM: Xid 31 old"]
        new = ["boot", "NVRM: Xid 31 old", "normal", "NVRM: Xid 109 new"]
        self.assertEqual(new_kernel_failures(old, new), ["NVRM: Xid 109 new"])

    def test_duplicate_failure_after_baseline_is_new(self) -> None:
        line = "NVRM: Xid 109 repeated"
        self.assertEqual(new_kernel_failures([line], [line, line]), [line])

    def test_extended_driver_failure_markers_are_detected(self) -> None:
        failure = "NVRM: RmInitAdapter failed! (0x26:0x65:1106)"
        self.assertEqual(new_kernel_failures([], [failure]), [failure])

    def test_cuda_identity_rejects_the_wrong_gpu(self) -> None:
        report = {
            "cuda": {
                "reported_sms": 124,
                "cuda_ordinal": 1,
                "pci_bus_id": "00000000:07:00.0",
            }
        }
        self.assertFalse(
            _cuda_identity_matches(
                report,
                target=124,
                bdf="0000:06:00.0",
                cuda_ordinal=1,
            )
        )

    def test_vram_sweep_requires_near_full_coverage_and_two_patterns(self) -> None:
        report = {
            "passed": True,
            "cuda": {
                "reported_sms": 124,
                "cuda_ordinal": 0,
                "pci_bus_id": "0000:06:00.0",
            },
            "allocation_complete": True,
            "advertised_bytes": 20 * GIB,
            "tested_bytes": 19 * GIB,
            "desired_test_bytes": 19 * GIB,
            "advertised_coverage_percent": 50.0,
            "patterns": [
                {
                    "passed": True,
                    "mismatched_words": 0,
                    "byte_pattern": "0xa5",
                    "verified_bytes": 19 * GIB,
                },
                {
                    "passed": True,
                    "mismatched_words": 0,
                    "byte_pattern": "0x5a",
                    "verified_bytes": 19 * GIB,
                },
            ],
        }
        self.assertFalse(
            _vram_sweep_passed(
                report,
                0,
                target=124,
                bdf="0000:06:00.0",
                cuda_ordinal=0,
            )
        )
        report["advertised_coverage_percent"] = 95.0
        arguments = {"target": 124, "bdf": "0000:06:00.0", "cuda_ordinal": 0}
        self.assertTrue(_vram_sweep_passed(report, 0, **arguments))
        mutations = [
            lambda r: r.update(advertised_coverage_percent=float("inf")),
            lambda r: r.update(tested_bytes=GIB),
            lambda r: r.update(desired_test_bytes=19 * GIB + 64 * 1024**2),
            lambda r: r.update(allocation_error="CUDA_ERROR_OUT_OF_MEMORY"),
            lambda r: r["patterns"][1].update(byte_pattern="0xa5"),
            lambda r: r["patterns"][0].update(verified_bytes=GIB),
        ]
        for mutate in mutations:
            changed = copy.deepcopy(report)
            mutate(changed)
            self.assertFalse(_vram_sweep_passed(changed, 0, **arguments))

    def test_soak_benchmark_rejects_large_performance_collapse(self) -> None:
        report = {
            "passed": True,
            "cuda": {
                "reported_sms": 124,
                "cuda_ordinal": 0,
                "pci_bus_id": "0000:06:00.0",
            },
            "samples": [{}, {}],
            "median_tflops": 2.0,
        }
        self.assertFalse(
            _benchmark_passed(
                report,
                0,
                target=124,
                bdf="0000:06:00.0",
                cuda_ordinal=0,
                repeats=2,
                metric="median_tflops",
                baseline=10.0,
            )
        )

    def test_tensor_probe_uses_selected_cuda_ordinal(self) -> None:
        sm = {
            "passed": True,
            "cuda": {
                "reported_sms": 124,
                "observed_sms": 124,
                "arithmetic_errors": 0,
                "checked_threads": 1024,
                "rounds": 32,
                "cuda_ordinal": 3,
                "pci_bus_id": "0000:06:00.0",
            },
        }
        tensor = {
            "passed": True,
            "cuda": {
                "reported_sms": 124,
                "cuda_ordinal": 3,
                "pci_bus_id": "0000:06:00.0",
            },
            "samples": [{}] * 32,
            "median_tflops": 1.0,
        }
        int8 = {
            "passed": True,
            "device": {"pci": "0000:06:00.0", "sms": 124},
            "metrics": {"int8": {"median_rate": 100.0, "unit": "TOP/s"}},
        }
        memory = {
            "passed": True,
            "cuda": {
                "reported_sms": 124,
                "cuda_ordinal": 3,
                "pci_bus_id": "0000:06:00.0",
            },
            "samples": [{}, {}],
            "median_effective_gib_per_second": 1.0,
        }
        vram = {
            "passed": True,
            "cuda": {
                "reported_sms": 124,
                "cuda_ordinal": 3,
                "pci_bus_id": "0000:06:00.0",
            },
            "allocation_complete": True,
            "advertised_bytes": 20 * GIB,
            "tested_bytes": 19 * GIB,
            "desired_test_bytes": 19 * GIB,
            "advertised_coverage_percent": 95.0,
            "patterns": [
                {
                    "passed": True,
                    "mismatched_words": 0,
                    "byte_pattern": "0xa5",
                    "verified_bytes": 19 * GIB,
                },
                {
                    "passed": True,
                    "mismatched_words": 0,
                    "byte_pattern": "0x5a",
                    "verified_bytes": 19 * GIB,
                },
            ],
        }
        calls = []

        def fake_tool(command, timeout):
            calls.append(command)
            if "sm_probe.py" in command[1]:
                return sm, 0, ""
            if "sm_fma_benchmark.py" in command[1]:
                return (
                    {
                        "passed": True,
                        "cuda": {
                            "reported_sms": 124,
                            "cuda_ordinal": 3,
                            "pci_bus_id": "0000:06:00.0",
                        },
                        "samples": [{}],
                        "median_tflops": 1.0,
                    },
                    0,
                    "",
                )
            if "tensor_bench.py" in command[1]:
                return int8, 0, ""
            if "memory_mix.py" in command[1]:
                return (vram if "--vram-sweep" in command else memory), 0, ""
            return tensor, 0, ""

        with (
            tempfile.TemporaryDirectory() as directory,
            patch("nvparadise.stress._parse_json_tool", side_effect=fake_tool),
            patch("nvparadise.stress.kernel_log", side_effect=[[], []]),
        ):
            report = run_stress(
                install_root=Path(directory),
                results_root=Path(directory) / "results",
                bdf="0000:06:00.0",
                target=124,
                profile_name="quick",
                duration_seconds=0,
                int8_tool=Path(directory) / "tensor_bench.py",
            )
        self.assertTrue(report["passed"])
        self.assertTrue(report["checks"]["post_qualification_sm_execution"]["passed"])
        self.assertTrue(report["checks"]["post_qualification_scalar_fp32"]["passed"])
        self.assertTrue(report["checks"]["post_qualification_tensor_core"]["passed"])
        self.assertTrue(report["checks"]["post_qualification_int8_matrix"]["passed"])
        self.assertTrue(
            report["checks"]["post_qualification_memory_hash_mix"]["passed"]
        )
        self.assertIn("--device", calls[2])
        self.assertEqual(calls[2][calls[2].index("--device") + 1], "3")

    def test_failed_sm_probe_is_retained_and_skips_tensor(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "nvparadise.stress._parse_json_tool",
                return_value=({"passed": False, "tool_error": "crash"}, 1, "crash"),
            ) as tool,
            patch("nvparadise.stress.kernel_log", side_effect=[[], []]),
        ):
            report = run_stress(
                install_root=Path(directory),
                results_root=Path(directory) / "results",
                bdf="0000:06:00.0",
                target=124,
                profile_name="quick",
                duration_seconds=0,
                int8_tool=Path(directory) / "tensor_bench.py",
            )
            self.assertTrue(Path(report["result_path"]).is_file())
        self.assertFalse(report["passed"])
        self.assertEqual(tool.call_count, 1)

    def test_inconsistent_sm_census_cannot_pass_qualification(self) -> None:
        bad_sm = {
            "passed": True,
            "cuda": {
                "reported_sms": 123,
                "observed_sms": 123,
                "arithmetic_errors": 99,
                "cuda_ordinal": 0,
            },
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "nvparadise.stress._parse_json_tool",
                return_value=(bad_sm, 0, ""),
            ) as tool,
            patch("nvparadise.stress.kernel_log", side_effect=[[], []]),
        ):
            report = run_stress(
                install_root=Path(directory),
                results_root=Path(directory) / "results",
                bdf="0000:06:00.0",
                target=124,
                profile_name="quick",
                duration_seconds=0,
                int8_tool=Path(directory) / "tensor_bench.py",
            )
        self.assertFalse(report["passed"])
        self.assertFalse(report["checks"]["sm_execution"]["passed"])
        self.assertEqual(tool.call_count, 1)

    def test_offline_memory_mix_is_bounded_and_deterministic(self) -> None:
        plan = work_plan(124, iterations=512, repeats=2, working_set_mib=64)
        self.assertEqual(plan["blocks"], 124 * 8)
        self.assertEqual(plan["working_set_bytes"], 64 * 1024**2)
        self.assertEqual(INPUT_WORD, 0xA5A5A5A5)
        self.assertEqual(expected_state(7, 8), expected_state(7, 8))
        self.assertNotEqual(expected_state(7, 8), expected_state(8, 8))
        self.assertIn(
            plan["total_threads"] - 1, validation_indices(plan["total_threads"])
        )

    def run_soak(self, kernel_log, *, int8_command=None, int8_passed=True):
        sm = {
            "passed": True,
            "cuda": {
                "reported_sms": 124,
                "observed_sms": 124,
                "arithmetic_errors": 0,
                "checked_threads": 1024,
                "rounds": 32,
                "cuda_ordinal": 0,
                "pci_bus_id": "0000:06:00.0",
            },
        }
        tensor = {
            "passed": True,
            "cuda": {
                "reported_sms": 124,
                "cuda_ordinal": 0,
                "pci_bus_id": "0000:06:00.0",
            },
            "samples": [{}] * 32,
            "median_tflops": 1.0,
        }
        fma = {
            "passed": True,
            "cuda": {
                "reported_sms": 124,
                "cuda_ordinal": 0,
                "pci_bus_id": "0000:06:00.0",
            },
            "samples": [{}],
            "median_tflops": 1.0,
        }
        calls = []

        def fake_tool(command, timeout):
            calls.append(command)
            if "sm_probe.py" in command[1]:
                return sm, 0, ""
            if "sm_fma_benchmark.py" in command[1]:
                return fma, 0, ""
            if "tensor_bench.py" in command[1]:
                if int8_passed:
                    return (
                        {
                            "passed": True,
                            "device": {"pci": "0000:06:00.0", "sms": 124},
                            "metrics": {"int8": {"median_rate": 100.0}},
                        },
                        0,
                        "",
                    )
                return {"passed": False, "error": "int8 crash"}, 1, "int8 crash"
            if "memory_mix.py" in command[1]:
                return (
                    {
                        "passed": True,
                        "cuda": {
                            "reported_sms": 124,
                            "cuda_ordinal": 0,
                            "pci_bus_id": "0000:06:00.0",
                        },
                        "samples": [{}, {}],
                        "median_effective_gib_per_second": 1.0,
                    },
                    0,
                    "",
                )
            return tensor, 0, ""

        sm_command = ["python3", "sm_probe.py", "--rounds", "32"]
        fma_command = ["python3", "sm_fma_benchmark.py", "--repeats", "1"]
        tensor_command = ["python3", "tensor_core_benchmark.py", "--repeats", "32"]
        memory_command = ["python3", "memory_mix.py", "--repeats", "2"]
        with (
            patch("nvparadise.stress._parse_json_tool", side_effect=fake_tool),
            patch("nvparadise.stress.time.monotonic", side_effect=[0, 0, 61, 61, 61]),
            patch("nvparadise.stress.gpu_telemetry", return_value={"available": True}),
            patch("nvparadise.stress.kernel_log", **kernel_log),
        ):
            report = run_builtin_soak(
                sm_command=sm_command,
                fma_command=fma_command,
                tensor_command=tensor_command,
                memory_command=memory_command,
                int8_command=int8_command,
                target=124,
                bdf="0000:06:00.0",
                cuda_ordinal=0,
                duration_seconds=60,
                kernel_baseline=[],
                baseline_metrics={
                    "fma": 1.0,
                    "tensor": 1.0,
                    "int8": 100.0,
                    "memory": 1.0,
                },
            )
        return report, calls

    def test_builtin_soak_repeats_all_cuda_probes_for_duration(self) -> None:
        report, calls = self.run_soak({"return_value": []})
        self.assertTrue(report["passed"])
        self.assertEqual(report["cycles"], 1)
        self.assertEqual(len(calls), 4)

    def test_unreadable_kernel_log_fails_the_soak_instead_of_raising(self) -> None:
        lost = StressError("kernel log is unavailable; cannot monitor GPU Xid failures")
        report, _ = self.run_soak({"side_effect": lost})
        self.assertFalse(report["passed"])
        self.assertIn("kernel log is unavailable", report["error"])

    def test_int8_matrix_runs_each_soak_cycle_and_gates_the_result(self) -> None:
        report, calls = self.run_soak(
            {"return_value": []},
            int8_command=["python3", "tensor_bench.py", "--pci", "0000:06:00.0"],
        )
        self.assertTrue(report["passed"])
        self.assertEqual(report["cycles"], 1)
        self.assertEqual(len(calls), 5)
        self.assertTrue(
            any("tensor_bench.py" in command[1] for command in calls),
        )
        self.assertEqual(report["int8_matrix_runs"], 1)
        self.assertEqual(report["last_median_int8_tops"], 100.0)

    def test_int8_matrix_failure_fails_the_soak(self) -> None:
        report, _ = self.run_soak(
            {"return_value": []},
            int8_command=["python3", "tensor_bench.py", "--pci", "0000:06:00.0"],
            int8_passed=False,
        )
        self.assertFalse(report["passed"])
        self.assertIn("INT8 tensor matrix work failed", report["error"])

    def test_int8_matrix_performance_collapse_fails_the_gate(self) -> None:
        good = {
            "passed": True,
            "device": {"pci": "0000:06:00.0", "sms": 124},
            "metrics": {"int8": {"median_rate": 100.0}},
        }
        self.assertTrue(
            stress._int8_matrix_passed(
                good, 0, target=124, bdf="0000:06:00.0", baseline=100.0
            )
        )
        collapsed = {
            "passed": True,
            "device": {"pci": "0000:06:00.0", "sms": 124},
            "metrics": {"int8": {"median_rate": 10.0}},
        }
        self.assertFalse(
            stress._int8_matrix_passed(
                collapsed, 0, target=124, bdf="0000:06:00.0", baseline=100.0
            )
        )
        for bad in (
            {"passed": False},
            {**good, "device": {"pci": "0000:07:00.0", "sms": 124}},
            {**good, "device": {"pci": "0000:06:00.0", "sms": 122}},
            {**good, "metrics": {}},
        ):
            self.assertFalse(
                stress._int8_matrix_passed(bad, 0, target=124, bdf="0000:06:00.0")
            )
        self.assertFalse(
            stress._int8_matrix_passed(good, 1, target=124, bdf="0000:06:00.0")
        )

    def test_int8_matrix_tool_deploys_the_pinned_asset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "tensor_bench.py"
            asset = SimpleNamespace(
                joinpath=lambda name: SimpleNamespace(
                    read_bytes=lambda: b"pinned asset bytes"
                )
            )
            with (
                patch.object(stress, "TOOL_CACHE", Path(directory)),
                patch.object(stress.resources, "files", return_value=asset),
                patch.object(stress.cmp_driver, "mkdir"),
                patch.object(stress.cmp_driver, "trusted"),
            ):
                self.assertEqual(stress.int8_matrix_tool(), target)
            self.assertEqual(target.read_bytes(), b"pinned asset bytes")
            self.assertEqual(target.stat().st_mode & 0o777, 0o755)


class VramWorkerTests(unittest.TestCase):
    def fake_cuda(self, *, initial_error=0, tail_oom=False):
        cuda = CUDA.__new__(CUDA)  # Do not load libcuda or touch a GPU.
        cuda.device_info = lambda ordinal: (C.c_int(ordinal), {"reported_sms": 124})
        cuda.error_name = lambda code: f"CUDA_FAKE_ERROR_{code}"
        attempts, calls, allocated = [], [], []

        def allocate(pointer, size):
            if size != 8:
                attempts.append(size)
                if len(attempts) == 1 and initial_error:
                    return initial_error
                if tail_oom and sum(allocated) >= 2 * GIB:
                    return 2
                allocated.append(size)
            pointer._obj.value = len(attempts) * GIB + 1
            return 0

        def call(name, *args):
            calls.append(name)
            if name in {"cuCtxCreate_v2", "cuModuleLoadData", "cuModuleGetFunction"}:
                args[0]._obj.value = 1
            elif name == "cuDeviceTotalMem_v2":
                args[0]._obj.value = 4 * GIB
            elif name == "cuMemGetInfo_v2":
                args[0]._obj.value = 3 * GIB + 64 * 1024**2
                args[1]._obj.value = 4 * GIB
            elif name == "cuMemAlloc_v2":
                self.assertEqual(allocate(*args), 0)

        cuda.lib = SimpleNamespace(cuMemAlloc_v2=allocate)
        cuda.call = call
        return cuda, attempts, calls

    def test_unexpected_allocation_error_stops_without_retry_and_cleans_context(self):
        cuda, attempts, calls = self.fake_cuda(initial_error=999)
        with self.assertRaisesRegex(RuntimeError, "CUDA_FAKE_ERROR_999"):
            cuda.vram_sweep(0)
        self.assertEqual(attempts, [GIB])
        self.assertIn("cuCtxDestroy_v2", calls)

    def test_out_of_memory_can_retry_with_a_smaller_chunk(self):
        cuda, attempts, _ = self.fake_cuda(initial_error=2)
        result = cuda.vram_sweep(0)
        self.assertTrue(result["passed"])
        self.assertEqual(attempts[:2], [GIB, GIB // 2])
        self.assertEqual(result["tested_bytes"], result["desired_test_bytes"])

    def test_failed_final_minimum_chunk_is_incomplete(self):
        cuda, _, calls = self.fake_cuda(tail_oom=True)
        result = cuda.vram_sweep(0)
        self.assertFalse(result["passed"])
        self.assertFalse(result["allocation_complete"])
        self.assertIsNotNone(result["allocation_error"])
        self.assertEqual(
            result["desired_test_bytes"] - result["tested_bytes"], 64 * 1024**2
        )
        self.assertEqual(calls.count("cuMemFree_v2"), 3)  # Two chunks plus the counter.


class MemoryTelemetryTests(unittest.TestCase):
    def test_vram_readings_survive_unavailable_nvidia_smi(self):
        readings = [{"label": "HBM A", "celsius": 66.5}]
        with (
            patch(
                "nvparadise.stress.thermals.vram_temperatures", return_value=readings
            ),
            patch("nvparadise.stress.run", side_effect=HostError("unavailable")),
        ):
            sample = gpu_telemetry("0000:06:00.0")
        self.assertFalse(sample["available"])
        self.assertEqual(sample["vram_temperatures"], readings)

    def test_vram_readings_are_attached_to_stress_samples(self):
        readings = [{"label": "Hottest", "celsius": 72.0}]
        with (
            patch(
                "nvparadise.stress.thermals.vram_temperatures", return_value=readings
            ),
            patch(
                "nvparadise.stress.run",
                return_value=subprocess.CompletedProcess(
                    [], 0, "52, 140, 1350, 1215, 512, P0\n", ""
                ),
            ),
        ):
            sample = gpu_telemetry("0000:06:00.0")
        self.assertTrue(sample["available"])
        self.assertEqual(sample["temperature_gpu"], 52)
        self.assertEqual(sample["vram_temperatures"], readings)


if __name__ == "__main__":
    unittest.main()
