from __future__ import annotations

import contextlib
import copy
import ctypes as C
import io
import struct
import unittest
from pathlib import Path
from unittest.mock import patch

from nvparadise.branding import render_result
from nvparadise.bundle import BundleError, _instrument_sm_probe, _read_assets
from nvparadise.cli import (
    _advance_per_gpu_reports,
    _classify_parallel_reports,
    _command_tune_per_gpu,
    _new_auto_campaign,
    _resume_fault_directed_variants,
    _run_pending_qualification,
    _tuning_diagnostic_hold,
    build_parser,
    command_start,
    main,
)
from nvparadise.constants import CORE_ASSETS
from tools.build_executable import _recovery_source_bundle


class CampaignDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.args = build_parser().parse_args(["start"])
        self.bdfs = ["0000:02:00.0", "0000:04:00.0"]
        self.campaign = _new_auto_campaign(
            self.args, self.bdfs, dict.fromkeys(self.bdfs, 70), 126
        )
        self.state = {
            "pcis": self.bdfs,
            "auto_tune": self.campaign,
            "devices": [{"pci": pci, "target_sm": 126} for pci in self.bdfs],
            "cold_boot_required": False,
        }

    def repeated(self):
        entry = self.campaign["device_tuning"][self.bdfs[0]]
        entry.update(known_failed_sms=[126, 124, 122, 120], candidate_sm=118, index=4)
        self.state["devices"][0]["target_sm"] = 118

    def test_existing_campaign_hold_is_pure_and_preserves_other_targets(self):
        self.repeated()
        before = copy.deepcopy(self.state)
        hold = _tuning_diagnostic_hold(self.state)
        self.assertEqual(hold["targets_by_pci"], dict(zip(self.bdfs, (118, 126))))
        self.assertEqual(list(hold["repeated_failures"]), [self.bdfs[0]])
        self.assertEqual(self.state, before)
        rendered = render_result(hold, color=False)
        self.assertIn("diagnosis required", rendered)
        self.assertNotIn("Run: sudo nvparadise start", rendered)
        self.assertNotIn("Fully power off the host", rendered)

    def test_start_holds_before_driver_or_runtime_checks(self):
        self.repeated()
        with (
            patch("nvparadise.cli._state_document", return_value=self.state),
            patch("nvparadise.cli._cmpunlocker_ready") as driver,
            patch("nvparadise.cli._configured_runtime") as runtime,
            patch("nvparadise.cli.write_json") as write,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(command_start(self.args), 2)
        driver.assert_not_called()
        runtime.assert_not_called()
        write.assert_not_called()

    def test_main_reports_hold_before_requesting_dangerous_action_confirmation(self):
        self.repeated()
        with (
            patch("nvparadise.cli._state_document", return_value=self.state),
            patch("builtins.input") as prompt,
            patch("nvparadise.cli.command_start") as start,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(["start"]), 2)
        prompt.assert_not_called()
        start.assert_not_called()

    def test_tune_holds_before_confirmation_probe_and_rearm(self):
        self.repeated()
        with (
            patch("nvparadise.cli._risk_gate") as risk,
            patch("nvparadise.cli.current_sm_report") as probe,
            patch("nvparadise.cli._arm_tuning_target") as arm,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(
                _command_tune_per_gpu(self.args, self.state, self.campaign, self.bdfs),
                2,
            )
        risk.assert_not_called()
        probe.assert_not_called()
        arm.assert_not_called()

    def test_second_failed_target_records_failure_without_arming(self):
        entry = self.campaign["device_tuning"][self.bdfs[0]]
        entry.update(candidate_sm=124, index=1, known_failed_sms=[126])
        self.state["devices"][0]["target_sm"] = 124
        reports = [
            {
                "pci": self.bdfs[0],
                "target_sm": 124,
                "passed": False,
                "checks": {"sm_execution": {"passed": False, "arithmetic_errors": 12}},
            },
            {"pci": self.bdfs[1], "target_sm": 126, "passed": True},
        ]
        with (
            patch("nvparadise.cli.write_json"),
            patch("nvparadise.cli._arm_tuning_target") as arm,
            patch("nvparadise.cli._restore_managed_configuration") as restore,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(
                _advance_per_gpu_reports(
                    self.args, self.state, self.campaign, self.bdfs, reports
                ),
                2,
            )
        arm.assert_not_called()
        restore.assert_not_called()
        self.assertEqual(entry["candidate_sm"], 124)
        self.assertEqual(entry["known_failed_sms"], [126, 124])
        self.assertEqual(
            self.campaign["device_tuning"][self.bdfs[1]]["selected_sm"], 126
        )

    def test_inconclusive_does_not_arm_identical_targets_or_request_reboot(self):
        reports = [
            {"pci": pci, "target_sm": 126, "passed": False, "checks": {}}
            for pci in self.bdfs
        ]
        with (
            patch("nvparadise.cli.write_json"),
            patch("nvparadise.cli._arm_tuning_target") as arm,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(
                _advance_per_gpu_reports(
                    self.args, self.state, self.campaign, self.bdfs, reports
                ),
                2,
            )
        arm.assert_not_called()
        self.assertFalse(self.state["cold_boot_required"])
        self.assertEqual(self.campaign["phase"], "isolated-retest-required")

    def test_isolated_retries_start_with_inconclusive_cards_and_stop_on_failure(self):
        self.campaign["device_tuning"][self.bdfs[0]]["known_failed_sms"] = [126]
        self.campaign["device_tuning"][self.bdfs[1]]["inconclusive_runs"] = 1
        with (
            patch("nvparadise.cli._run_stress_parallel") as parallel,
            patch(
                "nvparadise.cli._run_stress_from_args", return_value={"passed": False}
            ) as single,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            reports = _run_pending_qualification(
                self.args,
                self.state,
                self.campaign,
                self.bdfs,
                dict.fromkeys(self.bdfs, 126),
            )
        parallel.assert_not_called()
        self.assertEqual(single.call_count, 1)
        self.assertEqual(single.call_args.args[2], self.bdfs[1])
        self.assertEqual(reports[0]["qualification_mode"], "isolated")

    def test_same_target_repeats_are_not_multiple_failed_targets(self):
        self.campaign["device_tuning"][self.bdfs[0]]["known_failed_sms"] = [126, 126]
        self.assertIsNone(_tuning_diagnostic_hold(self.state))

    def test_invalid_sm_id_without_bad_math_is_inconclusive_not_a_reduction(self):
        reports = [
            {
                "pci": self.bdfs[0],
                "target_sm": 126,
                "passed": False,
                "checks": {
                    "sm_execution": {
                        "passed": False,
                        "arithmetic_errors": 0,
                        "invalid_sm_records": 16,
                        "validation_errors": 16,
                    }
                },
            }
        ]
        self.assertEqual(
            _classify_parallel_reports(reports), {self.bdfs[0]: "inconclusive"}
        )
        with (
            patch("nvparadise.cli.write_json"),
            patch("nvparadise.cli._arm_tuning_target") as arm,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(
                _advance_per_gpu_reports(
                    self.args, self.state, self.campaign, self.bdfs, reports
                ),
                2,
            )
        arm.assert_not_called()
        self.assertEqual(
            self.campaign["device_tuning"][self.bdfs[0]]["known_failed_sms"], []
        )
        self.assertEqual(
            self.campaign["device_tuning"][self.bdfs[1]]["inconclusive_runs"], 0
        )

    def test_isolated_invalid_sm_records_lower_only_the_tested_gpu(self):
        report = {
            "pci": self.bdfs[0],
            "target_sm": 126,
            "passed": False,
            "qualification_mode": "isolated",
            "checks": {
                "sm_execution": {
                    "passed": False,
                    "exit_status": 2,
                    "arithmetic_errors": 0,
                    "invalid_sm_records": 14,
                    "unwritten_records": 0,
                    "validation_errors": 14,
                }
            },
        }
        self.assertEqual(
            _classify_parallel_reports([report]),
            {self.bdfs[0]: "failed"},
        )
        with (
            patch("nvparadise.cli.write_json"),
            patch("nvparadise.cli._arm_tuning_target", return_value={}) as arm,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(
                _advance_per_gpu_reports(
                    self.args,
                    self.state,
                    self.campaign,
                    self.bdfs,
                    [report],
                ),
                10,
            )
        arm.assert_called_once()
        first = self.campaign["device_tuning"][self.bdfs[0]]
        second = self.campaign["device_tuning"][self.bdfs[1]]
        self.assertEqual(first["known_failed_sms"], [126])
        self.assertEqual(first["candidate_sm"], 124)
        self.assertEqual(second["candidate_sm"], 126)
        self.assertEqual(second["known_failed_sms"], [])

    def test_direct_failure_retries_a_fault_ranked_audited_mapping_first(self):
        report = {
            "pci": self.bdfs[0],
            "target_sm": 126,
            "passed": False,
            "result_path": "/results/gpu02.json",
            "qualification_mode": "isolated",
            "checks": {
                "sm_execution": {
                    "passed": False,
                    "probe_error": "CUDA_ERROR_ILLEGAL_ADDRESS",
                },
                "kernel": {
                    "passed": False,
                    "new_failures": [
                        "NVRM: Xid (PCI:0000:02:00): 31, MMU Fault: "
                        "ENGINE GRAPHICS GPC3 GPCCLIENT_T1_3"
                    ],
                },
            },
        }
        receipt = {
            "card_target": {
                "variant_catalog": [
                    {
                        "mapping_variant": 0,
                        "profile": "canonical",
                        "disabled_tpcs_by_gpc": [0] * 8,
                    },
                    {
                        "mapping_variant": 1,
                        "profile": "gpc1",
                        "disabled_tpcs_by_gpc": [0, 1, 0, 0, 0, 0, 0, 0],
                    },
                    {
                        "mapping_variant": 2,
                        "profile": "gpc3",
                        "disabled_tpcs_by_gpc": [0, 0, 0, 2, 0, 0, 0, 0],
                    },
                ],
                "equivalent_permutations": 6,
            }
        }
        with (
            patch("nvparadise.cli.topology_boot_receipt", return_value=receipt),
            patch("nvparadise.cli.write_json"),
            patch("nvparadise.cli._arm_tuning_target", return_value={}) as arm,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(
                _advance_per_gpu_reports(
                    self.args, self.state, self.campaign, self.bdfs, [report]
                ),
                10,
            )
        arm.assert_called_once()
        first = self.campaign["device_tuning"][self.bdfs[0]]
        second = self.campaign["device_tuning"][self.bdfs[1]]
        self.assertEqual(first["candidate_sm"], 126)
        self.assertEqual(first["mapping_variant"], 2)
        self.assertEqual(first["known_failed_sms"], [])
        self.assertEqual(first["topology_trials"]["126"]["tried_variants"], [0])
        self.assertEqual(first["topology_trials"]["126"]["fault_gpcs"], [3])
        self.assertEqual(second["candidate_sm"], 126)
        self.assertEqual(second["mapping_variant"], 0)

    def test_legacy_diagnostic_hold_migrates_to_variant_one(self):
        entry = self.campaign["device_tuning"][self.bdfs[0]]
        entry.update(
            candidate_sm=124,
            index=1,
            known_failed_sms=[126, 124],
            last_stress_result="/results/gpu02.json",
        )
        report = {
            "pci": self.bdfs[0],
            "target_sm": 124,
            "passed": False,
            "checks": {
                "sm_execution": {
                    "passed": False,
                    "probe_error": "CUDA_ERROR_ILLEGAL_ADDRESS",
                },
                "kernel": {"new_failures": ["MMU Fault: GPC3"]},
            },
        }
        receipt = {
            "card_target": {
                "equivalent_permutations": 72,
            }
        }
        with (
            patch("nvparadise.cli.Path.resolve", return_value=Path("/results")),
            patch("nvparadise.cli.read_json", return_value=report),
            patch("nvparadise.cli.topology_boot_receipt", return_value=receipt),
        ):
            resumed = _resume_fault_directed_variants(
                self.args, self.state, self.campaign, self.bdfs
            )
        self.assertEqual(resumed[self.bdfs[0]]["mapping_variant"], 1)
        self.assertEqual(entry["candidate_sm"], 124)
        self.assertEqual(entry["known_failed_sms"], [126])
        self.assertEqual(entry["mapping_variant"], 1)
        self.assertEqual(self.campaign["phase"], "fault-directed-topology")
        self.assertIsNone(_tuning_diagnostic_hold(self.state, self.campaign))

    def test_qualified_stable_cards_are_not_put_on_hold(self):
        self.repeated()
        self.campaign["device_tuning"][self.bdfs[0]]["status"] = "stable"
        self.assertIsNone(_tuning_diagnostic_hold(self.state))


class ProbeDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            archive = _recovery_source_bundle()
        except RuntimeError as error:
            raise unittest.SkipTest(
                "audited source archive is not available"
            ) from error
        assets = tuple(asset for asset in CORE_ASSETS if asset.key == "sm-probe")
        cls.original = _read_assets(archive, assets)["sm-probe"]
        cls.patched = _instrument_sm_probe(cls.original)

    def module(self, payload):
        result = {"__name__": "probe_test"}
        exec(compile(payload, "probe_test.py", "exec"), result)
        return result

    def test_cuda_kernel_is_unchanged(self):
        self.assertEqual(
            self.module(self.original)["PTX"], self.module(self.patched)["PTX"]
        )

    def test_unknown_source_is_rejected(self):
        with self.assertRaises(BundleError):
            _instrument_sm_probe(self.original + b"\n")

    def test_primary_error_survives_all_cleanup_failures(self):
        module = self.module(self.patched)
        probe = module["CUDA"].__new__(module["CUDA"])
        calls = []

        def call(name, *args):
            calls.append(name)
            if name == "cuDeviceGetAttribute":
                args[0]._obj.value = {16: 120, 75: 8, 76: 0}[args[1]]
            elif name in (
                "cuCtxCreate_v2",
                "cuModuleLoadData",
                "cuModuleGetFunction",
                "cuMemAlloc_v2",
            ):
                args[0]._obj.value = 1
            elif name == "cuCtxSynchronize":
                raise RuntimeError("PRIMARY: cuCtxSynchronize")
            elif name in ("cuMemFree_v2", "cuModuleUnload", "cuCtxDestroy_v2"):
                raise RuntimeError("CLEANUP: " + name)

        probe.call = call
        with self.assertRaisesRegex(RuntimeError, "PRIMARY") as caught:
            probe.inspect("0000:02:00.0", True)
        self.assertEqual(len(caught.exception.probe_cleanup_errors), 3)
        self.assertEqual(
            calls[-3:], ["cuMemFree_v2", "cuModuleUnload", "cuCtxDestroy_v2"]
        )

    def test_corruption_samples_are_bounded_and_fail_qualification(self):
        module = self.module(self.patched)
        probe = module["CUDA"].__new__(module["CUDA"])

        def call(name, *args):
            if name == "cuDeviceGetAttribute":
                args[0]._obj.value = {16: 120, 75: 8, 76: 0}[args[1]]
            elif name in (
                "cuCtxCreate_v2",
                "cuModuleLoadData",
                "cuModuleGetFunction",
                "cuMemAlloc_v2",
            ):
                args[0]._obj.value = 1
            elif name == "cuMemcpyDtoH_v2":
                C.memset(args[0], 0xFF, args[2])

        probe.call = call
        result = probe.inspect("0000:02:00.0", True)
        self.assertGreater(result["validation_errors"], 16)
        self.assertEqual(result["arithmetic_errors"], 0)
        self.assertEqual(result["unwritten_records"], result["validation_errors"])
        self.assertEqual(len(result["error_samples"]), 16)
        self.assertEqual(
            result["errors_by_observed_sm"]["unknown"], result["validation_errors"]
        )
        self.assertFalse(module["cuda_execution_checks"](result))

    def test_correct_math_with_invalid_start_id_is_not_arithmetic_corruption(self):
        module = self.module(self.patched)
        probe = module["CUDA"].__new__(module["CUDA"])
        mul, add = 1, 0
        for _ in range(2048):
            mul = mul * 1664525 & 0xFFFFFFFF
            add = (add * 1664525 + 1013904223) & 0xFFFFFFFF
        fp = struct.unpack("<I", struct.pack("<f", 2048.0))[0]
        output = b"".join(
            struct.pack(
                "<IIII",
                0xFFFFFFFF if i == 0 else i % 120,
                i % 120,
                (i * mul + add) & 0xFFFFFFFF,
                fp,
            )
            for i in range(120 * 8 * 128)
        )

        def call(name, *args):
            if name == "cuDeviceGetAttribute":
                args[0]._obj.value = {16: 120, 75: 8, 76: 0}[args[1]]
            elif name in (
                "cuCtxCreate_v2",
                "cuModuleLoadData",
                "cuModuleGetFunction",
                "cuMemAlloc_v2",
            ):
                args[0]._obj.value = 1
            elif name == "cuMemcpyDtoH_v2":
                C.memmove(args[0], output, len(output))

        probe.call = call
        result = probe.inspect("0000:08:00.0", True)
        self.assertEqual(result["arithmetic_errors"], 0)
        self.assertEqual(result["invalid_sm_records"], 1)
        self.assertEqual(result["validation_errors"], 1)
        self.assertEqual(result["observed_sms"], 120)
        self.assertFalse(module["cuda_execution_checks"](result))


if __name__ == "__main__":
    unittest.main()
