import argparse
import contextlib
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from nvparadise.branding import render_action_menu, render_banner, render_result
from nvparadise.cli import (
    _advance_per_gpu_reports,
    _classify_parallel_reports,
    _cleanup_false_negative_retry_target,
    _cmpunlocker_ready,
    _initial_auto_target,
    _install_or_validate_cmp,
    _legacy_forced_cleanup_false_negative,
    _progress,
    _restore_managed_configuration,
    _run_stress_parallel,
    _upgrade_multi_gpu_campaign,
    build_parser,
    command_force,
    command_setup,
    command_start,
    command_status,
    command_tune,
    interactive_argv,
    main,
)
from nvparadise.constants import AUTO_TUNE_START, AUTO_TUNE_TARGETS, TARGETS
from nvparadise.files import FileError
from nvparadise.host import HostError


def package_reference_registers() -> dict[str, int]:
    registers = {
        "boot": 0x170000A1,
        "max_gpcs": 8,
        "max_tpcs": 8,
        "fusectrl": 0xE0040000,
        "dsov": 0,
        "gpc_disable": 0x85,
        "gpc_defective": 0x80,
        "gpc_status": 0x85,
        "packed_pes_disable": 0x00E001C7,
    }
    opt = (0xFF, 0x01, 0xFF, 0x01, 0x00, 0x00, 0x01, 0xFF)
    reconfig = (0, 0, 0, 0, 1, 1, 0, 0)
    for gpc in range(8):
        registers[f"tpc_opt_{gpc}"] = opt[gpc]
        registers[f"tpc_reconfig_{gpc}"] = reconfig[gpc]
    return registers


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        # Never scan this machine's real GPU processes from CLI tests.
        exclusive = patch(
            "nvparadise.cli._exclusive_gpu_qualification",
            side_effect=contextlib.nullcontext,
        )
        exclusive.start()
        self.addCleanup(exclusive.stop)

    def test_start_default_is_replaced_by_live_native_detection(self) -> None:
        args = build_parser().parse_args(["start"])
        self.assertEqual(args.target, AUTO_TUNE_TARGETS[0])
        self.assertEqual(args.target, AUTO_TUNE_START)
        self.assertFalse(args.safety_confirmed)

    def test_only_package_backed_sm_counts_are_exposed(self) -> None:
        self.assertEqual(
            tuple(TARGETS),
            (78, 106, 112, 114, 116, 118, 120, 122, 124, 126),
        )
        self.assertEqual(
            AUTO_TUNE_TARGETS,
            (126, 124, 122, 120, 118, 116, 114, 112, 106, 78),
        )
        self.assertNotIn(104, TARGETS)
        self.assertIn(118, AUTO_TUNE_TARGETS)
        self.assertEqual(AUTO_TUNE_TARGETS[0], 126)

    def test_initial_auto_target_is_highest_descending_candidate(self) -> None:
        for native_sm in (74, 100, 106, 108, 126):
            self.assertEqual(_initial_auto_target(native_sm), 126)
        with self.assertRaisesRegex(HostError, "outside the automatic tuning domain"):
            _initial_auto_target(128)

    def test_public_interface_is_four_actions_without_settings(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["start", "--pci", "06:00.0"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["topology"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["stress"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["tune"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["experimental"])

    def test_stress_defaults_to_ten_minutes(self) -> None:
        args = build_parser().parse_args(["start"])
        self.assertEqual(args.duration_seconds, 600)
        self.assertEqual(args.profile, "balanced")

    def test_plain_banner_has_name_and_no_terminal_escapes(self) -> None:
        banner = render_banner(color=False)
        self.assertEqual(len(banner.splitlines()), 6)
        self.assertNotEqual(banner.splitlines()[-1], "NVPARADISE")
        self.assertNotIn("CMP 170HX", banner)
        self.assertNotIn("\x1b", banner)

    def test_menu_shows_only_application_branding(self) -> None:
        menu = render_action_menu((("1", "Start"),), color=True)
        self.assertIn("NVPARADISE", menu)
        self.assertNotIn("JETSKI", menu)
        self.assertNotIn(" by ", menu)

    def test_action_result_is_a_clear_instruction_panel(self) -> None:
        rendered = render_result(
            {
                "status": "auto-tune-first-candidate-armed",
                "target_sm": 120,
                "pcis": ["0000:01:00.0"],
                "runtime_assets": 26,
                "next": "cold boot",
            },
            color=False,
        )
        self.assertIn("Automatic tuning is ready", rendered)
        self.assertIn("120 SM", rendered)
        self.assertIn("Fully power off", rendered)
        self.assertIn("sudo nvparadise start", rendered)
        self.assertNotIn('"status"', rendered)

    def test_per_gpu_result_distinguishes_failed_and_retained_targets(self) -> None:
        rendered = render_result(
            {
                "status": "per-gpu-candidates-armed",
                "targets_by_pci": {
                    "0000:02:00.0": 124,
                    "0000:04:00.0": 126,
                },
                "outcomes": {
                    "0000:02:00.0": "failed",
                    "0000:04:00.0": "inconclusive",
                },
                "lowered": {
                    "0000:02:00.0": {
                        "failed_sm": 126,
                        "next_candidate_sm": 124,
                    }
                },
                "next": "Fully power off and boot.",
            },
            color=False,
        )
        self.assertIn("126 SM failed → 124 SM armed", rendered)
        self.assertIn("126 SM retained — isolated retest required", rendered)
        self.assertNotIn("124 SM — failed", rendered)

    def test_noninteractive_progress_reports_one_short_line(self) -> None:
        output = io.StringIO()
        with _progress("Checking GPU", stream=output):
            pass
        self.assertEqual(output.getvalue(), "Checking GPU...\n")

    def test_no_argument_menu_can_select_status(self) -> None:
        with (
            patch("builtins.input", side_effect=["4", "1", "3", "1", "2"]),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(interactive_argv(), ["status"])

    def test_no_argument_status_dispatches_without_force_target(self) -> None:
        with (
            patch(
                "builtins.input",
                side_effect=["4", "1", "3", "1", "2", "", "0", "0", "0", "0", "0"],
            ),
            patch("nvparadise.cli.command_status", return_value=0) as status,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(main([]), 0)
        status.assert_called_once()

    def test_direct_status_dispatches_without_force_target(self) -> None:
        with (
            patch("nvparadise.cli.command_status", return_value=0) as status,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(main(["status"]), 0)
        status.assert_called_once()

    def test_keyboard_interrupt_is_reported_without_traceback(self) -> None:
        errors = io.StringIO()
        with (
            patch("nvparadise.cli.command_status", side_effect=KeyboardInterrupt),
            contextlib.redirect_stderr(errors),
        ):
            self.assertEqual(main(["status"]), 130)
        self.assertIn("Cancelled.", errors.getvalue())

    def test_status_returns_nonzero_for_failed_gpu_probe(self) -> None:
        args = build_parser().parse_args(["status"])
        with (
            patch(
                "nvparadise.cli._status_document",
                return_value={"gpus": [{"passed": False}], "errors": ["probe failed"]},
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(command_status(args), 1)

    def test_corrupt_state_is_reported_without_traceback(self) -> None:
        errors = io.StringIO()
        with (
            patch(
                "nvparadise.cli.read_json", side_effect=FileError("invalid state JSON")
            ),
            contextlib.redirect_stderr(errors),
        ):
            self.assertEqual(main(["status"]), 1)
        self.assertIn("invalid state JSON", errors.getvalue())
        self.assertNotIn("Traceback", errors.getvalue())

    def test_no_argument_menu_can_start_guided_tuning(self) -> None:
        with (
            patch("builtins.input", side_effect=["4", "1", "3", "1", "1"]),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(interactive_argv(), ["start"])

    def test_force_menu_selects_single_action(self) -> None:
        with (
            patch("builtins.input", side_effect=["4", "1", "3", "1", "3"]),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(interactive_argv(), ["force"])

    def test_option_four_is_rollback_and_verify_is_not_public(self) -> None:
        with (
            patch("builtins.input", side_effect=["4", "1", "3", "1", "4"]),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(interactive_argv(), ["rollback"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["verify"])

    def test_no_argument_menu_can_exit(self) -> None:
        errors = io.StringIO()
        with (
            patch("builtins.input", return_value="0"),
            contextlib.redirect_stderr(errors),
        ):
            self.assertEqual(main([]), 0)
        self.assertIn("NVPARADISE", errors.getvalue())
        self.assertIn("NVPARADISE", errors.getvalue())
        self.assertIn("[1]", errors.getvalue())
        self.assertNotIn("package", errors.getvalue().lower())

    def test_8gb_card_is_absent_from_the_operational_picker(self) -> None:
        errors = io.StringIO()
        with (
            patch("builtins.input", side_effect=["4", "0", "0"]),
            contextlib.redirect_stderr(errors),
        ):
            self.assertIsNone(interactive_argv())
        self.assertNotIn("CMP 170HX 8 GB", errors.getvalue())
        self.assertIn("CMP 170HX 10 GB", errors.getvalue())

    def test_start_requires_typed_confirmation(self) -> None:
        with (
            patch("nvparadise.cli.command_start") as start,
            patch("builtins.input", return_value="no") as answer,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(main(["start"]), 0)
        start.assert_not_called()
        self.assertEqual(answer.call_count, 1)
        self.assertIn("Continue? [y/N]", answer.call_args.args[0])

    def test_start_uses_one_confirmation_for_the_complete_process(self) -> None:
        with (
            patch("nvparadise.cli.command_start", return_value=0) as start,
            patch(
                "nvparadise.cli.operation_lock", return_value=contextlib.nullcontext()
            ),
            patch("builtins.input", return_value="y") as answer,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(main(["start"]), 0)
        start.assert_called_once()
        self.assertTrue(start.call_args.args[0].safety_confirmed)
        self.assertEqual(answer.call_count, 1)

    def test_start_installs_when_nvparadise_is_not_configured(self) -> None:
        args = build_parser().parse_args(["start"])
        with (
            patch("nvparadise.cli.read_json", return_value={}),
            patch("nvparadise.cli.command_setup", return_value=10) as setup,
            patch("nvparadise.cli.command_tune") as tune,
        ):
            self.assertEqual(command_start(args), 10)
        setup.assert_called_once_with(args)
        tune.assert_not_called()

    def test_start_removes_legacy_generated_target_before_retrying(self) -> None:
        args = build_parser().parse_args(["start"])
        state = {
            "target_sm": 104,
            "pcis": ["0000:06:00.0"],
            "backups": {"present": True},
        }
        with (
            patch("nvparadise.cli._state_document", return_value=state),
            patch(
                "nvparadise.cli._restore_managed_configuration",
                return_value={
                    "status": "sm-topology-hook-removed",
                    "next": "cold boot",
                },
            ) as restore,
            patch("nvparadise.cli.command_setup") as setup,
            patch("nvparadise.cli.command_tune") as tune,
            patch("nvparadise.cli._print") as output,
        ):
            self.assertEqual(command_start(args), 10)
        restore.assert_called_once_with(args, state)
        setup.assert_not_called()
        tune.assert_not_called()
        self.assertEqual(
            output.call_args.args[0]["status"],
            "unverified-generated-topology-removed",
        )

    def test_start_recovers_old_transport_rollback_without_native_probe(self) -> None:
        args = build_parser().parse_args(["start"])
        pci = "0000:06:00.0"
        state = {
            "target_sm": None,
            "rolled_back_utc": "now",
            "auto_tune": {
                "schema": "nvparadise.tune.v6",
                "complete": True,
                "selected_sm": None,
                "failed_sm": 106,
                "native_sm_counts": {},
                "results": [
                    {
                        "target_sm": 106,
                        "passed": False,
                        "stage": "topology-boot",
                        "gpus": [
                            {
                                "pci": pci,
                                "error": (
                                    "signed topology transport is unavailable in "
                                    "this power cycle: scratch remained 0x0"
                                ),
                            }
                        ],
                    }
                ],
            },
        }
        with (
            patch("nvparadise.cli._state_document", return_value=state),
            patch("nvparadise.cli.command_setup", return_value=10) as setup,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(command_start(args), 10)
        setup.assert_called_once_with(args)
        self.assertEqual(args.target, 106)
        self.assertTrue(args.interrupted_campaign_recovery)
        self.assertEqual(
            args.interrupted_campaign_recovery_reason,
            "retry-incomplete-cold-cycle",
        )

    def test_start_recovers_old_real_failure_at_next_lower_target(self) -> None:
        args = build_parser().parse_args(["start"])
        state = {
            "target_sm": None,
            "rolled_back_utc": "now",
            "auto_tune": {
                "schema": "nvparadise.tune.v6",
                "complete": True,
                "selected_sm": None,
                "failed_sm": 106,
                "native_sm_counts": {},
                "results": [
                    {
                        "target_sm": 106,
                        "passed": False,
                        "stage": "cuda-live-topology",
                        "gpus": [{"error": "CUDA initialization failed"}],
                    }
                ],
            },
        }
        with (
            patch("nvparadise.cli._state_document", return_value=state),
            patch("nvparadise.cli.command_setup", return_value=10) as setup,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(command_start(args), 10)
        setup.assert_called_once_with(args)
        self.assertEqual(args.target, 78)
        self.assertEqual(
            args.interrupted_campaign_recovery_reason,
            "package-fallback-after-candidate-failure",
        )

    def test_start_continues_an_existing_campaign(self) -> None:
        args = build_parser().parse_args(["start"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "runtime-manifest.json").touch()
            for sm_count, target in TARGETS.items():
                applier = root / target.applier
                applier.parent.mkdir(parents=True, exist_ok=True)
                applier.touch()
                (root / f"tools/nvparadise_sm{sm_count}_plan.py").touch()
            state = {
                "install_root": directory,
                "target_sm": 120,
                "pcis": ["0000:06:00.0"],
            }
            with (
                patch("nvparadise.cli.read_json", return_value=state),
                patch("nvparadise.cli.validate_runtime", return_value={}),
                patch("nvparadise.cli.command_setup") as setup,
                patch("nvparadise.cli.command_tune", return_value=10) as tune,
                patch("nvparadise.cli._cmpunlocker_ready", return_value=True),
            ):
                self.assertEqual(command_start(args), 10)
        setup.assert_not_called()
        tune.assert_called_once_with(args)

    def test_start_turns_a_forced_native_target_into_auto_tuning(self) -> None:
        args = build_parser().parse_args(["start"])
        state = {
            "mode": "forced",
            "forced_target_sm": 74,
            "forced_utc": "now",
            "target_sm": 74,
            "pcis": ["0000:06:00.0"],
        }
        with (
            patch("nvparadise.cli._state_document", return_value=state),
            patch("nvparadise.cli._cmpunlocker_ready", return_value=True),
            patch("nvparadise.cli._configured_runtime", return_value=True),
            patch("nvparadise.cli.write_json") as write,
            patch("nvparadise.cli.command_tune", return_value=10) as tune,
        ):
            self.assertEqual(command_start(args), 10)
        self.assertEqual(state["mode"], "auto")
        self.assertNotIn("forced_target_sm", state)
        self.assertNotIn("forced_utc", state)
        write.assert_called_once_with(args.state_path, state)
        tune.assert_called_once_with(args)

    def test_start_refreshes_runtime_without_resetting_campaign(self) -> None:
        args = build_parser().parse_args(["start"])
        pci = "0000:06:00.0"
        state = {
            "install_root": str(args.install_root),
            "target_sm": 118,
            "pcis": [pci],
            "auto_tune": {"phase": "recovery", "index": 0},
        }
        refreshed = dict(state)
        with (
            patch("nvparadise.cli.read_json", return_value=state),
            patch("nvparadise.cli._configured_runtime", return_value=False),
            patch("nvparadise.cli._cmpunlocker_ready", return_value=True),
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch("nvparadise.cli._configured_pcis", return_value=[pci]),
            patch("nvparadise.cli._require_configured_pcis"),
            patch(
                "nvparadise.cli.install_embedded_runtime",
                return_value={"assets": [{}, {}]},
            ) as install,
            patch("nvparadise.cli.validate_runtime"),
            patch("nvparadise.cli.arm_target", return_value=refreshed) as arm,
            patch("nvparadise.cli.verify_effective_hook"),
            patch("nvparadise.cli.write_json"),
            patch("nvparadise.cli.command_setup") as setup,
            patch("nvparadise.cli.command_tune") as tune,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(command_start(args), 10)
        install.assert_called_once_with(args.install_root)
        self.assertEqual(arm.call_args.kwargs["target"], 118)
        self.assertEqual(refreshed["auto_tune"]["phase"], "recovery")
        setup.assert_not_called()
        tune.assert_not_called()

    def test_start_repairs_kernel_modules_and_retries_helper_rejected_target(
        self,
    ) -> None:
        args = build_parser().parse_args(["start"])
        pci = "0000:06:00.0"
        campaign = {
            "schema": "nvparadise.tune.v7",
            "mode": "auto",
            "phase": "descending-recovery",
            "candidates": [106],
            "index": 0,
            "known_failed_sms": [106],
            "failed_sm": 106,
            "last_stable_sm": None,
            "results": [
                {
                    "target_sm": 106,
                    "passed": False,
                    "stage": "topology-boot",
                    "gpus": [{"pci": pci, "passed": False}],
                }
            ],
            "complete": False,
        }
        state = {
            "install_root": str(args.install_root),
            "target_sm": 106,
            "pcis": [pci],
            "auto_tune": campaign,
        }
        refreshed = dict(state)
        with (
            patch("nvparadise.cli._state_document", return_value=state),
            patch("nvparadise.cli._configured_runtime", return_value=False),
            patch("nvparadise.cli._cmpunlocker_ready", return_value=False),
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch("nvparadise.cli._configured_pcis", return_value=[pci]),
            patch("nvparadise.cli._require_configured_pcis"),
            patch(
                "nvparadise.cli._install_or_validate_cmp",
                return_value={"path": "/lib/modules/test/updates/cmpunlocker"},
            ) as install_cmp,
            patch(
                "nvparadise.cli.install_embedded_runtime",
                return_value={"assets": [{}, {}]},
            ),
            patch("nvparadise.cli.validate_runtime"),
            patch("nvparadise.cli.arm_target", return_value=refreshed) as arm,
            patch("nvparadise.cli.verify_effective_hook"),
            patch("nvparadise.cli.write_json"),
            patch("nvparadise.cli.command_setup") as setup,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(command_start(args), 10)

        install_cmp.assert_called_once_with(args)
        self.assertEqual(arm.call_args.kwargs["target"], 106)
        repaired = refreshed["auto_tune"]
        self.assertEqual(repaired["phase"], "descending")
        self.assertEqual(repaired["candidates"][0], 106)
        self.assertEqual(repaired["results"], [])
        self.assertNotIn(106, repaired["known_failed_sms"])
        setup.assert_not_called()

    def test_force_prompts_for_sm_count(self) -> None:
        with (
            patch("nvparadise.cli.command_force", return_value=0) as force,
            patch("builtins.input", side_effect=["126", "FORCE"]),
            patch(
                "nvparadise.cli.operation_lock", return_value=contextlib.nullcontext()
            ),
            contextlib.redirect_stderr(io.StringIO()),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(["force"]), 0)
        args = force.call_args.args[0]
        self.assertEqual(args.target, 126)
        self.assertTrue(args.safety_confirmed)

    def test_force_installs_runtime_when_needed(self) -> None:
        args = build_parser().parse_args(["force"])
        args.target = 114
        args.safety_confirmed = True
        with (
            patch("nvparadise.cli.read_json", return_value={}),
            patch("nvparadise.cli.command_setup", return_value=10) as setup,
        ):
            self.assertEqual(command_force(args), 10)
        setup.assert_called_once_with(args)

    def test_start_installs_cmpunlocker_when_it_is_missing(self) -> None:
        args = build_parser().parse_args(["start"])
        state = {"target_sm": 120, "pcis": ["0000:06:00.0"]}
        with (
            patch("nvparadise.cli.read_json", return_value=state),
            patch("nvparadise.cli._configured_runtime", return_value=True),
            patch("nvparadise.cli._cmpunlocker_ready", return_value=False),
            patch("nvparadise.cli.command_setup", return_value=10) as setup,
            patch("nvparadise.cli.command_tune") as tune,
        ):
            self.assertEqual(command_start(args), 10)
        setup.assert_called_once_with(args)
        tune.assert_not_called()

    def test_new_embedded_cmpunlocker_bundle_is_reinstalled(self) -> None:
        args = build_parser().parse_args(["start"])
        source_id = "a" * 64
        checkout = Path("/var/cache/nvparadise/cmpunlocker-source") / source_id
        old = {
            "nvparadise_source_id": "b" * 64,
            "upstream": {"revision": "1" * 40},
        }
        current = {"nvparadise_source_id": source_id}
        with (
            patch(
                "nvparadise.cli.embedded_cmpunlocker_checkout", return_value=checkout
            ),
            patch("nvparadise.cli.validate_cmp_install", side_effect=[old, current]),
            patch("nvparadise.cli.install_cmpunlocker") as install,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(_install_or_validate_cmp(args), current)
        install.assert_called_once_with(checkout, "10gb")

    def test_matching_embedded_cmpunlocker_bundle_is_reused(self) -> None:
        args = build_parser().parse_args(["start"])
        source_id = "a" * 64
        checkout = Path("/var/cache/nvparadise/cmpunlocker-source") / source_id
        installed = {"nvparadise_source_id": source_id}
        with (
            patch(
                "nvparadise.cli.embedded_cmpunlocker_checkout", return_value=checkout
            ),
            patch("nvparadise.cli.validate_cmp_install", return_value=installed),
            patch("nvparadise.cli.install_cmpunlocker") as install,
        ):
            self.assertEqual(_install_or_validate_cmp(args), installed)
        install.assert_not_called()

    def test_ready_check_rejects_an_older_cmpunlocker_bundle(self) -> None:
        with (
            patch(
                "nvparadise.cli.validate_cmp_install",
                return_value={"nvparadise_source_id": "a" * 64},
            ),
            patch(
                "nvparadise.cli.embedded_cmpunlocker_info",
                return_value={"bundle_id": "b" * 64},
            ),
        ):
            self.assertFalse(_cmpunlocker_ready())

    def test_setup_provisions_closed_dsov_then_stops_for_cold_boot(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        registers = {
            "boot": 0x170000A1,
            "max_gpcs": 8,
            "max_tpcs": 8,
            "fusectrl": 0xE0040000,
            "dsov": 1,
            "gpc_disable": 0x85,
            "gpc_defective": 0,
            "gpc_status": 0x85,
        }
        audit = {"state_before": "blank"}
        provisioned = {
            "state_before": "blank",
            "programmed": ["primary", "redundant"],
            "rows_after": {"primary": "0x00000015", "redundant": "0x00000095"},
        }
        with (
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch(
                "nvparadise.cli._install_or_validate_cmp", return_value={"path": "/cmp"}
            ),
            patch(
                "nvparadise.cli.select_supported_devices", return_value=["0000:06:00.0"]
            ),
            patch("nvparadise.cli.read_driverless_registers", return_value=registers),
            patch(
                "nvparadise.cli.driverless_status", return_value={"driverless": True}
            ),
            patch(
                "nvparadise.cli.transition_to_driverless",
                return_value={"changed": True, "driverless": True},
            ),
            patch(
                "nvparadise.cli.access_dsov_rir", side_effect=[audit, provisioned]
            ) as access,
            patch("nvparadise.cli._confirm_interactive") as confirm,
            patch("nvparadise.cli.read_json", return_value={}),
            patch("nvparadise.cli.write_json") as save,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(command_setup(args), 10)
        self.assertFalse(access.call_args_list[0].kwargs["execute"])
        self.assertTrue(access.call_args_list[1].kwargs["execute"])
        saved = save.call_args.args[1]
        self.assertTrue(saved["dsov_provisioning"]["irreversible"])
        self.assertTrue(saved["cold_boot_required"])
        confirm.assert_not_called()

    def test_setup_enters_driverless_mode_without_more_confirmations(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        pci = "0000:06:00.0"
        active = {
            "driverless": False,
            "loaded_modules": ["nvidia"],
            "bound_devices": {pci: "nvidia"},
            "gpu_clients": [
                {
                    "pid": 123,
                    "command": "miner",
                    "devices": ["/dev/nvidia0"],
                    "start_time": "1",
                }
            ],
        }
        transition_receipt = {"changed": True, "initial_modules": ["nvidia"]}
        pending = [{"pci": pci, "audit": {"state_before": "blank"}}]
        provisioned = {
            "state_before": "blank",
            "programmed": ["primary", "redundant"],
            "rows_after": {"primary": "0x00000015", "redundant": "0x00000095"},
        }
        events: list[str] = []
        with (
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch("nvparadise.cli.select_supported_devices", return_value=[pci]),
            patch(
                "nvparadise.cli.driverless_status",
                side_effect=[active, {"driverless": True}],
            ),
            patch(
                "nvparadise.cli._install_or_validate_cmp",
                side_effect=lambda _args: events.append("cmp") or {"path": "/cmp"},
            ) as install_cmp,
            patch(
                "nvparadise.cli.transition_to_driverless",
                side_effect=lambda _bdfs: (
                    events.append("driverless") or transition_receipt
                ),
            ) as transition,
            patch(
                "nvparadise.cli._driverless_preflight",
                return_value=({}, pending),
            ),
            patch("nvparadise.cli.access_dsov_rir", return_value=provisioned) as access,
            patch("nvparadise.cli.read_json", return_value={}),
            patch("nvparadise.cli.write_json"),
            patch("nvparadise.cli._confirm_interactive") as confirm,
        ):
            self.assertEqual(command_setup(args), 10)

        confirm.assert_not_called()
        install_cmp.assert_called_once_with(args)
        self.assertEqual(events, ["cmp", "driverless"])
        transition.assert_called_once_with([pci])
        self.assertTrue(access.call_args.kwargs["execute"])

    def test_setup_refuses_dsov_write_if_driver_reloads_after_audit(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        pci = "0000:06:00.0"
        transition_receipt = {"changed": True, "driverless": True}
        pending = [{"pci": pci, "audit": {"state_before": "blank"}}]
        states = [
            {"driverless": True},
            {
                "driverless": False,
                "loaded_modules": ["nvidia"],
                "bound_devices": {pci: "nvidia"},
            },
        ]
        with (
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch(
                "nvparadise.cli._install_or_validate_cmp", return_value={"path": "/cmp"}
            ),
            patch("nvparadise.cli.select_supported_devices", return_value=[pci]),
            patch("nvparadise.cli.driverless_status", side_effect=states),
            patch(
                "nvparadise.cli.transition_to_driverless",
                return_value=transition_receipt,
            ),
            patch("nvparadise.cli._driverless_preflight", return_value=({}, pending)),
            patch("nvparadise.cli._confirm_interactive", return_value=True),
            patch("nvparadise.cli.access_dsov_rir") as access,
            patch("nvparadise.cli.restore_driver_stack") as restore,
        ):
            with self.assertRaisesRegex(HostError, "no repair record was programmed"):
                command_setup(args)

        access.assert_not_called()
        restore.assert_called_once_with(transition_receipt)

    def test_setup_restores_driver_when_driverless_preflight_fails(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        pci = "0000:06:00.0"
        active = {
            "driverless": False,
            "loaded_modules": ["nvidia"],
            "bound_devices": {pci: "nvidia"},
            "gpu_clients": [],
        }
        transition_receipt = {"changed": True, "initial_modules": ["nvidia"]}
        with (
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch("nvparadise.cli.select_supported_devices", return_value=[pci]),
            patch("nvparadise.cli.driverless_status", return_value=active),
            patch("nvparadise.cli._confirm_interactive", return_value=True),
            patch(
                "nvparadise.cli._install_or_validate_cmp", return_value={"path": "/cmp"}
            ),
            patch(
                "nvparadise.cli.transition_to_driverless",
                return_value=transition_receipt,
            ),
            patch(
                "nvparadise.cli._driverless_preflight",
                side_effect=HostError("fingerprint mismatch"),
            ),
            patch("nvparadise.cli.restore_driver_stack") as restore,
        ):
            with self.assertRaisesRegex(HostError, "fingerprint mismatch"):
                command_setup(args)

        restore.assert_called_once_with(transition_receipt)

    def test_setup_continues_normally_when_eligible_10gb_dsov_is_clear(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        registers = package_reference_registers()
        pci = "0000:06:00.0"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args.install_root = root / "opt/nvparadise"
            args.state_path = root / "var/lib/nvparadise/state.json"
            args.config_path = root / "etc/modprobe.d/zz-nvparadise.conf"
            args.service_path = root / "etc/systemd/system/nvparadise.service"
            sysctl = root / "etc/sysctl.d/99-nvparadise.conf"
            armed = {"devices": [{"pci": pci, "target_sm": 106}]}
            with (
                patch("nvparadise.cli.DEFAULT_SYSCTL_PATH", sysctl),
                patch("nvparadise.cli.require_root"),
                patch("nvparadise.cli.select_supported_devices", return_value=[pci]),
                patch(
                    "nvparadise.cli.driverless_status",
                    return_value={"driverless": True},
                ),
                patch(
                    "nvparadise.cli.transition_to_driverless",
                    return_value={"changed": True, "driverless": True},
                ),
                patch(
                    "nvparadise.cli.read_driverless_registers", return_value=registers
                ),
                patch("nvparadise.cli.access_dsov_rir") as dsov,
                patch(
                    "nvparadise.cli.install_embedded_runtime",
                    return_value={"assets": []},
                ),
                patch("nvparadise.cli.validate_runtime"),
                patch(
                    "nvparadise.cli._install_or_validate_cmp",
                    return_value={"path": "/cmp"},
                ),
                patch("nvparadise.cli.live_cuda_sm_counts", return_value={pci: 74}),
                patch("nvparadise.cli.current_hugepages", return_value=0),
                patch("nvparadise.cli.configure_hugepages", return_value=16),
                patch("nvparadise.cli.arm_target", return_value=armed) as arm,
                patch("nvparadise.cli.verify_effective_hook"),
                patch(
                    "nvparadise.cli.effective_install_hook",
                    return_value="install nvidia test",
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(command_setup(args), 10)
            dsov.assert_not_called()
            state = json.loads(args.state_path.read_text())
            self.assertEqual(arm.call_args.kwargs["target"], 126)
        self.assertEqual(state["setup_transaction"]["status"], "complete")
        self.assertEqual(state["mode"], "auto")
        self.assertEqual(state["auto_tune"]["candidates"], list(AUTO_TUNE_TARGETS))
        self.assertEqual(state["auto_tune"]["index"], 0)
        self.assertEqual(state["auto_tune"]["pcis"], [pci])
        self.assertFalse(state["auto_tune"]["complete"])

    def test_setup_interrupted_recovery_skips_broken_native_cuda_probe(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        args.target = 106
        args.interrupted_campaign_recovery = True
        args.interrupted_campaign_recovery_reason = "retry-incomplete-cold-cycle"
        args.interrupted_native_sm_counts = {}
        registers = package_reference_registers()
        pci = "0000:06:00.0"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args.install_root = root / "opt/nvparadise"
            args.state_path = root / "var/lib/nvparadise/state.json"
            args.config_path = root / "etc/modprobe.d/zz-nvparadise.conf"
            args.service_path = root / "etc/systemd/system/nvparadise.service"
            sysctl = root / "etc/sysctl.d/99-nvparadise.conf"
            armed = {
                "target_sm": 106,
                "devices": [{"pci": pci, "target_sm": 106}],
            }
            with (
                patch("nvparadise.cli.DEFAULT_SYSCTL_PATH", sysctl),
                patch("nvparadise.cli.require_root"),
                patch("nvparadise.cli.select_supported_devices", return_value=[pci]),
                patch(
                    "nvparadise.cli.driverless_status",
                    return_value={"driverless": True},
                ),
                patch(
                    "nvparadise.cli.transition_to_driverless",
                    return_value={"changed": True, "driverless": True},
                ),
                patch(
                    "nvparadise.cli.read_driverless_registers", return_value=registers
                ),
                patch("nvparadise.cli.access_dsov_rir") as dsov,
                patch(
                    "nvparadise.cli.install_embedded_runtime",
                    return_value={"assets": []},
                ),
                patch("nvparadise.cli.validate_runtime"),
                patch(
                    "nvparadise.cli._install_or_validate_cmp",
                    return_value={"path": "/cmp"},
                ),
                patch("nvparadise.cli.live_cuda_sm_counts") as live_counts,
                patch("nvparadise.cli.current_hugepages", return_value=0),
                patch("nvparadise.cli.configure_hugepages", return_value=16),
                patch("nvparadise.cli.arm_target", return_value=armed) as arm,
                patch("nvparadise.cli.verify_effective_hook"),
                patch(
                    "nvparadise.cli.effective_install_hook",
                    return_value="install nvidia test",
                ),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(command_setup(args), 10)
            live_counts.assert_not_called()
            dsov.assert_not_called()
            self.assertEqual(arm.call_args.kwargs["target"], 106)
            state = json.loads(args.state_path.read_text())
        self.assertEqual(state["target_sm"], 106)
        self.assertEqual(state["mode"], "auto")

    def test_setup_audits_every_closed_gpu_before_any_permanent_write(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        registers = {
            "boot": 0x170000A1,
            "max_gpcs": 8,
            "max_tpcs": 8,
            "fusectrl": 0xE0040000,
            "dsov": 1,
            "gpc_disable": 0x85,
            "gpc_defective": 0,
            "gpc_status": 0x85,
        }
        with (
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch(
                "nvparadise.cli._install_or_validate_cmp", return_value={"path": "/cmp"}
            ),
            patch(
                "nvparadise.cli.select_supported_devices",
                return_value=["0000:06:00.0", "0000:07:00.0"],
            ),
            patch("nvparadise.cli.read_driverless_registers", return_value=registers),
            patch(
                "nvparadise.cli.driverless_status", return_value={"driverless": True}
            ),
            patch(
                "nvparadise.cli.transition_to_driverless",
                return_value={"changed": True, "driverless": True},
            ),
            patch(
                "nvparadise.cli.access_dsov_rir",
                side_effect=[{"state_before": "blank"}, HostError("conflicting row")],
            ) as access,
            patch("nvparadise.cli._confirm_interactive") as confirm,
        ):
            with self.assertRaisesRegex(HostError, "conflicting row"):
                command_setup(args)
        self.assertEqual(len(access.call_args_list), 2)
        self.assertTrue(
            all(not call.kwargs["execute"] for call in access.call_args_list)
        )
        confirm.assert_not_called()

    def test_setup_does_not_reprogram_fully_armed_rows(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        registers = {
            "boot": 0x170000A1,
            "max_gpcs": 8,
            "max_tpcs": 8,
            "fusectrl": 0xE0040000,
            "dsov": 1,
        }
        audit = {
            "state_before": "both-armed",
            "rows_after": {"primary": "0x00000015", "redundant": "0x00000095"},
        }
        with (
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch(
                "nvparadise.cli._install_or_validate_cmp", return_value={"path": "/cmp"}
            ),
            patch(
                "nvparadise.cli.select_supported_devices", return_value=["0000:06:00.0"]
            ),
            patch("nvparadise.cli.read_driverless_registers", return_value=registers),
            patch(
                "nvparadise.cli.driverless_status", return_value={"driverless": True}
            ),
            patch(
                "nvparadise.cli.transition_to_driverless",
                return_value={"changed": True, "driverless": True},
            ),
            patch("nvparadise.cli.access_dsov_rir", return_value=audit) as access,
            patch("nvparadise.cli._confirm_interactive") as confirm,
            patch("nvparadise.cli.boot_id", return_value="boot-a"),
            patch("nvparadise.cli.read_json", return_value={}),
            patch("nvparadise.cli.write_json"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(command_setup(args), 10)
        access.assert_called_once_with("0000:06:00.0", execute=False)
        confirm.assert_not_called()

    def test_version_has_no_banner_or_diagnostic_noise(self) -> None:
        errors = io.StringIO()
        with (
            contextlib.redirect_stderr(errors),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            main(["--version"])
        self.assertEqual(errors.getvalue(), "")

    def test_auto_tune_accepts_highest_passing_candidate(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        pci = "0000:06:00.0"
        campaign = {
            "schema": "nvparadise.tune.v8",
            "mode": "auto",
            "phase": "descending",
            "candidates": list(AUTO_TUNE_TARGETS),
            "index": 0,
            "last_stable_sm": None,
            "candidate_policy": "audited-package-recipes",
            "qualification": "cuda-vram-pearlhash-when-installed",
            "profile": "balanced",
            "duration_seconds": 600,
            "pcis": [pci],
            "results": [],
            "complete": False,
        }
        state = {
            "target_sm": 126,
            "pcis": [pci],
            "devices": [{"pci": pci, "target_sm": 126}],
            "auto_tune": campaign,
        }
        report = {
            "pci": pci,
            "target_sm": 126,
            "passed": True,
            "result_path": "/results/sm126.json",
        }
        output = io.StringIO()
        with (
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch("nvparadise.cli._state_or_error", return_value=state),
            patch("nvparadise.cli._configured_pcis", return_value=[pci]),
            patch(
                "nvparadise.cli._runtime_install_root", return_value=args.install_root
            ),
            patch(
                "nvparadise.cli.current_sm_report",
                return_value={"cuda": {"reported_sms": 126}},
            ),
            patch("nvparadise.cli._run_stress_from_args", return_value=report),
            patch("nvparadise.cli.arm_target", return_value=dict(state)) as arm,
            patch("nvparadise.cli.write_json"),
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(command_tune(args), 0)
        arm.assert_not_called()
        self.assertTrue(campaign["complete"])
        self.assertEqual(campaign["selected_sm"], 126)
        self.assertIn("Automatic tuning complete", output.getvalue())
        self.assertIn("126 SM", output.getvalue())

    def test_auto_tune_first_high_failure_arms_next_lower_topology(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        pci = "0000:06:00.0"
        campaign = {
            "schema": "nvparadise.tune.v8",
            "mode": "auto",
            "phase": "descending",
            "candidates": list(AUTO_TUNE_TARGETS),
            "index": 0,
            "last_stable_sm": None,
            "candidate_policy": "audited-package-recipes",
            "qualification": "cuda-vram-pearlhash-when-installed",
            "profile": "balanced",
            "duration_seconds": 600,
            "pcis": [pci],
            "results": [],
            "complete": False,
        }
        state = {
            "target_sm": 126,
            "pcis": [pci],
            "devices": [{"pci": pci, "target_sm": 126}],
            "auto_tune": campaign,
        }
        report = {
            "pci": pci,
            "target_sm": 126,
            "passed": False,
            "result_path": "/results/sm126-failed.json",
        }
        output = io.StringIO()
        with (
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch("nvparadise.cli._state_or_error", return_value=state),
            patch("nvparadise.cli._configured_pcis", return_value=[pci]),
            patch(
                "nvparadise.cli._runtime_install_root", return_value=args.install_root
            ),
            patch(
                "nvparadise.cli.current_sm_report",
                return_value={"cuda": {"reported_sms": 126}},
            ),
            patch("nvparadise.cli._run_stress_from_args", return_value=report),
            patch("nvparadise.cli._restore_managed_configuration") as restore,
            patch("nvparadise.cli.arm_target", return_value=dict(state)) as arm,
            patch("nvparadise.cli.animate_topology"),
            patch("nvparadise.cli.write_json"),
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(command_tune(args), 10)
        restore.assert_not_called()
        self.assertEqual(arm.call_args.kwargs["target"], 124)
        self.assertIn("lower topology armed", output.getvalue())
        self.assertIn("126 SM", output.getvalue())
        self.assertIn("124 SM", output.getvalue())

    def test_auto_tune_goes_lower_when_candidate_never_reaches_cuda(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        pci = "0000:06:00.0"
        campaign = {
            "schema": "nvparadise.tune.v8",
            "mode": "auto",
            "phase": "descending",
            "candidates": list(AUTO_TUNE_TARGETS),
            "index": 0,
            "last_stable_sm": None,
            "candidate_policy": "audited-package-recipes",
            "qualification": "cuda-vram-pearlhash-when-installed",
            "profile": "balanced",
            "duration_seconds": 600,
            "pcis": [pci],
            "results": [],
            "complete": False,
        }
        state = {
            "target_sm": 126,
            "pcis": [pci],
            "devices": [{"pci": pci, "target_sm": 126}],
            "auto_tune": campaign,
        }
        output = io.StringIO()
        with (
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch("nvparadise.cli._state_or_error", return_value=state),
            patch("nvparadise.cli._configured_pcis", return_value=[pci]),
            patch(
                "nvparadise.cli._runtime_install_root", return_value=args.install_root
            ),
            patch(
                "nvparadise.cli.current_sm_report",
                side_effect=HostError("CUDA initialization timed out"),
            ),
            patch(
                "nvparadise.cli.topology_boot_succeeded", return_value=True
            ) as boot_success,
            patch("nvparadise.cli._run_stress_from_args") as stress,
            patch("nvparadise.cli._restore_managed_configuration") as restore,
            patch("nvparadise.cli.arm_target", return_value=dict(state)) as arm,
            patch("nvparadise.cli.animate_topology"),
            patch("nvparadise.cli.write_json"),
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(command_tune(args), 10)

        boot_success.assert_called_once_with(args.install_root, pci, 126)
        stress.assert_not_called()
        restore.assert_not_called()
        self.assertEqual(arm.call_args.kwargs["target"], 124)
        self.assertIn("lower topology armed", output.getvalue())

    def test_auto_tune_retries_same_candidate_after_incomplete_cold_cycle(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        pci = "0000:06:00.0"
        campaign = {
            "schema": "nvparadise.tune.v8",
            "mode": "auto",
            "phase": "descending",
            "candidates": list(AUTO_TUNE_TARGETS),
            "index": AUTO_TUNE_TARGETS.index(106),
            "last_stable_sm": None,
            "candidate_policy": "audited-package-recipes",
            "qualification": "cuda-vram-pearlhash-when-installed",
            "profile": "balanced",
            "duration_seconds": 600,
            "pcis": [pci],
            "results": [],
            "complete": False,
        }
        state = {
            "target_sm": 106,
            "pcis": [pci],
            "devices": [{"pci": pci, "target_sm": 106}],
            "auto_tune": campaign,
        }
        failure = {
            "error": (
                "signed topology transport is unavailable in this power cycle: "
                "scratch remained 0x00000000, reset_plm=0x8f; fully power off"
            )
        }
        output = io.StringIO()
        with (
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch("nvparadise.cli._state_or_error", return_value=state),
            patch("nvparadise.cli._configured_pcis", return_value=[pci]),
            patch(
                "nvparadise.cli._runtime_install_root", return_value=args.install_root
            ),
            patch(
                "nvparadise.cli.current_sm_report",
                side_effect=HostError("CUDA device unavailable"),
            ),
            patch("nvparadise.cli.topology_boot_failure", return_value=failure),
            patch("nvparadise.cli._restore_managed_configuration") as restore,
            patch("nvparadise.cli.arm_target", return_value=dict(state)) as arm,
            patch("nvparadise.cli.write_json"),
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(command_tune(args), 10)

        restore.assert_not_called()
        self.assertEqual(arm.call_args.kwargs["target"], 106)
        self.assertIn("candidate rearmed", output.getvalue())

    def test_auto_tune_does_not_descend_after_boot_helper_failure(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        pci = "0000:06:00.0"
        state = {
            "target_sm": 106,
            "pcis": [pci],
            "devices": [{"pci": pci, "target_sm": 106}],
        }
        failure = {
            "error": (
                "package TPC recovery verification failed and overrides were restored"
            )
        }
        output = io.StringIO()
        with (
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch("nvparadise.cli._state_or_error", return_value=state),
            patch("nvparadise.cli._configured_pcis", return_value=[pci]),
            patch(
                "nvparadise.cli._runtime_install_root", return_value=args.install_root
            ),
            patch(
                "nvparadise.cli.current_sm_report",
                side_effect=HostError("CUDA device unavailable"),
            ),
            patch("nvparadise.cli.topology_boot_failure", return_value=failure),
            patch(
                "nvparadise.cli._restore_managed_configuration",
                return_value={"next": "Fully power off, then boot."},
            ) as restore,
            patch("nvparadise.cli.arm_target") as arm,
            patch("nvparadise.cli.write_json"),
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(command_tune(args), 10)

        restore.assert_called_once()
        arm.assert_not_called()
        self.assertEqual(
            restore.call_args.args[1]["auto_tune"]["phase"],
            "topology-apply-failed",
        )
        self.assertIn("Topology Apply Failed Native Restored", output.getvalue())
        self.assertNotIn("lower topology armed", output.getvalue())

    def test_multi_gpu_boot_failure_is_attributed_before_cuda_probe(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        pcis = ["0000:02:00.0", "0000:06:00.0", "0000:07:00.0"]
        campaign = {
            "schema": "nvparadise.tune.v8",
            "mode": "auto",
            "phase": "descending",
            "candidates": list(AUTO_TUNE_TARGETS),
            "index": 0,
            "last_stable_sm": None,
            "native_sm_counts": {pci: 70 for pci in pcis},
            "candidate_policy": "audited-package-recipes",
            "qualification": "cuda-vram-pearlhash-when-installed",
            "profile": "balanced",
            "duration_seconds": 600,
            "pcis": pcis,
            "results": [],
            "complete": False,
        }
        state = {
            "target_sm": 126,
            "pcis": pcis,
            "devices": [{"pci": pci, "target_sm": 126} for pci in pcis],
            "auto_tune": campaign,
        }
        failure = {"error": "post-FLR adaptive target did not settle"}
        with (
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch("nvparadise.cli._state_or_error", return_value=state),
            patch("nvparadise.cli._configured_pcis", return_value=pcis),
            patch(
                "nvparadise.cli._runtime_install_root", return_value=args.install_root
            ),
            patch(
                "nvparadise.cli.topology_boot_failure",
                side_effect=[None, failure, None],
            ),
            patch(
                "nvparadise.cli.topology_boot_succeeded",
                side_effect=[True, False],
            ),
            patch("nvparadise.cli.current_sm_report") as live_probe,
            patch(
                "nvparadise.cli._restore_managed_configuration",
                return_value={"next": "Fully power off, then boot."},
            ) as restore,
            patch("nvparadise.cli.write_json"),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(command_tune(args), 10)

        live_probe.assert_not_called()
        restored_state = restore.call_args.args[1]
        result = restored_state["auto_tune"]["results"][-1]
        self.assertEqual(result["failed_pci"], pcis[1])
        self.assertTrue(result["gpus"][0]["passed"])
        self.assertEqual(result["gpus"][1]["error"], failure["error"])
        self.assertIn("not attempted", result["gpus"][2]["error"])

    def test_multi_gpu_driver_autoload_race_recovers_live_mixed_targets(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        pcis = ["0000:02:00.0", "0000:06:00.0", "0000:07:00.0"]
        targets = {
            "0000:02:00.0": 124,
            "0000:06:00.0": 126,
            "0000:07:00.0": 126,
        }
        campaign = {
            "schema": "nvparadise.tune.v10",
            "mode": "auto",
            "phase": "topology-apply-failed",
            "candidates": list(AUTO_TUNE_TARGETS),
            "native_sm_counts": {pci: 70 for pci in pcis},
            "candidate_policy": "audited-package-recipes",
            "qualification": "cuda-vram-pearlhash-when-installed",
            "profile": "balanced",
            "duration_seconds": 600,
            "pcis": pcis,
            "results": [],
            "complete": False,
            "device_tuning": {
                pci: {
                    "candidate_sm": targets[pci],
                    "index": list(AUTO_TUNE_TARGETS).index(targets[pci]),
                    "known_failed_sms": [126] if targets[pci] == 124 else [],
                    "last_stable_sm": None,
                    "native_sm": 70,
                    "status": "pending",
                    "inconclusive_runs": 0,
                }
                for pci in pcis
            },
        }
        state = {
            "target_sm": None,
            "targets_by_pci": targets,
            "pcis": pcis,
            "devices": [{"pci": pci, "target_sm": targets[pci]} for pci in pcis],
            "auto_tune": campaign,
        }
        reports = [
            {
                "pci": pci,
                "target_sm": targets[pci],
                "passed": True,
                "result_path": f"/results/{pci}.json",
            }
            for pci in pcis
        ]
        armed = dict(state)
        with (
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch("nvparadise.cli._state_or_error", return_value=state),
            patch("nvparadise.cli._configured_pcis", return_value=pcis),
            patch(
                "nvparadise.cli._runtime_install_root", return_value=args.install_root
            ),
            patch(
                "nvparadise.cli.topology_boot_failure",
                side_effect=[
                    None,
                    {"error": "driver is loaded before SM126 boot apply: ['nvidia']"},
                    None,
                ],
            ),
            patch(
                "nvparadise.cli.current_sm_report",
                side_effect=[{"cuda": {"reported_sms": targets[pci]}} for pci in pcis],
            ),
            patch("nvparadise.cli._arm_tuning_target", return_value=armed) as arm,
            patch(
                "nvparadise.cli._run_stress_parallel", return_value=reports
            ) as stress,
            patch("nvparadise.cli._restore_managed_configuration") as restore,
            patch("nvparadise.cli.write_json"),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(command_tune(args), 0)

        restore.assert_not_called()
        arm.assert_called_once()
        self.assertEqual(arm.call_args.args[2], targets)
        stress.assert_called_once()
        self.assertEqual(state["auto_tune"]["phase"], "complete")

    def test_runtime_upgrade_recovers_legacy_boot_failure_before_rearming(self) -> None:
        args = build_parser().parse_args(["start"])
        pci = "0000:06:00.0"
        state = {
            "install_root": str(args.install_root),
            "target_sm": 126,
            "pcis": [pci],
            "devices": [{"pci": pci, "target_sm": 126}],
            "native_sm_counts": {pci: 70},
        }
        failure = {"error": "post-FLR adaptive target did not settle"}
        with (
            patch("nvparadise.cli._state_document", return_value=state),
            patch("nvparadise.cli._cmpunlocker_ready", return_value=True),
            patch("nvparadise.cli._configured_runtime", return_value=False),
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch("nvparadise.cli._configured_pcis", return_value=[pci]),
            patch(
                "nvparadise.cli._current_boot_topology_receipts",
                return_value=({pci: failure}, {pci: False}),
            ),
            patch(
                "nvparadise.cli._restore_managed_configuration",
                return_value={"next": "Fully power off, then boot."},
            ) as restore,
            patch("nvparadise.cli.install_embedded_runtime") as install_runtime,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(command_start(args), 10)

        install_runtime.assert_not_called()
        restored_state = restore.call_args.args[1]
        self.assertEqual(restored_state["auto_tune"]["phase"], "topology-apply-failed")
        self.assertEqual(restored_state["auto_tune"]["results"][-1]["failed_pci"], pci)

    def test_auto_tune_accepts_first_passing_descending_candidate(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        pci = "0000:06:00.0"
        campaign = {
            "schema": "nvparadise.tune.v8",
            "mode": "auto",
            "phase": "descending-recovery",
            "candidates": [78],
            "index": 0,
            "last_stable_sm": None,
            "native_sm_counts": {},
            "known_failed_sms": [106],
            "candidate_policy": "audited-package-recipes",
            "qualification": "cuda-vram-pearlhash-when-installed",
            "profile": "balanced",
            "duration_seconds": 600,
            "pcis": [pci],
            "results": [],
            "complete": False,
        }
        state = {
            "target_sm": 78,
            "pcis": [pci],
            "devices": [{"pci": pci, "target_sm": 78}],
            "auto_tune": campaign,
        }
        report = {
            "pci": pci,
            "target_sm": 78,
            "passed": True,
            "result_path": "/results/sm78.json",
        }
        output = io.StringIO()
        with (
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch("nvparadise.cli._state_or_error", return_value=state),
            patch("nvparadise.cli._configured_pcis", return_value=[pci]),
            patch(
                "nvparadise.cli._runtime_install_root", return_value=args.install_root
            ),
            patch(
                "nvparadise.cli.current_sm_report",
                return_value={"cuda": {"reported_sms": 78}},
            ),
            patch("nvparadise.cli._run_stress_from_args", return_value=report),
            patch("nvparadise.cli.arm_target") as arm,
            patch("nvparadise.cli.write_json"),
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(command_tune(args), 0)

        arm.assert_not_called()
        self.assertTrue(campaign["complete"])
        self.assertEqual(campaign["selected_sm"], 78)
        self.assertIn("Automatic tuning complete", output.getvalue())

    def test_auto_tune_failure_arms_next_lower_candidate(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        pci = "0000:06:00.0"
        campaign = {
            "schema": "nvparadise.tune.v8",
            "mode": "auto",
            "phase": "descending",
            "candidates": list(AUTO_TUNE_TARGETS),
            "index": AUTO_TUNE_TARGETS.index(120),
            "last_stable_sm": None,
            "candidate_policy": "audited-package-recipes",
            "qualification": "cuda-vram-pearlhash-when-installed",
            "profile": "balanced",
            "duration_seconds": 600,
            "pcis": [pci],
            "results": [],
            "complete": False,
        }
        state = {
            "target_sm": 120,
            "pcis": [pci],
            "devices": [{"pci": pci, "target_sm": 120}],
            "auto_tune": campaign,
        }
        report = {
            "pci": pci,
            "target_sm": 120,
            "passed": False,
            "result_path": "/results/sm120-failed.json",
        }
        with (
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch("nvparadise.cli._state_or_error", return_value=state),
            patch("nvparadise.cli._configured_pcis", return_value=[pci]),
            patch(
                "nvparadise.cli._runtime_install_root", return_value=args.install_root
            ),
            patch(
                "nvparadise.cli.current_sm_report",
                return_value={"cuda": {"reported_sms": 120}},
            ),
            patch("nvparadise.cli._run_stress_from_args", return_value=report),
            patch("nvparadise.cli.arm_target", return_value=dict(state)) as arm,
            patch("nvparadise.cli.animate_topology"),
            patch("nvparadise.cli.write_json"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(command_tune(args), 10)
        self.assertEqual(arm.call_args.kwargs["target"], 118)

    def test_auto_tune_removes_hook_only_after_native_floor_fails(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        pci = "0000:06:00.0"
        campaign = {
            "schema": "nvparadise.tune.v8",
            "mode": "auto",
            "phase": "descending-recovery",
            "candidates": [78],
            "index": 0,
            "last_stable_sm": None,
            "native_sm_counts": {pci: 74},
            "candidate_policy": "audited-package-recipes",
            "qualification": "cuda-vram-pearlhash-when-installed",
            "profile": "balanced",
            "duration_seconds": 600,
            "pcis": [pci],
            "results": [],
            "complete": False,
        }
        state = {
            "target_sm": 78,
            "native_sm_counts": {pci: 74},
            "pcis": [pci],
            "devices": [{"pci": pci, "target_sm": 78}],
            "auto_tune": campaign,
        }
        report = {
            "pci": pci,
            "target_sm": 78,
            "passed": False,
            "result_path": "/results/sm78-failed.json",
        }
        with (
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch("nvparadise.cli._state_or_error", return_value=state),
            patch("nvparadise.cli._configured_pcis", return_value=[pci]),
            patch(
                "nvparadise.cli._runtime_install_root", return_value=args.install_root
            ),
            patch(
                "nvparadise.cli.current_sm_report",
                return_value={"cuda": {"reported_sms": 78}},
            ),
            patch("nvparadise.cli._run_stress_from_args", return_value=report),
            patch("nvparadise.cli._restore_managed_configuration") as restore,
            patch("nvparadise.cli.arm_target") as arm,
            patch("nvparadise.cli.write_json"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(command_tune(args), 10)
        restore.assert_called_once()
        arm.assert_not_called()

    def test_auto_tune_descends_from_124_to_122(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        campaign = {
            "schema": "nvparadise.tune.v8",
            "mode": "auto",
            "phase": "descending",
            "candidates": list(AUTO_TUNE_TARGETS),
            "index": AUTO_TUNE_TARGETS.index(124),
            "last_stable_sm": None,
            "candidate_policy": "audited-package-recipes",
            "qualification": "cuda-vram-pearlhash-when-installed",
            "profile": "balanced",
            "duration_seconds": 600,
            "pcis": ["0000:06:00.0"],
            "results": [],
            "complete": False,
        }
        state = {
            "target_sm": 124,
            "pcis": ["0000:06:00.0"],
            "devices": [{"pci": "0000:06:00.0", "target_sm": 124}],
            "auto_tune": campaign,
        }
        report = {
            "pci": "0000:06:00.0",
            "target_sm": 124,
            "passed": False,
            "result_path": "/results/sm124-failed.json",
        }
        output = io.StringIO()
        with (
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch("nvparadise.cli._state_or_error", return_value=state),
            patch("nvparadise.cli._configured_pcis", return_value=["0000:06:00.0"]),
            patch(
                "nvparadise.cli._runtime_install_root", return_value=args.install_root
            ),
            patch(
                "nvparadise.cli.current_sm_report",
                return_value={"cuda": {"reported_sms": 124}},
            ),
            patch("nvparadise.cli._run_stress_from_args", return_value=report),
            patch("nvparadise.cli.arm_target", return_value=dict(state)) as arm,
            patch("nvparadise.cli.write_json"),
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(command_tune(args), 10)
        self.assertEqual(arm.call_args.kwargs["target"], 122)
        self.assertIn("Candidate failed", output.getvalue())
        self.assertIn("124 SM", output.getvalue())
        self.assertIn("122 SM", output.getvalue())

    def test_force_arms_selected_profile_on_every_gpu(self) -> None:
        args = build_parser().parse_args(["force"])
        args.safety_confirmed = True
        args.target = 126
        pci = "0000:06:00.0"
        state = {
            "target_sm": 124,
            "pcis": [pci],
            "devices": [{"pci": pci, "target_sm": 124}],
            "auto_tune": {"mode": "auto", "index": 2},
        }
        with (
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch("nvparadise.cli.read_json", return_value=state),
            patch("nvparadise.cli._configured_runtime", return_value=True),
            patch("nvparadise.cli._cmpunlocker_ready", return_value=True),
            patch("nvparadise.cli._configured_pcis", return_value=[pci]),
            patch("nvparadise.cli._animate_tuning_target"),
            patch("nvparadise.cli.arm_target", return_value=dict(state)) as arm,
            patch("nvparadise.cli.write_json") as write,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(command_force(args), 10)
        self.assertEqual(arm.call_args.kwargs["target"], 126)
        self.assertEqual(arm.call_args.kwargs["bdf"], [pci])
        saved = write.call_args.args[1]
        self.assertEqual(saved["mode"], "forced")
        self.assertNotIn("auto_tune", saved)

    def test_multi_gpu_stress_workers_run_concurrently_in_pci_order(self) -> None:
        args = argparse.Namespace()
        bdfs = ["0000:06:00.0", "0000:07:00.0"]
        barrier = threading.Barrier(len(bdfs))

        def qualify(_args, _state, bdf, target):
            barrier.wait(timeout=2)
            return {"pci": bdf, "target_sm": target, "passed": True}

        with patch("nvparadise.cli._run_stress_from_args", side_effect=qualify):
            reports = _run_stress_parallel(args, {}, bdfs, 126)

        self.assertEqual([report["pci"] for report in reports], bdfs)
        self.assertTrue(all(report["target_sm"] == 126 for report in reports))

    def test_parallel_fault_classification_does_not_blame_every_gpu(self) -> None:
        xid = "kernel: NVRM: Xid (PCI:0000:02:00): 31, MMU Fault: ENGINE GRAPHICS"
        reports = [
            {
                "pci": "0000:02:00.0",
                "passed": False,
                "checks": {
                    "sm_execution": {
                        "passed": False,
                        "stderr": "CUDA_ERROR_ILLEGAL_ADDRESS",
                    },
                    "kernel": {"new_failures": [xid]},
                },
            },
            {
                "pci": "0000:03:00.0",
                "passed": False,
                "checks": {
                    "sm_execution": {"passed": True, "stderr": ""},
                    "kernel": {"new_failures": [xid]},
                },
            },
            {
                "pci": "0000:04:00.0",
                "passed": True,
                "checks": {"kernel": {"new_failures": [xid]}},
            },
        ]
        self.assertEqual(
            _classify_parallel_reports(reports),
            {
                "0000:02:00.0": "failed",
                "0000:03:00.0": "inconclusive",
                "0000:04:00.0": "passed",
            },
        )

    def test_parallel_xid_makes_other_gpu_workload_failure_inconclusive(self) -> None:
        xid = "kernel: NVRM: Xid (PCI:0000:02:00): 31, MMU Fault"
        reports = [
            {
                "pci": "0000:02:00.0",
                "passed": False,
                "checks": {"kernel": {"new_failures": [xid]}},
            },
            {
                "pci": "0000:06:00.0",
                "passed": False,
                "checks": {
                    "sm_execution": {"passed": True},
                    "representative_workload": {
                        "configured": True,
                        "passed": False,
                        "early_failure": "kernel/GPU failure appeared during PearlHash",
                        "new_kernel_failures": [xid],
                    },
                    "post_qualification_sm_execution": {
                        "passed": False,
                        "stderr": "CUDA_ERROR_ILLEGAL_ADDRESS",
                    },
                    "kernel": {"new_failures": [xid]},
                },
            },
        ]
        self.assertEqual(
            _classify_parallel_reports(reports),
            {
                "0000:02:00.0": "failed",
                "0000:06:00.0": "inconclusive",
            },
        )

    def test_v8_multi_gpu_history_upgrades_to_independent_candidates(self) -> None:
        bdfs = ["0000:02:00.0", "0000:03:00.0"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = build_parser().parse_args(["start"])
            args.results_root = root
            paths = []
            reports = [
                {
                    "pci": bdfs[0],
                    "target_sm": 124,
                    "passed": False,
                    "checks": {
                        "sm_execution": {
                            "passed": False,
                            "stderr": "CUDA_ERROR_ILLEGAL_ADDRESS",
                        },
                        "kernel": {
                            "new_failures": [
                                "NVRM: Xid (PCI:0000:02:00): 31, MMU Fault"
                            ]
                        },
                    },
                },
                {
                    "pci": bdfs[1],
                    "target_sm": 124,
                    "passed": False,
                    "checks": {
                        "sm_execution": {"passed": True, "stderr": ""},
                        "kernel": {
                            "new_failures": [
                                "NVRM: Xid (PCI:0000:02:00): 31, MMU Fault"
                            ]
                        },
                    },
                },
            ]
            for index, report in enumerate(reports):
                path = root / f"gpu-{index}.json"
                path.write_text(json.dumps(report))
                paths.append(path)
            campaign = {
                "schema": "nvparadise.tune.v8",
                "mode": "auto",
                "phase": "descending",
                "candidates": list(AUTO_TUNE_TARGETS),
                "index": 2,
                "native_sm_counts": {bdf: 74 for bdf in bdfs},
                "results": [
                    {
                        "target_sm": 124,
                        "passed": False,
                        "gpus": [
                            {
                                "pci": bdf,
                                "passed": False,
                                "result_path": str(paths[index]),
                            }
                            for index, bdf in enumerate(bdfs)
                        ],
                    }
                ],
            }
            upgraded = _upgrade_multi_gpu_campaign(
                args,
                {"native_sm_counts": {bdf: 74 for bdf in bdfs}},
                campaign,
                bdfs,
            )
        self.assertIsNotNone(upgraded)
        self.assertEqual(upgraded["schema"], "nvparadise.tune.v11")
        self.assertEqual(upgraded["device_tuning"][bdfs[0]]["candidate_sm"], 122)
        self.assertEqual(upgraded["device_tuning"][bdfs[1]]["candidate_sm"], 124)
        self.assertEqual(upgraded["device_tuning"][bdfs[1]]["status"], "pending")

    def test_v9_shared_xid_history_is_reclassified_per_gpu(self) -> None:
        bdfs = ["0000:02:00.0", "0000:04:00.0"]
        xid = "NVRM: Xid (PCI:0000:02:00): 31, MMU Fault"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = build_parser().parse_args(["start"])
            args.results_root = root
            paths = []
            for index, bdf in enumerate(bdfs):
                path = root / f"gpu-{index}.json"
                path.write_text(
                    json.dumps(
                        {
                            "pci": bdf,
                            "target_sm": 126,
                            "passed": False,
                            "checks": {
                                "sm_execution": {"passed": index == 1},
                                "representative_workload": {
                                    "configured": True,
                                    "passed": False,
                                    "early_failure": (
                                        "kernel/GPU failure appeared during PearlHash"
                                    ),
                                    "new_kernel_failures": [xid],
                                },
                                "kernel": {"new_failures": [xid]},
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                paths.append(path)
            campaign = {
                "schema": "nvparadise.tune.v9",
                "candidates": list(AUTO_TUNE_TARGETS),
                "results": [
                    {
                        "targets_by_pci": {bdf: 126 for bdf in bdfs},
                        "gpus": [
                            {
                                "pci": bdf,
                                "passed": False,
                                "result_path": str(paths[index]),
                            }
                            for index, bdf in enumerate(bdfs)
                        ],
                    }
                ],
                "device_tuning": {
                    bdf: {
                        "candidate_sm": 124,
                        "index": 1,
                        "known_failed_sms": [126],
                        "status": "pending",
                    }
                    for bdf in bdfs
                },
            }
            upgraded = _upgrade_multi_gpu_campaign(
                args,
                {"native_sm_counts": {bdf: 70 for bdf in bdfs}},
                campaign,
                bdfs,
            )

        self.assertIsNotNone(upgraded)
        self.assertEqual(upgraded["schema"], "nvparadise.tune.v11")
        self.assertEqual(upgraded["device_tuning"][bdfs[0]]["candidate_sm"], 124)
        self.assertEqual(upgraded["device_tuning"][bdfs[0]]["known_failed_sms"], [126])
        self.assertEqual(upgraded["device_tuning"][bdfs[1]]["candidate_sm"], 126)
        self.assertEqual(upgraded["device_tuning"][bdfs[1]]["known_failed_sms"], [])
        self.assertEqual(upgraded["device_tuning"][bdfs[1]]["status"], "pending")

    def test_per_gpu_failure_only_lowers_attributed_device(self) -> None:
        args = build_parser().parse_args(["start"])
        bdfs = ["0000:02:00.0", "0000:03:00.0", "0000:04:00.0"]
        campaign = {
            "schema": "nvparadise.tune.v10",
            "mode": "auto",
            "phase": "per-gpu-descending",
            "candidates": [124, 122, 120],
            "results": [],
            "device_tuning": {
                bdf: {
                    "candidate_sm": 124,
                    "index": 0,
                    "known_failed_sms": [],
                    "last_stable_sm": None,
                    "status": "pending",
                    "inconclusive_runs": 0,
                }
                for bdf in bdfs
            },
        }
        state = {
            "target_sm": 124,
            "pcis": bdfs,
            "devices": [{"pci": bdf, "target_sm": 124} for bdf in bdfs],
        }
        xid = "NVRM: Xid (PCI:0000:02:00): 31, MMU Fault"
        reports = [
            {
                "pci": bdfs[0],
                "target_sm": 124,
                "passed": False,
                "result_path": "/results/02.json",
                "checks": {
                    "sm_execution": {
                        "passed": False,
                        "stderr": "CUDA_ERROR_ILLEGAL_ADDRESS",
                    },
                    "kernel": {"new_failures": [xid]},
                },
            },
            {
                "pci": bdfs[1],
                "target_sm": 124,
                "passed": False,
                "result_path": "/results/03.json",
                "checks": {
                    "sm_execution": {"passed": True, "stderr": ""},
                    "kernel": {"new_failures": [xid]},
                },
            },
            {
                "pci": bdfs[2],
                "target_sm": 124,
                "passed": True,
                "result_path": "/results/04.json",
                "checks": {"kernel": {"new_failures": [xid]}},
            },
        ]
        armed = dict(state)
        with (
            patch("nvparadise.cli._arm_tuning_target", return_value=armed) as arm,
            patch("nvparadise.cli.write_json"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(
                _advance_per_gpu_reports(args, state, campaign, bdfs, reports),
                10,
            )
        self.assertEqual(
            arm.call_args.args[2],
            {
                "0000:02:00.0": 122,
                "0000:03:00.0": 124,
                "0000:04:00.0": 124,
            },
        )
        self.assertEqual(campaign["device_tuning"][bdfs[0]]["status"], "pending")
        self.assertEqual(campaign["device_tuning"][bdfs[1]]["status"], "pending")
        self.assertEqual(campaign["device_tuning"][bdfs[2]]["status"], "stable")

    def test_cleanup_only_miner_shutdown_failure_retries_same_candidate(self) -> None:
        bdfs = ["0000:06:00.0", "0000:07:00.0"]
        with tempfile.TemporaryDirectory() as directory:
            results_root = Path(directory)
            paths = []
            for index, bdf in enumerate(bdfs):
                path = results_root / f"gpu-{index}.json"
                report = {
                    "pci": bdf,
                    "target_sm": 126,
                    "passed": index == 0,
                    "checks": {},
                }
                if index:
                    report["checks"] = {
                        **{
                            name: {"passed": True}
                            for name in (
                                "sm_execution",
                                "scalar_fp32",
                                "tensor_core",
                                "int8_matrix",
                                "memory_hash_mix",
                                "vram_sweep",
                            )
                        },
                        **{
                            name: {
                                "passed": False,
                                "exit_status": 1,
                                "stderr": "",
                            }
                            for name in (
                                "post_qualification_sm_execution",
                                "post_qualification_scalar_fp32",
                                "post_qualification_tensor_core",
                                "post_qualification_int8_matrix",
                                "post_qualification_memory_hash_mix",
                            )
                        },
                        "kernel": {"passed": True, "new_failures": []},
                        "representative_workload": {
                            "configured": True,
                            "passed": False,
                            "timed_out": True,
                            "graceful_timeout_stop": False,
                            "return_code": -9,
                            "early_failure": None,
                            "progress_fresh_at_stop": True,
                            "new_kernel_failures": [],
                            "minimum_positive_samples": 3,
                            "positive_hashrate_samples": 58,
                        },
                    }
                    self.assertTrue(
                        _legacy_forced_cleanup_false_negative(
                            report, bdf=bdf, target=126
                        )
                    )
                path.write_text(json.dumps(report), encoding="utf-8")
                paths.append(path)

            campaign = {
                "candidates": list(AUTO_TUNE_TARGETS),
                "index": 1,
                "results": [
                    {
                        "target_sm": 126,
                        "passed": False,
                        "gpus": [
                            {
                                "pci": bdf,
                                "passed": index == 0,
                                "result_path": str(paths[index]),
                            }
                            for index, bdf in enumerate(bdfs)
                        ],
                    }
                ],
            }
            args = argparse.Namespace(results_root=results_root)
            self.assertEqual(
                _cleanup_false_negative_retry_target(args, campaign, bdfs),
                126,
            )

    def test_auto_tune_rearms_live_candidate_after_cleanup_false_negative(self) -> None:
        args = build_parser().parse_args(["start"])
        args.safety_confirmed = True
        pci = "0000:06:00.0"
        campaign = {
            "schema": "nvparadise.tune.v8",
            "mode": "auto",
            "phase": "descending",
            "candidates": list(AUTO_TUNE_TARGETS),
            "index": 1,
            "last_stable_sm": None,
            "candidate_policy": "audited-package-recipes",
            "qualification": "cuda-vram-pearlhash-when-installed",
            "profile": "balanced",
            "duration_seconds": 600,
            "pcis": [pci],
            "results": [{"target_sm": 126, "passed": False}],
            "complete": False,
            "failed_sm": 126,
            "known_failed_sms": [126],
        }
        state = {
            "target_sm": 124,
            "pcis": [pci],
            "devices": [{"pci": pci, "target_sm": 124}],
            "auto_tune": campaign,
        }
        report = {
            "pci": pci,
            "target_sm": 126,
            "passed": True,
            "result_path": "/results/sm126.json",
        }
        with (
            patch("nvparadise.cli.require_root"),
            patch("nvparadise.cli.validate_managed_paths"),
            patch("nvparadise.cli._state_or_error", return_value=state),
            patch("nvparadise.cli._state_document", return_value=state),
            patch("nvparadise.cli._configured_pcis", return_value=[pci]),
            patch(
                "nvparadise.cli._cleanup_false_negative_retry_target", return_value=126
            ),
            patch(
                "nvparadise.cli._runtime_install_root", return_value=args.install_root
            ),
            patch(
                "nvparadise.cli.current_sm_report",
                return_value={"cuda": {"reported_sms": 126}},
            ),
            patch(
                "nvparadise.cli._run_stress_from_args", return_value=report
            ) as stress,
            patch("nvparadise.cli.arm_target", return_value=dict(state)) as arm,
            patch("nvparadise.cli.animate_topology"),
            patch("nvparadise.cli.write_json"),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(command_tune(args), 0)

        self.assertEqual(arm.call_args.kwargs["target"], 126)
        self.assertEqual(stress.call_args.args[3], 126)
        self.assertTrue(campaign["complete"])
        self.assertEqual(campaign["selected_sm"], 126)

    def test_rollback_preflights_all_backups_before_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "etc/modprobe.d/zz-nvparadise.conf"
            service = root / "etc/systemd/system/nvparadise.service"
            sysctl = root / "etc/sysctl.d/99-nvparadise.conf"
            state_path = root / "var/lib/nvparadise/state.json"
            backup_root = state_path.parent / "backups/one"
            backup_root.mkdir(parents=True)
            config.parent.mkdir(parents=True)
            config.write_text("# Managed by NVParadise\n")
            missing = backup_root / config.name
            state = {
                "backup_root": str(backup_root),
                "backups": {
                    str(config): {
                        "existed": True,
                        "backup": str(missing),
                        "sha256": "0" * 64,
                    },
                    str(service): {"existed": False, "backup": None, "sha256": None},
                    str(sysctl): {"existed": False, "backup": None, "sha256": None},
                },
            }
            args = argparse.Namespace(
                install_root=root / "opt/nvparadise",
                config_path=config,
                service_path=service,
                state_path=state_path,
            )
            with (
                patch("nvparadise.cli.DEFAULT_SYSCTL_PATH", sysctl),
                patch("nvparadise.cli.require_root"),
                patch("nvparadise.cli.run") as run,
            ):
                with self.assertRaisesRegex(HostError, "backup is missing"):
                    _restore_managed_configuration(args, state)
            run.assert_not_called()
            self.assertTrue(config.is_file())

    def test_user_rollback_archives_campaign_and_clears_active_targets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "etc/modprobe.d/zz-nvparadise.conf"
            service = root / "etc/systemd/system/nvparadise.service"
            sysctl = root / "etc/sysctl.d/99-nvparadise.conf"
            state_path = root / "var/lib/nvparadise/state.json"
            backup_root = state_path.parent / "backups/one"
            backup_root.mkdir(parents=True)
            config.parent.mkdir(parents=True)
            config.write_text("# Managed by NVParadise\n")
            state = {
                "mode": "auto",
                "target_sm": 124,
                "targets_by_pci": {"0000:02:00.0": 124},
                "devices": [{"pci": "0000:02:00.0", "target_sm": 124}],
                "auto_tune": {
                    "schema": "nvparadise.tune.v10",
                    "device_tuning": {"0000:02:00.0": {"known_failed_sms": [126]}},
                },
                "armed_boot_id": "old-boot",
                "backup_root": str(backup_root),
                "backups": {
                    str(config): {"existed": False, "backup": None, "sha256": None},
                    str(service): {"existed": False, "backup": None, "sha256": None},
                    str(sysctl): {"existed": False, "backup": None, "sha256": None},
                },
            }
            args = argparse.Namespace(
                install_root=root / "opt/nvparadise",
                config_path=config,
                service_path=service,
                state_path=state_path,
            )
            with (
                patch("nvparadise.cli.DEFAULT_SYSCTL_PATH", sysctl),
                patch("nvparadise.cli.require_root"),
                patch("nvparadise.cli.validate_managed_paths"),
                patch("nvparadise.cli.run"),
                patch("nvparadise.cli.write_json") as write,
            ):
                _restore_managed_configuration(args, state, clear_campaign=True)

            saved = write.call_args.args[1]
            self.assertEqual(saved["mode"], "rolled-back")
            self.assertIsNone(saved["target_sm"])
            self.assertNotIn("targets_by_pci", saved)
            self.assertNotIn("auto_tune", saved)
            self.assertNotIn("armed_boot_id", saved)
            self.assertIsNone(saved["devices"][0]["target_sm"])
            archive = saved["auto_tune_rollback_history"][-1]
            self.assertEqual(
                archive["active_state"]["auto_tune"]["device_tuning"]["0000:02:00.0"][
                    "known_failed_sms"
                ],
                [126],
            )


class NoOpExitCodeTests(unittest.TestCase):
    """A request that changes nothing must not ask for a power cycle (exit 10)."""

    def run_quietly(self, function, args):
        with (
            patch("nvparadise.cli._confirm_interactive", return_value=True),
            patch(
                "nvparadise.cli.operation_lock", return_value=contextlib.nullcontext()
            ),
            patch("nvparadise.cli._progress", return_value=contextlib.nullcontext()),
            patch("nvparadise.cli._print"),
        ):
            return function(args)

    def test_tensor_enable_on_already_enabled_card_exits_zero(self) -> None:
        from nvparadise.cli import command_tensor

        args = build_parser().parse_args(
            ["tensor", "enable", "--gpu", "rtx3070", "--pci", "0000:01:00.0"]
        )
        with (
            patch("nvparadise.cli.tensor.select_device", return_value={"name": "GPU"}),
            patch(
                "nvparadise.cli.tensor.enable",
                return_value={"changed": False, "next": "Check Tensor status."},
            ),
        ):
            self.assertEqual(self.run_quietly(command_tensor, args), 0)
        with (
            patch("nvparadise.cli.tensor.select_device", return_value={"name": "GPU"}),
            patch(
                "nvparadise.cli.tensor.enable",
                return_value={"changed": True, "next": "Power off and on."},
            ),
        ):
            self.assertEqual(self.run_quietly(command_tensor, args), 10)

    def test_cmp100_disable_without_configuration_exits_zero(self) -> None:
        from nvparadise.cli import command_cmp100

        args = build_parser().parse_args(["cmp100", "disable", "--yes"])
        with patch("nvparadise.cli.cmp100.disable", return_value={"changed": False}):
            self.assertEqual(self.run_quietly(command_cmp100, args), 0)
        with patch(
            "nvparadise.cli.cmp100.disable", return_value={"next": "Power off and on."}
        ):
            self.assertEqual(self.run_quietly(command_cmp100, args), 10)


if __name__ == "__main__":
    unittest.main()
