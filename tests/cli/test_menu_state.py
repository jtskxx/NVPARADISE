"""Menu eligibility is advisory; saved evidence remains usable without hardware."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from nvparadise import benchmark
from nvparadise.branding import render_action_menu
from nvparadise.cli import build_parser, interactive_argv, main
from nvparadise.console import menu_state
from nvparadise.host import HostError
from tests.fixtures.benchmark import fixture


class MenuStateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.device = {
            "pci": "0000:02:00.0",
            "device": "2206",
            "profile": "rtx3080",
            "driver": "nvidia",
        }
        self.root_patch = patch.object(benchmark, "ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)

    def save(self, mode="unlock", reports=None, pci=None):
        reports = fixture(2) if reports is None else reports
        directory = benchmark.comparison_directory(
            pci or self.device["pci"], self.root, mode
        )
        directory.mkdir(parents=True, exist_ok=True)
        for phase, report in zip(("before", "after"), reports):
            report = {**report, "comparison_mode": mode}
            (directory / f"{phase}.json").write_text(json.dumps(report))
        return directory

    def navigate(self, answers, execute=None):
        output = io.StringIO()
        with (
            patch("builtins.input", side_effect=answers),
            contextlib.redirect_stderr(output),
        ):
            argv = interactive_argv(execute)
        return argv, output.getvalue()

    def tensor_choices(self, setting, observed, pending=False, devices=None):
        report = {
            "pending_recovery": pending,
            "gpus": [
                {"pci": self.device["pci"], "setting": setting, "observed": observed}
            ],
        }
        with patch.object(menu_state.tensor, "status", return_value=report):
            return menu_state.tensor_actions(
                "rtx3080",
                ("before", "after", "run"),
                [self.device] if devices is None else devices,
            )

    def test_saved_index_filters_mode_and_model_without_hardware_access(self):
        self.save()
        self.save("configuration")
        with patch.object(
            benchmark, "nvidia_devices", side_effect=AssertionError("must not probe")
        ):
            self.assertEqual(len(benchmark.saved_pairs()), 2)
            self.assertEqual(
                benchmark.saved_pairs(mode="unlock", device_ids=("2206",))[0]["pci"],
                self.device["pci"],
            )
            self.assertEqual(benchmark.saved_pairs(device_ids=("2684",)), [])
            self.assertEqual(
                benchmark.saved_pairs(mode="configuration")[0]["mode"], "configuration"
            )

    def test_saved_index_rejects_corrupt_wrong_identity_and_symlink_records(self):
        directory = self.save()
        (directory / "after.json").write_text("invalid JSON")
        self.assertEqual(benchmark.saved_pairs(), [])
        self.save(pci="0000:03:00.0")
        self.assertEqual(benchmark.saved_pairs(), [])
        self.save()
        original = directory / "original.json"
        (directory / "after.json").rename(original)
        (directory / "after.json").symlink_to(original)
        self.assertEqual(benchmark.saved_pairs(), [])

    def test_incomparable_but_valid_records_remain_available_for_explanation(self):
        before, after = fixture(2)
        after["source_sha256"] = "0" * 64
        self.save(reports=(before, after))
        self.assertEqual(len(benchmark.saved_pairs()), 1)
        comparison = benchmark.saved_comparison(self.device["pci"], self.root)[
            "comparison"
        ]
        self.assertFalse(comparison["comparable"])
        self.assertTrue(comparison["reasons"])

    def test_baseline_requires_valid_identity_and_current_worker(self):
        issue = lambda: benchmark.baseline_issue(self.device["pci"], "2206")
        self.assertIn("before benchmark first", issue())
        directory = self.save()
        self.assertIsNone(issue())
        self.assertIn(
            "different GPU", benchmark.baseline_issue(self.device["pci"], "2684")
        )
        before, after = fixture(2)
        before["source_sha256"] = "0" * 64
        self.save(reports=(before, after))
        self.assertIn("benchmark changed", issue())
        (directory / "before.json").write_text("{}")
        self.assertIsNotNone(issue())

    def test_consumer_and_global_comparisons_survive_inventory_failure(self):
        self.save()
        for inventory in ([], OSError("PCI scan unavailable")):
            kwargs = (
                {"side_effect": inventory}
                if isinstance(inventory, Exception)
                else {"return_value": inventory}
            )
            for answers in (["2", "2", "1", "2", "3"], ["7", "2", "4"]):
                with (
                    self.subTest(inventory=inventory, answers=answers),
                    patch("nvparadise.console.menu.tensor_devices", **kwargs),
                    patch.object(benchmark, "nvidia_devices", **kwargs),
                ):
                    argv, _ = self.navigate(answers)
                selected = build_parser().parse_args(argv)
                self.assertEqual(
                    (selected.benchmark_action, selected.pci, selected.mode),
                    ("compare", self.device["pci"], "unlock"),
                )

    def test_status_and_comparison_return_to_the_same_submenu(self):
        self.save()
        execute = Mock(return_value=0)
        with patch("nvparadise.console.menu.tensor_devices", return_value=[]):
            result, _ = self.navigate(
                [
                    "2",
                    "2",
                    "1",
                    "1",
                    "2",
                    "",
                    "2",
                    "",
                    "0",
                    "2",
                    "3",
                    "",
                    "3",
                    "",
                    "0",
                    "0",
                    "0",
                    "0",
                    "0",
                ],
                execute,
            )
        self.assertIsNone(result)
        commands = [call.args[0][:2] for call in execute.call_args_list]
        self.assertEqual(
            commands,
            [
                ["tensor", "status"],
                ["tensor", "status"],
                ["benchmark", "compare"],
                ["benchmark", "compare"],
            ],
        )

    def test_driver_status_returns_to_its_parent(self):
        execute = Mock(return_value=2)
        result, _ = self.navigate(
            ["4", "1", "3", "5", "2", "", "2", "", "0", "0", "0", "0", "0"], execute
        )
        self.assertIsNone(result)
        self.assertEqual(
            [c.args[0] for c in execute.call_args_list],
            [["driver", "status"], ["driver", "status"]],
        )

    def test_mutating_action_keeps_cold_boot_exit_code_and_leaves_menu(self):
        with (
            patch("nvparadise.console.menu.tensor_devices", return_value=[self.device]),
            patch("nvparadise.cli.command_tensor", return_value=10) as command,
            patch("builtins.input", side_effect=["2", "2", "1", "1", "1"]),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(main([]), 10)
        command.assert_called_once()
        self.assertEqual(command.call_args.args[0].pci, self.device["pci"])

    def test_interrupting_embedded_status_cancels_once(self):
        with (
            patch("nvparadise.cli.command_tensor", side_effect=KeyboardInterrupt),
            patch("builtins.input", side_effect=["2", "2", "1", "1", "2"]),
            contextlib.redirect_stderr(io.StringIO()) as output,
        ):
            self.assertEqual(main([]), 0)
        self.assertEqual(output.getvalue().count("Cancelled."), 1)

    def test_before_after_choices_require_the_correct_boot_and_baseline(self):
        choices, reasons = self.tensor_choices(
            "Disabled", "No successful unlock receipt this boot"
        )
        self.assertIn(self.device["pci"], choices["before"])
        self.assertIn("power-cycle", reasons["after"])
        choices, reasons = self.tensor_choices(
            "Enabled for boot", "Boot unlock confirmed"
        )
        self.assertFalse(choices["before"])
        self.assertIn("before benchmark first", reasons["after"])
        self.save()
        choices, reasons = self.tensor_choices(
            "Enabled for boot", "Boot unlock confirmed"
        )
        self.assertIn(self.device["pci"], choices["after"])
        self.assertNotIn("after", reasons)
        choices, reasons = self.tensor_choices(
            "Enabled for boot", "Boot unlock confirmed", pending=True
        )
        self.assertFalse(any(choices.values()))
        self.assertIn("pending Tensor recovery", reasons["after"])

    def test_after_filters_multiple_physical_cards_independently(self):
        self.save()
        second = {**self.device, "pci": "0000:03:00.0"}
        report = {
            "pending_recovery": False,
            "gpus": [
                {
                    "pci": d["pci"],
                    "setting": "Enabled for boot",
                    "observed": "Boot unlock confirmed",
                }
                for d in (self.device, second)
            ],
        }
        with patch.object(menu_state.tensor, "status", return_value=report):
            choices, reasons = menu_state.tensor_actions(
                "rtx3080", ("after",), [self.device, second]
            )
        self.assertEqual(list(choices["after"]), [self.device["pci"]])
        self.assertNotIn("after", reasons)

    def test_disable_remains_available_for_an_absent_configured_card(self):
        with patch.object(
            menu_state.tensor,
            "load_state",
            return_value={"cards": {self.device["pci"]: self.device}},
        ):
            choices, reasons = menu_state.tensor_actions(
                "rtx3080", ("enable", "disable", "status"), []
            )
        self.assertIn(self.device["pci"], choices["disable"])
        self.assertNotIn("disable", reasons)
        self.assertIn("enable", reasons)

    def test_configuration_menu_omits_unsupported_and_unbound_cards(self):
        devices = [
            self.device,
            {**self.device, "pci": "0000:03:00.0", "driver": ""},
            {**self.device, "pci": "0000:04:00.0", "device": "1f0b"},
        ]
        choices, reasons = menu_state.configuration_actions(devices)
        self.assertEqual(choices["run"], [self.device, devices[2]])
        self.assertEqual(choices["after"], [])
        self.assertIn("after", reasons)
        self.save("configuration")
        choices, reasons = menu_state.configuration_actions(devices)
        self.assertEqual(choices["after"], [self.device])

    def test_p2p_requires_a_pair_and_a_running_healthy_driver_for_verification(self):
        with patch.object(menu_state.p2p, "eligible", return_value=["0000:01:00.0"]):
            reasons = menu_state.maintenance("p2p")
        self.assertEqual(set(reasons), {"enable", "verify"})
        with (
            patch.object(
                menu_state.p2p,
                "eligible",
                return_value=["0000:01:00.0", "0000:02:00.0"],
            ),
            patch.object(menu_state.p2p, "live_enabled", return_value=False),
        ):
            self.assertEqual(set(menu_state.maintenance("p2p")), {"verify"})
        report = {
            "pending_recovery": False,
            "changed_files": [],
            "reboot_required": False,
        }
        with (
            patch.object(
                menu_state.p2p,
                "eligible",
                return_value=["0000:01:00.0", "0000:02:00.0"],
            ),
            patch.object(menu_state.p2p, "live_enabled", return_value=True),
            patch.object(menu_state.cmp_driver, "status", return_value=report),
        ):
            self.assertEqual(menu_state.maintenance("p2p"), {})
            report["reboot_required"] = True
            self.assertEqual(set(menu_state.maintenance("p2p")), {"verify"})

    def test_hardware_readiness_failure_keeps_recovery_actions_accessible(self):
        with patch.object(
            menu_state, "select_profile", side_effect=HostError("no matching card")
        ):
            self.assertEqual(
                menu_state.maintenance("driver", "cmp170hx"),
                {"install": "No matching card"},
            )
        with patch.object(menu_state.ecc, "eligible", return_value=[]):
            self.assertEqual(set(menu_state.maintenance("ecc")), {"enable"})

    def test_disabled_reasons_wrap_inside_the_menu_border(self):
        rendered = render_action_menu(
            (("1", "Enable"), ("2", "Status")),
            color=False,
            disabled={
                "1": "Requires a compatible GPU with a valid baseline and confirmed cold boot."
            },
        )
        rows = rendered.splitlines()
        self.assertIn("Unavailable:", rendered)
        self.assertEqual(
            len({len(row) for row in rows if row.startswith(("│", "╭", "╰", "├"))}), 1
        )
