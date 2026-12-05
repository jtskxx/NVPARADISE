from __future__ import annotations

import contextlib
import io
import unittest
from unittest.mock import patch

from nvparadise.branding import render_result
from nvparadise.cli import build_parser, command_force, command_start, main
from nvparadise.host import HostError
from nvparadise.recovery import native_baseline_hold

PCI = "0000:02:00.0"


def staged_state() -> dict:
    """A native-topology baseline staged for one GPU in boot-A."""
    return {
        "install_root": "/opt/nvparadise",
        "pcis": [PCI],
        "devices": [{"pci": PCI, "target_sm": None, "cold_boot_required": True}],
        "native_sm_counts": {PCI: 70},
        "mode": "diagnostic-native-baseline",
        "cold_boot_required": True,
        "armed_boot_id": "boot-A",
        "native_baseline": {
            "schema": "nvparadise.native-baseline.v1",
            "phase": "armed",
            "pci": PCI,
            "expected_native_sm": 70,
            "armed_boot_id": "boot-A",
            "qualified": False,
            "driver_sm_recovery_disabled": True,
        },
    }


class NativeBaselineTests(unittest.TestCase):
    def test_new_boot_is_not_mistaken_for_verified_native_topology(self):
        state = staged_state()
        old = native_baseline_hold(state, "boot-A")
        new = native_baseline_hold(state, "boot-B")
        self.assertEqual(old["status"], "native-baseline-armed")
        self.assertEqual(new["status"], "native-baseline-verification-required")
        self.assertIn("does not prove a cold power cycle", new["next"])
        self.assertNotIn("sudo nvparadise start", render_result(new, color=False))
        self.assertIn("70 SM", render_result(new, color=False))

    def test_malformed_recovery_state_fails_closed(self):
        self.assertIsNone(native_baseline_hold({}, "boot-A"))
        with self.assertRaisesRegex(HostError, "automatic changes are blocked"):
            native_baseline_hold({"native_baseline": None}, "boot-A")

    def test_legacy_helper_only_recovery_is_not_reported_as_native(self):
        state = staged_state()
        state["native_baseline"].pop("driver_sm_recovery_disabled")
        result = native_baseline_hold(state, "boot-B")
        self.assertEqual(result["status"], "native-baseline-incomplete")
        self.assertIn("not a native baseline", result["next"])
        self.assertNotIn("Fully power off", render_result(result, color=False))

    def test_start_and_force_hold_before_confirmation_or_hardware_actions(self):
        for action in ["start", "force"]:
            with (
                self.subTest(action=action),
                patch("nvparadise.cli._state_document", return_value=staged_state()),
                patch("nvparadise.cli.boot_id", return_value="boot-A"),
                patch("builtins.input") as prompt,
                patch("nvparadise.cli.command_start") as start,
                patch("nvparadise.cli.command_force") as force,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(main([action]), 2)
                prompt.assert_not_called()
                start.assert_not_called()
                force.assert_not_called()

    def test_direct_start_and_force_do_not_modify_configuration(self):
        for action, function in [("start", command_start), ("force", command_force)]:
            with (
                self.subTest(action=action),
                patch("nvparadise.cli._state_document", return_value=staged_state()),
                patch("nvparadise.cli._risk_gate") as risk,
                patch("nvparadise.cli.arm_target") as arm,
                patch("nvparadise.cli._cmpunlocker_ready") as driver,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                args = build_parser().parse_args([action])
                self.assertEqual(function(args), 2)
                risk.assert_not_called()
                arm.assert_not_called()
                driver.assert_not_called()


if __name__ == "__main__":
    unittest.main()
