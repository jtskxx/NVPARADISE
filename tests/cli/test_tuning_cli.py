"""Optional tuning tools must preserve card selection and process outcomes."""

import contextlib
import io
import unittest
from unittest.mock import patch

from nvparadise import cli

PCI = "0000:06:00.0"


class TuningCommandTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        for name in ("operation_lock", "_progress"):
            self.stack.enter_context(
                patch.object(cli, name, return_value=contextlib.nullcontext())
            )
        self.stack.enter_context(
            patch.object(
                cli.operations, "session", return_value=contextlib.nullcontext()
            )
        )
        self.stack.enter_context(patch.object(cli, "_print"))

    def test_v100_dry_run_keeps_target_and_skips_mutation_confirmation(self):
        with (
            patch.object(
                cli.fbr_tuning, "execute", return_value={"passed": True}
            ) as execute,
            patch.object(
                cli, "_confirm_interactive", side_effect=AssertionError("confirmation")
            ),
        ):
            self.assertEqual(
                cli.main(["tuning", "v100", "apply", "--pci", PCI, "--dry-run"]), 0
            )
        execute.assert_called_once_with("apply", PCI, sprint=False, dry_run=True)

    def test_declined_change_never_executes_tool(self):
        with (
            patch.object(cli.fbr_tuning, "execute") as execute,
            patch.object(cli, "_confirm_interactive", return_value=False),
        ):
            self.assertEqual(cli.main(["tuning", "v100", "restore", "--pci", PCI]), 0)
        execute.assert_not_called()

    def test_v100_preserves_refusal_rollback_and_unknown_exit_codes(self):
        for code in (2, 3, 4):
            with (
                self.subTest(code=code),
                patch.object(
                    cli.fbr_tuning,
                    "execute",
                    return_value={"passed": False, "returncode": code},
                ),
            ):
                self.assertEqual(
                    cli.main(["tuning", "v100", "apply", "--pci", PCI, "--yes"]), code
                )

    def test_clean_exit_after_cancellation_does_not_report_success(self):
        with patch.object(
            cli.fbr_tuning,
            "execute",
            return_value={"passed": False, "returncode": 0, "interrupted": True},
        ):
            self.assertEqual(
                cli.main(["tuning", "v100", "apply", "--pci", PCI, "--yes"]), 130
            )

    def test_prepare_needs_no_card_and_uses_pinned_installer(self):
        with patch.object(
            cli.fbr_tuning, "prepare", return_value={"passed": True}
        ) as prepare:
            self.assertEqual(cli.main(["tuning", "v100", "prepare"]), 0)
        prepare.assert_called_once_with()

    def test_cmp170_gate_preserves_user_values(self):
        from nvparadise import tune170

        with patch.object(tune170, "execute", return_value={"passed": True}) as execute:
            self.assertEqual(
                cli.main(
                    [
                        "tuning",
                        "cmp170",
                        "hbm-gate",
                        "--pci",
                        PCI,
                        "--ndiv",
                        "70",
                        "--sweeps",
                        "8",
                        "--yes",
                    ]
                ),
                0,
            )
        execute.assert_called_once_with(
            "hbm-gate", gpu=PCI, ndiv=70, timings=None, sweeps=8, timeout=1800
        )
