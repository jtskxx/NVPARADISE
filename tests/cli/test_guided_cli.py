"""Command/menu integration with no GPU execution or system writes."""

import contextlib
import io
import unittest
from unittest.mock import Mock, patch

from nvparadise import cli
from nvparadise.host import HostError

PCI = "0000:02:00.0"


def progress(stage="baseline", **values):
    return {
        "status": "guided-workflow",
        "pci": PCI,
        "gpu": "GeForce RTX 3080",
        "profile": "rtx3080",
        "kind": "tensor",
        "stage": stage,
        "stage_label": stage,
        "next_action": stage,
        "next": f"sudo nvparadise workflow resume --pci {PCI}",
        "blockers": [],
        "reboot_required": False,
        "confirmation_token": "saved-token",
        **values,
    }


class GuidedCommandTests(unittest.TestCase):
    def setUp(self):
        self.output = io.StringIO()
        for manager in (
            contextlib.redirect_stdout(self.output),
            contextlib.redirect_stderr(self.output),
        ):
            manager.__enter__()
            self.addCleanup(manager.__exit__, None, None, None)

    def test_readonly_commands_do_not_require_root_lock_or_confirmation(self):
        for detailed in (False, True):
            options = ["--details"] if detailed else []
            with (
                self.subTest(detailed=detailed),
                patch.object(cli, "require_root", side_effect=AssertionError("root")),
                patch.object(cli, "operation_lock", side_effect=AssertionError("lock")),
                patch.object(
                    cli,
                    "_confirm_interactive",
                    side_effect=AssertionError("confirmation"),
                ),
                patch.object(cli, "_print") as output,
                patch.object(
                    cli.overview, "inspect", return_value={"errors": []}
                ) as inspect,
                patch.object(cli.workflow, "status", return_value=progress()) as status,
            ):
                self.assertEqual(cli.main(["overview", "--pci", PCI, *options]), 0)
                self.assertEqual(
                    cli.main(["workflow", "status", "--pci", PCI, *options]), 0
                )
                inspect.assert_called_once_with(PCI)
                status.assert_called_once_with(PCI)
                self.assertEqual(
                    [call.args[0]["detailed"] for call in output.call_args_list],
                    [detailed, detailed],
                )

    def test_start_is_locked_and_only_creates_workflow(self):
        order = []

        @contextlib.contextmanager
        def lock():
            order.append("lock")
            yield
            order.append("unlock")

        def start(pci, **options):
            order.append("start")
            self.assertEqual(pci, PCI)
            self.assertEqual(options, {"new": True})
            return progress()

        with (
            patch.object(cli, "require_root"),
            patch.object(cli, "operation_lock", lock),
            patch.object(cli.workflow, "start", side_effect=start),
            patch.object(cli.workflow, "resume") as resume,
            patch.object(cli, "_print"),
        ):
            self.assertEqual(cli.main(["workflow", "start", "--pci", PCI, "--new"]), 0)
            resume.assert_not_called()
        self.assertEqual(order, ["lock", "start", "unlock"])

    def test_declined_stage_does_not_lock_or_dispatch(self):
        for stage in ("baseline", "apply", "after"):
            with (
                self.subTest(stage=stage),
                patch.object(cli.workflow, "status", return_value=progress(stage)),
                patch.object(cli, "_confirm_interactive", return_value=False),
                patch.object(cli, "_print"),
                patch.object(cli, "operation_lock", side_effect=AssertionError("lock")),
                patch.object(cli.workflow, "resume") as resume,
            ):
                self.assertEqual(cli.main(["workflow", "resume", "--pci", PCI]), 0)
                resume.assert_not_called()

    def test_resume_passes_confirmation_token_and_preserves_cold_boot_exit(self):
        result = progress("cold_boot", next_action="verify_boot", reboot_required=True)
        with (
            patch.object(cli.workflow, "status", return_value=progress("apply")),
            patch.object(cli.workflow, "resume", return_value=result) as resume,
            patch.object(cli, "require_root"),
            patch.object(cli, "operation_lock", return_value=contextlib.nullcontext()),
            patch.object(cli, "_print"),
            patch.object(cli, "_confirm_interactive", return_value=True),
        ):
            self.assertEqual(cli.main(["workflow", "resume", "--pci", PCI]), 10)
        resume.assert_called_once_with(PCI, expected_token="saved-token")

    def test_blocked_or_complete_progress_never_dispatches_a_stage(self):
        for result, code in (
            (progress(blockers=["GPU identity changed"]), 2),
            (progress("complete"), 0),
        ):
            with (
                self.subTest(code=code),
                patch.object(cli.workflow, "status", return_value=result),
                patch.object(cli.workflow, "resume") as resume,
                patch.object(cli, "_print"),
                patch.object(
                    cli,
                    "_confirm_interactive",
                    side_effect=AssertionError("confirmation"),
                ),
            ):
                self.assertEqual(cli.main(["workflow", "resume", "--pci", PCI]), code)
                resume.assert_not_called()

    def test_explicit_yes_skips_prompt_but_still_uses_saved_token(self):
        with (
            patch.object(cli.workflow, "status", return_value=progress()),
            patch.object(
                cli.workflow, "resume", return_value=progress("apply")
            ) as resume,
            patch.object(cli, "require_root"),
            patch.object(cli, "operation_lock", return_value=contextlib.nullcontext()),
            patch.object(cli, "_print"),
            patch.object(
                cli, "_confirm_interactive", side_effect=AssertionError("prompt")
            ),
        ):
            self.assertEqual(cli.main(["workflow", "resume", "--pci", PCI, "--yes"]), 0)
            resume.assert_called_once_with(PCI, expected_token="saved-token")

    def test_unknown_stage_or_missing_token_cannot_dispatch_unconfirmed_work(self):
        for result in (
            progress(next_action="future_action"),
            progress(confirmation_token=None),
        ):
            with (
                self.subTest(result=result),
                patch.object(cli.workflow, "status", return_value=result),
                patch.object(cli.workflow, "resume") as resume,
            ):
                self.assertEqual(
                    cli.main(["workflow", "resume", "--pci", PCI, "--yes"]), 1
                )
                resume.assert_not_called()


class GuidedMenuTests(unittest.TestCase):
    def navigate(self, answers, execute=None):
        with (
            patch("builtins.input", side_effect=answers),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return cli.interactive_argv(execute)

    def test_overview_returns_to_menu(self):
        execute = Mock(return_value=0)
        self.assertIsNone(self.navigate(["6", "", "0"], execute))
        execute.assert_called_once_with(["overview"])

    def test_saved_status_is_reachable_when_inventory_is_unavailable(self):
        with patch.object(
            cli.overview, "inspect", side_effect=AssertionError("must not scan")
        ):
            self.assertEqual(self.navigate(["7", "1", "3"]), ["workflow", "status"])

    def test_resume_uses_saved_pci_even_when_card_is_absent(self):
        with (
            patch.object(
                cli.workflow,
                "status",
                return_value={"workflows": [progress("cold_boot")], "errors": []},
            ),
            patch.object(
                cli.overview, "inspect", side_effect=AssertionError("must not scan")
            ),
        ):
            self.assertEqual(
                self.navigate(["7", "1", "2"]), ["workflow", "resume", "--pci", PCI]
            )

    def test_new_experiment_preserves_completed_session(self):
        with (
            patch.object(
                cli.workflow,
                "status",
                return_value={"workflows": [progress("complete")], "errors": []},
            ),
            patch.object(
                cli.overview,
                "inspect",
                return_value={
                    "devices": [
                        {
                            "pci": PCI,
                            "present": True,
                            "name": "GeForce RTX 3080",
                            "workflow_supported": True,
                        }
                    ]
                },
            ),
        ):
            self.assertEqual(
                self.navigate(["7", "1", "1"]),
                ["workflow", "start", "--pci", PCI, "--new"],
            )

    def test_start_over_explicitly_archives_unfinished_progress(self):
        with (
            patch.object(
                cli.workflow,
                "status",
                return_value={"workflows": [progress("apply")], "errors": []},
            ),
            patch.object(
                cli.overview, "inspect", side_effect=AssertionError("must not scan")
            ),
        ):
            self.assertEqual(
                self.navigate(["7", "1", "4"]),
                ["workflow", "start", "--pci", PCI, "--new"],
            )

    def test_cancel_never_dispatches_a_workflow(self):
        for answers in (
            ["7", "1", "0", "0", "0"],
            ["7", "1", KeyboardInterrupt],
            ["7", "1", EOFError],
        ):
            execute = Mock()
            with self.subTest(answers=answers):
                self.assertIsNone(self.navigate(answers, execute))
                execute.assert_not_called()

    def test_unreadable_storage_and_inventory_keep_back_navigation(self):
        for failing in ("storage", "inventory"):
            with (
                self.subTest(failing=failing),
                patch.object(
                    cli.workflow,
                    "status",
                    side_effect=HostError("private /home/alice/state")
                    if failing == "storage"
                    else None,
                    return_value={"workflows": []},
                ),
                patch.object(
                    cli.overview,
                    "inspect",
                    side_effect=OSError("inventory unavailable"),
                ),
                patch.object(cli.workflow, "start") as start,
            ):
                self.assertIsNone(self.navigate(["7", "1", "1", "0", "0", "0"]))
                start.assert_not_called()


if __name__ == "__main__":
    unittest.main()
