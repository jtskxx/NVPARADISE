"""Common controls and advanced aliases preserve targeting and confirmations."""

import contextlib
import io
import unittest
from unittest.mock import patch

from nvparadise import cli
from nvparadise.host import HostError

PCI = "0000:01:00.0"
PEER = "0000:02:00.0"


def preview(action="enable", backend="tensor"):
    return {
        "action": action,
        "pci": PCI,
        "backend": backend,
        "profile": "rtx3070" if backend == "tensor" else "cmp170hx",
        "name": "Reviewed GPU",
        "affected_pcis": [PCI, PEER],
        "fingerprint": "preview-identity-and-configuration",
    }


class CommonCommandTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.output = io.StringIO()
        self.stack.enter_context(contextlib.redirect_stdout(self.output))
        self.stack.enter_context(contextlib.redirect_stderr(self.output))
        self.stack.enter_context(
            patch.object(
                cli.operations, "session", return_value=contextlib.nullcontext()
            )
        )
        self.stack.enter_context(
            patch.object(cli, "_progress", return_value=contextlib.nullcontext())
        )

    def test_common_controls_require_explicit_pci_and_do_not_accept_yes(self):
        with patch.object(
            cli.common_control, "plan", side_effect=AssertionError("plan")
        ):
            for command in ("enable", "disable"):
                for args in ([command], [command, "--pci", PCI, "--yes"]):
                    with (
                        self.subTest(args=args),
                        self.assertRaises(SystemExit) as raised,
                    ):
                        cli.main(args)
                    self.assertEqual(raised.exception.code, 2)

    def test_declining_common_control_never_locks_or_applies(self):
        for action in ("enable", "disable"):
            plan = preview(action, "cmp")
            scope = f"{action} affects the shared NVIDIA driver at {PCI} and {PEER}"
            with (
                self.subTest(action=action),
                patch.object(cli.common_control, "plan", return_value=plan) as planner,
                patch.object(
                    cli.common_control, "describe", return_value=scope
                ) as describe,
                patch.object(
                    cli, "_confirm_interactive", return_value=False
                ) as confirm,
                patch.object(
                    cli, "operation_lock", side_effect=AssertionError("lock")
                ) as lock,
                patch.object(
                    cli.common_control, "apply", side_effect=AssertionError("apply")
                ) as apply,
            ):
                self.assertEqual(cli.main([action, "--pci", PCI]), 0)
                planner.assert_called_once_with(action, PCI)
                describe.assert_called_once_with(plan)
                confirm.assert_called_once_with(None, scope)
                lock.assert_not_called()
                apply.assert_not_called()

    def test_confirmed_control_applies_only_the_reviewed_plan_under_lock(self):
        for action, backend in (
            ("enable", "tensor"),
            ("disable", "cmp"),
            ("disable", "cmp100"),
        ):
            with self.subTest(action=action, backend=backend):
                plan = preview(action, backend)
                order = []

                @contextlib.contextmanager
                def lock():
                    order.append("lock")
                    try:
                        yield
                    finally:
                        order.append("unlock")

                def confirm(phrase, explanation):
                    order.append("confirm")
                    self.assertEqual(explanation, "reviewed change scope")
                    return True

                def apply(expected):
                    order.append("apply")
                    self.assertIs(expected, plan)
                    return {"status": "configured", "reboot_required": True}

                with (
                    patch.object(cli.common_control, "plan", return_value=plan),
                    patch.object(
                        cli.common_control,
                        "describe",
                        return_value="reviewed change scope",
                    ),
                    patch.object(cli, "_confirm_interactive", side_effect=confirm),
                    patch.object(cli, "operation_lock", lock),
                    patch.object(cli.common_control, "apply", side_effect=apply),
                    patch.object(cli, "_print") as output,
                ):
                    self.assertEqual(cli.main([action, "--pci", PCI]), 10)
                    output.assert_called_once_with(
                        {"status": "configured", "reboot_required": True}
                    )
                self.assertEqual(order, ["confirm", "lock", "apply", "unlock"])

    def test_common_control_preserves_backend_completion_and_power_cycle_results(self):
        for document, code in (
            ({"status": "disabled"}, 0),
            (
                {
                    "status": "tensor-enabled",
                    "changed": False,
                    "reboot_required": False,
                    "next": "Check Tensor status for this boot.",
                },
                0,
            ),
            ({"status": "configured", "next": "Fully power off and on."}, 10),
        ):
            with (
                self.subTest(document=document),
                patch.object(cli.common_control, "plan", return_value=preview()),
                patch.object(
                    cli.common_control, "describe", return_value="change scope"
                ),
                patch.object(cli, "_confirm_interactive", return_value=True),
                patch.object(
                    cli, "operation_lock", return_value=contextlib.nullcontext()
                ),
                patch.object(cli.common_control, "apply", return_value=document),
                patch.object(cli, "_print") as output,
            ):
                self.assertEqual(cli.main(["enable", "--pci", PCI]), code)
                output.assert_called_once_with(document)

    def test_failed_plan_never_prompts_or_mutates(self):
        with (
            patch.object(
                cli.common_control,
                "plan",
                side_effect=HostError("GPU selection is ambiguous"),
            ),
            patch.object(
                cli, "_confirm_interactive", side_effect=AssertionError("confirmation")
            ) as confirm,
            patch.object(
                cli, "operation_lock", side_effect=AssertionError("lock")
            ) as lock,
            patch.object(
                cli.common_control, "apply", side_effect=AssertionError("apply")
            ) as apply,
        ):
            self.assertEqual(cli.main(["disable", "--pci", PCI]), 1)
            self.assertIn("GPU selection is ambiguous", self.output.getvalue())
            confirm.assert_not_called()
            lock.assert_not_called()
            apply.assert_not_called()

    def test_changed_plan_is_reported_once_without_retry_and_lock_is_released(self):
        order = []

        @contextlib.contextmanager
        def lock():
            order.append("lock")
            try:
                yield
            finally:
                order.append("unlock")

        with (
            patch.object(cli.common_control, "plan", return_value=preview()),
            patch.object(cli.common_control, "describe", return_value="change scope"),
            patch.object(cli, "_confirm_interactive", return_value=True) as confirm,
            patch.object(cli, "operation_lock", lock),
            patch.object(
                cli.common_control,
                "apply",
                side_effect=HostError("GPU identity changed; password=private-secret"),
            ) as apply,
        ):
            self.assertEqual(cli.main(["enable", "--pci", PCI]), 1)
            apply.assert_called_once()
            confirm.assert_called_once()
        self.assertEqual(order, ["lock", "unlock"])
        self.assertIn("GPU identity changed", self.output.getvalue())
        self.assertNotIn("private-secret", self.output.getvalue())

    def test_benchmark_without_action_dispatches_the_existing_standalone_measurement(
        self,
    ):
        with (
            patch.object(cli, "operation_lock", return_value=contextlib.nullcontext()),
            patch.object(
                cli.benchmark, "measure", return_value={"passed": True}
            ) as measure,
            patch.object(
                cli.benchmark, "saved_comparison", side_effect=AssertionError("compare")
            ),
            patch.object(cli, "_print"),
        ):
            self.assertEqual(cli.main(["benchmark", "--pci", PCI]), 0)
            measure.assert_called_once_with("run", PCI, None, mode="unlock")

    def test_links_bandwidth_dispatches_single_card_measurement(self):
        with (
            patch.object(cli, "operation_lock", return_value=contextlib.nullcontext()),
            patch.object(
                cli.host_transfer,
                "measure",
                return_value={"status": "links-bandwidth", "passed": True},
            ) as measure,
            patch.object(cli, "_print"),
        ):
            self.assertEqual(cli.main(["links", "bandwidth", "--pci", PCI]), 0)
            measure.assert_called_once_with(PCI)

    def test_advanced_readonly_commands_do_not_enter_mutation_contexts(self):
        cases = (
            (["status"], "command_status"),
            (["tensor", "status"], "command_tensor"),
            (["driver", "status"], "command_driver"),
            (["cmp100", "status"], "command_cmp100"),
            (["p2p", "status"], "command_p2p"),
            (["ecc", "status"], "command_ecc"),
            (["pcie", "status"], "command_pcie"),
            (["workflow", "status"], "command_workflow"),
            (["efi", "status"], "command_efi"),
            (["qualify", "inspect"], "command_qualify"),
            (["links", "inspect"], "command_links"),
            (["libraries", "list"], "command_libraries"),
            (["benchmark", "compare", "--pci", PCI], "command_benchmark"),
        )
        for argv, handler in cases:
            with (
                self.subTest(argv=argv),
                patch.object(cli, handler, return_value=0) as dispatch,
                patch.object(
                    cli.operations, "session", side_effect=AssertionError("session")
                ),
                patch.object(cli, "operation_lock", side_effect=AssertionError("lock")),
                patch.object(cli, "require_root", side_effect=AssertionError("root")),
                patch.object(
                    cli,
                    "_confirm_interactive",
                    side_effect=AssertionError("confirmation"),
                ),
            ):
                self.assertEqual(cli.main(["advanced", *argv]), 0)
                dispatch.assert_called_once()
                self.assertEqual(dispatch.call_args.args[0].command, argv[0])

    def test_advanced_sm_rollback_retains_typed_confirmation_and_lock(self):
        with (
            patch.object(cli, "command_rollback", return_value=10) as rollback,
            patch.object(cli, "_confirm_interactive", return_value=False) as confirm,
            patch.object(cli, "operation_lock", side_effect=AssertionError("lock")),
        ):
            self.assertEqual(cli.main(["advanced", "rollback"]), 0)
            self.assertEqual(confirm.call_args.args[0], "ROLLBACK")
            rollback.assert_not_called()
        with (
            patch.object(cli, "command_rollback", return_value=10) as rollback,
            patch.object(cli, "_confirm_interactive", return_value=True) as confirm,
            patch.object(
                cli, "operation_lock", return_value=contextlib.nullcontext()
            ) as lock,
        ):
            self.assertEqual(cli.main(["advanced", "rollback"]), 10)
            self.assertEqual(confirm.call_args.args[0], "ROLLBACK")
            lock.assert_called_once()
            self.assertTrue(rollback.call_args.args[0].safety_confirmed)

    def test_advanced_sm_start_preserves_baseline_hold_before_confirmation(self):
        hold = {"status": "native-baseline-required"}
        with (
            patch.object(cli, "_state_document", return_value={}),
            patch.object(cli, "boot_id", return_value="boot"),
            patch.object(cli, "native_baseline_hold", return_value=hold),
            patch.object(
                cli, "command_start", side_effect=AssertionError("start")
            ) as start,
            patch.object(
                cli, "_confirm_interactive", side_effect=AssertionError("confirmation")
            ),
            patch.object(cli, "operation_lock", side_effect=AssertionError("lock")),
            patch.object(cli, "_print") as output,
        ):
            self.assertEqual(cli.main(["advanced", "start"]), 2)
            start.assert_not_called()
            output.assert_called_once_with(hold)

    def test_advanced_sm_force_keeps_target_prompt_and_explicit_confirmation(self):
        with (
            patch.object(cli, "_state_document", return_value={}),
            patch.object(cli, "boot_id", return_value="boot"),
            patch.object(cli, "native_baseline_hold", return_value=None),
            patch.object(cli, "_prompt_forced_target", return_value=112) as target,
            patch.object(
                cli, "command_force", side_effect=AssertionError("force")
            ) as force,
            patch.object(cli, "_confirm_interactive", return_value=False) as confirm,
            patch.object(cli, "operation_lock", side_effect=AssertionError("lock")),
        ):
            self.assertEqual(cli.main(["advanced", "force"]), 0)
            target.assert_called_once()
            self.assertEqual(confirm.call_args.args[0], "FORCE")
            self.assertIn("112-SM", confirm.call_args.args[1])
            force.assert_not_called()

    def test_advanced_forms_preserve_legacy_options_and_defaults(self):
        forms = [
            ["status"],
            ["start"],
            ["force"],
            ["rollback"],
            ["supported"],
            ["supported", "--all"],
            ["unlock", "--all", "--dry-run"],
            ["unlock", "--all", "--yes", "--ecc"],
            ["tensor", "status"],
            ["tensor", "status", "--pci", PCI],
            ["tensor", "enable", "--gpu", "rtx3070", "--pci", PCI],
            ["tensor", "--gpu", "rtx3070", "--pci", PCI, "enable"],
            ["tensor", "disable", "--pci", PCI],
            ["driver", "status"],
            ["driver", "rollback"],
            ["driver", "--gpu", "cmp50hx", "install"],
            ["workflow", "start", "--pci", PCI, "--new"],
            ["workflow", "resume", "--pci", PCI, "--yes"],
            ["workflow", "status", "--details"],
            ["efi", "status"],
            [
                "efi",
                "prepare",
                "--pci",
                PCI,
                "--destination",
                "/tmp/staging",
                "--experimental",
                "--dry-run",
            ],
            ["efi", "verify", "--destination", "/tmp/staging"],
            ["efi", "remove", "--destination", "/tmp/staging"],
            ["qualify", "inspect"],
            ["qualify", "run", "--pci", PCI, "--peer", PEER, "--torch"],
            ["qualify", "show", "--pci", PCI],
            ["links", "inspect"],
            ["links", "run", "--pci", PCI, "--peer", PEER],
            ["links", "show", "--pci", PCI],
            ["libraries", "list"],
            [
                "libraries",
                "prepare",
                "--feature",
                "nvenc",
                "--source",
                "/tmp/original.so",
                "--destination",
                "/tmp/staging",
                "--driver-version",
                "610.57.04",
            ],
        ]
        forms.extend(
            [
                ["libraries", action, "--destination", "/tmp/staging"]
                for action in ("status", "verify", "remove")
            ]
        )
        forms.extend(
            [
                [family, action]
                for family, actions in (
                    ("p2p", ("status", "enable", "verify", "disable")),
                    ("ecc", ("status", "enable", "disable")),
                    ("pcie", ("status", "enable", "disable")),
                    ("cmp100", ("status", "enable", "disable", "recover")),
                )
                for action in actions
            ]
        )
        forms.extend(
            [
                ["benchmark", action, "--pci", PCI, "--mode", mode]
                for action in ("before", "after", "compare", "run")
                for mode in ("unlock", "configuration")
            ]
        )
        parser = cli.build_parser()
        for argv in forms:
            with self.subTest(argv=argv):
                legacy = vars(parser.parse_args(argv))
                advanced = vars(parser.parse_args(["advanced", *argv]))
                self.assertEqual(
                    {key: value for key, value in legacy.items() if key != "command"},
                    {
                        key: value
                        for key, value in advanced.items()
                        if key != "command" and not key.startswith("advanced")
                    },
                )

    def test_advanced_help_does_not_discover_or_modify_hardware(self):
        with (
            patch.object(
                cli.common_control, "plan", side_effect=AssertionError("plan")
            ),
            patch.object(
                cli.tensor, "select_device", side_effect=AssertionError("GPU")
            ),
            patch.object(cli, "operation_lock", side_effect=AssertionError("lock")),
            patch.object(cli, "require_root", side_effect=AssertionError("root")),
            self.assertRaises(SystemExit) as raised,
        ):
            cli.main(["advanced", "--help"])
        self.assertEqual(raised.exception.code, 0)
        self.assertIn("advanced", self.output.getvalue())


if __name__ == "__main__":
    unittest.main()
