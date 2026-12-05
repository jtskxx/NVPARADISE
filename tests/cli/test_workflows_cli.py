"""EFI staging and GA100 qualification keep explicit action/evidence boundaries."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nvparadise import cli
from nvparadise.branding import render_result

PCI, PEER = "0000:01:00.0", "0000:02:00.0"


def plain(text: str) -> str:
    return " ".join(text.replace("│", " ").split())


class WorkflowParserTests(unittest.TestCase):
    def test_action_specific_flags_cannot_silently_change_another_workflow(self):
        invalid = (
            ["efi", "status", "--experimental"],
            ["efi", "verify", "--destination", "/stage", "--pci", PCI],
            [
                "efi",
                "remove",
                "--destination",
                "/stage",
                "--package",
                "/runtime.tar.gz",
            ],
            ["efi", "prepare", "--pci", PCI],
            ["qualify", "inspect", "--pci", PCI],
            ["qualify", "show", "--pci", PCI, "--torch"],
            ["qualify", "show", "--pci", PCI, "--peer", PEER],
            ["qualify", "run", "--torch"],
            ["qualify", "run", "--pci", PCI, "--experimental"],
        )
        for arguments in invalid:
            with (
                self.subTest(arguments=arguments),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                cli.build_parser().parse_args(arguments)
            self.assertEqual(error.exception.code, 2)

    def test_qualification_defaults_remain_bounded_and_optional(self):
        args = cli.build_parser().parse_args(["qualify", "run", "--pci", PCI])
        self.assertEqual((args.repeats, args.timeout), (2, 900))
        self.assertFalse(args.torch)
        self.assertIsNone(args.peer)
        self.assertIsNone(args.torch_python)
        self.assertIs(args.func, cli.command_qualify)

    def test_readonly_classification_excludes_gpu_work_and_media_mutations(self):
        for arguments in (
            ["efi", "status"],
            ["efi", "verify"],
            ["efi", "prepare", "--dry-run"],
            ["qualify", "inspect"],
            ["qualify", "show"],
        ):
            self.assertTrue(cli.is_readonly_action(arguments), arguments)
        for arguments in (["efi", "prepare"], ["efi", "remove"], ["qualify", "run"]):
            self.assertFalse(cli.is_readonly_action(arguments), arguments)


class WorkflowDispatchTests(unittest.TestCase):
    def test_efi_dry_run_only_plans_and_does_not_enter_mutation_session(self):
        document = {
            "status": "efi-plan",
            "ready": False,
            "blockers": ["fixture blocker"],
        }
        with (
            patch.object(cli.efi, "plan", return_value=document) as plan,
            patch.object(cli.efi, "prepare") as prepare,
            patch.object(cli, "operation_lock") as lock,
            patch.object(cli.operations, "session") as session,
            patch.object(cli, "_progress") as progress,
            patch.object(cli, "_print"),
        ):
            code = cli.main(
                [
                    "efi",
                    "prepare",
                    "--pci",
                    PCI,
                    "--destination",
                    "/new-stage",
                    "--experimental",
                    "--platform-profile",
                    "timi-a7r-dgpu-direct",
                    "--package",
                    "/offline.tar.gz",
                    "--dry-run",
                ]
            )
        self.assertEqual(code, 2)
        plan.assert_called_once_with(
            Path("/new-stage"),
            PCI,
            experimental=True,
            platform_profile="timi-a7r-dgpu-direct",
        )
        for mutation in (prepare, lock, session, progress):
            mutation.assert_not_called()

    def test_efi_prepare_forwards_exact_offline_package_and_profile(self):
        args = cli.build_parser().parse_args(
            [
                "efi",
                "prepare",
                "--pci",
                PCI,
                "--destination",
                "/new-stage",
                "--experimental",
                "--package",
                "/offline.tar.gz",
            ]
        )
        with (
            patch.object(
                cli.efi,
                "prepare",
                return_value={"status": "efi-prepared", "hardware_verified": False},
            ) as prepare,
            patch.object(cli, "_progress", return_value=contextlib.nullcontext()),
            patch.object(cli, "_print"),
        ):
            self.assertEqual(cli.command_efi(args), 0)
        prepare.assert_called_once_with(
            Path("/new-stage"),
            PCI,
            package=Path("/offline.tar.gz"),
            experimental=True,
            platform_profile=None,
        )

    def test_qualification_lock_covers_worker_and_all_options_are_forwarded(self):
        events = []

        @contextlib.contextmanager
        def locked():
            events.append("lock entered")
            try:
                yield
            finally:
                events.append("lock exited")

        def run(*args, **kwargs):
            self.assertEqual(events, ["lock entered"])
            events.append("worker ran")
            return {"passed": True, "status": "passed"}

        with (
            patch.object(cli, "operation_lock", side_effect=locked),
            patch.object(cli, "_progress", return_value=contextlib.nullcontext()),
            patch.object(cli.qualification, "run", side_effect=run) as run_worker,
            patch.object(cli, "_print"),
        ):
            args = cli.build_parser().parse_args(
                [
                    "qualify",
                    "run",
                    "--pci",
                    PCI,
                    "--peer",
                    PEER,
                    "--torch",
                    "--torch-python",
                    "/venv/bin/python",
                    "--repeats",
                    "4",
                    "--timeout",
                    "120",
                    "--results-dir",
                    "/evidence",
                ]
            )
            self.assertEqual(cli.command_qualify(args), 0)
        self.assertEqual(events, ["lock entered", "worker ran", "lock exited"])
        run_worker.assert_called_once_with(
            PCI,
            peer=PEER,
            torch=True,
            torch_python="/venv/bin/python",
            repeats=4,
            timeout=120,
            root=Path("/evidence"),
        )

    def test_failed_incomplete_or_missing_pass_flag_never_exit_successfully(self):
        for document in (
            {"status": "failed", "passed": False},
            {"status": "incomplete", "passed": False},
            {"status": "incomplete"},
        ):
            with (
                self.subTest(document=document),
                patch.object(
                    cli, "operation_lock", return_value=contextlib.nullcontext()
                ),
                patch.object(cli, "_progress", return_value=contextlib.nullcontext()),
                patch.object(
                    cli.operations, "session", return_value=contextlib.nullcontext()
                ),
                patch.object(cli.qualification, "run", return_value=document),
                patch.object(cli, "_print"),
            ):
                self.assertEqual(cli.main(["qualify", "run", "--pci", PCI]), 2)

    def test_saved_show_reads_actual_evidence_without_gpu_detection_or_locks(self):
        checks = {
            name: {"status": "not_tested", "passed": False}
            for name in ("memory", "kernel_faults", "identity")
        }
        document = {
            "schema": cli.qualification.SCHEMA,
            "status": "incomplete",
            "passed": False,
            "pci": PCI,
            "requested_checks": list(checks),
            "checks": checks,
        }
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / PCI
            target.mkdir()
            (target / "latest.json").write_text(json.dumps(document))
            with (
                patch.object(
                    cli.qualification,
                    "nvidia_devices",
                    side_effect=AssertionError("no live device detection"),
                ),
                patch.object(
                    cli.qualification, "run", side_effect=AssertionError("no GPU work")
                ),
                patch.object(
                    cli, "operation_lock", side_effect=AssertionError("no lock needed")
                ),
                patch.object(
                    cli.operations,
                    "session",
                    side_effect=AssertionError("read-only action"),
                ),
                patch.object(cli, "_print") as output,
            ):
                self.assertEqual(
                    cli.main(
                        ["qualify", "show", "--pci", PCI, "--results-dir", directory]
                    ),
                    2,
                )
            output.assert_called_once_with(document)

    def test_qualification_inventory_is_readonly_even_without_pass_flag(self):
        with (
            patch.object(
                cli.qualification,
                "inspect",
                return_value={"status": "qualification-inventory"},
            ) as inspect,
            patch.object(cli, "operation_lock") as lock,
            patch.object(cli.operations, "session") as session,
            patch.object(cli, "_print"),
        ):
            self.assertEqual(cli.main(["qualify", "inspect"]), 0)
        inspect.assert_called_once_with()
        lock.assert_not_called()
        session.assert_not_called()


class WorkflowMenuTests(unittest.TestCase):
    def navigate(self, answers, execute=None):
        output = io.StringIO()
        with (
            patch("builtins.input", side_effect=answers),
            contextlib.redirect_stderr(output),
        ):
            result = cli.interactive_argv(execute)
        return result, output.getvalue()

    def test_top_level_qualification_forwards_requested_checks(self):
        arguments, _ = self.navigate(
            ["7", "4", "1", "2", PCI, "2", "/venv/bin/python", PEER]
        )
        self.assertEqual(
            arguments,
            [
                "qualify",
                "run",
                "--pci",
                PCI,
                "--torch",
                "--torch-python",
                "/venv/bin/python",
                "--peer",
                PEER,
            ],
        )

    def test_cmp170_qualification_routes_to_same_backend(self):
        arguments, _ = self.navigate(["4", "1", "3", "4", "2", PCI, "1", ""])
        self.assertEqual(arguments, ["qualify", "run", "--pci", PCI])

    def test_saved_result_can_return_to_menu_without_selecting_live_gpu(self):
        executed = []
        with patch.object(
            cli.qualification,
            "inspect",
            side_effect=AssertionError("no inventory needed"),
        ):
            arguments, _ = self.navigate(
                ["7", "4", "1", "3", PCI, "", "0", "0", "0", "0"],
                execute=lambda args: executed.append(args) or 2,
            )
        self.assertIsNone(arguments)
        self.assertEqual(executed, [["qualify", "show", "--pci", PCI]])

    def test_efi_menu_keeps_explicit_pci_destination_and_mobile_platform(self):
        with (
            patch.object(cli.efi, "catalog", return_value={"status": "efi-catalog"}),
            patch("nvparadise.console.menu.print_result"),
        ):
            arguments, _ = self.navigate(
                ["7", "3", "1", "2", PCI, "/new-stage", "timi-a7r-dgpu-direct"]
            )
        self.assertEqual(
            arguments,
            [
                "efi",
                "prepare",
                "--pci",
                PCI,
                "--destination",
                "/new-stage",
                "--experimental",
                "--platform-profile",
                "timi-a7r-dgpu-direct",
            ],
        )


class WorkflowBrandingTests(unittest.TestCase):
    def test_qualification_shows_actual_coverage_reserve_missing_check_and_evidence(
        self,
    ):
        report = {
            "schema": cli.qualification.SCHEMA,
            "status": "incomplete",
            "passed": False,
            "pci": PCI,
            "checks": {
                "memory": {
                    "status": "passed",
                    "coverage": {
                        "allocated_bytes": 3840 * 1024**2,
                        "cuda_total_bytes": 4 * 1024**3,
                        "reserve_bytes": 256 * 1024**2,
                    },
                },
                "torch": {"status": "not_tested", "reason": "PyTorch is not installed"},
            },
            "result_file": "/evidence/result.json",
            "limitations": ["Long-term stability is not established."],
        }
        rendered = plain(render_result(report, color=False))
        for expected in (
            "GA100 qualification — Incomplete",
            "3.75 / 4.00 GiB CUDA-visible VRAM",
            "256 MiB",
            "not tested",
            "PyTorch is not installed",
            "/evidence/result.json",
            "Long-term stability is not established.",
        ):
            self.assertIn(expected, rendered)

    def test_peer_pass_does_not_claim_nvlink_was_exercised(self):
        report = {
            "schema": cli.qualification.SCHEMA,
            "status": "passed",
            "pci": PCI,
            "checks": {
                "peer": {
                    "status": "passed",
                    "observed_topology": "NVLink",
                    "directions": [
                        {"source": PCI, "target": PEER, "passed": True},
                        {"source": PEER, "target": PCI, "passed": True},
                    ],
                }
            },
        }
        rendered = plain(render_result(report, color=False))
        self.assertIn("NVLink use not proven", rendered)
        self.assertIn(PCI + " → " + PEER, rendered)
        self.assertIn(PEER + " → " + PCI, rendered)

    def test_verified_media_is_not_presented_as_hardware_unlock_success(self):
        report = {
            "status": "efi-verified",
            "verified": True,
            "hardware_verified": False,
            "destination": "/new-stage",
            "release": "fixture",
            "files": 10,
            "target": {"pci": PCI, "device": "2684"},
        }
        rendered = plain(render_result(report, color=False))
        self.assertIn("EFI boot media — Verified", rendered)
        self.assertIn(
            "staged-file verification does not prove a hardware unlock", rendered
        )
        self.assertNotIn("Hardware unlock passed", rendered)
        with (
            patch.object(cli.efi, "verify", return_value=report),
            patch.object(cli, "_print"),
        ):
            self.assertEqual(
                cli.main(["efi", "verify", "--destination", "/new-stage"]), 0
            )


if __name__ == "__main__":
    unittest.main()
