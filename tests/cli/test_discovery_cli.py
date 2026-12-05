"""New features preserve read-only inspection and explicit workload boundaries."""

import contextlib
import io
import unittest
from pathlib import Path
from unittest.mock import patch

from nvparadise import cli, pcie, userspace

PCI, PEER = "0000:01:00.0", "0000:02:00.0"


class DiscoveryCliTests(unittest.TestCase):
    def test_action_specific_arguments_reject_accidental_mutations(self):
        for arguments in (
            ["libraries", "prepare", "--feature", "nvenc"],
            ["libraries", "remove", "--destination", "/stage", "--source", "/original"],
            ["links", "run", "--pci", PCI],
            ["links", "show", "--pci", PCI, "--peer", PEER],
        ):
            with (
                self.subTest(arguments=arguments),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                cli.build_parser().parse_args(arguments)

    def test_readonly_classification(self):
        for args in (
            ["libraries", "list"],
            ["libraries", "verify"],
            ["libraries", "status"],
            ["links", "inspect"],
            ["links", "show"],
            ["pcie", "status"],
        ):
            self.assertTrue(cli.is_readonly_action(args), args)
        for args in (
            ["libraries", "prepare"],
            ["libraries", "remove"],
            ["links", "run"],
            ["pcie", "enable"],
        ):
            self.assertFalse(cli.is_readonly_action(args), args)

    def test_library_prepare_forwards_paths_without_global_configuration(self):
        args = cli.build_parser().parse_args(
            [
                "libraries",
                "prepare",
                "--feature",
                "nvenc",
                "--source",
                "/original",
                "--destination",
                "/stage",
                "--driver-version",
                "610.43.03",
            ]
        )
        with (
            patch.object(
                userspace, "prepare", return_value={"verified": True}
            ) as prepare,
            patch.object(
                cli,
                "operation_lock",
                side_effect=AssertionError("local copies need no GPU lock"),
            ),
            patch.object(cli, "_progress", return_value=contextlib.nullcontext()),
            patch.object(cli, "_print"),
        ):
            self.assertEqual(cli.command_libraries(args), 0)
        prepare.assert_called_once_with(
            "nvenc", Path("/original"), Path("/stage"), driver_version="610.43.03"
        )

    def test_peer_checks_hold_lock_and_failure_exits_nonzero(self):
        events = []

        @contextlib.contextmanager
        def locked():
            events.append("locked")
            yield
            events.append("released")

        def run(*args, **kwargs):
            self.assertEqual(events, ["locked"])
            return {"passed": False}

        args = cli.build_parser().parse_args(
            ["links", "run", "--pci", PCI, "--peer", PEER]
        )
        with (
            patch.object(cli, "operation_lock", side_effect=locked),
            patch.object(cli.linkcheck, "run", side_effect=run),
            patch.object(cli, "_progress", return_value=contextlib.nullcontext()),
            patch.object(cli, "_print"),
        ):
            self.assertEqual(cli.command_links(args), 2)
        self.assertEqual(events, ["locked", "released"])

    def test_pcie_changes_require_confirmation(self):
        for action in ("enable", "disable"):
            args = cli.build_parser().parse_args(["pcie", action])
            with (
                self.subTest(action=action),
                patch("builtins.input", return_value="n"),
                patch.object(pcie, "set_enabled") as change,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(cli.command_pcie(args), 0)
            change.assert_not_called()

    def test_pcie_reboot_requirement_uses_existing_exit_code(self):
        args = cli.build_parser().parse_args(["pcie", "enable", "--yes"])
        with (
            patch.object(cli, "operation_lock", return_value=contextlib.nullcontext()),
            patch.object(cli, "_progress", return_value=contextlib.nullcontext()),
            patch.object(cli, "_print"),
            patch.object(
                pcie, "set_enabled", return_value={"reboot_required": True}
            ) as enable,
        ):
            self.assertEqual(cli.command_pcie(args), 10)
        enable.assert_called_once_with(True)


if __name__ == "__main__":
    unittest.main()
