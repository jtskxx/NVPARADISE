"""Useful command guidance without leaking input or changing command targets."""

import contextlib
import io
import unittest
from unittest.mock import patch

from nvparadise import cli

PCI = "0000:01:00.0"


class CliGuidanceTests(unittest.TestCase):
    def parse_error(self, argv):
        output = io.StringIO()
        with (
            contextlib.redirect_stderr(output),
            self.assertRaises(SystemExit) as raised,
        ):
            cli.build_parser().parse_args(argv)
        self.assertEqual(raised.exception.code, 2)
        # The usage header already contains option names; the diagnostic itself
        # must tell the user what to correct.
        self.assertIn("error:", output.getvalue())
        return output.getvalue().split("error:", 1)[1]

    def test_invalid_known_values_identify_the_option_and_relevant_help(self):
        cases = (
            (
                ["tensor", "enable", "--gpu", "private-invalid-profile", "--pci", PCI],
                "--gpu",
                r"nvparadise tensor(?: enable)? --help",
            ),
            (
                ["cmp100", "enable", "--pcie", "private-not-a-number"],
                "--pcie",
                r"nvparadise cmp100(?: enable)? --help",
            ),
            (
                ["cmp100", "enable", "--pcie", "5"],
                "--pcie",
                r"nvparadise cmp100(?: enable)? --help",
            ),
            (
                ["qualify", "run", "--pci", PCI, "--repeats", "private-not-a-number"],
                "--repeats",
                r"nvparadise qualify run --help",
            ),
        )
        for argv, option, help_command in cases:
            with self.subTest(argv=argv):
                error = self.parse_error(argv)
                self.assertIn(option, error)
                self.assertRegex(error, help_command)
                self.assertNotIn("private-", error)

    def test_invalid_actions_list_available_actions_without_echoing_input(self):
        cases = (
            (["workflow"], ("start", "resume", "status"), "nvparadise workflow --help"),
            (["tensor"], ("enable", "status", "disable"), "nvparadise tensor --help"),
            (
                ["workflow", "private-invalid-action"],
                ("start", "resume", "status"),
                "nvparadise workflow --help",
            ),
            (
                ["tensor", "private-invalid-action"],
                ("enable", "status", "disable"),
                "nvparadise tensor --help",
            ),
        )
        for argv, actions, help_command in cases:
            with self.subTest(argv=argv):
                error = self.parse_error(argv)
                self.assertIn(help_command, error)
                for action in actions:
                    self.assertIn(action, error)
                self.assertNotIn("private-invalid-action", error)

    def test_unknown_arguments_keep_nested_help_context_and_hide_input(self):
        for tail in (
            ["--private-option", "private-value"],
            ["private-extra-value"],
            ["--yes", "private-extra-value"],
        ):
            with self.subTest(tail=tail):
                error = self.parse_error(["workflow", "resume", "--pci", PCI, *tail])
                self.assertIn("nvparadise workflow resume --help", error)
                self.assertNotIn("private-", error)

    def test_hostile_values_cannot_forge_diagnostic_context_or_expose_input(self):
        for value in (
            "private-value: --pci: password=private-secret",
            "private-value\nFORGED PRIVATE MESSAGE\n--gpu",
            "--private-option-like-value",
        ):
            with self.subTest(value=value):
                error = self.parse_error(["tensor", "status", "--gpu=" + value])
                self.assertIn("--gpu", error)
                self.assertRegex(error, r"nvparadise tensor(?: status)? --help")
                self.assertNotIn("private-", error)
                self.assertNotIn("FORGED", error)

        error = self.parse_error(["unlock", "--all", "--yes=private-secret"])
        self.assertIn("--yes", error)
        self.assertIn("does not take a value", error)
        self.assertNotIn("private-secret", error)

    def test_missing_option_value_identifies_flag_and_nested_help(self):
        error = self.parse_error(["workflow", "resume", "--pci"])
        self.assertIn("--pci", error)
        self.assertIn("nvparadise workflow resume --help", error)

    def test_legacy_benchmark_option_errors_point_to_detailed_help(self):
        for option, value in (("--gpu", "private-profile"), ("--mode", "private-mode")):
            with self.subTest(option=option):
                error = self.parse_error(["benchmark", "--pci", PCI, option, value])
                self.assertIn(option, error)
                self.assertIn("nvparadise advanced benchmark --help", error)
                self.assertNotIn(value, error)

    def test_missing_tensor_selectors_are_reported_together_before_host_access(self):
        cases = (
            (["tensor", "enable"], ("--gpu", "--pci")),
            (["tensor", "enable", "--pci", PCI], ("--gpu",)),
            (["tensor", "enable", "--gpu", "rtx3070"], ("--pci",)),
            (["tensor", "disable"], ("--pci",)),
        )
        for argv, missing in cases:
            with self.subTest(argv=argv), contextlib.ExitStack() as stack:
                output = io.StringIO()
                stack.enter_context(contextlib.redirect_stderr(output))
                stack.enter_context(contextlib.redirect_stdout(output))
                guarded = [
                    stack.enter_context(
                        patch.object(owner, name, side_effect=AssertionError(name))
                    )
                    for owner, name in (
                        (cli, "require_root"),
                        (cli, "operation_lock"),
                        (cli, "_confirm_interactive"),
                        (cli.tensor, "select_device"),
                        (cli.tensor, "load_state"),
                        (cli.tensor, "enable"),
                        (cli.tensor, "disable"),
                    )
                ]
                self.assertEqual(cli.main(argv), 1)
                message = output.getvalue()
                for option in missing:
                    self.assertIn(option, message.split("Example:", 1)[0])
                self.assertIn("nvparadise tensor " + argv[1], message)
                self.assertNotIn("Unexpected", message)
                for call in guarded:
                    call.assert_not_called()

    def test_existing_options_before_and_after_flat_actions_remain_equivalent(self):
        pairs = (
            (
                ["tensor", "enable", "--gpu", "rtx3070", "--pci", PCI],
                ["tensor", "--gpu", "rtx3070", "--pci", PCI, "enable"],
            ),
            (
                ["driver", "install", "--gpu", "cmp50hx"],
                ["driver", "--gpu", "cmp50hx", "install"],
            ),
            (
                ["benchmark", "before", "--pci", PCI, "--mode", "configuration"],
                ["benchmark", "--pci", PCI, "before", "--mode", "configuration"],
            ),
        )
        for after, before in pairs:
            with self.subTest(argv=after):
                parser = cli.build_parser()
                self.assertEqual(
                    vars(parser.parse_args(after)), vars(parser.parse_args(before))
                )

    def test_existing_target_and_confirmation_defaults_are_preserved(self):
        parser = cli.build_parser()
        benchmark = parser.parse_args(["benchmark", "before", "--pci", PCI])
        self.assertEqual(benchmark.pci, PCI)
        self.assertEqual(benchmark.mode, "unlock")
        self.assertIsNone(benchmark.gpu)
        cmp100 = parser.parse_args(["cmp100", "enable"])
        self.assertEqual(cmp100.pcie, 2)
        self.assertFalse(cmp100.yes)
        workflow = parser.parse_args(["workflow", "start", "--pci", PCI])
        self.assertFalse(workflow.new)
        self.assertEqual(workflow.pci, PCI)
        resume = parser.parse_args(["workflow", "resume", "--pci", PCI])
        self.assertFalse(resume.yes)
        rig = parser.parse_args(["unlock", "--all"])
        self.assertTrue(rig.all)
        self.assertFalse(rig.yes)
        self.assertFalse(rig.ecc)

    def test_confirmation_flags_remain_scoped_to_existing_commands(self):
        for argv, help_command in (
            (
                ["tensor", "enable", "--gpu", "rtx3070", "--pci", PCI, "--yes"],
                r"nvparadise tensor(?: enable)? --help",
            ),
            (["driver", "install", "--yes"], r"nvparadise driver(?: install)? --help"),
            (["p2p", "enable", "--yes"], r"nvparadise p2p(?: enable)? --help"),
        ):
            with self.subTest(argv=argv):
                self.assertRegex(self.parse_error(argv), help_command)


if __name__ == "__main__":
    unittest.main()
