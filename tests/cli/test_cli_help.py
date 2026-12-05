"""CLI help stays accurate without selecting GPUs or changing parser behavior."""

import argparse
import contextlib
import io
import re
import unittest
from unittest.mock import patch

from nvparadise.cli import build_parser


class CommandHelpTests(unittest.TestCase):
    def help_text(self, *args, parser=None):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as ended:
            (parser or build_parser()).parse_args([*args, "--help"])
        self.assertEqual(ended.exception.code, 0)
        return output.getvalue()

    def test_root_help_shows_only_everyday_commands_and_advanced(self):
        parser = build_parser()
        text = self.help_text(parser=parser)
        choices = next(
            action.choices
            for action in parser._actions
            if isinstance(action, argparse._SubParsersAction)
        )
        section = text.split("Commands:", 1)[1].split("options:", 1)[0]
        listed = re.findall(r"^\s{4}([a-z0-9]+)\s{2,}", section, re.MULTILINE)
        self.assertEqual(
            listed,
            ["overview", "unlock", "enable", "disable", "benchmark", "advanced"],
        )
        self.assertTrue(set(listed).issubset(choices))
        for hidden in ("tensor", "driver", "cmp100", "workflow", "start", "status"):
            self.assertIn(hidden, choices)
            self.assertNotIn(hidden, listed)
        for group in ("Everyday commands", "More tools"):
            self.assertIn(group + ":", text)
        self.assertNotIn("{overview,workflow", text)
        for example in (
            "nvparadise overview",
            "nvparadise unlock --all --dry-run",
            "nvparadise enable --pci 0000:01:00.0",
            "nvparadise benchmark --pci 0000:01:00.0",
        ):
            self.assertIn(example, text)
        for line in text.split("Examples:\n", 1)[1].split("\n\n", 1)[0].splitlines():
            command = line.split("#", 1)[0].split()
            if command[0] == "sudo":
                command = command[1:]
            parser.parse_args(command[1:])

    def test_advanced_help_exposes_specialist_commands_and_legacy_aliases_still_parse(
        self,
    ):
        parser = build_parser()
        root_choices = next(
            action.choices
            for action in parser._actions
            if isinstance(action, argparse._SubParsersAction)
        )
        advanced = root_choices["advanced"]
        advanced_choices = next(
            action.choices
            for action in advanced._actions
            if isinstance(action, argparse._SubParsersAction)
        )
        expected = set(root_choices) - {"overview", "enable", "disable", "advanced"}
        self.assertEqual(set(advanced_choices), expected)
        text = self.help_text("advanced", parser=parser)
        section = text.split("Advanced commands:", 1)[1].split("options:", 1)[0]
        listed = re.findall(r"^\s{4}([a-z0-9]+)\s{2,}", section, re.MULTILINE)
        self.assertCountEqual(listed, expected)
        for args in (
            ["tensor", "status"],
            ["driver", "status"],
            ["workflow", "status"],
            ["start"],
        ):
            direct = parser.parse_args(args)
            nested = parser.parse_args(["advanced", *args])
            self.assertIs(direct.func, nested.func)

    def test_common_enable_disable_help_requires_a_gpu_and_explains_scope(self):
        for command in ("enable", "disable"):
            text = self.help_text(command)
            usage = text.split("\n\n", 1)[0]
            self.assertIn("--pci PCI", usage)
            self.assertNotIn("[--pci", usage)
            self.assertNotIn("--gpu", text)
            self.assertIn("confirm", text)
        self.assertIn(
            "whole managed configuration", " ".join(self.help_text("disable").split())
        )

    def test_common_benchmark_help_is_short_and_advanced_help_has_all_modes(self):
        parser = build_parser()
        text = self.help_text("benchmark", parser=parser)
        usage = text.split("\n\n", 1)[0]
        self.assertIn("nvparadise benchmark", usage)
        self.assertIn("--pci PCI", usage)
        self.assertNotIn("before", usage)
        self.assertNotIn("--gpu", text)
        self.assertNotIn("--mode", text)
        self.assertIn("nvparadise advanced benchmark --help", text)
        args = parser.parse_args(["benchmark", "--pci", "0000:01:00.0"])
        self.assertEqual(args.benchmark_action, "run")
        advanced = self.help_text("advanced", "benchmark", parser=parser)
        for action in ("before", "after", "compare", "run"):
            self.assertIn(action, advanced)
        self.assertIn("--mode", advanced)
        self.assertIn("--gpu", advanced)
        legacy = self.help_text("benchmark", "before", parser=parser)
        self.assertIn("--mode", legacy)
        self.assertIn("{before,after,compare,run}", legacy)
        self.assertEqual(
            parser.parse_args(
                ["benchmark", "before", "--pci", "0000:01:00.0"]
            ).benchmark_action,
            "before",
        )

    def test_advanced_tensor_action_help_uses_canonical_paths_without_changing_direct_help(
        self,
    ):
        parser = build_parser()
        text = self.help_text("advanced", "tensor", "enable", parser=parser)
        self.assertIn("nvparadise advanced tensor enable", text)
        self.assertIn("Profiles: nvparadise advanced tensor --help", text)
        self.assertIn("sudo nvparadise advanced tensor enable --gpu rtx3070", text)
        parent = self.help_text("advanced", "tensor", parser=parser)
        self.assertIn("nvparadise advanced tensor <action> --help", parent)
        direct = self.help_text("tensor", "enable", parser=parser)
        self.assertNotIn("advanced", direct)
        self.assertIn("Profiles: nvparadise tensor --help", direct)

    def test_general_overview_and_specialist_status_are_explicit(self):
        self.assertIn("all GPUs", self.help_text("overview"))
        self.assertIn("Read-only", self.help_text("overview"))
        text = self.help_text("status")
        self.assertIn("CMP170 SM", text)
        self.assertIn("nvparadise overview", text)
        for command in ("start", "force", "rollback"):
            text = self.help_text(command)
            self.assertIn("CMP170 SM", text)
            self.assertIn("permanent DSOV", text)

    def test_listing_and_applying_unlocks_are_distinct(self):
        self.assertIn("Read-only", self.help_text("supported"))
        self.assertIn("Apply supported unlocks", self.help_text("unlock"))
        self.assertIn("--dry-run", self.help_text("unlock"))

    def test_tensor_enable_help_has_required_selectors_and_example(self):
        text = self.help_text("tensor", "enable")
        usage = text.split("\n\n", 1)[0]
        self.assertIn("nvparadise tensor enable", usage)
        self.assertIn("--gpu PROFILE", usage)
        self.assertIn("--pci PCI", usage)
        self.assertNotIn("[--gpu", usage)
        self.assertNotIn("[--pci", usage)
        self.assertIn(
            "sudo nvparadise tensor enable --gpu rtx3070 --pci 0000:01:00.0", text
        )
        self.assertIn("full power cycle", text)

    def test_tensor_status_and_disable_help_keep_correct_requirements(self):
        status = self.help_text("tensor", "status").split("\n\n", 1)[0]
        self.assertIn("[--gpu PROFILE]", status)
        self.assertIn("[--pci PCI]", status)
        disable = self.help_text("tensor", "disable").split("\n\n", 1)[0]
        self.assertIn("[--gpu PROFILE]", disable)
        self.assertIn("--pci PCI", disable)
        self.assertNotIn("[--pci", disable)

    def test_action_help_preserves_parser_reuse_and_options_before_action(self):
        parser = build_parser()
        self.help_text("tensor", "enable", parser=parser)
        status = parser.parse_args(["tensor", "status"])
        self.assertIsNone(status.gpu)
        self.assertIsNone(status.pci)
        parsed = parser.parse_args(
            ["tensor", "--gpu", "rtx3070", "--pci", "0000:01:00.0", "enable"]
        )
        self.assertEqual(parsed.tensor_action, "enable")
        self.assertEqual(parsed.gpu, "rtx3070")
        self.assertEqual(parsed.pci, "0000:01:00.0")
        self.assertIn(
            "nvparadise tensor enable",
            self.help_text("tensor", "--gpu", "rtx3070", "enable"),
        )

    def test_parent_tensor_help_lists_profiles_once_and_action_requirements(self):
        text = self.help_text("tensor")
        self.assertEqual(text.count("rtx3070ti_laptop_hp_omen"), 1)
        self.assertEqual(text.count("rtx4090d"), 1)
        self.assertNotIn("--gpu {", text)
        self.assertIn("enable   --gpu PROFILE --pci PCI", text)
        self.assertIn("disable  --pci PCI", text)
        self.assertIn("status   optional", text)
        self.assertIn("nvparadise tensor <action> --help", text)

    def test_nested_workflow_help_describes_target_and_effect(self):
        text = self.help_text("workflow", "resume")
        self.assertIn("next stage", text)
        self.assertIn("physical GPU address", text)
        self.assertIn("--yes", text)
        self.assertIn("sudo nvparadise workflow resume --pci 0000:01:00.0", text)

    def test_library_actions_explain_their_effect_and_destination(self):
        parent = " ".join(self.help_text("libraries").split())
        for action, phrase in (
            ("status", "compatibility"),
            ("verify", "launch instructions"),
            ("remove", "Remove the verified"),
        ):
            self.assertIn(phrase, parent)
            text = self.help_text("libraries", action)
            self.assertIn(phrase, text)
            self.assertIn("local staging directory", text)

    def test_help_does_not_discover_or_modify_hardware(self):
        with (
            patch(
                "nvparadise.cli.tensor.select_device",
                side_effect=AssertionError("hardware selection"),
            ),
            patch("nvparadise.cli.require_root", side_effect=AssertionError("root")),
            patch("nvparadise.cli.operation_lock", side_effect=AssertionError("lock")),
        ):
            self.help_text()
            self.help_text("tensor", "enable")
            self.help_text("workflow", "resume")
