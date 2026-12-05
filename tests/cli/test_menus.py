"""Interactive navigation must preserve exact command and physical GPU selection."""

import contextlib
import io
import unittest
from unittest.mock import patch

from nvparadise.console.menu import _GPU_SERIES, interactive_argv


class MenuTests(unittest.TestCase):
    def navigate(self, answers):
        output = io.StringIO()
        with (
            patch("builtins.input", side_effect=answers),
            contextlib.redirect_stderr(output),
        ):
            command = interactive_argv()
        return command, output.getvalue()

    def test_tools_are_grouped_and_back_returns_to_the_previous_screen(self):
        command, output = self.navigate(["7", "3", "0", "4", "0", "0", "0"])
        self.assertIsNone(command)
        screens = output.split("╭")[1:]
        self.assertEqual(len(screens), 7)
        rows = [
            [
                line.split("]  ", 1)[1].rstrip("│ ")
                for line in screen.splitlines()
                if "]  " in line
            ]
            for screen in screens
        ]
        home, tools, setup, tools_again, diagnostics, tools_last, home_again = rows
        # Four series, unlock all, overview, tools and exit.
        self.assertEqual(len(home), 8)
        self.assertEqual(
            home[-4:], ["Unlock all GPUs", "GPU overview", "Tools", "Exit"]
        )
        self.assertEqual(
            tools,
            [
                "Guided before/after",
                "Benchmarks",
                "Rig setup",
                "Diagnostics",
                "Clock and memory tuning",
                "Back",
            ],
        )
        self.assertEqual(
            setup,
            ["EFI boot media", "Vulkan and video libraries", "Back"],
        )
        self.assertEqual(
            diagnostics, ["GA100 qualification", "PCIe / BAR1 / peer checks", "Back"]
        )
        self.assertEqual((tools_again, tools_last, home_again), (tools, tools, home))

    def test_startup_groups_series_and_keeps_card_lists_to_names(self):
        _, startup = self.navigate(["0"])
        for name in (
            "GeForce RTX 20 Series",
            "GeForce RTX 30 Series",
            "GeForce RTX 40 Series",
            "CMP Series",
        ):
            self.assertIn(name, startup)
        self.assertNotIn("CMP 170HX", startup)
        self.assertNotIn("GPU support details", startup)
        self.assertNotIn("[u]", startup)
        for series in ("1", "2", "3", "4"):
            _, output = self.navigate([series, "0", "0"])
            self.assertNotIn("experimental", output.lower())
            self.assertNotIn("COMING SOON", output)
            self.assertNotIn("driver unlock", output)
            self.assertNotIn("(GA106)", output)

    def test_every_consumer_card_routes_to_its_exact_status_profile(self):
        routes = [(["1", str(i)], key) for i, key in enumerate(_GPU_SERIES[0][1], 1)]
        for series, models in (
            (
                "2",
                (
                    ("rtx3090", "rtx3090ti"),
                    ("rtx3080", "rtx3080ti"),
                    ("rtx3070", "rtx3070ti", "rtx3070ti_laptop_hp_omen"),
                    ("rtx3060", "rtx3060ti"),
                    ("rtx3050", "rtx3050_6gb"),
                ),
            ),
            (
                "3",
                (
                    ("rtx4090", "rtx4090d"),
                    ("rtx4080", "rtx4080super"),
                    (
                        "rtx4070",
                        "rtx4070_laptop",
                        "rtx4070super",
                        "rtx4070ti",
                        "rtx4070tisuper",
                    ),
                    ("rtx4060", "rtx4060ti"),
                ),
            ),
        ):
            for model, variants in enumerate(models, 1):
                routes.extend(
                    ([series, str(model), str(i)], key)
                    for i, key in enumerate(variants, 1)
                )
        self.assertEqual(
            {key for _, key in routes},
            {key for _, keys in _GPU_SERIES[:3] for key in keys},
        )
        for route, key in routes:
            with self.subTest(profile=key):
                command, output = self.navigate([*route, "1", "2"])
                self.assertEqual(command, ["tensor", "status", "--gpu", key])
                self.assertNotIn("experimental", output.lower())

    def test_long_series_show_model_numbers_before_exact_variants(self):
        for series, first, last in (("2", "3090", "3050"), ("3", "4090", "4060")):
            with self.subTest(series=series):
                _, output = self.navigate([series, "0", "0"])
                self.assertIn("RTX " + first, output)
                self.assertIn("RTX " + last, output)
                self.assertNotIn(" Ti", output)
                self.assertNotIn(" SUPER", output)
        _, output = self.navigate(["2", "3", "0", "0", "0"])
        self.assertIn("RTX 3070 Ti Laptop (HP Omen 16-k0620ng)", output)

    def test_back_returns_to_the_parent_and_allows_switching_series(self):
        command, _ = self.navigate(
            ["2", "3", "2", "1", "0", "0", "0", "0", "3", "2", "2", "1", "2"]
        )
        self.assertEqual(command, ["tensor", "status", "--gpu", "rtx4080super"])

    def test_invalid_input_does_not_change_the_selected_card_or_action(self):
        command, output = self.navigate(
            ["bad", "3", "99", "3", "99", "5", "99", "1", "99", "2"]
        )
        self.assertEqual(command, ["tensor", "status", "--gpu", "rtx4070tisuper"])
        self.assertEqual(output.count("Choose one of the listed options."), 5)

    def test_cancel_exits_from_each_menu_depth(self):
        for prefix in ([], ["1"], ["2", "3"], ["2", "3", "2"], ["2", "3", "2", "1"]):
            for interruption in (EOFError, KeyboardInterrupt):
                with self.subTest(prefix=prefix, interruption=interruption):
                    command, output = self.navigate([*prefix, interruption()])
                    self.assertIsNone(command)
                    self.assertEqual(output.count("Cancelled."), 1)

    def test_details_retain_the_exact_variant_and_qualification(self):
        command, output = self.navigate(["2", "5", "1", "i", "0", "0", "0", "0"])
        self.assertIsNone(command)
        self.assertIn("GeForce RTX 3050 (GA106)", output)
        self.assertIn("10de:2507", output)
        self.assertIn("qualification pending", output)

    def test_cmp100_and_ecc_keep_their_separate_backends(self):
        for answers, expected in (
            (["4", "2", "1", "1"], ["cmp100", "enable"]),
            (["4", "1", "3", "3", "1"], ["ecc", "enable"]),
        ):
            with patch("nvparadise.console.menu_state.maintenance", return_value={}):
                command, output = self.navigate(answers)
            self.assertEqual(command, expected)
            self.assertNotIn("experimental", output.lower())

    def test_cmp_control_screens_only_show_features_of_the_selected_card(self):
        for number in ("1", "2", "3", "4", "5"):
            with self.subTest(card=number):
                _, output = self.navigate(["4", number, "0", "0", "0"])
                self.assertIn(
                    "[1]  Unlock everything" if number == "1" else "[1]  GPU unlock",
                    output,
                )
                self.assertEqual("[2]  Benchmarks" in output, number != "2")
                self.assertEqual(
                    "[3]  Advanced controls" in output, number in {"1", "4", "5"}
                )
                self.assertEqual("[3]  PCIe and peer checks" in output, number == "3")
                for label in (
                    "SM tuning",
                    "Error correction (ECC)",
                    "Vulkan libraries",
                    "Gen2 through PLX",
                ):
                    self.assertNotIn(label, output)

    def test_card_specific_tools_can_be_opened_and_left_with_back(self):
        for answers, expected in (
            (
                ["7", "5", "1", "2", "0000:01:00.0"],
                ["tuning", "v100", "status", "--pci", "0000:01:00.0"],
            ),
            (["4", "3", "3", "1"], ["links", "inspect"]),
            (
                ["4", "3", "3", "4", "0000:01:00.0"],
                ["links", "bandwidth", "--pci", "0000:01:00.0"],
            ),
            (["4", "4", "3", "2", "1"], ["pcie", "status"]),
            (["4", "5", "3", "2", "1"], ["libraries", "list"]),
            (["4", "1", "3", "1", "0", "0", "3", "5", "2"], ["driver", "status"]),
        ):
            with (
                self.subTest(answers=answers),
                patch("nvparadise.console.menu_state.maintenance", return_value={}),
            ):
                command, _ = self.navigate(answers)
                self.assertEqual(command, expected)

    def test_cmp_benchmark_stays_on_the_selected_model(self):
        devices = [
            {
                "pci": "0000:01:00.0",
                "name": "RTX 3090",
                "device": "2204",
                "driver": "nvidia",
            },
            {
                "pci": "0000:02:00.0",
                "name": "CMP 90HX",
                "device": "220d",
                "driver": "nvidia",
            },
            {
                "pci": "0000:03:00.0",
                "name": "CMP 50HX",
                "device": "1e09",
                "driver": "nvidia",
            },
            {
                "pci": "0000:04:00.0",
                "name": "CMP 40HX",
                "device": "1f0b",
                "driver": "nvidia",
            },
        ]
        for number, pci in (
            ("3", "0000:02:00.0"),
            ("4", "0000:03:00.0"),
            ("5", "0000:04:00.0"),
        ):
            with (
                self.subTest(card=number),
                patch("nvparadise.cli.benchmark.nvidia_devices", return_value=devices),
            ):
                command, _ = self.navigate(["4", number, "2", "2"])
            self.assertEqual(
                command,
                ["benchmark", "before", "--pci", pci, "--mode", "configuration"],
            )

    def test_missing_gpu_can_go_back_without_dispatching_an_unlock(self):
        with (
            patch("nvparadise.console.menu.tensor_devices", return_value=[]),
            patch("nvparadise.cli.tensor.enable") as enable,
        ):
            command, output = self.navigate(
                ["2", "3", "2", "1", "1", "0", "0", "0", "0", "0"]
            )
        self.assertIsNone(command)
        self.assertIn("Unavailable: No matching GPU detected.", output)
        enable.assert_not_called()
