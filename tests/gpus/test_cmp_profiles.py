import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nvparadise import cmp_driver as driver
from nvparadise import cmp_profiles, p2p, unlocks
from nvparadise.branding import render_result
from nvparadise.cli import build_parser, command_driver, interactive_argv
from nvparadise.gpu_profiles import nvidia_devices
from nvparadise.host import HostError
from tests import PROJECT_ROOT


def card(device="220d", subsystem="10de:1555", pci="0000:01:00.0"):
    return {"device": device, "subsystem": subsystem, "pci": pci, "name": "Test GPU"}


class CMPProfileTests(unittest.TestCase):
    def test_exact_board_and_family_selection(self):
        self.assertEqual(cmp_profiles.select_profile(devices=[card()]), "cmp90hx")
        for subsystem in ("10de:1554", "1462:371f"):
            self.assertEqual(
                cmp_profiles.select_profile(devices=[card("1e09", subsystem)]),
                "cmp50hx",
            )
        for devices in (
            [],
            [card("2684")],
            [card(subsystem="unknown")],
            [card(subsystem="10de:1554")],
            [card("1e09", "1462:9999")],
            [card(), card("2082", pci="0000:02:00.0")],
        ):
            with self.subTest(devices=devices), self.assertRaises(HostError):
                cmp_profiles.select_profile(devices=devices)
        with self.assertRaisesRegex(HostError, "no supported CMP GPU"):
            cmp_profiles.select_profile("cmp40hx", [card()])
        with self.assertRaisesRegex(HostError, "unknown"):
            cmp_profiles.select_profile("cmp100", [card()])

    def test_detection_reads_subsystem_without_changing_tensor_allowlist(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "0000:01:00.0"
            path.mkdir()
            for name, value in {
                "vendor": "0x10de",
                "device": "0x1e09",
                "class": "0x030200",
                "subsystem_vendor": "0x1462",
                "subsystem_device": "0x371f",
            }.items():
                (path / name).write_text(value)
            device = nvidia_devices(Path(tmp))[0]
            self.assertEqual(device["subsystem"], "1462:371f")
            self.assertEqual(device["name"], "CMP 50HX")
            self.assertEqual(device["profile"], "")

    def test_catalog_distinguishes_ready_unknown_and_research(self):
        ready = unlocks.catalog([card()], include_all=True)
        self.assertTrue(ready["devices"][0]["installable"])
        self.assertIn("--gpu cmp90hx", ready["devices"][0]["control"])
        self.assertFalse(
            unlocks.catalog([card(subsystem="ffff:ffff")])["devices"][0]["installable"]
        )
        self.assertTrue(unlocks.catalog([card("1d84")])["devices"][0]["installable"])
        self.assertTrue(
            unlocks.catalog([card("1df4", "10de:12b8")])["devices"][0]["installable"]
        )
        for device in ("1df4", "20c2", "9999"):
            self.assertFalse(
                unlocks.catalog([card(device)])["devices"][0]["installable"]
            )
        self.assertTrue(all(not p["installable"] for p in ready["research_only"]))
        rendered = render_result(ready, color=False)
        self.assertIn("CMP 90HX", rendered)
        self.assertIn("610.43.03", rendered)
        self.assertNotIn("{'", rendered)
        turing = unlocks.catalog([card("1e09", "10de:1554")])["devices"][0]
        self.assertIn("FP16/INT8", turing["benchmark"])

    def test_source_selection_excludes_unrelated_patches_and_versions(self):
        root = PROJECT_ROOT
        spec = driver.load_source(root)
        for key in ("cmp40hx", "cmp50hx", "cmp90hx"):
            selected = driver.profile_source(spec, key)
            self.assertEqual(
                tuple(selected["sources"]), cmp_profiles.CMP_BY_KEY[key].versions
            )
            self.assertEqual(selected["copies"], {})
            self.assertTrue(
                all(name.startswith(key + "-") for name in selected["patches"])
            )
            self.assertFalse(
                any(
                    "p2p" in name or "2080ti" in name or "auto-pstate" in name
                    for name in selected["patches"]
                )
            )
        with self.assertRaisesRegex(HostError, "untracked"):
            driver.profile_source(
                {
                    **spec,
                    "profiles": {
                        "cmp40hx": {
                            "versions": ["610.57.04"],
                            "patches": ["../outside.patch"],
                        }
                    },
                },
                "cmp40hx",
            )
        with self.assertRaisesRegex(HostError, "not bundled"):
            driver.prepare_source(
                root, root / "must-not-be-created", "610.43.03", "cmp40hx"
            )

    def test_cross_family_reinstall_is_rejected_before_building(self):
        with (
            patch.object(driver, "preflight"),
            patch.object(driver, "recover"),
            patch.object(driver, "select_profile"),
            patch.object(
                driver,
                "load_state",
                return_value={"files": {"managed": "hash"}, "profile": "cmp50hx"},
            ),
            patch.object(driver, "prepare_source") as prepare,
        ):
            with self.assertRaisesRegex(HostError, "roll back"):
                driver.install(profile="cmp90hx")
        prepare.assert_not_called()

    def test_kernel_hook_preserves_selected_profile(self):
        state = {
            "checkout": "/owned/source",
            "bundle_id": "id",
            "profile": "cmp90hx",
            "kernels": {},
        }
        with (
            patch.object(sys, "argv", ["manager.pyz", "test-kernel"]),
            patch(
                "nvparadise.host.operation_lock", return_value=contextlib.nullcontext()
            ),
            patch.object(driver, "preflight"),
            patch.object(driver, "recover"),
            patch.object(driver, "load_state", return_value=state),
            patch.object(driver, "load_source"),
            patch.object(driver, "profile_source"),
            patch.object(driver, "installed_version", return_value="610.43.03"),
            patch.object(driver, "install") as install,
        ):
            self.assertEqual(driver.kernel_update(), 0)
        install.assert_called_once_with(
            Path("/owned/source"), ["test-kernel"], profile="cmp90hx"
        )

    def test_wrong_profile_modules_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "kernel-open").mkdir()
            for name in driver.CMP_MODULE_NAMES:
                (root / "kernel-open" / name).write_bytes(
                    b"SM-RECONFIG recoveredTPC NVPARADISE: CMP P2P NVreg_NVParadiseP2P"
                )

            def info(argv):
                return subprocess.CompletedProcess(
                    argv, 0, "610.43.03" if argv[2] == "version" else "kernel SMP", ""
                )

            with (
                patch.object(driver, "run", side_effect=info),
                self.assertRaisesRegex(HostError, "cmp90hx"),
            ):
                driver._verify_modules(root, "610.43.03", "kernel", "cmp90hx")

    def test_menu_and_system_wide_rollback_scope(self):
        for key, number in (("cmp40hx", "5"), ("cmp50hx", "4"), ("cmp90hx", "3")):
            with (
                patch("builtins.input", side_effect=["4", number, "1", "1"]),
                patch("nvparadise.console.menu_state.maintenance", return_value={}),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(
                    interactive_argv(), ["driver", "install", "--gpu", key]
                )
        parser = build_parser()
        self.assertTrue(parser.parse_args(["supported", "--all"]).all)
        with self.assertRaisesRegex(HostError, "system-wide"):
            command_driver(
                parser.parse_args(["driver", "rollback", "--gpu", "cmp90hx"])
            )

    def test_p2p_rejects_non_170_profile(self):
        with (
            patch.object(driver, "preflight"),
            patch.object(driver, "recover"),
            patch.object(driver, "load_state", return_value={"profile": "cmp50hx"}),
        ):
            with self.assertRaisesRegex(HostError, "only.*170HX"):
                p2p.set_enabled(True)


if __name__ == "__main__":
    unittest.main()
