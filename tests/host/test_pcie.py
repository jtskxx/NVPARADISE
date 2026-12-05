import subprocess
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

from nvparadise import cmp_driver as driver
from nvparadise import pcie
from nvparadise.files import write_json
from nvparadise.host import HostError

CARD = {"device": "1e09", "subsystem": "10de:1554", "pci": "0000:05:00.0"}


class PCIeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.paths = driver.DriverPaths(
            **{f.name: self.root / f.name for f in fields(driver.DriverPaths)}
        )
        self.state = driver.load_state(self.paths)
        self.state.update(
            profile="cmp50hx",
            version=pcie.VERSION,
            kernels={
                "test": {
                    "profile": "cmp50hx",
                    "version": pcie.VERSION,
                    "pcie_plx_gen2": "available-default-off",
                }
            },
        )
        write_json(self.paths.state, self.state)

    def host(self):
        stack = ExitStack()
        for name in ("trusted", "preflight", "_refresh"):
            stack.enter_context(patch.object(driver, name))
        stack.enter_context(patch.object(driver, "needs_reboot", return_value=False))
        stack.enter_context(patch.object(driver, "boot_kernels", return_value=["test"]))
        stack.enter_context(
            patch.object(driver, "installed_version", return_value=pcie.VERSION)
        )
        stack.enter_context(patch.object(pcie, "nvidia_devices", return_value=[CARD]))
        stack.enter_context(
            patch.object(pcie, "inventory", return_value=[{**CARD, "eligible": True}])
        )
        stack.enter_context(patch.object(pcie, "boot_id", return_value="boot-one"))

        def showconfig(argv):
            self.assertEqual(argv, ["modprobe", "--showconfig"])
            text = (
                f"options nvidia {pcie.PARAMETER}=1\n"
                if self.paths.pcie_config.exists()
                else ""
            )
            return subprocess.CompletedProcess(argv, 0, text, "")

        stack.enter_context(patch.object(pcie, "run", side_effect=showconfig))
        return stack

    def test_enable_disable_and_rollback_keep_ownership(self):
        with self.host():
            report = pcie.set_enabled(True, self.paths)
            self.assertTrue(report["reboot_required"])
            self.assertFalse(report["hardware_qualified"])
            self.assertIn(pcie.PARAMETER, self.paths.pcie_config.read_text())
            state = driver.load_state(self.paths)
            self.assertTrue(state["pcie_plx_gen2"])
            self.assertIn(str(self.paths.pcie_config), state["originals"])
            self.assertIn(str(self.paths.pcie_config), state["files"])
            pcie.set_enabled(False, self.paths)
            self.assertFalse(self.paths.pcie_config.exists())
            self.assertFalse(driver.load_state(self.paths)["pcie_plx_gen2"])
            pcie.set_enabled(True, self.paths)
            driver.rollback(self.paths)
            self.assertFalse(self.paths.pcie_config.exists())
            self.assertFalse(driver.load_state(self.paths)["files"])

    def test_config_readback_and_initramfs_failures_restore_previous_setting(self):
        with self.host(), patch.object(pcie, "_options", side_effect=[[], []]):
            with self.assertRaisesRegex(HostError, "readback"):
                pcie.set_enabled(True, self.paths)
        self.assertFalse(self.paths.pcie_config.exists())
        self.assertEqual(driver.load_state(self.paths), self.state)
        self.assertFalse(self.paths.journal.exists())
        with (
            self.host(),
            patch.object(
                driver, "_refresh", side_effect=[HostError("initramfs failed"), None]
            ),
        ):
            with self.assertRaisesRegex(HostError, "initramfs"):
                pcie.set_enabled(True, self.paths)
        self.assertFalse(self.paths.pcie_config.exists())
        self.assertEqual(driver.load_state(self.paths), self.state)

    def test_unmanaged_option_and_unknown_board_are_rejected(self):
        for enabled in (True, False):
            with (
                self.host(),
                patch.object(
                    pcie,
                    "_options",
                    return_value=[f"options nvidia {pcie.PARAMETER}=1"],
                ),
            ):
                with self.assertRaisesRegex(HostError, "outside"):
                    pcie.set_enabled(enabled, self.paths)
        with (
            self.host(),
            patch.object(
                pcie,
                "nvidia_devices",
                return_value=[{**CARD, "subsystem": "ffff:ffff"}],
            ),
        ):
            with self.assertRaisesRegex(HostError, "unsupported subsystem"):
                pcie.set_enabled(True, self.paths)
        with (
            self.host(),
            patch.object(pcie, "inventory", return_value=[{**CARD, "eligible": False}]),
        ):
            with self.assertRaisesRegex(HostError, "PEX8747"):
                pcie.set_enabled(True, self.paths)

    def test_old_build_missing_kernel_and_userspace_mismatch_are_rejected(self):
        self.state["kernels"]["test"].pop("pcie_plx_gen2")
        write_json(self.paths.state, self.state)
        with self.host(), self.assertRaisesRegex(HostError, "rebuild"):
            pcie.set_enabled(True, self.paths)
        self.state["kernels"]["test"]["pcie_plx_gen2"] = "available-default-off"
        write_json(self.paths.state, self.state)
        with (
            self.host(),
            patch.object(driver, "boot_kernels", return_value=["test", "other"]),
        ):
            with self.assertRaisesRegex(HostError, "every boot kernel"):
                pcie.set_enabled(True, self.paths)
        with (
            self.host(),
            patch.object(
                driver, "installed_version", side_effect=HostError("userspace mismatch")
            ),
        ):
            with self.assertRaisesRegex(HostError, "userspace"):
                pcie.set_enabled(True, self.paths)

    def test_disable_remains_available_after_capability_metadata_is_lost(self):
        with self.host():
            pcie.set_enabled(True, self.paths)
            state = driver.load_state(self.paths)
            state["kernels"]["test"].pop("pcie_plx_gen2")
            write_json(self.paths.state, state)
            pcie.set_enabled(False, self.paths)
            self.assertFalse(self.paths.pcie_config.exists())

    def test_status_separates_live_request_link_observation_and_qualification(self):
        with self.host():
            pcie.set_enabled(True, self.paths)
            with patch.object(pcie, "live_requested", return_value=True):
                report = pcie.status(self.paths)
                self.assertTrue(report["reboot_required"])
                self.assertFalse(report["hardware_qualified"])
                self.assertTrue(report["live_requested"])
                with patch.object(pcie, "boot_id", return_value="boot-two"):
                    self.assertFalse(pcie.status(self.paths)["reboot_required"])

    def test_inventory_requires_immediate_exact_bridge_and_keeps_observations(self):
        sysfs = self.root / "sysfs"
        sysfs.mkdir()
        parent = self.root / "devices/0000:04:00.0"
        endpoint = parent / CARD["pci"]
        endpoint.mkdir(parents=True)
        (sysfs / CARD["pci"]).symlink_to(endpoint)
        for name, value in {
            "vendor": "0x10b5",
            "device": "0x8747",
            "class": "0x060400",
        }.items():
            (parent / name).write_text(value)
        (endpoint / "current_link_speed").write_text("5.0 GT/s PCIe")
        (endpoint / "current_link_width").write_text("16")
        result = pcie.inventory([CARD], sysfs)[0]
        self.assertTrue(result["eligible"])
        self.assertEqual(result["upstream"], parent.name)
        self.assertEqual(result["link_speed"], "5.0 GT/s PCIe")
        (parent / "device").write_text("0x8748")
        self.assertFalse(pcie.inventory([CARD], sysfs)[0]["eligible"])


if __name__ == "__main__":
    unittest.main()
