"""Exercise RTX 4070 Laptop platform admission and boot safeguards."""

import os
import shutil
import subprocess
import unittest
from unittest.mock import patch

from nvparadise import gpu_profiles, tensor, tensor_ada_laptop, unlocks
from nvparadise.host import HostError
from tests.fixtures.drivers import PCI_A, TensorFixture


class AdaLaptopTests(TensorFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.sysfs = self.root / "pci"
        self.dmi_root = self.root / "dmi"
        self.proc_root = self.root / "proc"
        self.sys_root = self.root / "sys"

    def platform(self, device="2820"):
        dmi = (
            {
                "sys_vendor": "Micro-Star International Co., Ltd.",
                "product_name": "Katana 15 B13VGK",
                "board_name": "MS-1585",
                "bios_version": "E1585IMS.10A",
            }
            if device == "2820"
            else {
                "sys_vendor": "ASUSTeK COMPUTER INC.",
                "product_name": "ROG Zephyrus G16 GA605WI_GA605WI",
                "board_name": "GA605WI",
                "bios_version": "GA605WI.300",
            }
        )
        subsystem = "1462:1585" if device == "2820" else "1043:1e83"
        vbios = "95.06.15.40.2E" if device == "2820" else "95.06.31.40.0A"
        self.dmi_root.mkdir()
        for name, value in dmi.items():
            (self.dmi_root / name).write_text(value)
        path = self.sysfs / PCI_A
        path.mkdir(parents=True)
        for name, value in {
            "vendor": "10de",
            "device": device,
            "class": "030000",
            "subsystem_vendor": subsystem[:4],
            "subsystem_device": subsystem[5:],
        }.items():
            (path / name).write_text("0x" + value)
        self.proc_root.mkdir()
        (self.proc_root / "cmdline").write_text(tensor_ada_laptop.POWER_OPTION)
        power = self.proc_root / "driver/nvidia/gpus" / PCI_A / "power"
        power.parent.mkdir(parents=True)
        power.write_text("Runtime D3 status: Disabled\n")
        ac = self.sys_root / "class/power_supply/AC"
        ac.mkdir(parents=True)
        (ac / "type").write_text("Mains")
        (ac / "online").write_text("1")
        record = {"device": device, "subsystem": subsystem, "vbios": vbios, "dmi": dmi}
        detected = gpu_profiles.nvidia_devices(self.sysfs, dmi_root=self.dmi_root)
        self.assertEqual(detected[0]["profile"], tensor_ada_laptop.PROFILE)
        self.assertNotIn(device, gpu_profiles.PROFILES_BY_ID)
        return record, {**detected[0], "driver": "nvidia"}

    def test_platform_qualification_and_unmatched_variants(self):
        for device in ("2820", "2860"):
            with self.subTest(device=device):
                record, detected = self.platform(device)
                with patch.object(
                    tensor_ada_laptop,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        [], 0, record["vbios"] + "\n", ""
                    ),
                ):
                    self.assertEqual(
                        tensor_ada_laptop.qualify(
                            detected,
                            dmi_root=self.dmi_root,
                            proc_root=self.proc_root,
                            sys_root=self.sys_root,
                        ),
                        record,
                    )
                    catalog = unlocks.catalog([detected])["devices"][0]
                    self.assertTrue(catalog["installable"])
                    self.assertTrue(catalog["manual_only"])
                    self.assertEqual(catalog["profile"], tensor_ada_laptop.PROFILE)

                    (self.proc_root / "cmdline").write_text("quiet")
                    with self.assertRaisesRegex(HostError, "persistent boot option"):
                        tensor_ada_laptop.qualify(
                            detected,
                            dmi_root=self.dmi_root,
                            proc_root=self.proc_root,
                            sys_root=self.sys_root,
                        )
                    (self.proc_root / "cmdline").write_text(
                        tensor_ada_laptop.POWER_OPTION
                    )
                    (self.sys_root / "class/power_supply/AC/online").write_text("0")
                    with self.assertRaisesRegex(HostError, "AC power"):
                        tensor_ada_laptop.qualify(
                            detected,
                            dmi_root=self.dmi_root,
                            proc_root=self.proc_root,
                            sys_root=self.sys_root,
                        )
                self.assertRaises(
                    HostError,
                    tensor_ada_laptop.validate_record,
                    {**record, "device": "2860" if device == "2820" else "2820"},
                )
                if device == "2820":
                    with self.assertRaisesRegex(HostError, "platform identity"):
                        tensor_ada_laptop.validate_record(
                            {**record, "vbios": "95.06.15.40.2F"}
                        )
                with self.assertRaisesRegex(HostError, "explicit per-card"):
                    with (
                        patch.object(tensor, "_preflight"),
                        patch.object(tensor, "_validate_managed"),
                    ):
                        tensor.prepare_enable_many([detected], self.paths)
                for root in (self.sysfs, self.dmi_root, self.proc_root, self.sys_root):
                    shutil.rmtree(root)

    def test_saved_identity_controls_early_boot_target(self):
        record, _ = self.platform()
        card = {
            "profile": tensor_ada_laptop.PROFILE,
            "device": record["device"],
            "platform": record,
            "armed_boot_id": "earlier-boot",
        }
        rendered = tensor.render_boot_files({PCI_A: card}, self.paths)
        self.assertIn(b"manual_add_modules ac", rendered[self.paths.hook])
        self.assertNotIn(b"hp_wmi", rendered[self.paths.hook])
        capture = self.root / "captured"
        modprobe = self.root / "modprobe"
        modprobe.write_text(f'#!/bin/sh\nprintf "%s\\n" "$*" >> "{capture}"\n')
        modprobe.chmod(0o755)
        script = self.root / "early.sh"
        script.write_text(
            rendered[self.paths.early]
            .decode()
            .replace("/sys/bus/pci/devices", str(self.sysfs))
            .replace("/sys/class/dmi/id", str(self.dmi_root))
            .replace(
                "/sys/class/power_supply", str(self.sys_root / "class/power_supply")
            )
            .replace("/proc/cmdline", str(self.proc_root / "cmdline"))
            .replace("/dev/kmsg", str(self.root / "kmsg"))
        )
        environment = {**os.environ, "PATH": str(self.root) + ":" + os.environ["PATH"]}

        def boot():
            capture.unlink(missing_ok=True)
            subprocess.run(["sh", str(script)], env=environment, check=True)
            return capture.read_text().splitlines() if capture.exists() else []

        self.assertEqual(
            boot(),
            [
                "ac",
                f"nvparadise_ada_laptop_unlock targets={PCI_A} ad106_experimental=1",
            ],
        )
        (self.dmi_root / "product_name").write_text("Different laptop")
        self.assertEqual(boot(), ["ac"])
        (self.dmi_root / "product_name").write_text(record["dmi"]["product_name"])
        (self.proc_root / "cmdline").write_text("quiet")
        self.assertEqual(boot(), ["ac"])
        (self.proc_root / "cmdline").write_text(
            tensor_ada_laptop.POWER_OPTION + " nvparadise.tensor=off"
        )
        self.assertEqual(boot(), [])

    def test_manual_enable_saves_platform_and_rechecks_before_commit(self):
        record, detected = self.platform()
        with (
            patch.object(tensor, "_preflight"),
            patch.object(tensor, "select_device", return_value=detected),
            patch.object(tensor, "_validate_managed"),
            patch.object(tensor, "_prepare_backends"),
            patch.object(tensor, "commit_cards") as commit,
            patch.object(tensor_ada_laptop, "qualify", return_value=record) as qualify,
        ):
            tensor.enable(tensor_ada_laptop.PROFILE, PCI_A, self.paths)
            self.assertEqual(commit.call_args.args[1][PCI_A]["platform"], record)
            self.assertEqual(qualify.call_count, 2)
            qualify.side_effect = [
                record,
                {**record, "dmi": {**record["dmi"], "bios_version": "changed"}},
            ]
            commit.reset_mock()
            with self.assertRaisesRegex(HostError, "identity changed"):
                tensor.enable(tensor_ada_laptop.PROFILE, PCI_A, self.paths)
            commit.assert_not_called()
