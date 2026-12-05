"""Qualify the laptop path using fake sysfs and mocked PCI/unlock functions."""

import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from nvparadise import gpu_profiles, rig_unlock, tensor, tensor_mobile, unlocks
from nvparadise.host import HostError
from tests import requires_build_inputs
from tests.fixtures.drivers import CARD_A, PCI_A, PCI_B, TensorFixture

# Representative DMI strings, not claimed to be captured from the upstream
# author's machine. The production path records actual strings before arming.
DMI = {
    "sys_vendor": "HP",
    "product_name": "OMEN by HP Gaming Laptop 16-k0xxx",
    "board_name": "8A4C",
    "bios_version": "test-BIOS",
}
RECORD = {
    "subsystem": tensor_mobile.SUBSYSTEM,
    "vbios": tensor_mobile.VBIOS,
    "dmi": DMI,
}
DEVICE = {
    "pci": PCI_B,
    "device": "24e0",
    "subsystem": tensor_mobile.SUBSYSTEM,
    "profile": tensor_mobile.PROFILE,
    "driver": "nvidia",
    "name": "HP Omen",
    "evidence": tensor_mobile.EVIDENCE,
}
CARD = {
    "profile": tensor_mobile.PROFILE,
    "device": "24e0",
    "platform": RECORD,
    "armed_boot_id": "previous",
}


class MobileTests(TensorFixture, unittest.TestCase):
    def identity(self):
        dmi = self.root / "dmi"
        dmi.mkdir()
        for key, value in DMI.items():
            (dmi / key).write_text(value)
        sysfs = self.root / "pci"
        for pci, device, subsystem in [
            (PCI_A, "2484", "1234:5678"),
            (PCI_B, "24e0", tensor_mobile.SUBSYSTEM),
        ]:
            path = sysfs / pci
            path.mkdir(parents=True)
            for name, value in {
                "vendor": "10de",
                "device": device,
                "class": "030000",
                "subsystem_vendor": subsystem[:4],
                "subsystem_device": subsystem[5:],
            }.items():
                (path / name).write_text("0x" + value)
        return sysfs, dmi

    def power(self):
        proc, sys = self.root / "proc", self.root / "sys"
        proc.mkdir()
        (proc / "cmdline").write_text("quiet " + tensor_mobile.POWER_OPTION)
        power = proc / "driver/nvidia/gpus" / PCI_B / "power"
        power.parent.mkdir(parents=True)
        power.write_text("Runtime D3 status:          Disabled\n")
        profile = sys / "firmware/acpi/platform_profile"
        profile.parent.mkdir(parents=True)
        profile.write_text("performance")
        ac = sys / "class/power_supply/AC"
        ac.mkdir(parents=True)
        (ac / "type").write_text("Mains")
        (ac / "online").write_text("1")
        return proc, sys

    def test_detection_requires_subsystem_and_nonempty_hp_omen_identity(self):
        sysfs, dmi = self.identity()
        self.assertNotIn("24e0", gpu_profiles.PROFILES_BY_ID)
        self.assertTrue(gpu_profiles.PROFILES_BY_KEY[tensor_mobile.PROFILE].manual_only)
        self.assertEqual(
            [d["profile"] for d in gpu_profiles.tensor_devices(sysfs, dmi_root=dmi)],
            ["rtx3070", tensor_mobile.PROFILE],
        )
        for path in [
            sysfs / PCI_B / "subsystem_device",
            dmi / "product_name",
            dmi / "bios_version",
        ]:
            before = path.read_text()
            path.write_text("" if path.name == "bios_version" else "wrong")
            self.assertEqual(
                [
                    d["profile"]
                    for d in gpu_profiles.tensor_devices(sysfs, dmi_root=dmi)
                ],
                ["rtx3070"],
            )
            path.write_text(before)

    def test_device_inventory_imports_in_isolated_minimal_manager_bundle(self):
        package = self.root / "nvparadise"
        package.mkdir()
        (package / "__init__.py").touch()
        (package / "gpu_profiles.py").write_bytes(
            Path(gpu_profiles.__file__).read_bytes()
        )
        shutil.copytree(
            Path(gpu_profiles.__file__).with_name("gpus"),
            package / "gpus",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        script = (
            "import sys; sys.path.insert(0, " + repr(str(self.root)) + "); "
            "from nvparadise import gpu_profiles; "
            "assert 'nvparadise.tensor_mobile' not in sys.modules; "
            "assert gpu_profiles.PROFILES_BY_KEY[gpu_profiles.OMEN_PROFILE].manual_only"
        )
        subprocess.run(
            [sys.executable, "-I", "-S", "-c", script],
            cwd=self.root,
            check=True,
            capture_output=True,
        )

    def test_qualification_checks_measured_vbios_power_policy_ac_and_performance(self):
        _, dmi = self.identity()
        proc, sys = self.power()

        def qualify():
            return tensor_mobile.qualify(
                DEVICE, dmi_root=dmi, proc_root=proc, sys_root=sys
            )

        with patch.object(
            tensor_mobile,
            "run",
            return_value=subprocess.CompletedProcess(
                [], 0, tensor_mobile.VBIOS + "\n", ""
            ),
        ) as run:
            self.assertEqual(qualify(), RECORD)
            self.assertEqual(run.call_args.args[0][2], PCI_B)
            changes = [
                (proc / "cmdline", "quiet", "persistent boot option"),
                (
                    proc / "cmdline",
                    tensor_mobile.POWER_OPTION + " " + tensor_mobile.POWER_OPTION,
                    "persistent boot option",
                ),
                (
                    proc / "driver/nvidia/gpus" / PCI_B / "power",
                    "Runtime D3 status: Enabled",
                    "Runtime D3",
                ),
                (sys / "class/power_supply/AC/online", "0", "AC power"),
                (sys / "firmware/acpi/platform_profile", "balanced", "performance"),
            ]
            for path, value, error in changes:
                before = path.read_text()
                path.write_text(value)
                with (
                    self.subTest(path=path, value=value),
                    self.assertRaisesRegex(HostError, error),
                ):
                    qualify()
                path.write_text(before)
            run.return_value.stdout = "94.04.7C.00.11"
            with self.assertRaisesRegex(HostError, "VBIOS"):
                qualify()

    def test_boot_guard_skips_changed_laptop_but_preserves_desktop_and_rescue(self):
        sysfs, dmi = self.identity()
        proc, sys = self.power()
        capture = self.root / "captured"
        binary = self.root / "modprobe"
        binary.write_text(f'#!/bin/sh\nprintf "%s\\n" "$*" >> "{capture}"\n')
        binary.chmod(0o755)
        rendered = tensor.render_boot_files({PCI_A: CARD_A, PCI_B: CARD}, self.paths)
        self.assertIn(b"manual_add_modules ac", rendered[self.paths.hook])
        script = self.root / "early.sh"
        script.write_text(
            rendered[self.paths.early]
            .decode()
            .replace("/sys/bus/pci/devices", str(sysfs))
            .replace("/sys/class/dmi/id", str(dmi))
            .replace("/sys/class/power_supply", str(sys / "class/power_supply"))
            .replace(
                "/sys/firmware/acpi/platform_profile",
                str(sys / "firmware/acpi/platform_profile"),
            )
            .replace("/proc/cmdline", str(proc / "cmdline"))
            .replace("/dev/kmsg", str(self.root / "kmsg"))
        )
        env = {**os.environ, "PATH": str(self.root) + ":" + os.environ["PATH"]}

        def boot():
            capture.unlink(missing_ok=True)
            subprocess.run(["sh", str(script)], env=env, check=True)
            return capture.read_text().splitlines() if capture.exists() else []

        self.assertEqual(
            boot(),
            [
                "ac",
                "hp_wmi",
                f"gpu_unlock targets={PCI_A}",
                f"{tensor_mobile.MODULE} targets={PCI_B}",
            ],
        )
        # Firmware often pads DMI strings; the guard trims them like dmi_identity().
        for field in tensor_mobile.DMI_FIELDS:
            (dmi / field).write_text(f"  {DMI[field]} \n")
        self.assertIn(f"{tensor_mobile.MODULE} targets={PCI_B}", boot())
        for field in tensor_mobile.DMI_FIELDS:
            (dmi / field).write_text(DMI[field])
        checks = [(dmi / field, "changed") for field in tensor_mobile.DMI_FIELDS]
        checks += [
            (sysfs / PCI_B / "subsystem_device", "0x0001"),
            (sys / "class/power_supply/AC/online", "0"),
            (sys / "firmware/acpi/platform_profile", "balanced"),
            (proc / "cmdline", "quiet"),
            (
                proc / "cmdline",
                tensor_mobile.POWER_OPTION
                + " nvidia.NVreg_DynamicPowerManagement=0x02",
            ),
        ]
        for path, value in checks:
            before = path.read_text()
            path.write_text(value)
            with self.subTest(path=path):
                self.assertEqual(
                    boot(), ["ac", "hp_wmi", f"gpu_unlock targets={PCI_A}"]
                )
            path.write_text(before)
        (proc / "cmdline").write_text(
            tensor_mobile.POWER_OPTION + " nvparadise.tensor=off"
        )
        self.assertEqual(boot(), [])

    def test_platform_record_is_required_and_shell_values_are_quoted(self):
        for record in [
            None,
            {},
            {**RECORD, "vbios": "wrong"},
            {**RECORD, "dmi": {**DMI, "bios_version": "bad\nvalue"}},
        ]:
            with (
                self.subTest(record=record),
                self.assertRaisesRegex(HostError, "platform identity"),
            ):
                tensor.render_boot_files(
                    {PCI_B: {**CARD, "platform": record}}, self.paths
                )
        unusual = {**RECORD, "dmi": {**DMI, "bios_version": "one'$(false)"}}
        guard = tensor_mobile.boot_guard(PCI_B, unusual)
        self.assertIn("'one'\"'\"'$(false)'", guard)

    def test_explicit_enable_persists_and_rechecks_platform_before_commit(self):
        with (
            patch.object(tensor, "_preflight"),
            patch.object(tensor, "select_device", return_value=DEVICE),
            patch.object(tensor, "_validate_managed"),
            patch.object(tensor, "_prepare_backends"),
            patch.object(tensor, "commit_cards") as commit,
            patch.object(tensor_mobile, "qualify", return_value=RECORD) as qualify,
        ):
            tensor.enable(tensor_mobile.PROFILE, PCI_B, self.paths)
            self.assertEqual(commit.call_args.args[1][PCI_B]["platform"], RECORD)
            self.assertEqual(qualify.call_count, 2)
            qualify.side_effect = [
                RECORD,
                {**RECORD, "dmi": {**DMI, "bios_version": "changed"}},
            ]
            commit.reset_mock()
            with self.assertRaisesRegex(HostError, "identity changed"):
                tensor.enable(tensor_mobile.PROFILE, PCI_B, self.paths)
            commit.assert_not_called()

    def test_bulk_staging_refuses_laptop_even_if_forged_into_plan(self):
        with (
            patch.object(tensor, "_preflight"),
            patch.object(tensor, "_validate_managed"),
            patch.object(tensor, "tensor_devices", return_value=[DEVICE]),
            patch.object(tensor, "_prepare_backends") as prepare,
        ):
            with self.assertRaisesRegex(HostError, "explicit per-card"):
                tensor.prepare_enable_many([DEVICE], self.paths)
            prepare.assert_not_called()
        with (
            patch.object(tensor, "load_state", return_value=self.blank_state()),
            patch.object(
                rig_unlock.cmp_driver, "load_state", return_value={"files": {}}
            ),
            patch.object(
                rig_unlock.cmp100, "load_state", return_value={"enabled": False}
            ),
        ):
            plan = rig_unlock.plan([DEVICE], tensor_paths=self.paths)
        self.assertEqual(plan["tensor_targets"], [])
        self.assertEqual(plan["devices"][0]["action"], "skip")
        self.assertIn("explicit", plan["devices"][0]["reason"])
        catalog = unlocks.catalog([DEVICE])["devices"][0]
        self.assertTrue(catalog["manual_only"])
        self.assertIn(tensor_mobile.PROFILE, catalog["control"])

    @requires_build_inputs
    def test_mobile_backend_is_isolated_and_post_suspend_is_unverified(self):
        members = tensor.source_members("mobile")
        main = members["kernel/gpu_unlock/main.c"].decode()
        self.assertIn("static const bool resume = false;", main)
        self.assertNotIn("module_param(resume", main)
        self.assertIn(
            b"nvparadise-omen-unlock/610.43.03/",
            members["kernel/gpu_unlock/unlock_610.c"],
        )
        self.assertEqual(
            tensor._firmware_hashes(members),
            tensor._firmware_hashes(tensor.source_members()),
        )
        evidence = tensor.kernel_evidence(
            [
                f"pci {PCI_B}: {tensor_mobile.MODULE}: unlocked",
                "PM: suspend entry (deep)",
            ]
        )
        self.assertEqual(evidence[PCI_B], "Unverified after suspend/hibernation")
        self.commit(self.blank_state(), {PCI_A: CARD_A, PCI_B: CARD})
        self.commit(tensor.load_state(self.paths), {PCI_A: CARD_A})
        self.assertNotIn(tensor_mobile.MODULE, self.paths.early.read_text())
        self.assertIn("gpu_unlock", self.paths.early.read_text())

    @requires_build_inputs
    def test_adapted_c_dispatch_rejects_other_subsystems_all_and_resume(self):
        members = tensor.source_members("mobile")
        for name, payload in members.items():
            if name.startswith(("kernel/gpu_unlock/", "tests/main_shim/")):
                path = self.root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if name.endswith("compat.h"):
                    payload = payload.replace(
                        b"unsigned short vendor, device;",
                        b"unsigned short vendor, device, subsystem_vendor, subsystem_device;",
                    )
                path.write_bytes(payload)
        fixture = members["tests/test_main.c"].split(b"int main(void)", 1)[0]
        fixture = fixture.replace(b"\tresume = true;", b"")
        body = r"""
int main(void) {
    reset("0000:01:00.0,0000:02:00.0,0000:03:00.0");
    add("0000:01:00.0", 0x24e0, false);
    add("0000:02:00.0", 0x24e0, false);
    add("0000:03:00.0", 0x2484, false);
    devices[0].subsystem_vendor = devices[1].subsystem_vendor = 0x103c;
    devices[0].subsystem_device = 0x8a4c;
    devices[1].subsystem_device = 0x0001;
    boot();
    assert(fake.unlocks[0] == 1 && !fake.unlocks[1] && !fake.unlocks[2]);
    devices[0].driver = &nvidia_driver;
    notify(PM_POST_SUSPEND);
    assert(!fake.resumes[0]);
    shutdown();
    reset("all");
    assert(test_module_init() == -EINVAL && !fake.started);
    shutdown();
    return 0;
}
"""
        source = self.root / "tests/test_main.c"
        source.write_bytes(fixture + body.encode())
        binary = self.root / "mobile-dispatch"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unused-parameter",
                "-Wno-unused-function",
                "-Wno-unused-variable",
                "-Wno-sign-compare",
                "-pthread",
                "-I",
                str(self.root / "tests/main_shim"),
                str(source),
                "-o",
                str(binary),
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run([str(binary)], check=True, capture_output=True, timeout=15)


if __name__ == "__main__":
    unittest.main()
