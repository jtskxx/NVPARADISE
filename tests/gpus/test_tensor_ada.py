import contextlib
import hashlib
import io
import json
import os
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from nvparadise import tensor, tensor_ada
from nvparadise.gpu_profiles import PROFILES_BY_ID
from nvparadise.host import HostError
from tests import FIXTURES, requires_build_inputs
from tests.fixtures.drivers import AD102, CARD_A, PCI_A, PCI_B, TensorFixture

ADA = {"profile": "rtx4070tisuper", "device": "2705", "armed_boot_id": "previous"}


class AdaTests(TensorFixture, unittest.TestCase):
    def image_listing(self):
        return (
            super().image_listing()
            + "\n"
            + "\n".join(
                [
                    "lib/modules/test/updates/dkms/nvparadise_ada_unlock.ko.zst",
                    *[
                        f"usr/lib/firmware/{tensor_ada.FIRMWARE_PREFIX}/{name}"
                        for name in tensor._firmware_hashes(
                            tensor.source_members("ada")
                        )
                    ],
                ]
            )
        )

    @requires_build_inputs
    def test_adapted_c_module_enforces_exact_dispatch_and_experimental_guard(self):
        members = tensor.source_members("ada")
        for name, payload in members.items():
            if name.startswith(("kernel/gpu_unlock/", "tests/main_shim/")):
                path = self.root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
        fixture = members["tests/test_main.c"].split(b"int main(void)", 1)[0]
        fixture = fixture.replace(
            b"ad103_experimental = false;",
            b"ad103_experimental = false; rtx4090d_experimental = false;",
        )
        body = (FIXTURES / "tensor_ada_dispatch.c").read_bytes()
        source = self.root / "tests/test_main.c"
        source.write_bytes(fixture + body)
        binary = self.root / "dispatch"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unused-parameter",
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

    @requires_build_inputs
    def test_ada_archive_is_pinned_source_only_and_adaptation_is_restricted(self):
        members = tensor.source_members("ada")
        self.assertIn("licenses/GPL-2.0.txt", members)
        self.assertIn("firmware/NOTICE.md", members)
        self.assertFalse(any(name.endswith((".bin", ".ko")) for name in members))
        main = members["kernel/gpu_unlock/main.c"].decode()
        self.assertIn("\t0x2684,\n\t0x2584,\n};", main)
        self.assertNotIn("0x2206", main)
        self.assertIn("return *id->enabled;", main)
        self.assertIn("all || !listed(pci_name(pdev))", main)
        self.assertIn("nvparadise_ada_unlock: unlocked", main)
        for name in ("Kbuild", "dkms.conf"):
            self.assertIn(
                b"nvparadise_ada_unlock", members["kernel/gpu_unlock/" + name]
            )
        firmware = members["kernel/gpu_unlock/unlock_610.c"]
        self.assertNotIn(b'"gpu-unlock/610.43.03/', firmware)
        self.assertIn(tensor_ada.FIRMWARE_PREFIX.encode(), firmware)
        hashes = tensor._firmware_hashes(members)
        self.assertEqual(
            hashes["v67-ad102-610.43.03-four-plm.bin"],
            "44c36b2d6b3424e53e18f3e55db85c833655de071ce66ce42749588a4a7dc8cb",
        )
        with (
            patch.object(tensor_ada, "SOURCE_SHA256", "0" * 64),
            self.assertRaisesRegex(HostError, "checksum"),
        ):
            tensor.source_members("ada")

    def test_exact_ada_profile_allowlist(self):
        self.assertEqual(
            {
                device
                for device, profile in PROFILES_BY_ID.items()
                if profile.backend == "ada"
            },
            {
                "2684",
                "2584",
                *[
                    device
                    for device, _ in tensor_ada.TARGETS.values()
                    if device != "2702"
                ],
            },
        )
        for device in ("2757", "28a0", "28e0", "28e1", "2b85", "2c02"):
            self.assertNotIn(device, PROFILES_BY_ID)

    @requires_build_inputs
    def test_ada_payload_inventory_matches_its_manifest_without_legacy_alias(self):
        members = tensor.source_members("ada")
        payload = json.loads(members["firmware/ada-610.43.03.json"])["payload"]
        hashes = tensor._firmware_hashes(members)
        self.assertEqual(
            {name for name in hashes if name.startswith("v67-ad102-")},
            {payload["filename"]},
        )
        self.assertEqual(hashes[payload["filename"]], payload["sha256"])
        # Both namespaces now use the verified four-PLM payload.
        ad103 = tensor._firmware_hashes(tensor.source_members("ad103"))
        self.assertEqual(
            {name for name in ad103 if name.startswith("v67-ad102-")},
            {payload["filename"]},
        )

    def test_multiple_exact_ada_targets_share_backend_with_required_flags(self):
        for cards in ({PCI_A: AD102, PCI_B: ADA}, {PCI_A: ADA, PCI_B: ADA}):
            early = tensor.render_boot_files(cards, self.paths)[
                self.paths.early
            ].decode()
            self.assertIn("ad103_experimental=1", early)
            self.assertIn(PCI_A, early)
            self.assertIn(PCI_B, early)
            self.assertNotIn("targets=all", early)
        mixed = {PCI_A: ADA, PCI_B: {"profile": "rtx4060", "device": "2882"}}
        early = tensor.render_boot_files(mixed, self.paths)[self.paths.early].decode()
        self.assertIn("ad103_experimental=1 ad107_experimental=1", early)

    def test_mixed_boot_groups_targets_and_continues_after_ada_failure(self):
        rendered = tensor.render_boot_files({PCI_A: CARD_A, PCI_B: ADA}, self.paths)
        hook = rendered[self.paths.hook].decode()
        self.assertIn("manual_add_modules gpu_unlock", hook)
        self.assertIn("manual_add_modules nvparadise_ada_unlock", hook)
        sysfs = self.root / "sysfs"
        for pci, device in ((PCI_A, "2484"), (PCI_B, "2705")):
            (sysfs / pci).mkdir(parents=True)
            (sysfs / pci / "vendor").write_text("0x10de\n")
            (sysfs / pci / "device").write_text("0x" + device + "\n")
        cmdline = self.root / "cmdline"
        cmdline.write_text("quiet")
        capture = self.root / "captured"
        binary = self.root / "modprobe"
        binary.write_text(f'#!/bin/sh\nprintf "%s\\n" "$*" >> "{capture}"\nexit 1\n')
        binary.chmod(0o755)
        script = self.root / "early.sh"
        script.write_text(
            rendered[self.paths.early]
            .decode()
            .replace("/sys/bus/pci/devices", str(sysfs))
            .replace("/proc/cmdline", str(cmdline))
            .replace("/dev/kmsg", str(self.root / "kmsg"))
        )
        env = {**os.environ, "PATH": str(self.root) + ":" + os.environ["PATH"]}
        subprocess.run(["sh", str(script)], env=env, check=True)
        self.assertEqual(
            capture.read_text().splitlines(),
            [
                f"nvparadise_ada_unlock targets={PCI_B} ad103_experimental=1",
                f"gpu_unlock targets={PCI_A}",
            ],
        )
        capture.unlink()
        (sysfs / PCI_B / "device").write_text("0x2689\n")
        subprocess.run(["sh", str(script)], env=env, check=True)
        self.assertEqual(
            capture.read_text().splitlines(), [f"gpu_unlock targets={PCI_A}"]
        )
        capture.unlink()
        cmdline.write_text("nvparadise.tensor=off")
        subprocess.run(["sh", str(script)], env=env, check=True)
        self.assertFalse(capture.exists())

    def test_mixed_transaction_checks_both_modules_and_disable_retains_ampere(self):
        self.commit(self.blank_state(), {PCI_A: CARD_A, PCI_B: ADA})
        state = tensor.load_state(self.paths)
        self.assertEqual(
            state["backends"],
            {"ampere": tensor.UPSTREAM_REVISION, "ada": tensor_ada.REVISION},
        )
        self.commit(state, {PCI_A: CARD_A})
        self.assertNotIn("nvparadise_ada_unlock", self.paths.hook.read_text())
        self.assertIn("manual_add_modules gpu_unlock", self.paths.hook.read_text())
        self.assertEqual(tensor.load_state(self.paths)["cards"], {PCI_A: CARD_A})

    def test_missing_ada_firmware_rolls_back_mixed_configuration(self):
        self.commit(self.blank_state(), {PCI_A: CARD_A})
        state = tensor.load_state(self.paths)
        before = self.paths.early.read_bytes()
        with (
            patch.object(tensor, "_trusted"),
            patch.object(tensor, "_boot_kernels", return_value=["test"]),
            patch.object(tensor, "run", side_effect=self.successful_run),
            patch.object(
                tensor,
                "_image_payloads",
                side_effect=lambda kernel, cards: (
                    {"lib/firmware/missing-ada.bin": "0" * 64} if PCI_B in cards else {}
                ),
            ),
            self.assertRaisesRegex(HostError, "missing or stale contents"),
        ):
            tensor.commit_cards(state, {PCI_A: CARD_A, PCI_B: ADA}, self.paths)
        self.assertEqual(self.paths.early.read_bytes(), before)
        self.assertEqual(tensor.load_state(self.paths), state)
        self.assertFalse(self.paths.journal.exists())

    @requires_build_inputs
    def test_ada_backend_build_uses_separate_paths_and_receipt(self):
        members = tensor.source_members("ada")
        assets = {name: name.encode() for name in tensor._firmware_hashes(members)}
        (self.paths.cache_ada / "assets").mkdir(parents=True)
        for name, data in assets.items():
            (self.paths.cache_ada / "assets" / name).write_bytes(data)
        module = self.root / "module.ko"
        module.write_bytes(b"module")
        original_is_dir = Path.is_dir

        def is_dir(path):
            return (
                True
                if str(path) == "/lib/modules/6.1.0-test/build"
                else original_is_dir(path)
            )

        with (
            patch.object(tensor, "_trusted"),
            patch.object(tensor, "_boot_kernels", return_value=["6.1.0-test"]),
            patch.object(
                tensor,
                "_firmware_hashes",
                return_value={
                    name: hashlib.sha256(data).hexdigest()
                    for name, data in assets.items()
                },
            ),
            patch.object(tensor, "_module_path", return_value=module) as module_path,
            patch.object(tensor.shutil, "which", return_value="/usr/bin/tool"),
            patch.object(Path, "is_dir", is_dir),
            patch.object(
                tensor,
                "run",
                side_effect=lambda argv, **kwargs: subprocess.CompletedProcess(
                    argv,
                    0,
                    tensor_ada.VERSION
                    if argv[:3] == ["modinfo", "-F", "version"]
                    else "6.1.0-test SMP"
                    if argv[:3] == ["modinfo", "-F", "vermagic"]
                    else "",
                    "",
                ),
            ) as run,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            tensor.ensure_backend(self.paths, "ada")
            module_path.assert_called_with("6.1.0-test", "nvparadise_ada_unlock")
            self.assertIn(
                [
                    "dkms",
                    "install",
                    "-m",
                    "nvparadise-ada-unlock",
                    "-v",
                    tensor_ada.VERSION,
                    "-k",
                    "6.1.0-test",
                    "--force",
                ],
                [call.args[0] for call in run.call_args_list],
            )
            run.reset_mock()
            tensor.ensure_backend(self.paths, "ada")
            run.assert_not_called()
        self.assertFalse(self.paths.source.exists())
        self.assertFalse(self.paths.firmware.exists())
        self.assertFalse(self.paths.backend.exists())
        self.assertTrue(self.paths.backend_ada.is_file())

    def test_ada_boot_receipts_do_not_hide_failures(self):
        evidence = tensor.kernel_evidence(
            [
                f"pci {PCI_A}: gpu_unlock: unlocked",
                f"pci {PCI_B}: nvparadise_ada_unlock: unlocked",
            ]
        )
        self.assertEqual(evidence[PCI_B], "Boot unlock confirmed")
        evidence = tensor.kernel_evidence(
            [
                f"pci {PCI_B}: nvparadise_ada_unlock: unlocked",
                f"pci {PCI_B}: nvparadise_ada_unlock: unlock failed (-5)",
            ]
        )
        self.assertIn("failed", evidence[PCI_B])
