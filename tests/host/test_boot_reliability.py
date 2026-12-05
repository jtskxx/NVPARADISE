"""Failure injection for image publication, backend upgrades and child cleanup."""

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from nvparadise import cmp_driver, host, initramfs, tensor
from nvparadise.files import write_json
from tests.fixtures.drivers import (
    CARD_A,
    CARD_B,
    PCI_A,
    PCI_B,
    CmpDriverFixture,
    TensorFixture,
)


class BootTransactionTests(TensorFixture, unittest.TestCase):
    def stale_image(self, payload):
        def extract(argv, **kwargs):
            result = self.extract_image(argv, **kwargs)
            loader = Path(argv[-1]) / "main/scripts/init-top/00-nvparadise-tensor"
            loader.write_bytes(payload)
            loader.chmod(0o755)
            return result

        return extract

    def test_successful_updater_with_old_target_list_cannot_commit(self):
        self.commit(self.blank_state(), {PCI_A: CARD_A})
        state = tensor.load_state(self.paths)
        old = self.paths.early.read_bytes()
        with (
            patch.object(tensor, "_trusted"),
            patch.object(tensor, "run", side_effect=self.successful_run),
            patch.object(initramfs, "run", side_effect=self.stale_image(old)),
        ):
            with self.assertRaisesRegex(host.HostError, "missing or stale contents"):
                tensor.commit_cards(state, {PCI_B: CARD_B}, self.paths)
        self.assertEqual(tensor.load_state(self.paths), state)
        self.assertFalse(self.paths.journal.exists())

    def test_last_disable_checks_loader_removal_and_rolls_back_stale_image(self):
        self.commit(self.blank_state(), {PCI_A: CARD_A})
        state = tensor.load_state(self.paths)
        old = self.paths.early.read_bytes()
        with (
            patch.object(tensor, "_trusted"),
            patch.object(tensor, "run", side_effect=self.successful_run),
            patch.object(initramfs, "run", side_effect=self.stale_image(old)),
        ):
            with self.assertRaisesRegex(
                host.HostError, "still contains disabled loader"
            ):
                tensor.commit_cards(state, {}, self.paths)
        self.assertEqual(tensor.load_state(self.paths), state)
        self.assertFalse(self.paths.journal.exists())

    def test_recovery_keeps_journal_until_restored_image_is_verified(self):
        with (
            patch.object(tensor, "_trusted"),
            patch.object(tensor, "run", side_effect=self.successful_run),
            patch.object(
                initramfs, "run", side_effect=self.stale_image(b"wrong loader")
            ),
        ):
            with self.assertRaisesRegex(host.HostError, "recovery is pending"):
                tensor.commit_cards(self.blank_state(), {PCI_A: CARD_A}, self.paths)
            self.assertTrue(self.paths.journal.exists())
            with self.assertRaisesRegex(
                host.HostError, "still contains disabled loader"
            ):
                tensor.recover_transaction(self.paths)
            self.assertTrue(self.paths.journal.exists())
        with (
            patch.object(tensor, "_trusted"),
            patch.object(tensor, "run", side_effect=self.successful_run),
        ):
            tensor.recover_transaction(self.paths)
        self.assertFalse(self.paths.journal.exists())

    def test_retry_after_backend_upgrade_requires_fresh_boot_receipt(self):
        saved_cards = {PCI_A: dict(CARD_A)}
        old = {"revision": "old", "modules": {"kernel": "old module"}}
        new = {"revision": "new", "modules": {"kernel": "new module"}}
        saved_cards[PCI_A]["backend_identity"] = hashlib.sha256(
            json.dumps(old, sort_keys=True).encode()
        ).hexdigest()
        write_json(self.paths.backend, old)
        with (
            patch.object(
                tensor,
                "ensure_backend",
                side_effect=lambda *args: write_json(self.paths.backend, new),
            ),
            patch.object(tensor, "boot_id", return_value="current"),
        ):
            first = copy.deepcopy(saved_cards)
            tensor._prepare_backends(first, self.paths)
            # Publication failed and rolled back the old state, but the DKMS
            # upgrade remains installed. A retry must retain the boot gate.
            retry = copy.deepcopy(saved_cards)
            tensor._prepare_backends(retry, self.paths)
            self.assertEqual(retry[PCI_A]["armed_boot_id"], "current")
            tensor._prepare_backends(retry, self.paths)
            self.assertEqual(retry, first)


class ImageContentsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def extract(self, argv, **kwargs):
        root = Path(argv[-1])
        root.mkdir()
        (root / "init").write_text("init")
        (root / "loader").write_bytes(b"old")
        (root / "udev").write_bytes(b"no prerequisite")
        return subprocess.CompletedProcess(argv, 0, "", "")

    def test_checks_bytes_permissions_order_and_disabled_dependencies(self):
        digest = hashlib.sha256(b"new").hexdigest()
        cases = [
            ({"expected": {"loader": digest}}, "stale contents"),
            ({"expected": {}, "executable": ("loader",)}, "non-executable"),
            (
                {"expected": {}, "contains": {"udev": b"required"}},
                "missing loader ordering",
            ),
            (
                {"expected": {}, "forbidden": {"udev": b"prerequisite"}},
                "disabled loader ordering",
            ),
        ]
        for arguments, error in cases:
            with (
                self.subTest(error=error),
                patch.object(initramfs, "run", side_effect=self.extract),
            ):
                with self.assertRaisesRegex(host.HostError, error):
                    initramfs.verify("test", **arguments)

    def test_image_links_cannot_resolve_to_the_live_host(self):
        (self.root / "usr/lib").mkdir(parents=True)
        (self.root / "lib").symlink_to("usr/lib")
        (self.root / "usr/lib/module").write_text("image module")
        self.assertTrue(initramfs.image_paths(self.root, "lib/module"))
        (self.root / "lib").unlink()
        (self.root / "lib").symlink_to("/usr/lib")
        with self.assertRaisesRegex(host.HostError, "escapes"):
            initramfs.image_paths(self.root, "lib/module")

    def test_symlinked_temporary_directory_is_not_an_escape(self):
        real = self.root / "real"
        (real / "usr/lib").mkdir(parents=True)
        (real / "usr/lib/module").write_text("image module")
        (self.root / "link").symlink_to(real)
        self.assertEqual(
            len(initramfs.image_paths(self.root / "link", "lib/module")), 1
        )

    def test_installed_module_must_have_expected_version_and_kernel(self):
        for version, kernel, passes in [
            ("1.0", "6.1 SMP", True),
            ("old", "6.1 SMP", False),
            ("1.0", "other SMP", False),
            ("1.0", "", False),
        ]:
            with (
                self.subTest(version=version, kernel=kernel),
                patch.object(
                    tensor,
                    "run",
                    side_effect=[
                        subprocess.CompletedProcess([], 0, version, ""),
                        subprocess.CompletedProcess([], 0, kernel, ""),
                    ],
                ),
            ):
                if passes:
                    tensor._verify_module_identity(Path("module.ko"), "6.1", "1.0")
                else:
                    with self.assertRaisesRegex(
                        host.HostError, "version/kernel mismatch"
                    ):
                        tensor._verify_module_identity(Path("module.ko"), "6.1", "1.0")

    def test_timeout_stops_child_before_it_can_overwrite_rollback(self):
        marker = self.root / "late-write"
        child = f"import time; from pathlib import Path; time.sleep(0.5); Path({str(marker)!r}).touch()"
        parent = f"import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',{child!r}]); print('started',flush=True); time.sleep(10)"
        started = time.monotonic()
        with self.assertRaises(host.HostError):
            host.run([sys.executable, "-c", parent], timeout=0.15)
        self.assertLess(time.monotonic() - started, 3)
        time.sleep(0.65)
        self.assertFalse(marker.exists())


class DriverImageTests(CmpDriverFixture, unittest.TestCase):
    def test_stale_module_or_ecc_setting_cannot_complete_a_refresh(self):
        selected = self.paths.modules / "kernel/updates/cmpunlocker/nvidia.ko"
        selected.parent.mkdir(parents=True)
        selected.write_bytes(b"new driver")
        self.paths.ecc_config.write_bytes(b"options nvidia NVreg_NVParadiseECC=1\n")

        def run(argv, **kwargs):
            if argv[0] == "modinfo":
                return subprocess.CompletedProcess(
                    argv, 0 if argv[-1] == "nvidia" else 1, str(selected), ""
                )
            return subprocess.CompletedProcess(argv, 0, "", "")

        mode = "module"

        def extract(argv, **kwargs):
            root = Path(argv[-1])
            (root / "lib/modules/kernel/updates/old").mkdir(parents=True)
            (root / "init").write_text("init")
            (root / "lib/modules/kernel/updates/old/nvidia.ko").write_bytes(
                b"old driver" if mode == "module" else b"new driver"
            )
            config = root / "etc/modprobe.d" / self.paths.ecc_config.name
            config.parent.mkdir(parents=True)
            config.write_bytes(
                b"old setting" if mode == "ecc" else self.paths.ecc_config.read_bytes()
            )
            return subprocess.CompletedProcess(argv, 0, "", "")

        with (
            patch.object(cmp_driver, "trusted"),
            patch.object(cmp_driver, "run", side_effect=run),
            patch.object(initramfs, "run", side_effect=extract),
        ):
            for mode, error in [
                ("module", "stale driver module"),
                ("ecc", "stale contents"),
            ]:
                with (
                    self.subTest(mode=mode),
                    self.assertRaisesRegex(host.HostError, error),
                ):
                    cmp_driver._refresh(["kernel"], self.paths)
            mode = "correct"
            cmp_driver._refresh(["kernel"], self.paths)
