"""Pinned FBR preparation and selected-card invocation use offline fixtures."""

import hashlib
import io
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from nvparadise import fbr_tuning as fbr
from nvparadise.host import HostError

PCI = "0000:01:00.0"
CARD = {
    "pci": PCI,
    "vendor": "10de",
    "device": "1db1",
    "driver": "nvidia",
    "name": "Tesla V100-SXM2-16GB",
}


def outcome(code=0, **flags):
    return {
        "returncode": code,
        "stdout": "agent output\n",
        "stderr": "",
        "timed_out": False,
        "interrupted": False,
        "forced_kill": False,
        **flags,
    }


class FbrTuningTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        temporary = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.root = Path(temporary) / "fbr"
        self.payloads = {
            "v100-unlock": b"offline agent fixture",
            "LICENSE": b"offline license fixture",
            "NOTICE": b"offline notice fixture",
        }
        assets = {
            name: {
                "url": "https://example.invalid/" + name,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "mode": 0o755 if name == "v100-unlock" else 0o644,
            }
            for name, payload in self.payloads.items()
        }
        self.stack.enter_context(patch.object(fbr, "ASSETS", assets))
        self.stack.enter_context(patch.object(fbr, "require_root"))
        self.stack.enter_context(patch.object(fbr.cmp_driver, "trusted"))
        self.stack.enter_context(
            patch.object(fbr.platform, "system", return_value="Linux")
        )
        self.stack.enter_context(
            patch.object(fbr.platform, "machine", return_value="x86_64")
        )
        self.stack.enter_context(
            patch.object(fbr, "nvidia_devices", return_value=[CARD])
        )
        self.idle = self.stack.enter_context(
            patch.object(fbr, "require_no_gpu_workloads")
        )
        self.stack.enter_context(
            patch.object(
                fbr.tuning_runtime, "trusted_executable", side_effect=lambda path: path
            )
        )
        self.download = self.stack.enter_context(
            patch.object(
                fbr.urllib.request,
                "urlopen",
                side_effect=lambda url, **_: io.BytesIO(
                    self.payloads[url.rsplit("/", 1)[1]]
                ),
            )
        )
        self.run = self.stack.enter_context(
            patch.object(fbr.tuning_runtime, "run", return_value=outcome())
        )

    def test_prepare_verifies_assets_and_reuses_the_complete_installation(self):
        report = fbr.prepare(root=self.root)
        self.assertTrue(report["passed"])
        for name, payload in self.payloads.items():
            self.assertEqual((self.root / name).read_bytes(), payload)
        self.assertEqual((self.root / "v100-unlock").stat().st_mode & 0o777, 0o755)
        self.assertEqual(self.download.call_count, 3)
        fbr.prepare(root=self.root)
        self.assertEqual(self.download.call_count, 3)
        (self.root / "v100-unlock").chmod(0o644)
        fbr.prepare(root=self.root)
        self.assertEqual(self.download.call_count, 3)
        self.assertEqual((self.root / "v100-unlock").stat().st_mode & 0o777, 0o755)
        self.run.assert_not_called()

    def test_bad_download_cannot_create_a_partial_installation(self):
        self.payloads["NOTICE"] = b"wrong notice"
        with self.assertRaisesRegex(HostError, "checksum"):
            fbr.prepare(root=self.root)
        self.assertFalse(self.root.exists())
        self.run.assert_not_called()

    def test_missing_or_modified_assets_cannot_execute(self):
        fbr.prepare(root=self.root)
        (self.root / "NOTICE").unlink()
        with self.assertRaisesRegex(HostError, "Prepare the pinned"):
            fbr.execute("status", PCI, root=self.root)
        fbr.prepare(root=self.root)
        (self.root / "v100-unlock").write_bytes(b"modified")
        with self.assertRaisesRegex(HostError, "checksum changed"):
            fbr.execute("apply", PCI, root=self.root)
        self.run.assert_not_called()

    def test_selected_card_and_explicit_options_reach_the_agent(self):
        fbr.prepare(root=self.root)
        report = fbr.execute("apply", "01:00.0", sprint=True, root=self.root)
        self.assertEqual(report["state"], "applied")
        self.run.assert_called_once_with(
            [str(self.root / "v100-unlock"), "apply", "--card", PCI, "--sprint"],
            timeout=120,
        )
        self.idle.assert_called_once()
        self.idle.reset_mock()
        report = fbr.execute("restore", PCI, dry_run=True, root=self.root)
        self.assertEqual(report["state"], "dry-run")
        self.assertIn("--dry-run", self.run.call_args.args[0])
        self.idle.assert_not_called()
        report = fbr.execute("status", PCI, root=self.root)
        self.assertEqual(report["state"], "observed")
        self.idle.assert_not_called()

    def test_cmp100_and_driverless_v100_are_rejected(self):
        for changes in ({"device": "1d84"}, {"driver": "vfio-pci"}, {"vendor": "ffff"}):
            with (
                self.subTest(changes=changes),
                patch.object(fbr, "nvidia_devices", return_value=[{**CARD, **changes}]),
                self.assertRaisesRegex(HostError, "select a Tesla V100"),
            ):
                fbr.execute("apply", PCI, root=self.root)
        self.run.assert_not_called()

    def test_failure_and_cancellation_preserve_recovery_state(self):
        fbr.prepare(root=self.root)
        for result, state in (
            (outcome(2), "refused"),
            (outcome(3), "rolled-back"),
            (outcome(4), "unknown"),
            (outcome(1), "unknown"),
            (outcome(0, interrupted=True), "unknown"),
            (outcome(3, timed_out=True), "rolled-back"),
            (outcome(3, interrupted=True, forced_kill=True), "unknown"),
        ):
            with self.subTest(result=result):
                self.run.return_value = result
                report = fbr.execute("apply", PCI, root=self.root)
                self.assertFalse(report["passed"])
                self.assertEqual(report["state"], state)
                self.assertTrue(report["recovery"])
                self.assertEqual(report["output"], "agent output")

    def test_read_only_failures_do_not_request_hardware_recovery(self):
        fbr.prepare(root=self.root)
        for action, dry_run in (("status", False), ("apply", True), ("restore", True)):
            for result in (
                outcome(1),
                outcome(3),
                outcome(4),
                outcome(0, interrupted=True),
                outcome(3, timed_out=True),
                outcome(-9, forced_kill=True),
            ):
                with self.subTest(action=action, result=result):
                    self.run.return_value = result
                    report = fbr.execute(action, PCI, dry_run=dry_run, root=self.root)
                    self.assertFalse(report["passed"])
                    self.assertEqual(report["state"], "read-failed")
                    self.assertIn("read-only inspection failed", report["recovery"])
                    self.assertNotIn("power", report["recovery"])
        self.idle.assert_not_called()

    def test_invalid_actions_and_flags_fail_before_running_the_agent(self):
        for action, flags in (
            ("unknown", {}),
            ("restore", {"sprint": True}),
            ("status", {"dry_run": True}),
        ):
            with self.subTest(action=action, flags=flags), self.assertRaises(HostError):
                fbr.execute(action, PCI, root=self.root, **flags)
        self.run.assert_not_called()
