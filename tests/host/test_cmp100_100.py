"""Pinned CMP 100-100 preparation and invocation use offline fixtures."""

import base64
import hashlib
import io
import struct
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from nvparadise import cmp100_100 as tool
from nvparadise.host import HostError

PCI = "0000:01:00.0"
CARD = {
    "pci": PCI,
    "vendor": "10de",
    "device": "15c2",
    "driver": "nvidia",
    "name": "NVIDIA CMP 100-100",
}


def static_elf() -> bytes:
    """A minimal x86-64 ELF with one PT_LOAD and no dynamic segment."""

    header = bytearray(64)
    header[0:4] = b"\x7fELF"
    header[4] = 2  # 64-bit
    header[5] = 1  # little endian
    header[6] = 1  # version
    struct.pack_into("<HHI", header, 16, 2, 0x3E, 1)  # EXEC, x86-64
    struct.pack_into("<Q", header, 32, 64)  # e_phoff
    struct.pack_into("<H", header, 54, 56)  # e_phentsize
    struct.pack_into("<H", header, 56, 1)  # e_phnum
    program = bytearray(56)
    struct.pack_into("<I", program, 0, 1)  # PT_LOAD
    return bytes(header) + bytes(program)


def outcome(code=0, **flags):
    return {
        "returncode": code,
        "stdout": "runner output\n",
        "stderr": "",
        "timed_out": False,
        "interrupted": False,
        "forced_kill": False,
        **flags,
    }


class Cmp100100Tests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        temporary = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.root = Path(temporary) / "cmp100-100"
        self.helper = static_elf()
        self.payloads = {
            tool.UPSTREAM_RUNNER: (
                "#!/usr/bin/env bash\n"
                "HELPER_SHA256='"
                + "a" * 64
                + "'\n__HELPER_B64_BEGIN__\n"
                + base64.encodebytes(b"upstream helper").decode()
                + "__HELPER_B64_END__\n"
            ).encode(),
            tool.HELPER_SOURCE: b"offline helper source fixture",
            "LICENSE": b"offline license fixture",
            "NOTICE.md": b"offline notice fixture",
        }
        assets = {
            name: {
                "url": "https://example.invalid/" + name,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "mode": 0o644,
            }
            for name, payload in self.payloads.items()
        }
        self.stack.enter_context(patch.object(tool, "ASSETS", assets))
        self.stack.enter_context(patch.object(tool, "require_root"))
        self.stack.enter_context(patch.object(tool.cmp_driver, "trusted"))
        self.stack.enter_context(
            patch.object(tool.platform, "system", return_value="Linux")
        )
        self.stack.enter_context(
            patch.object(tool.platform, "machine", return_value="x86_64")
        )
        self.stack.enter_context(
            patch.object(tool.shutil, "which", return_value="/usr/bin/gcc")
        )
        self.stack.enter_context(
            patch.object(tool, "nvidia_devices", return_value=[CARD])
        )
        self.idle = self.stack.enter_context(
            patch.object(tool, "require_no_gpu_workloads")
        )
        self.stack.enter_context(
            patch.object(
                tool.tuning_runtime, "trusted_executable", side_effect=lambda path: path
            )
        )
        self.download = self.stack.enter_context(
            patch.object(
                tool.urllib.request,
                "urlopen",
                side_effect=lambda url, **_: io.BytesIO(
                    self.payloads[url.rsplit("/", 1)[1]]
                ),
            )
        )

        def build(command, **_):
            Path(command[command.index("-o") + 1]).write_bytes(self.helper)
            return outcome()

        self.build = self.stack.enter_context(
            patch.object(tool, "run", side_effect=build)
        )
        self.run = self.stack.enter_context(
            patch.object(tool.tuning_runtime, "run", return_value=outcome())
        )

    def test_prepare_builds_and_splices_the_static_helper(self):
        report = tool.prepare(root=self.root)
        self.assertTrue(report["passed"])
        self.build.assert_called_once()
        runner = (self.root / tool.RUNNER).read_bytes()

        def without_helper(data: bytes) -> list[bytes]:
            lines = data.split(b"\n")
            begin = lines.index(b"__HELPER_B64_BEGIN__")
            end = lines.index(b"__HELPER_B64_END__")
            kept = lines[: begin + 1] + lines[end:]
            return [
                b"HELPER_SHA256=''" if line.startswith(b"HELPER_SHA256='") else line
                for line in kept
            ]

        # The controller outside the helper block and hash line is intact.
        self.assertEqual(
            without_helper(runner), without_helper(self.payloads[tool.UPSTREAM_RUNNER])
        )
        self.assertNotIn(base64.encodebytes(b"upstream helper"), runner)
        self.assertIn(base64.encodebytes(self.helper), runner)
        self.assertIn(
            f"HELPER_SHA256='{hashlib.sha256(self.helper).hexdigest()}'".encode(),
            runner,
        )
        self.assertEqual(runner.count(b"__HELPER_B64_BEGIN__"), 1)
        self.assertEqual((self.root / tool.RUNNER).stat().st_mode & 0o777, 0o755)
        self.assertEqual(self.download.call_count, 4)
        tool.prepare(root=self.root)
        self.assertEqual(self.download.call_count, 4)
        self.assertEqual(self.build.call_count, 2)
        self.run.assert_not_called()

    def test_missing_gcc_or_wrong_platform_cannot_prepare(self):
        with patch.object(tool.shutil, "which", return_value=None):
            with self.assertRaisesRegex(HostError, "GCC"):
                tool.prepare(root=self.root)
        with patch.object(tool.platform, "system", return_value="Darwin"):
            with self.assertRaisesRegex(HostError, "x86-64 Linux"):
                tool.prepare(root=self.root)
        self.assertFalse(self.root.exists())
        self.build.assert_not_called()
        self.run.assert_not_called()

    def test_a_dynamic_helper_build_is_refused(self):
        dynamic = bytearray(self.helper)
        struct.pack_into("<H", dynamic, 56, 2)  # two program headers
        program = bytearray(56)
        struct.pack_into("<I", program, 0, 2)  # PT_DYNAMIC
        self.helper = bytes(dynamic) + bytes(program)
        with self.assertRaisesRegex(HostError, "static ELF"):
            tool.prepare(root=self.root)
        self.assertFalse((self.root / tool.RUNNER).exists())
        self.run.assert_not_called()

    def test_bad_download_cannot_create_a_partial_installation(self):
        self.payloads["NOTICE.md"] = b"wrong notice"
        with self.assertRaisesRegex(HostError, "checksum"):
            tool.prepare(root=self.root)
        self.assertFalse(self.root.exists())
        self.run.assert_not_called()

    def test_missing_or_modified_inputs_cannot_execute(self):
        tool.prepare(root=self.root)
        (self.root / "LICENSE").unlink()
        with self.assertRaisesRegex(HostError, "Prepare the pinned"):
            tool.execute("check", PCI, root=self.root)
        tool.prepare(root=self.root)
        (self.root / tool.UPSTREAM_RUNNER).write_bytes(b"modified")
        with self.assertRaisesRegex(HostError, "checksum changed"):
            tool.execute("apply", PCI, root=self.root)
        tool.prepare(root=self.root)
        (self.root / tool.RUNNER).write_bytes(b"modified runner")
        with self.assertRaisesRegex(HostError, "runner changed"):
            tool.execute("apply", PCI, root=self.root)
        self.run.assert_not_called()

    def test_selected_card_and_default_scope_reach_the_runner(self):
        tool.prepare(root=self.root)
        report = tool.execute("apply", "01:00.0", root=self.root)
        self.assertEqual(report["state"], "applied")
        self.assertEqual(report["selected"], [PCI])
        self.run.assert_called_once_with(
            ["bash", str(self.root / tool.RUNNER), "--apply", PCI],
            timeout=600,
        )
        self.idle.assert_called_once()
        self.run.reset_mock()
        self.idle.reset_mock()
        report = tool.execute("check", root=self.root)
        self.assertEqual(report["state"], "checked")
        self.assertEqual(report["selected"], [PCI])
        self.run.assert_called_once_with(
            ["bash", str(self.root / tool.RUNNER), "--check"],
            timeout=120,
        )
        self.idle.assert_not_called()
        self.assertFalse(report["hardware_qualified"])

    def test_boot_actions_run_without_card_selection(self):
        tool.prepare(root=self.root)
        report = tool.execute("install-boot", root=self.root)
        self.assertEqual(report["state"], "boot-entry-installed")
        self.run.assert_called_once_with(
            ["bash", str(self.root / tool.RUNNER), "--install-boot"],
            timeout=120,
        )
        self.idle.assert_not_called()
        self.run.reset_mock()
        report = tool.execute("uninstall-boot", root=self.root)
        self.assertEqual(report["state"], "boot-entry-removed")

    def test_other_devices_and_driverless_apply_are_rejected(self):
        tool.prepare(root=self.root)
        for changes in (
            {"device": "1d84"},
            {"vendor": "ffff"},
            {"driver": "vfio-pci"},
        ):
            with (
                self.subTest(changes=changes),
                patch.object(
                    tool, "nvidia_devices", return_value=[{**CARD, **changes}]
                ),
                self.assertRaisesRegex(HostError, "select a present CMP 100-100"),
            ):
                tool.execute("apply", PCI, root=self.root)
        self.run.assert_not_called()

    def test_check_tolerates_an_unbound_card_and_requires_any_card(self):
        tool.prepare(root=self.root)
        with patch.object(
            tool, "nvidia_devices", return_value=[{**CARD, "driver": None}]
        ):
            report = tool.execute("check", PCI, root=self.root)
        self.assertEqual(report["state"], "checked")
        with patch.object(tool, "nvidia_devices", return_value=[]):
            with self.assertRaisesRegex(HostError, "No CMP 100-100"):
                tool.execute("check", root=self.root)
        self.run.assert_called_once()

    def test_failure_and_cancellation_preserve_recovery_state(self):
        tool.prepare(root=self.root)
        for result, state in (
            (outcome(1), "failed"),
            (outcome(0, interrupted=True), "unknown"),
            (outcome(0, timed_out=True), "unknown"),
            (outcome(2, forced_kill=True), "unknown"),
        ):
            with self.subTest(result=result):
                self.run.return_value = result
                report = tool.execute("apply", PCI, root=self.root)
                self.assertEqual(report["state"], state)
                self.assertFalse(report["passed"])
                self.assertTrue(report["recovery"])
        self.idle.assert_called()


if __name__ == "__main__":
    unittest.main()
