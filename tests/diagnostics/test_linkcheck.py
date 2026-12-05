"""Peer evidence and read-only PCI observations do not enable any feature."""

import copy
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from nvparadise import linkcheck as l
from nvparadise.host import HostError

PCI, PEER = "0000:01:00.0", "0000:02:00.0"
CARDS = [
    {
        "pci": pci,
        "vendor": "10de",
        "device": "220d",
        "subsystem": "10de:1555",
        "driver": "nvidia",
        "name": "CMP 90HX",
    }
    for pci in (PCI, PEER)
]


def peer_result():
    return {
        "status": "passed",
        "passed": True,
        "protocol": 2,
        "binary_sha256": "a" * 64,
        "transport": "unproven",
        "nvlink_exercised": "not_proven",
        "directions": [
            {
                "source": a,
                "target": b,
                "status": "passed",
                "passed": True,
                "protocol": 2,
                "stage": "complete",
                "cuda_error": 0,
                "returncode": 0,
                "bytes": 16 * 1024**2,
                "copy_gbps": 6.7,
                "sm_reads_verified": True,
                "sm_writes_verified": True,
            }
            for a, b in ((PCI, PEER), (PEER, PCI))
        ],
    }


class LinkCheckTests(unittest.TestCase):
    def harness(self):
        stack = ExitStack()
        stack.enter_context(patch.object(l.cmp_driver, "trusted"))
        for name, value in (
            ("require_root", None),
            ("gpu_client_processes", []),
            ("nvidia_devices", CARDS),
            ("boot_id", "test-boot"),
        ):
            stack.enter_context(patch.object(l, name, return_value=value))
        for name, value in (
            ("_identity", {"uuid": "GPU-test", "index": "0"}),
            ("_driver_identity", {"version": "610.43.03"}),
            ("_kernel_log", "initial log\n"),
            ("_peer", peer_result()),
        ):
            stack.enter_context(patch.object(l.q, name, return_value=value))
        return stack

    def test_inventory_distinguishes_assigned_aperture_from_physical_memory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / PCI
            path.mkdir()
            (path / "resource").write_text("0 0 0\n1000000000 1fffffffff 200\n")
            (path / "current_link_speed").write_text("5.0 GT/s PCIe\n")
            (path / "current_link_width").write_text("16\n")
            result = l.inspect(CARDS[:1], sysfs=root)
            self.assertEqual(result["devices"][0]["bar1_bytes"], 64 * 1024**3)
            self.assertEqual(result["devices"][0]["current_link_width"], "16")
            self.assertIn("not VRAM capacity", result["note"])
            sensor = path / "hwmon" / "hwmon7"
            sensor.mkdir(parents=True)
            (sensor / "name").write_text("vram\n")
            (sensor / "temp1_label").write_text("HBM A\n")
            (sensor / "temp1_input").write_text("66500\n")
            temperatures = l.inspect(CARDS[:1], sysfs=root)["devices"][0][
                "vram_temperatures"
            ]
            self.assertEqual(temperatures[0]["label"], "HBM A")
            self.assertEqual(temperatures[0]["celsius"], 66.5)
            (path / "resource").write_text("0 0 0\n0 0 200\n")
            self.assertIsNone(
                l.inspect(CARDS[:1], sysfs=root)["devices"][0]["bar1_bytes"]
            )

    def test_unknown_ids_and_same_card_are_rejected_before_gpu_work(self):
        with self.harness(), patch.object(l.q, "_peer") as worker:
            with self.assertRaises(HostError):
                l.run(PCI, PCI)
            with patch.object(
                l,
                "nvidia_devices",
                return_value=[{**row, "device": "ffff"} for row in CARDS],
            ):
                with self.assertRaises(HostError):
                    l.run(PCI, PEER)
            worker.assert_not_called()

    def test_success_records_both_direct_directions_and_reads_without_hardware(self):
        with tempfile.TemporaryDirectory() as temporary, self.harness():
            result = l.run(PCI, PEER, root=Path(temporary))
            self.assertTrue(result["passed"])
            with patch.object(
                l,
                "nvidia_devices",
                side_effect=AssertionError("saved reads need no GPU"),
            ):
                self.assertEqual(l.show(PCI, root=Path(temporary)), result)
            self.assertEqual(result["checks"]["peer"]["nvlink_exercised"], "not_proven")

    def test_read_only_peer_success_cannot_claim_direct_write_qualification(self):
        with tempfile.TemporaryDirectory() as temporary, self.harness():
            result = l.run(PCI, PEER, root=Path(temporary))
            result["checks"]["peer"]["directions"][1].pop("sm_writes_verified")
            (Path(temporary) / PCI / "latest.json").write_text(json.dumps(result))
            with self.assertRaisesRegex(HostError, "direct SM"):
                l.show(PCI, root=Path(temporary))

    def test_faults_or_identity_change_prevent_success(self):
        for check in ("fault", "identity"):
            with (
                self.subTest(check=check),
                tempfile.TemporaryDirectory() as temporary,
                self.harness(),
            ):
                with ExitStack() as stack:
                    if check == "fault":
                        stack.enter_context(
                            patch.object(
                                l.q,
                                "_kernel_log",
                                side_effect=[
                                    "initial log\n",
                                    "initial log\nNVRM: Xid (PCI:0000:01:00): 31\n",
                                ],
                            )
                        )
                    else:
                        stack.enter_context(
                            patch.object(l, "boot_id", side_effect=["before", "after"])
                        )
                    self.assertFalse(l.run(PCI, PEER, root=Path(temporary))["passed"])

    def test_interruption_and_missing_compiler_are_saved_as_unsuccessful(self):
        for response in (
            KeyboardInterrupt,
            {"status": "not_tested", "passed": False, "reason": "no compiler"},
        ):
            with (
                self.subTest(response=response),
                tempfile.TemporaryDirectory() as temporary,
                self.harness(),
            ):
                arguments = (
                    {"side_effect": response}
                    if response is KeyboardInterrupt
                    else {"return_value": copy.deepcopy(response)}
                )
                with patch.object(l.q, "_peer", **arguments):
                    if response is KeyboardInterrupt:
                        with self.assertRaises(KeyboardInterrupt):
                            l.run(PCI, PEER, root=Path(temporary))
                    else:
                        l.run(PCI, PEER, root=Path(temporary))
                self.assertFalse(l.show(PCI, root=Path(temporary))["passed"])


if __name__ == "__main__":
    unittest.main()
