"""VRAM temperature observation stays optional and local to the selected GPU."""

import tempfile
import unittest
from pathlib import Path

from nvparadise.host import HostError
from nvparadise.thermals import vram_temperatures

PCI = "0000:01:00.0"
PEER = "0000:02:00.0"


class VramTemperatureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def monitor(self, pci=PCI, number=0, name="vram", **files):
        path = self.root / pci / "hwmon" / f"hwmon{number}"
        path.mkdir(parents=True)
        for key, value in {"name": name, **files}.items():
            (path / key).write_text(str(value) + "\n", encoding="ascii")
        return path

    def test_readings_belong_to_the_selected_gpu_and_vram_device(self):
        self.monitor(temp1_input=64500, temp1_label="HBM A")
        self.monitor(PEER, temp1_input=90000, temp1_label="HBM B")
        self.monitor(number=1, name="nvidia", temp1_input=45000)
        self.assertEqual(
            vram_temperatures("01:00.0", sysfs=self.root),
            [
                {
                    "label": "HBM A",
                    "celsius": 64.5,
                    "channel": "temp1",
                    "hwmon": "hwmon0",
                }
            ],
        )

    def test_sparse_channels_keep_labels_and_fall_back_to_channel_names(self):
        self.monitor(
            temp1_input=62000,
            temp1_label="VRAM max",
            temp3_input=60000,
            temp7_input=61000,
            temp7_label="",
        )
        self.assertEqual(
            [
                (r["channel"], r["label"], r["celsius"])
                for r in vram_temperatures(PCI, sysfs=self.root)
            ],
            [("temp1", "VRAM max", 62), ("temp3", "temp3", 60), ("temp7", "temp7", 61)],
        )

    def test_unavailable_invalid_disabled_and_faulted_channels_are_omitted(self):
        self.assertEqual(vram_temperatures(PCI, sysfs=self.root), [])
        path = self.monitor(
            temp1_input="N/A",
            temp2_input="nan",
            temp3_input=60000,
            temp3_enable=0,
            temp4_input=61000,
            temp4_fault=1,
            temp5_input=62000,
            temp5_enable="invalid",
            temp6_input=63000,
            temp6_fault="invalid",
            temp7_input=64000,
            temp7_enable=1,
            temp7_fault=0,
        )
        (path / "temp8_input").write_bytes(b"\xff\n")
        self.assertEqual(
            [r["channel"] for r in vram_temperatures(PCI, sysfs=self.root)],
            ["temp7"],
        )

    def test_invalid_pci_address_is_rejected(self):
        with self.assertRaises(HostError):
            vram_temperatures("../hwmon", sysfs=self.root)
