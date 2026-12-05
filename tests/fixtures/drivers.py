"""Temporary driver and boot-image fixtures shared by GPU and host tests."""

import subprocess
import tempfile
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

from nvparadise import cmp_driver as driver
from nvparadise import initramfs, tensor

PCI_A = "0000:01:00.0"
PCI_B = "0000:02:00.0"
CARD_A = {"profile": "rtx3070", "device": "2484", "armed_boot_id": "previous"}
CARD_B = {"profile": "rtx3090", "device": "2204", "armed_boot_id": "previous"}
AD102 = {"profile": "rtx4090", "device": "2684", "armed_boot_id": "previous"}


class TensorFixture:
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.paths = tensor.TensorPaths(
            **{
                field.name: self.root / field.name
                for field in fields(tensor.TensorPaths)
            }
        )
        kernels = patch.object(
            tensor, "_boot_kernels", return_value=["kernel-a", "kernel-b"]
        )
        kernels.start()
        self.addCleanup(kernels.stop)
        payloads = patch.object(tensor, "_image_payloads", return_value={})
        payloads.start()
        self.addCleanup(payloads.stop)
        image_run = patch.object(
            initramfs,
            "run",
            side_effect=self.extract_image,
        )
        image_run.start()
        self.addCleanup(image_run.stop)

    def extract_image(self, argv, **kwargs):
        root = Path(argv[-1]) / "main"
        root.mkdir(parents=True)
        (root / "init").write_text("#!/bin/sh\n")
        scripts = root / "scripts/init-top"
        scripts.mkdir(parents=True)
        udev = scripts / "udev"
        udev.write_bytes(b"#!/bin/sh\n")
        udev.chmod(0o755)
        if self.paths.early.exists():
            loader = scripts / "00-nvparadise-tensor"
            loader.write_bytes(self.paths.early.read_bytes())
            loader.chmod(0o755)
            udev.write_bytes(
                b'#!/bin/sh\ncase "${1:-}" in prereqs) echo 00-nvparadise-tensor;; esac\n'
            )
        return subprocess.CompletedProcess(argv, 0, "", "")

    def blank_state(self):
        return {"schema": tensor.SCHEMA, "cards": {}, "files": {}}

    def image_listing(self):
        return "\n".join(
            [
                "scripts/init-top/00-nvparadise-tensor",
                "lib/modules/test/updates/dkms/gpu_unlock.ko.zst",
                *[
                    f"usr/lib/firmware/gpu-unlock/{tensor.FIRMWARE_VERSION}/{name}"
                    for name in tensor._firmware_hashes(tensor.source_members())
                ],
            ]
        )

    def successful_run(self, argv, **kwargs):
        return subprocess.CompletedProcess(
            argv, 0, self.image_listing() if argv[0] == "lsinitramfs" else "", ""
        )

    def commit(self, state, cards):
        with (
            patch.object(tensor, "_trusted"),
            patch.object(
                tensor, "_boot_kernels", return_value=["kernel-a", "kernel-b"]
            ),
            patch.object(tensor, "run", side_effect=self.successful_run) as run,
        ):
            tensor.commit_cards(state, cards, self.paths)
        return run


class CmpDriverFixture:
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.paths = driver.DriverPaths(
            **{
                field.name: self.root / field.name
                for field in fields(driver.DriverPaths)
            }
        )
