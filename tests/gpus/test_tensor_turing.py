"""Admission, source isolation and mixed-rig boot checks for Turing."""

import hashlib
import json
import re
import unittest
from unittest.mock import patch

from nvparadise import tensor, tensor_turing
from nvparadise.files import write_json
from nvparadise.gpu_profiles import PROFILES_BY_ID
from nvparadise.host import HostError
from tests import requires_build_inputs
from tests.fixtures.drivers import CARD_A, PCI_A, PCI_B, TensorFixture


class TuringTests(TensorFixture, unittest.TestCase):
    def test_upgrade_prepares_retained_backends_and_invalidates_only_changed_receipts(
        self,
    ):
        cards = {
            PCI_A: dict(CARD_A),
            PCI_B: {"profile": "rtx4090", "device": "2684", "armed_boot_id": "old"},
        }
        cards[PCI_A]["backend_identity"] = hashlib.sha256(
            json.dumps({"revision": "unchanged"}, sort_keys=True).encode()
        ).hexdigest()
        write_json(self.paths.backend, {"revision": "unchanged"})
        write_json(self.paths.backend_ada, {"revision": "old"})

        def prepare(paths, backend):
            if backend == "ada":
                write_json(paths.backend_ada, {"revision": "new"})

        with (
            patch.object(tensor, "ensure_backend", side_effect=prepare) as install,
            patch.object(tensor, "boot_id", return_value="current"),
        ):
            tensor._prepare_backends(cards, self.paths)
        self.assertEqual(
            {call.args[1] for call in install.call_args_list}, {"ampere", "ada"}
        )
        self.assertEqual(cards[PCI_A]["armed_boot_id"], "previous")
        self.assertEqual(cards[PCI_B]["armed_boot_id"], "current")

    @requires_build_inputs
    def test_only_reported_desktop_ids_are_admitted(self):
        members = tensor.source_members("turing")
        main = members["kernel/turing_unlock/main.c"].decode()
        ids = set(re.findall(r"0x([0-9a-f]{4})", main))
        self.assertEqual(ids, {"1e07", "1e87", "1e84", "1f07"})
        self.assertEqual(
            ids,
            {
                device
                for device, profile in PROFILES_BY_ID.items()
                if profile.backend == "turing"
            },
        )
        for device in ("1e09", "1f0b", "1f02", "1f08"):
            self.assertNotIn(device, ids)
        self.assertIn("turing_unlock_card(pdev)", main)
        self.assertIn("pdev->driver", main)
        self.assertIn("mutex_lock(&turing_lock)", main)

    @requires_build_inputs
    def test_source_firmware_and_dkms_namespaces_are_isolated(self):
        members = tensor.source_members("turing")
        self.assertIn("licenses/GPL-2.0.txt", members)
        self.assertIn("firmware/NOTICE.md", members)
        self.assertFalse(any(name.endswith((".bin", ".ko")) for name in members))
        for name in ("Kbuild", "dkms.conf"):
            self.assertIn(
                b"nvparadise_turing_unlock", members[tensor_turing.KERNEL_PREFIX + name]
            )
        firmware = tensor._firmware_hashes(members)
        self.assertEqual(len(firmware), 7)
        self.assertEqual(
            firmware["v67-tu102-610.43.03.bin"],
            "b0ec90294d1de3c67e024631c0a11000f281470d76eed806fc24c66b7fd1ef41",
        )
        sources = b"\n".join(
            data
            for name, data in members.items()
            if name.startswith(tensor_turing.KERNEL_PREFIX)
            and name.endswith((".c", ".h"))
        )
        self.assertIn(tensor_turing.FIRMWARE_PREFIX.encode(), sources)
        self.assertNotIn(b'"turing-unlock/610.43.03/', sources)
        self.assertNotIn(b"hashlib.file_digest", members["firmware/fetch_artifacts.py"])
        with (
            patch.object(tensor_turing, "SOURCE_SHA256", "0" * 64),
            self.assertRaisesRegex(HostError, "checksum"),
        ):
            tensor.source_members("turing")

    def test_mixed_rig_uses_exact_identity_and_separate_modules(self):
        rendered = tensor.render_boot_files(
            {PCI_A: CARD_A, PCI_B: {"profile": "rtx2070", "device": "1f07"}}
        )
        early = rendered[tensor.PATHS.early].decode()
        self.assertIn("add_card " + PCI_B + " 1f07", early)
        self.assertIn('modprobe nvparadise_turing_unlock "targets=$targets"', early)
        self.assertIn('modprobe gpu_unlock "targets=$targets"', early)
        self.assertNotIn("targets=all", early)
        self.assertIn("nvparadise.tensor=off", early)
        evidence = tensor.kernel_evidence(
            [
                f"pci {PCI_B}: nvparadise_turing_unlock: unlocked",
                f"pci {PCI_B}: nvparadise_turing_unlock: unlock failed (-5)",
            ]
        )
        self.assertIn("failed", evidence[PCI_B])

    def test_plm_open_is_not_a_performance_confirmation(self):
        message = f"pci {PCI_A}: nvparadise_ada_unlock: already unlocked (PLM open at entry), skipping"
        self.assertEqual(
            tensor.kernel_evidence([message])[PCI_A],
            "Permission gate already open; Tensor rate unverified",
        )
