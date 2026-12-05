import copy
import hashlib
import subprocess
import sys
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nvparadise import cmp100 as c
from nvparadise import cmp100_adapter, tensor
from nvparadise.files import write_json
from nvparadise.host import HostError
from tests import requires_build_inputs


def card(bus=1, device="1d84", subsystem="10de:0000"):
    return {
        "pci": f"0000:{bus:02x}:00.0",
        "device": device,
        "subsystem": subsystem,
        "name": "CMP100",
    }


class CMP100Tests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.paths = c.Paths(**{f.name: self.root / f.name for f in fields(c.Paths)})
        for name, target in (
            ("trusted", c.driver),
            ("_refresh", c),
            ("require_root", c),
        ):
            mock = patch.object(target, name)
            mock.start()
            self.addCleanup(mock.stop)

    def firmware(self, compressed=False):
        stock = {
            name: (relative, hashlib.sha256(name.encode()).hexdigest())
            for name, (relative, _) in c.STOCK.items()
        }
        mock = patch.object(c, "STOCK", stock)
        mock.start()
        self.addCleanup(mock.stop)
        for name, (relative, _) in stock.items():
            path = self.paths.firmware / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if compressed:
                Path(str(path) + ".xz").write_bytes(c.lzma.compress(name.encode()))
            else:
                path.write_bytes(name.encode())
        inputs, records = c.firmware_inputs(self.paths)
        for name, data in inputs.items():
            path = self.paths.runtime / "stock" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return records

    def enabled(self):
        state = c.load_state(self.paths)
        state.update(
            cards=c.identities([card()]),
            enabled=True,
            revision=c.REVISION,
            pcie=2,
            armed_boot_id="previous",
            firmware=self.firmware(),
            kernels={c.KERNEL: "1" * 64},
        )
        write_json(self.paths.state, state)
        return state

    def test_exact_inventory_boundary_and_serial_order(self):
        self.assertEqual(
            [g["pci"] for g in c.select([card(2, "1df4", "10de:12b8"), card()])],
            ["0000:01:00.0", "0000:02:00.0"],
        )
        for devices in (
            [],
            [card(), card(2, "2684")],
            [card(device="1df4")],
            [{**card(), "pci": "0001:01:00.0"}],
            [{**card(), "pci": "0000:01:01.0"}],
        ):
            with self.assertRaises(HostError):
                c.select(devices)

    def test_malformed_enabled_firmware_records_fail_with_host_error(self):
        state = self.enabled()
        for firmware in (None, 1, [[]]):
            with self.subTest(firmware=firmware):
                write_json(self.paths.state, {**state, "firmware": firmware})
                with self.assertRaisesRegex(
                    HostError, "invalid CMP100 firmware records"
                ):
                    c.load_state(self.paths)

    def test_other_installers_refuse_active_cmp100_service(self):
        with (
            patch.object(c.driver, "require_root"),
            patch.object(c.driver, "read_json", return_value={"enabled": True}),
            self.assertRaisesRegex(HostError, "disable the separate CMP100"),
        ):
            c.driver.preflight(building=True)
        with (
            patch.object(tensor, "require_root"),
            patch.object(tensor, "read_json", return_value={"enabled": True}),
            self.assertRaisesRegex(HostError, "disable the separate CMP100"),
        ):
            tensor._preflight(tensor.PATHS, enabling=True)

    @requires_build_inputs
    def test_pinned_source_adapter_and_manager_dependencies(self):
        source = c.source_members()
        self.assertIn("LICENSE", source)
        self.assertFalse(any(n.endswith((".ko", ".bin")) for n in source))
        runner = self.root / "runner"
        runner.write_bytes(cmp100_adapter.adapt(source["sbin/cmp100-unlock"]))
        subprocess.run(["bash", "-n", str(runner)], check=True)
        self.assertIn("unfinished run", runner.read_text())
        self.assertLess(
            runner.read_text().index("trap cleanup EXIT"),
            runner.read_text().index("# ---- quiesce ----") + 100,
        )
        with self.assertRaisesRegex(HostError, "adaptation"):
            cmp100_adapter.adapt(b"wrong revision")
        with (
            patch.object(c, "SOURCE_SHA256", "0" * 64),
            self.assertRaisesRegex(HostError, "checksum"),
        ):
            c.source_members()
        manager = self.root / "manager.pyz"
        manager.write_bytes(c.manager_archive())
        result = subprocess.run(
            [sys.executable, "-I", str(manager), "invalid"],
            capture_output=True,
            text=True,
            cwd=self.root,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("invalid CMP100 manager action", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_driver_vbios_kernel_and_proprietary_license_constraints(self):
        def result(argv, **kwargs):
            value = (
                {"version": c.DRIVER, "license": "NVIDIA"}.get(argv[-2], "")
                if argv[0] == "modinfo"
                else f"00000000:01:00.0, {c.DRIVER}, 88.00.9D.00.00\n"
            )
            return subprocess.CompletedProcess(argv, 0, value, "")

        with patch.object(c, "run", side_effect=result):
            c.check_driver([card()], [c.KERNEL])
            with self.assertRaisesRegex(HostError, "VBIOS"):
                c.check_driver([card(device="1df4", subsystem="10de:12b8")], [c.KERNEL])
            with self.assertRaisesRegex(HostError, "reviewed Nouveau kernel"):
                c.check_driver([card()], ["6.8.0-139-generic"])
        with (
            patch.object(
                c,
                "run",
                return_value=subprocess.CompletedProcess([], 0, "610.43.03", ""),
            ),
            self.assertRaisesRegex(HostError, "proprietary"),
        ):
            c.check_driver([card()], [c.KERNEL])

    def test_isolated_bridge_required_only_for_pcie(self):
        sysfs = self.root / "devices"
        sysfs.mkdir()
        bridge = self.root / "0000:00:01.0"
        endpoint = bridge / card()["pci"]
        endpoint.mkdir(parents=True)
        (sysfs / endpoint.name).symlink_to(endpoint)
        c.check_topology([card()], 2, sysfs)
        (bridge / "0000:01:00.1").mkdir()
        with self.assertRaisesRegex(HostError, "isolated"):
            c.check_topology([card()], 3, sysfs)
        c.check_topology([card()], 0, sysfs)

    def test_install_and_disable_files_are_transactional(self):
        state = c.load_state(self.paths)
        c.commit({self.paths.unit: (b"unit", 0o644)}, state, [c.KERNEL], self.paths)
        self.assertEqual(
            c.load_state(self.paths)["files"][str(self.paths.unit)],
            hashlib.sha256(b"unit").hexdigest(),
        )
        c.disable(self.paths)
        self.assertFalse(self.paths.unit.exists())
        self.assertFalse(self.paths.journal.exists())

    def test_disable_without_configuration_changes_nothing(self):
        with patch.object(c, "commit") as commit:
            report = c.disable(self.paths)
        commit.assert_not_called()
        self.assertIs(report["changed"], False)
        self.assertNotIn("next", report)

    def test_failed_refresh_or_interrupt_restores_previous_files_and_state(self):
        old = c.load_state(self.paths)
        c.commit({self.paths.unit: (b"original", 0o644)}, old, [c.KERNEL], self.paths)
        old = c.load_state(self.paths)
        for error in (HostError("initramfs failed"), KeyboardInterrupt()):
            with (
                patch.object(c, "_refresh", side_effect=[error, None]),
                self.assertRaises(type(error)),
            ):
                c.commit(
                    {self.paths.unit: (b"replacement", 0o644)},
                    copy.deepcopy(old),
                    [c.KERNEL],
                    self.paths,
                )
            self.assertEqual(c.load_state(self.paths), old)
            self.assertEqual(self.paths.unit.read_bytes(), b"original")
            self.assertFalse(self.paths.journal.exists())

    def test_foreign_and_modified_files_and_corrupt_journals_are_refused(self):
        self.paths.unit.write_bytes(b"foreign")
        with self.assertRaisesRegex(HostError, "already exists"):
            c.commit(
                {self.paths.unit: (b"new", 0o644)},
                c.load_state(self.paths),
                [],
                self.paths,
            )
        write_json(
            self.paths.journal,
            {
                "schema": c.SCHEMA,
                "before": {},
                "after": {},
                "kernels": ["../../etc"],
                "state": c.load_state(self.paths),
            },
        )
        with self.assertRaisesRegex(HostError, "kernel"):
            c.recover_transaction(self.paths)
        self.assertEqual(self.paths.unit.read_bytes(), b"foreign")
        with self.assertRaisesRegex(HostError, "unexpected CMP100"):
            c.commit(
                {self.root / "outside": (b"new", 0o644)},
                c.load_state(self.paths),
                [],
                self.paths,
            )

    def test_firmware_recovery_validates_all_inputs_before_mutation(self):
        records = self.firmware()
        names = list(c.STOCK)
        first, last = [Path(records[name]["path"]) for name in (names[0], names[-1])]
        payload = b"known payload"
        with patch.object(c, "PAYLOADS", {"test": hashlib.sha256(payload).hexdigest()}):
            first.write_bytes(payload)
            last.write_bytes(b"unrelated edit")
            with self.assertRaisesRegex(HostError, "changed externally"):
                c.restore_firmware({"firmware": records}, self.paths)
            self.assertEqual(first.read_bytes(), payload)
            last.write_bytes(names[-1].encode())
            c.restore_firmware({"firmware": records}, self.paths)
            self.assertEqual(first.read_bytes(), names[0].encode())

    def test_compressed_stock_files_survive_install_and_remove(self):
        records = self.firmware(compressed=True)
        self.assertTrue(all(not record["present"] for record in records.values()))
        c.restore_firmware({"firmware": records}, self.paths)
        self.assertTrue(all(Path(r["path"]).exists() for r in records.values()))
        c.restore_firmware({"firmware": records}, self.paths, removing=True)
        self.assertTrue(
            all(
                not Path(r["path"]).exists() and Path(r["path"] + ".xz").exists()
                for r in records.values()
            )
        )

    def test_same_boot_interruption_cannot_be_cleared(self):
        self.enabled()
        marker = self.paths.runtime / "in-progress"
        marker.write_text("current")
        with (
            patch.object(c, "boot_id", return_value="current"),
            self.assertRaisesRegex(HostError, "power off"),
        ):
            c.recover_hardware(self.paths)
        self.assertTrue(marker.exists())
        with patch.object(c, "boot_id", return_value="newboot"):
            c.recover_hardware(self.paths)
        self.assertFalse(marker.exists())

    def test_receipts_are_bound_to_current_configuration_kernel_inventory_and_boot(
        self,
    ):
        state = self.enabled()
        receipt = {
            "boot_id": "current",
            "kernel": c.os.uname().release,
            "passed": True,
            "state_identity": c.state_identity(state),
        }
        write_json(self.paths.runtime / "last-boot.json", receipt)
        with (
            patch.object(c, "boot_id", return_value="current"),
            patch.object(c, "nvidia_devices", return_value=[card()]),
        ):
            self.assertIn("Boot unlock confirmed", c.status(self.paths)["observed"])
            for changed in ({"pcie": 3}, {"armed_boot_id": "current"}):
                write_json(self.paths.state, {**state, **changed})
                self.assertIn("No current", c.status(self.paths)["observed"])
            write_json(self.paths.state, state)
            marker = self.paths.runtime / "in-progress"
            marker.touch()
            self.assertTrue(c.status(self.paths)["pending_recovery"])
            self.assertIn("No current", c.status(self.paths)["observed"])
            marker.unlink()
        with (
            patch.object(c, "boot_id", return_value="current"),
            patch.object(c, "nvidia_devices", return_value=[card(2)]),
        ):
            self.assertIn("No current", c.status(self.paths)["observed"])

    def test_boot_inventory_and_pending_install_fail_before_runner(self):
        self.enabled()
        with (
            patch.object(c, "nvidia_devices", return_value=[card(2)]),
            patch.object(c, "run") as runner,
        ):
            with self.assertRaisesRegex(HostError, "inventory changed"):
                c.boot(self.paths)
            runner.assert_not_called()
        self.paths.journal.touch()
        with (
            patch.object(c, "run") as runner,
            self.assertRaisesRegex(HostError, "pending recovery"),
        ):
            c.boot(self.paths)
        runner.assert_not_called()

    def test_prepare_inventory_change_blocks_publication(self):
        previous = c.load_state(self.paths)
        candidate = {**previous, "cards": c.identities([card()])}
        prepared = c.Prepared(candidate, previous, {}, [], self.paths)
        with (
            patch.object(c, "select", return_value=[card(2)]),
            patch.object(c, "commit") as commit,
            self.assertRaisesRegex(HostError, "inventory changed"),
        ):
            c.publish(prepared)
        commit.assert_not_called()

    def test_boot_result_does_not_certify_hardware_or_hide_failed_run(self):
        state = self.enabled()
        required = [
            self.paths.lib / name for name in ("runner", "config", "manager.pyz")
        ]
        required += [
            self.paths.lib / "kernels" / c.KERNEL / name
            for name in ("manifest.env", "gv100_nouveau_acr_hook.ko")
        ]
        required += [self.paths.lib / "payloads" / name for name in c.PAYLOADS]
        for path in required:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture")
            state["files"][str(path)] = hashlib.sha256(b"fixture").hexdigest()
        for name, (_, digest) in c.STOCK.items():
            state["files"][str(self.paths.runtime / "stock" / name)] = digest
        write_json(self.paths.state, state)
        with (
            patch.object(c, "boot_id", return_value="current"),
            patch.object(c, "nvidia_devices", return_value=[card()]),
            patch.object(c.os, "uname", return_value=SimpleNamespace(release=c.KERNEL)),
            patch.object(c, "check_driver"),
            patch.object(c, "check_topology"),
            patch.object(
                c, "run", return_value=subprocess.CompletedProcess([], 0, "PASS", "")
            ) as runner,
        ):
            c.boot(self.paths)
            self.assertIn("Boot unlock confirmed", c.status(self.paths)["observed"])
            self.assertFalse(c.status(self.paths)["hardware_qualified"])
            receipt = c.status(self.paths)["last_boot"]
            self.assertEqual(receipt["exit_code"], 0)
            self.assertNotIn("output", receipt)
            self.assertNotIn("error", receipt)
            self.assertIsNone(runner.call_args.kwargs["timeout"])
            runner.return_value = subprocess.CompletedProcess(
                [], 1, "", "failed handoff"
            )
            with self.assertRaisesRegex(HostError, "boot unlock failed"):
                c.boot(self.paths)
            self.assertIn("No current", c.status(self.paths)["observed"])
            self.assertFalse(c.status(self.paths)["last_boot"]["passed"])
            runner.reset_mock()
            state["files"].pop(str(self.paths.lib / "runner"))
            write_json(self.paths.state, state)
            with self.assertRaisesRegex(HostError, "not completely recorded"):
                c.boot(self.paths)
            runner.assert_not_called()
