"""Saved workflow transitions with CPU fixtures, never live GPU operations."""

import copy
import hashlib
import shutil
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from nvparadise import tensor, workflow
from nvparadise.files import read_json, write_json
from nvparadise.host import HostError
from tests import requires_build_inputs
from tests.fixtures.benchmark import native_fixture

PCI = "0000:02:00.0"


class WorkflowSourcePinTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.package = Path(temporary.name) / "nvparadise"
        shutil.copytree(
            Path(workflow.__file__).parent,
            self.package,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        from tools.build_executable import BUILD_INPUTS, backend_source_files

        for archive in backend_source_files(BUILD_INPUTS):
            shutil.copyfile(archive, self.package / "assets" / archive.name)
        # Source checkouts do not contain the built CMP package manifest.
        embedded = self.package / "_cmpunlocker"
        embedded.mkdir(exist_ok=True)
        (embedded / "manifest.json").write_text('{"bundle_id": "fixture"}')
        package_files = patch.object(
            workflow.resources, "files", return_value=self.package
        )
        package_files.start()
        self.addCleanup(package_files.stop)

    def pins(self):
        return {
            "tensor": workflow._source_pin("tensor", "rtx3080"),
            "cmp": workflow._source_pin("cmp", "cmp170hx"),
        }

    @requires_build_inputs
    def test_gpu_catalog_changes_invalidate_both_backend_source_pins(self):
        before = self.pins()
        profiles = self.package / "gpus"
        for source in (*profiles.glob("*.py"), *profiles.glob("*/*/profile.json")):
            original = source.read_bytes()
            with self.subTest(source=source.relative_to(profiles)):
                source.write_bytes(original + b"\n")
                after = self.pins()
                self.assertNotEqual(before["tensor"], after["tensor"])
                self.assertNotEqual(before["cmp"], after["cmp"])
            source.write_bytes(original)

    @requires_build_inputs
    def test_metadata_cache_and_documentation_do_not_change_source_pins(self):
        before = self.pins()
        profiles = self.package / "gpus"
        (profiles / "README.md").write_text("Documentation only")
        cache = profiles / "rtx30/rtx3080/__pycache__"
        cache.mkdir(parents=True)
        (cache / "__init__.cpython-310.pyc").write_bytes(b"cache")
        unregistered = profiles / "new_series/new_model/profile.json"
        unregistered.parent.mkdir(parents=True)
        unregistered.write_text("{}")
        self.assertEqual(before, self.pins())

    @requires_build_inputs
    def test_ad103_pin_includes_the_shared_ada_source_transform(self):
        before = workflow._source_pin("tensor", "rtx4080super")
        ada = self.package / "tensor_ada.py"
        ada.write_bytes(ada.read_bytes() + b"\n# Changed shared Ada transformation\n")
        self.assertNotEqual(before, workflow._source_pin("tensor", "rtx4080super"))

    @requires_build_inputs
    def test_missing_family_package_reports_a_backend_package_error(self):
        shutil.rmtree(self.package / "gpus")
        with self.assertRaisesRegex(HostError, "complete NVParadise package"):
            self.pins()


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.device = {
            "pci": PCI,
            "device": "2206",
            "subsystem": "10de:1234",
            "profile": "rtx3080",
            "name": "RTX 3080",
            "driver": "nvidia",
        }
        self.devices = [self.device]
        self.identity = {
            "pci": PCI,
            "device": "2206",
            "subsystem": "10de:1234",
            "uuid": "gpu-test",
            "vbios": "test-bios",
        }
        self.boot = "boot-a"
        self.tensor_config = {"schema": tensor.SCHEMA, "cards": {}, "files": {}}
        self.cmp_config = {
            "schema": "nvparadise.driver.v1",
            "files": {},
            "kernels": {},
            "originals": {},
        }
        self.pending = []
        self.fail_measure = False
        self.replace_uuid = False
        self.prepared = None
        self.patches = [
            patch.object(workflow, "require_root"),
            patch.object(workflow.tensor, "_trusted"),
            patch.object(
                workflow,
                "nvidia_devices",
                side_effect=lambda: copy.deepcopy(self.devices),
            ),
            patch.object(
                workflow,
                "_identity",
                side_effect=lambda _: copy.deepcopy(self.identity),
            ),
            patch.object(workflow, "boot_id", side_effect=lambda: self.boot),
            patch.object(workflow, "_source_pin", return_value="a" * 64),
            patch.object(workflow, "_pending", side_effect=lambda: list(self.pending)),
            patch.object(workflow, "_stock_driver_matches", return_value=True),
            patch.object(
                workflow.tensor,
                "load_state",
                side_effect=lambda: copy.deepcopy(self.tensor_config),
            ),
            patch.object(workflow.tensor, "status", side_effect=self.tensor_status),
            patch.object(workflow.tensor, "enable", side_effect=self.enable),
            patch.object(
                workflow.cmp_driver,
                "load_state",
                side_effect=lambda *_: copy.deepcopy(self.cmp_config),
            ),
            patch.object(workflow.cmp_driver, "status", side_effect=self.driver_status),
            patch.object(
                workflow.cmp_driver, "prepare_install", side_effect=self.prepare_driver
            ),
            patch.object(
                workflow.cmp_driver, "publish_install", side_effect=self.publish_driver
            ),
            patch.object(workflow.benchmark, "measure", side_effect=self.measure),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def tensor_status(self, *_):
        card = self.tensor_config["cards"].get(PCI)
        observed = "No successful unlock receipt this boot"
        if card:
            observed = (
                "Awaiting cold boot; new setting has not been verified"
                if card["armed_boot_id"] == self.boot
                else "Boot unlock confirmed"
            )
        return {
            "pending_recovery": False,
            "gpus": [
                {
                    "pci": PCI,
                    "setting": "Enabled for boot" if card else "Disabled",
                    "observed": observed,
                }
            ],
        }

    def driver_status(self):
        return {
            "pending_recovery": False,
            "changed_files": [],
            "kernels": list(self.cmp_config["kernels"]),
            "profile": self.cmp_config.get("profile"),
            "reboot_required": self.cmp_config.get("installed_boot_id") == self.boot,
        }

    def enable(self, profile, pci, *, verify_target=None):
        if verify_target:
            verify_target()
        self.tensor_config["cards"][pci] = {
            "profile": profile,
            "device": self.device["device"],
            "armed_boot_id": self.boot,
            "backend_identity": "f" * 64,
        }
        helper = self.root / "boot-helper"
        helper.write_bytes(b"managed boot configuration")
        self.tensor_config["files"] = {
            str(helper): hashlib.sha256(helper.read_bytes()).hexdigest()
        }
        self.tensor_config["backends"] = {"ampere": tensor.UPSTREAM_REVISION}
        return {"status": "tensor-enabled"}

    def prepare_driver(self, *, profile):
        self.prepared = SimpleNamespace(
            state={
                **copy.deepcopy(self.cmp_config),
                "kernels": {"test-kernel": {}},
                "profile": profile,
                "installed_boot_id": self.boot,
                "files": {},
            },
            changes={Path("/module"): (b"driver-module", 0o644)},
        )
        return self.prepared

    def publish_driver(self, prepared):
        self.cmp_config = copy.deepcopy(prepared.state)
        for path, payload in prepared.changes.items():
            self.cmp_config["files"][str(path)] = hashlib.sha256(payload[0]).hexdigest()
            self.cmp_config["originals"][str(path)] = {
                "backup": "/generated/unique-backup",
                "sha256": "b" * 64,
                "mode": 0o644,
            }
        return {"status": "driver-installed"}

    def measure(self, phase, pci, profile=None, root=None, mode="unlock"):
        report = copy.deepcopy(native_fixture()[phase == "after"])
        report.update(
            phase=phase,
            pci=pci,
            pci_device=self.device["device"],
            comparison_mode=mode,
            boot_id=self.boot,
        )
        report["device"]["uuid"] = (
            "GPU-another" if self.replace_uuid else self.identity["uuid"]
        )
        for kind in report["metrics"].values():
            for sample in kind["samples"]:
                for point in ("before", "after"):
                    sample[point]["uuid"] = report["device"]["uuid"]
        report["initial"]["uuid"] = report["device"]["uuid"]
        directory = workflow.benchmark.comparison_directory(pci, root, mode)
        directory.mkdir(parents=True, exist_ok=True)
        report["result_file"] = str(directory / (phase + "-attempt.json"))
        if phase == "after":
            report["baseline_file"] = read_json(directory / "before.json")[
                "result_file"
            ]
        if self.fail_measure:
            return {"passed": False, "error": "fixture workload failure"}
        write_json(Path(report["result_file"]), report, mode=0o644)
        write_json(directory / (phase + ".json"), report, mode=0o644)
        return report

    def start(self, **kwargs):
        return workflow.start(PCI, root=self.root, **kwargs)

    def status(self):
        return workflow.status(PCI, root=self.root)

    def resume(self):
        preview = self.status()
        return workflow.resume(
            PCI, root=self.root, expected_token=preview["confirmation_token"]
        )

    def state(self):
        return read_json(self.root / (PCI + ".json"))

    def baseline(self):
        self.start()
        result = self.resume()
        self.assertEqual(result["stage"], "apply")

    def finish(self):
        self.baseline()
        self.assertEqual(self.resume()["stage"], "cold_boot")
        self.boot = "boot-b"
        self.assertEqual(self.resume()["stage"], "after")
        result = self.resume()
        self.assertEqual(result["stage"], "complete")
        return result

    def test_full_tensor_workflow_persists_one_stage_at_a_time(self):
        result = self.start()
        self.assertEqual(result["stage"], "baseline")
        workflow.benchmark.measure.assert_not_called()
        workflow.tensor.enable.assert_not_called()
        self.assertEqual(self.resume()["stage"], "apply")
        self.assertEqual(self.resume()["stage"], "cold_boot")
        self.assertTrue(self.status()["reboot_required"])
        self.assertEqual(self.resume()["stage"], "cold_boot")
        self.assertEqual(workflow.benchmark.measure.call_count, 1)
        self.boot = "boot-b"
        self.assertEqual(self.resume()["stage"], "after")
        result = self.resume()
        self.assertTrue(result["comparison"]["comparable"])
        self.assertEqual(result["stage"], "complete")
        self.devices = []
        self.assertTrue(self.status()["comparison"]["comparable"])
        self.assertEqual(len(workflow.status(root=self.root)["workflows"]), 1)

    def test_changed_boot_does_not_replace_backend_confirmation(self):
        self.baseline()
        self.resume()
        self.boot = "warm-reboot"
        with patch.object(
            workflow.tensor,
            "status",
            return_value={
                "pending_recovery": False,
                "gpus": [
                    {
                        "setting": "Enabled for boot",
                        "observed": "Permission gate already open; Tensor rate unverified",
                    }
                ],
            },
        ):
            result = self.resume()
        self.assertEqual(result["stage"], "cold_boot")
        self.assertTrue(result["blockers"])
        self.assertEqual(workflow.benchmark.measure.call_count, 1)

    def test_gpu_replacement_blocks_before_apply(self):
        self.baseline()
        self.identity["uuid"] = "gpu-replacement"
        result = self.resume()
        self.assertIn("identity", result["blockers"][0])
        workflow.tensor.enable.assert_not_called()

    def test_confirmation_token_rejects_changed_state(self):
        preview = self.start()
        state = self.state()
        state["error"] = "another operation wrote state"
        write_json(self.root / (PCI + ".json"), state)
        with self.assertRaisesRegex(HostError, "preview"):
            workflow.resume(
                PCI, root=self.root, expected_token=preview["confirmation_token"]
            )
        workflow.benchmark.measure.assert_not_called()

    def test_missing_or_changed_baseline_is_not_overwritten(self):
        self.baseline()
        state = self.state()
        path = workflow._report_path(state, self.root, "before")
        path.write_text("{}")
        result = self.resume()
        self.assertIn("baseline", result["blockers"][0])
        self.assertEqual(path.read_text(), "{}")
        workflow.tensor.enable.assert_not_called()

    def test_backend_and_configuration_changes_block_resume(self):
        self.baseline()
        with patch.object(workflow, "_source_pin", return_value="b" * 64):
            self.assertIn("changed", self.resume()["blockers"][0])
        self.tensor_config["files"] = {"changed": "c" * 64}
        self.assertIn("configuration", self.resume()["blockers"][0])
        workflow.tensor.enable.assert_not_called()

    def test_failed_benchmark_keeps_stage_and_baseline(self):
        self.start()
        self.fail_measure = True
        with self.assertRaisesRegex(HostError, "workload failure"):
            self.resume()
        self.assertEqual(self.state()["stage"], "baseline")
        self.fail_measure = False
        self.resume()
        before = workflow._report_path(self.state(), self.root, "before").read_bytes()
        self.resume()
        self.boot = "boot-b"
        self.resume()
        self.fail_measure = True
        with self.assertRaisesRegex(HostError, "workload failure"):
            self.resume()
        self.assertEqual(self.state()["stage"], "after")
        self.assertEqual(
            workflow._report_path(self.state(), self.root, "before").read_bytes(),
            before,
        )

    def test_interrupted_apply_reconciles_before_retrying(self):
        self.baseline()
        with patch.object(workflow.tensor, "enable", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.resume()
        self.assertEqual(self.state()["stage"], "applying")
        self.assertEqual(self.status()["next_action"], "reconcile")
        self.assertEqual(self.resume()["stage"], "apply")
        workflow.tensor.enable.assert_not_called()
        self.assertEqual(self.resume()["stage"], "cold_boot")

    def test_interruption_after_publication_does_not_repeat_enable(self):
        self.baseline()

        def interrupted(profile, pci, **kwargs):
            self.enable(profile, pci, **kwargs)
            raise KeyboardInterrupt()

        with patch.object(workflow.tensor, "enable", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.resume()
        self.assertEqual(self.resume()["stage"], "cold_boot")
        workflow.tensor.enable.assert_not_called()

    def test_pending_recovery_blocks_start_and_resume(self):
        self.pending = ["pending driver recovery"]
        with self.assertRaisesRegex(HostError, "pending driver recovery"):
            self.start()
        self.pending = []
        self.start()
        self.pending = ["pending Tensor recovery"]
        self.assertIn("pending Tensor", self.resume()["blockers"][0])
        workflow.benchmark.measure.assert_not_called()

    def test_new_experiment_archives_state_and_preserves_evidence(self):
        self.finish()
        old = self.state()
        before = workflow._report_path(old, self.root, "before")
        payload = before.read_bytes()
        with self.assertRaisesRegex(HostError, "already exists"):
            self.start()
        self.tensor_config = {"cards": {}, "files": {}}
        result = self.start(new=True)
        self.assertNotEqual(result["session_id"], old["session_id"])
        self.assertEqual(
            read_json(self.root / PCI / old["session_id"] / "workflow.json"), old
        )
        self.assertEqual(before.read_bytes(), payload)

    def test_new_can_archive_stale_unfinished_baseline_but_not_interrupted_apply(self):
        self.baseline()
        old = self.state()
        self.start(new=True)
        self.assertTrue(
            (self.root / PCI / old["session_id"] / "workflow.json").exists()
        )
        self.resume()
        with patch.object(workflow.tensor, "enable", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.resume()
        with self.assertRaisesRegex(HostError, "reconciling"):
            self.start(new=True)

    def test_dedicated_baseline_is_independent_of_manual_benchmarks(self):
        self.baseline()
        call = workflow.benchmark.measure.call_args
        self.assertNotEqual(call.kwargs["root"], workflow.benchmark.ROOT)
        self.assertIn(self.state()["session_id"], str(call.kwargs["root"]))

    def test_cmp_comparison_uses_shared_driver_without_unlock_claim(self):
        self.device.update(device="2082", profile="", name="CMP 170HX")
        self.identity["device"] = "2082"
        result = self.finish()
        self.assertEqual(result["benchmark_mode"], "configuration")
        self.assertIn("does not certify", result["evidence_note"])
        workflow.cmp_driver.prepare_install.assert_called_once_with(profile="cmp170hx")
        workflow.tensor.enable.assert_not_called()

    def test_cmp_inventory_change_during_build_prevents_publication(self):
        self.device.update(device="2082", profile="", name="CMP 170HX")
        self.identity["device"] = "2082"
        self.baseline()

        def changed(**kwargs):
            prepared = self.prepare_driver(**kwargs)
            self.devices.append({**self.device, "pci": "0000:03:00.0"})
            return prepared

        with patch.object(workflow.cmp_driver, "prepare_install", side_effect=changed):
            with self.assertRaisesRegex(HostError, "inventory changed"):
                self.resume()
        workflow.cmp_driver.publish_install.assert_not_called()

    def test_cmp_baseline_refuses_old_module_after_disk_rollback(self):
        self.device.update(device="2082", profile="", name="CMP 170HX")
        self.identity["device"] = "2082"
        with patch.object(workflow, "_stock_driver_matches", return_value=False):
            with self.assertRaisesRegex(HostError, "restored and running"):
                self.start()
        workflow.benchmark.measure.assert_not_called()

    def test_tensor_same_model_replacement_during_build_prevents_publication(self):
        self.baseline()

        def changed(profile, pci, *, verify_target):
            self.identity["uuid"] = "gpu-replacement"
            verify_target()
            self.fail("must not publish after changed identity")

        with patch.object(workflow.tensor, "enable", side_effect=changed):
            with self.assertRaisesRegex(HostError, "identity"):
                self.resume()
        self.assertFalse(self.tensor_config["cards"])

    def test_saved_baseline_remains_visible_when_gpu_is_absent(self):
        self.baseline()
        self.devices = []
        report = self.status()
        self.assertTrue(report["baseline_verified"])
        self.assertIsNone(report["identity_match"])
        self.assertIn("reconnect", report["blockers"][0])

    def test_cmp_publication_interruption_reconciles_generated_backup_records(self):
        self.device.update(device="2082", profile="", name="CMP 170HX")
        self.identity["device"] = "2082"
        self.baseline()

        def interrupted(prepared):
            self.publish_driver(prepared)
            raise KeyboardInterrupt()

        with patch.object(
            workflow.cmp_driver, "publish_install", side_effect=interrupted
        ):
            with self.assertRaises(KeyboardInterrupt):
                self.resume()
        self.assertEqual(self.resume()["stage"], "cold_boot")
        self.assertEqual(workflow.cmp_driver.prepare_install.call_count, 1)

    def test_cmp_workflow_accepts_real_transaction_generated_state(self):
        self.device.update(device="2082", profile="", name="CMP 170HX")
        self.identity["device"] = "2082"
        self.baseline()
        paths = workflow.cmp_driver.DriverPaths(
            **{
                field.name: self.root / "driver" / field.name
                for field in fields(workflow.cmp_driver.DriverPaths)
            }
        )
        module = self.root / "installed-module"
        module.write_bytes(b"previous driver")

        def prepare(**kwargs):
            prepared = self.prepare_driver(**kwargs)
            prepared.changes = {module: (b"maintained driver", 0o644)}
            return prepared

        def publish(prepared):
            with (
                patch.object(workflow.cmp_driver, "trusted"),
                patch.object(workflow.cmp_driver, "allowed", return_value=True),
                patch.object(workflow.cmp_driver, "_refresh"),
            ):
                workflow.cmp_driver.commit(
                    prepared.changes, prepared.state, ["test-kernel"], paths
                )
            self.cmp_config = read_json(paths.state)

        with (
            patch.object(workflow.cmp_driver, "prepare_install", side_effect=prepare),
            patch.object(workflow.cmp_driver, "publish_install", side_effect=publish),
        ):
            result = self.resume()
        self.assertEqual(result["stage"], "cold_boot")
        self.assertTrue(result["reboot_required"])
        self.assertEqual(module.read_bytes(), b"maintained driver")
        original = self.cmp_config["originals"][str(module)]
        self.assertEqual(Path(original["backup"]).read_bytes(), b"previous driver")

    def test_changed_boot_evidence_during_measurement_rejects_baseline(self):
        self.start()
        backend = workflow.tensor.status.side_effect

        def measure_then_change(*args, **kwargs):
            result = self.measure(*args, **kwargs)
            workflow.tensor.status.side_effect = lambda *_: {
                "pending_recovery": False,
                "gpus": [
                    {
                        "setting": "Disabled",
                        "observed": "Kernel log unavailable; unlock unverified",
                    }
                ],
            }
            return result

        try:
            with patch.object(
                workflow.benchmark, "measure", side_effect=measure_then_change
            ):
                with self.assertRaisesRegex(HostError, "Baseline"):
                    self.resume()
        finally:
            workflow.tensor.status.side_effect = backend
        self.assertEqual(self.state()["stage"], "baseline")

    def test_corrupt_boot_configuration_blocks_power_cycle_instruction(self):
        self.baseline()
        self.resume()
        (self.root / "boot-helper").write_bytes(b"external changes")
        result = self.status()
        self.assertTrue(result["blockers"])
        self.assertFalse(result["reboot_required"])
        self.assertIn("repair it before powering off", result["blockers"][0])

    def test_after_measurement_requires_still_confirmed_boot(self):
        self.baseline()
        self.resume()
        self.boot = "boot-b"
        self.resume()
        backend = workflow.tensor.status.side_effect

        def measure_then_suspend(*args, **kwargs):
            result = self.measure(*args, **kwargs)
            workflow.tensor.status.side_effect = lambda *_: {
                "pending_recovery": False,
                "gpus": [
                    {
                        "setting": "Enabled for boot",
                        "observed": "Unverified after suspend/hibernation",
                    }
                ],
            }
            return result

        try:
            with patch.object(
                workflow.benchmark, "measure", side_effect=measure_then_suspend
            ):
                with self.assertRaisesRegex(HostError, "not confirmed"):
                    self.resume()
        finally:
            workflow.tensor.status.side_effect = backend
        self.assertEqual(self.state()["stage"], "after")

    def test_unsupported_gpu_and_malformed_saved_state_fail_cleanly(self):
        self.device.update(device="1d84", profile="")
        with self.assertRaisesRegex(HostError, "external SM70"):
            self.start()
        for value in ([], {"schema": workflow.SCHEMA, "pci": PCI, "stage": []}):
            write_json(self.root / (PCI + ".json"), value)
            with self.assertRaisesRegex(HostError, "Invalid saved"):
                self.status()
            self.assertEqual(len(workflow.status(root=self.root)["errors"]), 1)

    def test_mismatched_measured_uuid_does_not_advance_baseline(self):
        self.start()
        self.replace_uuid = True
        with self.assertRaisesRegex(HostError, "UUID"):
            self.resume()
        self.assertEqual(self.state()["stage"], "baseline")

    def test_no_saved_workflows_and_read_only_status_do_not_write(self):
        with patch.object(
            workflow, "write_json", side_effect=AssertionError("must not write")
        ):
            self.assertEqual(workflow.status(root=self.root)["workflows"], [])
        self.start()
        old = (self.root / (PCI + ".json")).read_bytes()
        with patch.object(
            workflow, "write_json", side_effect=AssertionError("must not write")
        ):
            self.status()
        self.assertEqual((self.root / (PCI + ".json")).read_bytes(), old)


if __name__ == "__main__":
    unittest.main()
