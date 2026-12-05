"""Unified inspection keeps readiness, configuration and measured evidence separate."""

import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from nvparadise import benchmark, overview
from nvparadise.files import write_json
from nvparadise.host import HostError
from tests.fixtures.benchmark import fixture

PCI = "0000:02:00.0"
CMP = "0000:03:00.0"
DEVICE = {
    "pci": PCI,
    "device": "2206",
    "profile": "rtx3080",
    "name": "GeForce RTX 3080",
    "subsystem": "10de:0000",
    "driver": "nvidia",
}
CMP_DEVICE = {
    "pci": CMP,
    "device": "1f0b",
    "profile": "",
    "name": "CMP 40HX",
    "subsystem": "unknown",
    "driver": "nvidia",
}
CMP170_DEVICE = {
    "pci": CMP,
    "device": "2082",
    "profile": "",
    "name": "CMP 170HX 10 GB",
    "subsystem": "unknown",
    "driver": "nvidia",
}


class OverviewTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.tensor_state = {"cards": {}, "files": {}}
        self.driver_state = {"files": {}, "kernels": {}}
        self.cmp100_state = {"enabled": False, "cards": [], "files": {}, "kernels": {}}
        self.tensor_report = {
            "pending_recovery": False,
            "gpus": [
                {
                    "pci": PCI,
                    "setting": "Disabled",
                    "observed": "No successful unlock receipt this boot",
                }
            ],
        }
        self.driver_report = {
            "profile": None,
            "pending_recovery": False,
            "changed_files": [],
            "reboot_required": False,
        }
        self.patches = [
            patch.object(
                overview, "nvidia_devices", return_value=[copy.deepcopy(DEVICE)]
            ),
            patch.object(overview.tensor, "load_state", return_value=self.tensor_state),
            patch.object(
                overview.cmp_driver, "load_state", return_value=self.driver_state
            ),
            patch.object(overview.cmp100, "load_state", return_value=self.cmp100_state),
            patch.object(overview.tensor, "status", return_value=self.tensor_report),
            patch.object(
                overview.cmp_driver, "status", return_value=self.driver_report
            ),
            patch.object(
                overview,
                "_host_checks",
                return_value=[
                    {"key": "tools", "state": "passed", "detail": "Tools available"}
                ],
            ),
            patch.object(
                overview.cmp_driver, "installed_version", return_value="610.57.04"
            ),
            patch.object(
                overview.workflow,
                "status",
                return_value={"workflows": [], "errors": []},
            ),
            # Keep the rig's real SM tuning state out of the test run.
            patch.object(
                overview, "DEFAULT_STATE_PATH", Path("/nonexistent-state.json")
            ),
        ]
        for mocked in self.patches:
            mocked.start()
            self.addCleanup(mocked.stop)

    def inspect(self, pci=None):
        return overview.inspect(pci, benchmark_root=self.root)

    def configure_tensor(self, observed="Boot unlock confirmed"):
        self.tensor_state["cards"][PCI] = {"profile": "rtx3080", "device": "2206"}
        self.tensor_report["gpus"][0].update(
            setting="Enabled for boot", observed=observed
        )

    def save_pair(self, *, before=None, after=None):
        first, second = fixture(2)
        directory = benchmark.comparison_directory(PCI, self.root, "unlock")
        write_json(directory / "before.json", first if before is None else before)
        write_json(directory / "after.json", second if after is None else after)
        return directory

    def configure_cmp170(self, *, reboot_required=False, driver="nvidia"):
        overview.nvidia_devices.return_value = [
            {**copy.deepcopy(CMP170_DEVICE), "driver": driver}
        ]
        self.driver_state.update(profile="cmp170hx", kernels={"kernel": {}})
        self.driver_report.update(
            profile="cmp170hx", reboot_required=reboot_required, p2p=False
        )

    def save_campaign(self, *, complete=False, armed_boot_id="boot-1", pcis=(CMP,)):
        write_json(
            self.root / "state.json",
            {
                "auto_tune": {"phase": "per-gpu-descending", "complete": complete},
                "armed_boot_id": armed_boot_id,
                "devices": [{"pci": pci, "target_sm": 132} for pci in pcis],
            },
        )
        patcher = patch.object(overview, "DEFAULT_STATE_PATH", self.root / "state.json")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_clean_tensor_readiness_does_not_claim_an_unlock_or_performance(self):
        row = self.inspect()["devices"][0]
        self.assertFalse(row["configured"])
        self.assertTrue(row["workflow_supported"])
        self.assertEqual(row["readiness"]["code"], "ready")
        self.assertEqual(row["boot_state"]["code"], "disabled")
        self.assertEqual(row["benchmark"]["comparison"], "missing")
        self.assertEqual(row["next"], f"sudo nvparadise workflow start --pci {PCI}")

    def test_overview_reads_memory_temperatures_for_the_present_gpu(self):
        readings = [{"label": "Hottest", "celsius": 70.5}]
        with patch.object(
            overview.thermals, "vram_temperatures", return_value=readings
        ) as read:
            row = self.inspect(PCI)["devices"][0]
        read.assert_called_once_with(PCI)
        self.assertEqual(row["vram_temperatures"], readings)

    def test_configured_does_not_mean_confirmed_and_build_tools_do_not_block_active_card(
        self,
    ):
        self.configure_tensor("Awaiting cold boot; new setting has not been verified")
        overview._host_checks.side_effect = AssertionError(
            "no preparation checks for a configured card"
        )
        row = self.inspect()["devices"][0]
        self.assertTrue(row["configured"])
        self.assertEqual(row["readiness"]["code"], "awaiting_cold_boot")
        self.assertIn("Fully power off", row["next"])
        self.tensor_report["gpus"][0]["observed"] = "Boot unlock confirmed"
        row = self.inspect()["devices"][0]
        self.assertEqual(row["boot_state"]["code"], "confirmed")
        self.assertEqual(row["benchmark"]["baseline"], "missing")
        self.assertIn("disable", row["next"])

    def test_missing_prerequisites_and_unknown_secure_boot_are_visible(self):
        overview._host_checks.return_value = [
            {
                "key": "headers",
                "state": "blocked",
                "detail": "Missing headers: other-kernel",
            },
            {
                "key": "secure_boot",
                "state": "unknown",
                "detail": "Secure Boot could not be read",
            },
        ]
        row = self.inspect()["devices"][0]
        self.assertEqual(row["readiness"]["code"], "blocked")
        self.assertIn("Missing headers: other-kernel", row["blockers"])
        self.assertEqual(row["prerequisites"][1]["state"], "unknown")
        self.assertIn("Fix the issues above", row["next"])

    def test_prerequisite_read_error_preserves_gpu_with_unknown_check(self):
        overview._host_checks.side_effect = PermissionError("boot metadata unreadable")
        report = self.inspect()
        self.assertEqual(report["devices"][0]["prerequisites"][0]["state"], "unknown")
        self.assertEqual(report["devices"][0]["readiness"]["code"], "blocked")
        self.assertTrue(report["errors"])

    def test_partial_backend_failure_keeps_other_gpu_visible(self):
        overview.nvidia_devices.return_value = [DEVICE, CMP_DEVICE]
        overview.tensor.status.side_effect = HostError("kernel logs unreadable")
        rows = {row["pci"]: row for row in self.inspect()["devices"]}
        self.assertEqual(set(rows), {PCI, CMP})
        self.assertEqual(rows[PCI]["boot_state"]["code"], "unknown")
        self.assertTrue(rows[PCI]["blockers"])
        self.assertEqual(rows[CMP]["readiness"]["code"], "ready")
        self.assertEqual(rows[CMP]["benchmark"]["mode"], "configuration")

    def test_absent_configured_target_remains_visible_and_never_confirmed(self):
        self.configure_tensor()
        overview.nvidia_devices.return_value = []
        row = self.inspect()["devices"][0]
        self.assertFalse(row["present"])
        self.assertTrue(row["configured"])
        self.assertEqual(row["boot_state"]["code"], "absent")
        self.assertIn("Configured GPU is absent.", row["blockers"])
        self.assertFalse(row["workflow_supported"])

    def test_inventory_failure_is_unknown_not_an_absent_gpu_claim(self):
        self.configure_tensor()
        overview.nvidia_devices.side_effect = PermissionError("inventory unreadable")
        result = self.inspect()
        self.assertIsNone(result["devices"][0]["present"])
        self.assertEqual(result["devices"][0]["boot_state"]["code"], "unknown")
        self.assertTrue(result["errors"])

    def test_unreadable_state_does_not_report_disabled(self):
        overview.tensor.load_state.side_effect = PermissionError("private state")
        row = self.inspect()["devices"][0]
        self.assertIsNone(row["configured"])
        self.assertEqual(row["readiness"]["code"], "unknown")
        self.assertNotIn("workflow start", row["next"])

    def test_replaced_gpu_retains_action_to_remove_old_configuration(self):
        self.configure_tensor()
        overview.nvidia_devices.return_value = [
            {**DEVICE, "device": "dead", "profile": "", "name": "Unreviewed GPU"}
        ]
        row = self.inspect()["devices"][0]
        self.assertEqual(row["support"]["code"], "unsupported")
        self.assertEqual(row["boot_state"]["code"], "identity_changed")
        self.assertIn("tensor disable", row["next"])

    def test_valid_saved_comparison_and_invalid_baseline_are_distinguished(self):
        self.save_pair()
        row = self.inspect()["devices"][0]
        self.assertEqual(row["benchmark"]["comparison"], "comparable")
        self.assertTrue(row["benchmark"]["metrics"])
        self.assertIn("benchmark compare", row["next"])
        directory = benchmark.comparison_directory(PCI, self.root, "unlock")
        write_json(directory / "before.json", {"passed": True})
        row = self.inspect()["devices"][0]
        self.assertEqual(row["benchmark"]["comparison"], "unknown")
        self.assertEqual(row["benchmark"]["metrics"], [])
        self.assertNotIn("benchmark compare", row["next"])

    def test_other_gpu_saved_results_are_not_attached_to_selected_gpu(self):
        before, after = fixture(2)
        before["pci_device"] = after["pci_device"] = "2684"
        self.save_pair(before=before, after=after)
        row = self.inspect()["devices"][0]
        self.assertEqual(row["benchmark"]["comparison"], "unknown")
        self.assertEqual(row["benchmark"]["metrics"], [])

    def test_cmp_running_driver_is_not_hardware_unlock_confirmation(self):
        overview.nvidia_devices.return_value = [CMP_DEVICE]
        self.driver_state.update(profile="cmp40hx", kernels={"kernel": {}})
        self.driver_report.update(profile="cmp40hx", p2p=False)
        row = self.inspect()["devices"][0]
        self.assertTrue(row["configured"])
        self.assertEqual(row["boot_state"]["code"], "driver_active")
        self.assertIn("unqualified", row["boot_state"]["label"])
        self.assertIn("previous driver", row["next"])
        self.assertNotIn("workflow start", row["next"])

    def test_unbound_gpu_and_unreadable_conflicting_backend_do_not_appear_ready(self):
        overview.nvidia_devices.return_value = [{**DEVICE, "driver": "unbound"}]
        row = self.inspect()["devices"][0]
        self.assertEqual(row["readiness"]["code"], "blocked")
        self.assertTrue(any("Load the NVIDIA" in issue for issue in row["blockers"]))
        overview.nvidia_devices.return_value = [DEVICE]
        overview.cmp100.load_state.side_effect = PermissionError("private state")
        row = self.inspect()["devices"][0]
        self.assertEqual(row["readiness"]["code"], "blocked")
        self.assertTrue(any("Cannot rule out" in issue for issue in row["blockers"]))

    def test_cmp_shared_driver_rejects_unreviewed_companion(self):
        overview.nvidia_devices.return_value = [
            CMP_DEVICE,
            {**DEVICE, "device": "dead", "profile": ""},
        ]
        row = next(row for row in self.inspect()["devices"] if row["pci"] == CMP)
        self.assertFalse(row["workflow_supported"])
        self.assertTrue(any("companion" in message for message in row["blockers"]))

    def test_cmp100_has_external_benchmark_and_no_guided_support(self):
        overview.nvidia_devices.return_value = [
            {**DEVICE, "device": "1d84", "profile": "", "name": "CMP 100-210"}
        ]
        report = {
            "pending_recovery": False,
            "changed_files": [],
            "observed": "No current successful boot receipt",
        }
        with (
            patch.object(overview.cmp100, "status", return_value=report),
            patch.object(overview.cmp100, "check_driver"),
        ):
            row = self.inspect()["devices"][0]
        self.assertFalse(row["workflow_supported"])
        self.assertEqual(row["benchmark"]["baseline"], "unsupported")
        self.assertIn("SM70", row["benchmark"]["baseline_label"])

    def test_armed_campaign_from_an_earlier_boot_is_due_for_tuning(self):
        # The power cycle after arming already happened; the module stays
        # unloaded until tuning loads it, so overview must not ask for
        # another power cycle.
        self.configure_cmp170(reboot_required=True, driver="unbound")
        self.save_campaign(armed_boot_id="boot-1")
        with patch.object(overview, "boot_id", return_value="boot-2"):
            row = self.inspect()["devices"][0]
        self.assertEqual(row["boot_state"]["code"], "sm_tuning_due")
        self.assertEqual(row["sm_tuning"], "due")
        self.assertEqual(row["next"], "sudo nvparadise unlock --all")
        self.assertEqual(row["readiness"]["code"], "sm_tuning_due")
        self.assertFalse(any("NVIDIA driver" in blocker for blocker in row["blockers"]))

    def test_fresh_170hx_points_at_the_one_command_unlock(self):
        overview.nvidia_devices.return_value = [copy.deepcopy(CMP170_DEVICE)]
        row = self.inspect()["devices"][0]
        self.assertFalse(row["configured"])
        self.assertEqual(row["boot_state"]["code"], "not_configured")
        self.assertEqual(row["next"], "sudo nvparadise unlock --all")
        self.assertNotIn("workflow start", row["next"])

    def test_armed_campaign_this_boot_waits_for_its_power_cycle(self):
        self.configure_cmp170(reboot_required=True, driver="unbound")
        self.save_campaign(armed_boot_id="boot-2")
        with patch.object(overview, "boot_id", return_value="boot-2"):
            row = self.inspect()["devices"][0]
        self.assertEqual(row["boot_state"]["code"], "awaiting_cold_boot")
        self.assertEqual(
            row["boot_state"]["label"],
            "SM topology armed; fully power off and on to apply it",
        )
        self.assertEqual(row["sm_tuning"], "armed")
        self.assertEqual(
            row["next"],
            "Fully power off and restore GPU power, then run sudo nvparadise unlock --all.",
        )

    def test_finished_campaign_keeps_the_driver_active_hints(self):
        self.configure_cmp170(reboot_required=False, driver="nvidia")
        self.save_campaign(complete=True, armed_boot_id="boot-1")
        with patch.object(overview, "boot_id", return_value="boot-2"):
            row = self.inspect()["devices"][0]
        self.assertEqual(row["boot_state"]["code"], "driver_active")
        self.assertEqual(row["sm_tuning"], "complete")
        self.assertIn("previous driver", row["next"])

    def test_without_a_campaign_the_driver_hints_stay_unchanged(self):
        self.configure_cmp170(reboot_required=True, driver="unbound")
        row = self.inspect()["devices"][0]
        self.assertEqual(row["boot_state"]["code"], "awaiting_cold_boot")
        self.assertEqual(
            row["boot_state"]["label"],
            "The installed driver is not the running driver",
        )
        self.assertIsNone(row.get("sm_tuning"))
        self.assertEqual(
            row["next"],
            f"Fully power off and restore GPU power, then run nvparadise overview --pci {CMP}.",
        )

    def test_campaign_for_other_cards_does_not_speak_for_this_one(self):
        self.configure_cmp170(reboot_required=True, driver="unbound")
        self.save_campaign(pcis=("0000:09:00.0",))
        with patch.object(overview, "boot_id", return_value="boot-2"):
            row = self.inspect()["devices"][0]
        self.assertEqual(row["boot_state"]["code"], "awaiting_cold_boot")
        self.assertIsNone(row.get("sm_tuning"))

    def test_unreadable_tuning_state_keeps_the_driver_hints(self):
        self.configure_cmp170(reboot_required=False, driver="nvidia")
        self.save_campaign(armed_boot_id="boot-1")
        (self.root / "state.json").write_text("{not json")
        with patch.object(overview, "boot_id", return_value="boot-2"):
            row = self.inspect()["devices"][0]
        self.assertEqual(row["boot_state"]["code"], "driver_active")
        self.assertIsNone(row.get("sm_tuning"))

    def test_other_cmp_families_ignore_the_saved_campaign(self):
        overview.nvidia_devices.return_value = [copy.deepcopy(CMP_DEVICE)]
        self.driver_state.update(profile="cmp40hx", kernels={"kernel": {}})
        self.driver_report.update(profile="cmp40hx", p2p=False)
        self.save_campaign(armed_boot_id="boot-1")
        with patch.object(overview, "boot_id", return_value="boot-2"):
            row = self.inspect()["devices"][0]
        self.assertEqual(row["boot_state"]["code"], "driver_active")
        self.assertIsNone(row.get("sm_tuning"))

    def test_inspection_never_calls_mutation_preflight_or_cuda_measurements(self):
        forbidden = Mock(side_effect=AssertionError("inspection must be read-only"))
        with (
            patch.object(overview.tensor, "_preflight", forbidden),
            patch.object(overview.cmp_driver, "preflight", forbidden),
            patch.object(overview.tensor, "enable", forbidden),
            patch.object(overview.cmp_driver, "install", forbidden),
            patch.object(overview.benchmark, "measure", forbidden),
        ):
            self.assertEqual(self.inspect()["status"], "gpu-overview")
        forbidden.assert_not_called()

    def test_filter_and_empty_inventory_are_explicit(self):
        overview.nvidia_devices.return_value = [DEVICE, CMP_DEVICE]
        result = self.inspect(CMP)
        self.assertEqual([row["pci"] for row in result["devices"]], [CMP])
        self.assertIn(
            "No detected or configured GPU", self.inspect("0000:09:00.0")["errors"][0]
        )
        overview.nvidia_devices.return_value = []
        self.assertEqual(self.inspect()["devices"], [])

    def saved_workflow(self, stage="complete"):
        return {
            "pci": PCI,
            "gpu": "GeForce RTX 3080",
            "device": "2206",
            "profile": "rtx3080",
            "kind": "tensor",
            "stage": stage,
            "stage_label": "Completed"
            if stage == "complete"
            else "Enable selected feature",
            "benchmark_mode": "unlock",
            "baseline_verified": True,
            "baseline_error": None,
            "blockers": [],
            "reboot_required": False,
            "comparison": benchmark.compare(*fixture(2))
            if stage == "complete"
            else None,
            "next": f"nvparadise workflow status --pci {PCI}"
            if stage == "complete"
            else f"sudo nvparadise workflow resume --pci {PCI}",
        }

    def test_workflow_session_evidence_is_visible_without_manual_benchmark_files(self):
        saved = self.saved_workflow()
        overview.workflow.status.return_value = {"workflows": [saved], "errors": []}
        row = self.inspect()["devices"][0]
        self.assertEqual(row["workflow"]["stage"], "complete")
        self.assertEqual(row["benchmark"]["baseline"], "valid")
        self.assertEqual(row["benchmark"]["comparison"], "comparable")
        self.assertTrue(row["benchmark"]["metrics"])
        self.assertEqual(row["next"], saved["next"])

    def test_absent_saved_workflow_card_keeps_valid_historical_results(self):
        overview.nvidia_devices.return_value = []
        overview.tensor.status.return_value = {"pending_recovery": False, "gpus": []}
        overview.workflow.status.return_value = {
            "workflows": [self.saved_workflow()],
            "errors": [],
        }
        row = self.inspect()["devices"][0]
        self.assertFalse(row["present"])
        self.assertFalse(row["configured"])
        self.assertEqual(row["benchmark"]["comparison"], "comparable")
        self.assertIn("workflow status", row["next"])

    def test_active_workflow_resumes_and_cannot_hide_backend_recovery(self):
        saved = self.saved_workflow("apply")
        overview.workflow.status.return_value = {"workflows": [saved], "errors": []}
        self.assertEqual(self.inspect()["devices"][0]["next"], saved["next"])
        self.tensor_report["pending_recovery"] = True
        row = self.inspect()["devices"][0]
        self.assertIn("tensor disable", row["next"])
        self.assertEqual(row["readiness"]["code"], "blocked")
        overview.nvidia_devices.return_value = []
        row = self.inspect()["devices"][0]
        self.assertFalse(row["present"])
        self.assertIn("tensor disable", row["next"])

    def test_saved_workflow_cannot_assign_metrics_to_replaced_gpu(self):
        overview.nvidia_devices.return_value = [
            {**DEVICE, "device": "dead", "profile": ""}
        ]
        overview.workflow.status.return_value = {
            "workflows": [self.saved_workflow()],
            "errors": [],
        }
        row = self.inspect()["devices"][0]
        self.assertEqual(row["benchmark"]["metrics"], [])
        self.assertTrue(row["workflow"]["comparison"]["metrics"])
        self.assertTrue(any("different GPU" in issue for issue in row["blockers"]))

    def test_saved_workflow_same_model_replacement_does_not_inherit_old_evidence(self):
        saved = {**self.saved_workflow(), "identity_match": False}
        overview.workflow.status.return_value = {"workflows": [saved], "errors": []}
        row = self.inspect()["devices"][0]
        self.assertEqual(row["benchmark"]["metrics"], [])
        self.assertTrue(
            any("different GPU identity" in issue for issue in row["blockers"])
        )

    def test_real_workflow_reader_supplies_pinned_baseline_and_completed_metrics(self):
        self.patches[
            8
        ].stop()  # Use actual workflow.status against a temporary saved experiment.
        trusted = patch.object(overview.tensor, "_trusted")
        trusted.start()
        self.addCleanup(trusted.stop)
        real_status = overview.workflow.status
        before, after = fixture(2)
        state = {
            "schema": overview.workflow.SCHEMA,
            "pci": PCI,
            "device": "2206",
            "profile": "rtx3080",
            "kind": "tensor",
            "gpu": "GeForce RTX 3080",
            "stage": "complete",
            "session_id": "b" * 32,
            "source_pin": "a" * 64,
            "worker_sha256": before["source_sha256"],
            "created": "2026-11-17",
            "configuration": {},
            "inventory": [],
            "apply_boot_id": "boot-a",
            "identity": {
                "pci": PCI,
                "device": "2206",
                "subsystem": "10de:0000",
                "uuid": "gpu-test",
                "vbios": "test",
            },
        }
        for phase, report in (("before", before), ("after", after)):
            path = overview.workflow._report_path(state, self.root, phase)
            write_json(path, report)
            state["baseline_sha256" if phase == "before" else "after_sha256"] = (
                hashlib.sha256(path.read_bytes()).hexdigest()
            )
        write_json(self.root / (PCI + ".json"), state)
        with (
            patch.object(overview.tensor, "_trusted"),
            patch.object(
                overview.workflow,
                "status",
                side_effect=lambda: real_status(root=self.root),
            ),
            patch.object(
                overview.workflow,
                "_probe",
                side_effect=AssertionError("completed history needs no GPU probe"),
            ),
        ):
            row = self.inspect()["devices"][0]
        self.assertTrue(row["workflow"]["baseline_verified"])
        self.assertEqual(row["benchmark"]["comparison"], "comparable")
        self.assertTrue(row["benchmark"]["metrics"])

    def test_secure_boot_unknown_and_enabled_never_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(overview._secure_boot(root)["state"], "unknown")
            (root / "efivars").mkdir()
            (root / "efivars/SecureBoot-test").write_bytes(b"\x07\x00\x00\x00\x01")
            self.assertEqual(overview._secure_boot(root)["state"], "blocked")
            (root / "efivars/SecureBoot-test").write_bytes(b"\x07\x00\x00\x00\x00")
            self.assertEqual(overview._secure_boot(root)["state"], "passed")

    def test_host_checks_report_every_missing_header_without_building(self):
        # Remove the setup mock to exercise the real read-only prerequisite code.
        self.patches[6].stop()
        with (
            patch.object(
                overview.tensor, "_boot_kernels", return_value=["first", "second"]
            ),
            patch.object(overview.shutil, "which", return_value="/bin/tool"),
            patch.object(
                overview,
                "_secure_boot",
                return_value={
                    "key": "secure_boot",
                    "state": "passed",
                    "detail": "Disabled",
                },
            ),
            patch.object(Path, "is_dir", return_value=False),
        ):
            checks = overview._host_checks("tensor")
        headers = next(check for check in checks if check["key"] == "headers")
        self.assertEqual(headers["state"], "blocked")
        self.assertIn("first, second", headers["detail"])


if __name__ == "__main__":
    unittest.main()
