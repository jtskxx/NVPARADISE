"""Common controls retain exact selection, real scope and backend transactions."""

import copy
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch, sentinel

from nvparadise import cmp100, cmp_driver, tensor
from nvparadise import common_control as common
from nvparadise.files import FileError, write_json
from nvparadise.host import HostError


def gpu(bus, device="2484", subsystem="10de:0000"):
    return {
        "pci": f"0000:{bus:02x}:00.0",
        "device": device,
        "subsystem": subsystem,
        "name": "ignored display label",
        "vendor": "10de",
    }


class CommonControlTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.tp = tensor.TensorPaths(
            **{
                f.name: self.root / ("tensor-" + f.name)
                for f in fields(tensor.TensorPaths)
            }
        )
        self.dp = cmp_driver.DriverPaths(
            **{
                f.name: self.root / ("driver-" + f.name)
                for f in fields(cmp_driver.DriverPaths)
            }
        )
        self.cp = cmp100.Paths(
            **{f.name: self.root / ("volta-" + f.name) for f in fields(cmp100.Paths)}
        )
        self.paths = {
            "tensor_paths": self.tp,
            "driver_paths": self.dp,
            "cmp100_paths": self.cp,
        }
        self.devices = [gpu(1)]
        inventory = patch.object(
            common, "nvidia_devices", side_effect=lambda: copy.deepcopy(self.devices)
        )
        inventory.start()
        self.addCleanup(inventory.stop)

    def plan(self, action="enable", pci="0000:01:00.0"):
        return common.plan(action, pci, **self.paths)

    def apply(self, expected):
        return common.apply(expected, **self.paths)

    def tensor_state(self, *cards):
        state = tensor.load_state(self.tp)
        state["cards"] = {
            card["pci"]: {
                "device": card["device"],
                "profile": "rtx3070",
                "armed_boot_id": "previous",
            }
            for card in cards
        }
        write_json(self.tp.state, state)
        return state

    def driver_state(self, profile="cmp170hx"):
        state = cmp_driver.load_state(self.dp)
        state.update(profile=profile, files={str(self.dp.depmod): "a" * 64})
        write_json(self.dp.state, state)
        return state

    def volta_state(self, *cards, pcie=2):
        state = cmp100.load_state(self.cp)
        state.update(
            enabled=True,
            cards=cmp100.identities(list(cards)),
            pcie=pcie,
            revision=cmp100.REVISION,
            armed_boot_id="previous",
            kernels={cmp100.KERNEL: "a" * 64},
            firmware={
                name: {"present": True, "path": str(self.cp.firmware / record[0])}
                for name, record in cmp100.STOCK.items()
            },
        )
        write_json(self.cp.state, state)
        return state

    def test_desktop_selection_is_exact_and_planning_does_not_write(self):
        self.devices = [gpu(2), gpu(1), gpu(3, "2684")]
        plan = self.plan(pci="01:00.0")
        self.assertEqual(plan["backend"], "tensor")
        self.assertEqual(plan["profile"], "rtx3070")
        self.assertEqual(plan["scope"], "gpu")
        self.assertEqual([card["pci"] for card in plan["affected"]], [gpu(1)["pci"]])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_unsupported_and_manual_profiles_are_not_automatically_enabled(self):
        for device in ("20c2", "15f8", "1b30", "9999", "24e0"):
            with self.subTest(device=device):
                self.devices = [gpu(1, device, "103c:8a4c")]
                with self.assertRaises(HostError):
                    self.plan()
        self.devices = []
        with self.assertRaisesRegex(HostError, "No NVIDIA GPU"):
            self.plan()

    def test_cmp_driver_scope_includes_companion_consumers(self):
        self.devices = [gpu(1, "2082"), gpu(2, "2082"), gpu(3)]
        plan = self.plan()
        self.assertEqual(
            (plan["backend"], plan["profile"], plan["scope"]),
            ("cmp", "cmp170hx", "host"),
        )
        text = common.describe(plan)
        self.assertIn("whole host", text)
        self.assertIn("all managed boot kernels", text)
        for device in self.devices:
            self.assertIn(device["pci"], text)
        self.assertIn("full power cycle", text)

    def test_cmp_enable_preserves_board_family_and_companion_guards(self):
        for devices in (
            [gpu(1, "1e09")],
            [gpu(1, "220d")],
            [gpu(1, "2082"), gpu(2, "220d", "10de:1555")],
            [gpu(1, "2082"), gpu(2, "20c2")],
            [gpu(1, "2082"), gpu(2, "24e0", "103c:8a4c")],
        ):
            with self.subTest(devices=devices):
                self.devices = devices
                with self.assertRaises(HostError):
                    self.plan()
        self.devices = [gpu(1, "1e09", "1462:371f")]
        self.assertEqual(self.plan()["profile"], "cmp50hx")

    def test_cmp100_enable_targets_the_dedicated_rig_and_retains_saved_mode(self):
        self.devices = [gpu(1, "1d84"), gpu(2, "1df4", "10de:12b8")]
        plan = self.plan()
        self.assertEqual(
            (plan["backend"], plan["scope"], plan["pcie"]), ("cmp100", "host", 2)
        )
        self.assertEqual(len(plan["affected"]), 2)
        self.assertIn("all CMP100 GPUs", common.describe(plan))
        self.volta_state(*self.devices, pcie=0)
        self.assertEqual(self.plan()["pcie"], 0)
        self.assertIn("Tensor only", common.describe(self.plan()))

    def test_cmp100_common_enable_cannot_bypass_dedicated_rig_or_subsystem(self):
        for devices in (
            [gpu(1, "1d84"), gpu(2)],
            [gpu(1, "1df4")],
            [{**gpu(1, "1d84"), "pci": "0001:01:00.0"}],
        ):
            self.devices = devices
            with self.subTest(devices=devices), self.assertRaises(HostError):
                self.plan(pci=devices[0]["pci"])

    def test_cmp100_reenable_cannot_silently_remove_or_replace_saved_peers(self):
        original = [gpu(1, "1d84"), gpu(2, "1d84")]
        self.devices = copy.deepcopy(original)
        self.volta_state(*original)
        expected = self.plan()
        for current, reason in (
            ([original[0]], "absent"),
            ([original[0], gpu(2, "1df4", "10de:12b8")], "changed identity"),
            ([original[0], gpu(2, "1d84", "10de:9999")], "changed identity"),
        ):
            self.devices = current
            with (
                self.subTest(reason=reason, current=current),
                patch.object(cmp100, "prepare") as prepare,
                patch.object(cmp100, "publish") as publish,
            ):
                for operation in (self.plan, lambda: self.apply(expected)):
                    with self.assertRaisesRegex(HostError, reason) as error:
                        operation()
                    self.assertIn(
                        "nvparadise advanced cmp100 status", str(error.exception)
                    )
                    self.assertIn(
                        "nvparadise advanced cmp100 enable", str(error.exception)
                    )
                prepare.assert_not_called()
                publish.assert_not_called()

    def test_absent_configured_tensor_can_be_disabled_without_touching_another_card(
        self,
    ):
        self.tensor_state(gpu(1), gpu(2))
        self.devices = [gpu(2)]
        plan = self.plan("disable")
        self.assertEqual(plan["backend"], "tensor")
        self.assertEqual(len(plan["affected"]), 1)
        self.assertFalse(plan["affected"][0]["present"])
        self.assertIn("currently absent", common.describe(plan))

        def removal(pci, paths, *, verify_target):
            self.assertEqual((pci, paths), (gpu(1)["pci"], self.tp))
            verify_target()
            return {"status": "tensor-disabled", "next": "Power off"}

        with patch.object(tensor, "disable", side_effect=removal) as disable:
            self.assertTrue(self.apply(plan)["reboot_required"])
        disable.assert_called_once()

    def test_replacement_gpu_does_not_inherit_saved_tensor_or_cmp100_selection(self):
        self.tensor_state(gpu(1))
        self.devices = [gpu(1, "2684")]
        for action in ("enable", "disable"):
            with self.assertRaisesRegex(HostError, "differs from the saved"):
                self.plan(action)
        self.tp.state.unlink()
        self.volta_state(gpu(1, "1df4", "10de:12b8"))
        self.devices = [gpu(1, "1df4", "10de:9999")]
        with self.assertRaisesRegex(HostError, "differs from the saved"):
            self.plan("disable")

    def test_cmp100_disable_explains_all_saved_targets_and_current_companions(self):
        self.volta_state(gpu(1, "1d84"), gpu(2, "1d84"))
        self.devices = [gpu(2, "1d84"), gpu(3)]
        plan = self.plan("disable")
        self.assertEqual(plan["backend"], "cmp100")
        self.assertEqual(len(plan["affected"]), 3)
        text = common.describe(plan)
        self.assertIn("whole CMP100 boot setup", text)
        for bus in (1, 2, 3):
            self.assertIn(gpu(bus)["pci"], text)
        with patch.object(
            cmp100,
            "disable",
            return_value={"status": "cmp100-disabled", "next": "Power off"},
        ) as disable:
            self.apply(plan)
        disable.assert_called_once_with(self.cp)

    def test_unconfigured_consumer_does_not_trigger_shared_driver_rollback(self):
        self.devices = [gpu(1), gpu(2, "2082")]
        self.driver_state()
        with self.assertRaisesRegex(HostError, "No managed unlock"):
            self.plan("disable")
        plan = self.plan("disable", gpu(2)["pci"])
        self.assertEqual(plan["backend"], "cmp")
        self.assertEqual(len(plan["affected"]), 2)
        self.assertIn("Permanent repair records are unchanged", common.describe(plan))

    def test_cmp_disable_requires_matching_installed_profile(self):
        self.driver_state("cmp50hx")
        self.devices = [gpu(1, "2082")]
        with self.assertRaises(HostError):
            self.plan("disable")

    def test_incomplete_or_unreadable_state_never_falls_back_to_hardware_guessing(self):
        for path in (self.tp.state, self.dp.state, self.cp.state):
            with self.subTest(path=path):
                path.write_text('{"schema":"broken"}')
                with self.assertRaises((HostError, FileError)):
                    self.plan()
                path.unlink()
        with patch.object(
            tensor, "load_state", side_effect=PermissionError("unreadable")
        ):
            with self.assertRaises(PermissionError):
                self.plan()
        state = cmp100.load_state(self.cp)
        state["cards"] = [gpu(1, "1d84")]
        write_json(self.cp.state, state)
        with self.assertRaisesRegex(HostError, "Incomplete CMP100"):
            self.plan()

    def test_pending_recovery_and_conflicting_backends_require_advanced_tools(self):
        self.cp.runtime.mkdir()
        for path in (
            self.tp.journal,
            self.dp.journal,
            self.cp.journal,
            self.cp.runtime / "in-progress",
        ):
            with self.subTest(path=path):
                path.touch()
                for action in ("enable", "disable"):
                    with self.assertRaisesRegex(
                        HostError, "Recovery is pending.*advanced"
                    ):
                        self.plan(action)
                path.unlink()
        self.tensor_state(gpu(1))
        self.volta_state(gpu(2, "1d84"))
        for action in ("enable", "disable"):
            with self.assertRaisesRegex(HostError, "Conflicting managed backends"):
                self.plan(action)

    def test_changed_inventory_configuration_or_forged_preview_prevents_dispatch(self):
        original = self.plan()
        with patch.object(tensor, "enable") as enable:
            self.devices[0]["subsystem"] = "10de:9999"
            with self.assertRaisesRegex(HostError, "changed after confirmation"):
                self.apply(original)
            self.devices = [gpu(1)]
            changed = cmp_driver.load_state(self.dp)
            changed["p2p"] = True
            write_json(self.dp.state, changed)
            with self.assertRaisesRegex(HostError, "changed after confirmation"):
                self.apply(original)
            self.dp.state.unlink()
            forged = {**original, "backend": "cmp"}
            with self.assertRaisesRegex(HostError, "changed after confirmation"):
                self.apply(forged)
            enable.assert_not_called()

    def test_tensor_enable_rechecks_after_preparation_and_normalizes_no_change(self):
        expected = self.plan()

        def enable(profile, pci, paths, *, verify_target):
            self.assertEqual((profile, pci, paths), ("rtx3070", gpu(1)["pci"], self.tp))
            verify_target()
            return {
                "status": "tensor-enabled",
                "changed": False,
                "next": "Check status",
            }

        with patch.object(tensor, "enable", side_effect=enable):
            self.assertFalse(self.apply(expected)["reboot_required"])

        def changed(profile, pci, paths, *, verify_target):
            self.devices.append(gpu(2))
            verify_target()
            self.fail("changed scope passed verification")

        with patch.object(tensor, "enable", side_effect=changed):
            with self.assertRaisesRegex(HostError, "changed after confirmation"):
                self.apply(expected)

    def test_cmp_build_revalidates_scope_before_publishing(self):
        self.devices = [gpu(1, "2082"), gpu(2)]
        expected = self.plan()
        events = []

        def prepare(**kwargs):
            events.append("prepare")
            self.assertEqual(kwargs, {"paths": self.dp, "profile": "cmp170hx"})
            return sentinel.prepared

        with (
            patch.object(cmp_driver, "prepare_install", side_effect=prepare),
            patch.object(
                cmp_driver, "publish_install", return_value={"next": "Power off"}
            ) as publish,
        ):
            self.assertTrue(self.apply(expected)["reboot_required"])
            publish.assert_called_once_with(sentinel.prepared)

        def changed(**kwargs):
            self.devices.append(gpu(3))
            return sentinel.prepared

        with (
            patch.object(cmp_driver, "prepare_install", side_effect=changed),
            patch.object(cmp_driver, "publish_install") as publish,
        ):
            with self.assertRaisesRegex(HostError, "changed after confirmation"):
                self.apply(expected)
            publish.assert_not_called()

    def test_tensor_disable_revalidates_before_publishing_remaining_targets(self):
        self.devices = [gpu(1), gpu(2)]
        for change in ("inventory", "state", "journal"):
            with self.subTest(change=change):
                self.devices = [gpu(1), gpu(2)]
                self.tp.journal.unlink(missing_ok=True)
                self.tensor_state(*self.devices)
                expected = self.plan("disable")

                def prepare(cards, paths):
                    self.assertEqual(set(cards), {gpu(2)["pci"]})
                    if change == "inventory":
                        self.devices.append(gpu(3))
                    elif change == "state":
                        self.tensor_state(gpu(1), gpu(2), gpu(3))
                    else:
                        self.tp.journal.touch()

                with (
                    patch.object(tensor, "_preflight"),
                    patch.object(tensor, "recover_transaction"),
                    patch.object(tensor, "_prepare_backends", side_effect=prepare),
                    patch.object(tensor, "commit_cards") as commit,
                ):
                    with self.assertRaisesRegex(HostError, "changed"):
                        self.apply(expected)
                    commit.assert_not_called()

    def test_cmp100_build_revalidates_before_publishing(self):
        self.devices = [gpu(1, "1d84")]
        expected = self.plan()
        with (
            patch.object(cmp100, "prepare", return_value=sentinel.prepared) as prepare,
            patch.object(
                cmp100, "publish", return_value={"next": "Power off"}
            ) as publish,
        ):
            self.assertTrue(self.apply(expected)["reboot_required"])
            prepare.assert_called_once_with(2, self.cp)
            publish.assert_called_once_with(sentinel.prepared)

        def changed(*args):
            self.devices.append(gpu(2, "1d84"))
            return sentinel.prepared

        with (
            patch.object(cmp100, "prepare", side_effect=changed),
            patch.object(cmp100, "publish") as publish,
        ):
            with self.assertRaisesRegex(HostError, "changed after confirmation"):
                self.apply(expected)
            publish.assert_not_called()

    def test_driver_rollback_preserves_backend_sm_hook_refusal(self):
        self.devices = [gpu(1, "2082")]
        self.driver_state()
        expected = self.plan("disable")
        with patch.object(
            cmp_driver, "rollback", side_effect=HostError("remove the SM tuning hook")
        ) as rollback:
            with self.assertRaisesRegex(HostError, "SM tuning hook"):
                self.apply(expected)
            rollback.assert_called_once_with(self.dp)

    def test_malformed_inventory_and_input_are_rejected_without_echoing_private_values(
        self,
    ):
        for devices in (
            [gpu(1), gpu(1)],
            [{**gpu(1), "device": "private-value"}],
            [{**gpu(1), "pci": "private-value"}],
            [{**gpu(1), "subsystem": "private-value"}],
        ):
            self.devices = devices
            with self.assertRaises(HostError) as error:
                self.plan()
            self.assertNotIn("private-value", str(error.exception))
        self.devices = [{**gpu(1), "name": "private-value"}]
        self.assertNotIn("private-value", common.describe(self.plan()))
        with self.assertRaises(HostError) as error:
            self.plan(pci="private-value")
        self.assertNotIn("private-value", str(error.exception))


if __name__ == "__main__":
    unittest.main()
