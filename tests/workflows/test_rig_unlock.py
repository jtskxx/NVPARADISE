import argparse
import contextlib
import copy
import datetime as dt
import hashlib
import io
import json
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch, sentinel

from nvparadise import cli, cmp100, cmp_driver, ecc, p2p, rig_unlock, tensor
from nvparadise.branding import render_result
from nvparadise.cli import build_parser, command_unlock, interactive_argv, main
from nvparadise.files import FileError, write_json
from nvparadise.gpu_profiles import PROFILES_BY_ID
from nvparadise.host import HostError


def gpu(number, device="2484", subsystem="10de:0000"):
    profile = PROFILES_BY_ID.get(device)
    return {
        "pci": f"0000:{number:02x}:00.0",
        "device": device,
        "subsystem": subsystem,
        "name": profile.name if profile else "CMP or other GPU",
        "profile": profile.key if profile else "",
        "evidence": "test",
    }


class RigUnlockTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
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

    def plan(self, devices):
        return rig_unlock.plan(devices, tensor_paths=self.tp, driver_paths=self.dp)

    def test_multiple_models_and_repeated_models_are_all_selected(self):
        devices = [gpu(1), gpu(2), gpu(3, "2204"), gpu(4, "2684"), gpu(5, "2684")]
        plan = self.plan(devices)
        self.assertEqual(len(plan["tensor_targets"]), 5)
        self.assertEqual(plan["blockers"], [])
        self.assertEqual(len({t["pci"] for t in plan["tensor_targets"]}), 5)
        self.assertEqual(list(self.root.iterdir()), [])  # Planning is read-only.

    def test_same_family_cmp_cards_share_one_driver_with_consumer_tensor(self):
        plan = self.plan(
            [gpu(1, "220d", "10de:1555"), gpu(2, "220d", "10de:1555"), gpu(3)]
        )
        self.assertEqual(plan["cmp_profile"], "cmp90hx")
        self.assertEqual(len(plan["tensor_targets"]), 1)
        self.assertFalse(plan["blockers"])

    def test_unknown_gpus_skip_for_tensor_but_block_global_driver_replacement(self):
        plan = self.plan([gpu(1), gpu(2, "9999")])
        self.assertEqual(plan["devices"][1]["action"], "skip")
        self.assertFalse(plan["blockers"])
        plan = self.plan([gpu(1, "2082"), gpu(2, "1d84")])
        self.assertTrue(any("system-wide" in reason for reason in plan["blockers"]))

    def test_mixed_cmp_and_bad_board_block_before_preparing(self):
        rigs = [
            [gpu(1, "2082"), gpu(2, "220d", "10de:1555")],
            [gpu(1, "220d", "10de:0000")],
        ]
        for devices in rigs:
            plan = self.plan(devices)
            self.assertTrue(plan["blockers"])
            with (
                patch.object(rig_unlock, "nvidia_devices", return_value=devices),
                patch.object(cmp_driver, "prepare_install") as prepare,
            ):
                with self.assertRaisesRegex(HostError, "blocked"):
                    rig_unlock.apply(plan, tensor_paths=self.tp, driver_paths=self.dp)
            prepare.assert_not_called()
        for devices in (
            [gpu(1), gpu(2, "2705")],
            [gpu(1, "2705"), gpu(2, "2684")],
            [gpu(1, "2705"), gpu(2, "2705")],
        ):
            self.assertFalse(self.plan(devices)["blockers"])

    def test_existing_targets_retained_and_identity_change_refused(self):
        saved = {"profile": "rtx3070", "device": "2484", "armed_boot_id": "old"}
        state = {"schema": tensor.SCHEMA, "cards": {gpu(1)["pci"]: saved}, "files": {}}
        write_json(self.tp.state, state)
        original = self.tp.state.read_bytes()
        plan = self.plan([gpu(2)])
        self.assertIn(gpu(1)["pci"], " ".join(plan["notes"]))
        self.assertEqual(self.tp.state.read_bytes(), original)
        self.assertTrue(self.plan([gpu(1, "2204")])["blockers"])

    def test_pending_recovery_and_installed_family_conflict_are_visible(self):
        self.tp.journal.touch()
        self.assertTrue(any("recovery" in r for r in self.plan([gpu(1)])["blockers"]))
        self.tp.journal.unlink()
        state = cmp_driver.load_state(self.dp)
        state.update(profile="cmp50hx", files={str(self.dp.depmod): "a" * 64})
        write_json(self.dp.state, state)
        self.assertTrue(
            any(
                "different family" in r for r in self.plan([gpu(1, "2082")])["blockers"]
            )
        )

    def test_gpu_change_after_confirmation_prevents_all_preparation(self):
        plan = self.plan([gpu(1)])
        with (
            patch.object(rig_unlock, "nvidia_devices", return_value=[gpu(2)]),
            patch.object(tensor, "prepare_enable_many") as prepare,
        ):
            with self.assertRaisesRegex(HostError, "changed after the preview"):
                rig_unlock.apply(plan, tensor_paths=self.tp, driver_paths=self.dp)
        prepare.assert_not_called()

    def apply_fixture(
        self, devices, events, tensor_error=None, publish_error=None, after_build=None
    ):
        plan = self.plan(devices)

        def prepare_driver(**kwargs):
            events.append("prepare-driver")
            return sentinel.driver

        def prepare_tensor(*args):
            events.append("prepare-tensor")
            if tensor_error:
                raise tensor_error
            if after_build:
                after_build()
            return sentinel.tensor

        def publish_tensor(*args):
            events.append("publish-tensor")
            if publish_error:
                raise publish_error

        with (
            patch.object(rig_unlock, "nvidia_devices", return_value=devices),
            patch.object(cmp_driver, "preflight"),
            patch.object(tensor, "_preflight"),
            patch.object(cmp_driver, "prepare_install", side_effect=prepare_driver),
            patch.object(tensor, "prepare_enable_many", side_effect=prepare_tensor),
            patch.object(
                cmp_driver,
                "publish_install",
                side_effect=lambda _: events.append("publish-driver"),
            ),
            patch.object(tensor, "publish_enable_many", side_effect=publish_tensor),
        ):
            return rig_unlock.apply(plan, tensor_paths=self.tp, driver_paths=self.dp)

    def test_every_component_prepared_before_any_publication(self):
        events = []
        result = self.apply_fixture([gpu(1), gpu(2), gpu(3, "2082")], events)
        self.assertEqual(
            events,
            ["prepare-driver", "prepare-tensor", "publish-driver", "publish-tensor"],
        )
        self.assertEqual(len(result["completed"]), 2)
        self.assertTrue(result["reboot_required"])
        self.assertIsNone(result["failed"])

    def test_build_failure_or_hotplug_publishes_neither_component(self):
        events = []
        result = self.apply_fixture(
            [gpu(1), gpu(2, "2082")], events, tensor_error=HostError("DKMS failed")
        )
        self.assertEqual(events, ["prepare-driver", "prepare-tensor"])
        self.assertEqual(result["completed"], [])
        self.assertIn("DKMS failed", result["failed"])
        devices = [gpu(1), gpu(2, "2082")]
        events = []
        result = self.apply_fixture(devices, events, after_build=lambda: devices.pop())
        self.assertEqual(events, ["prepare-driver", "prepare-tensor"])
        self.assertIn("changed during preparation", result["failed"])

    def test_partial_publication_and_interrupt_are_reported_honestly(self):
        for error in (HostError("initramfs failed"), KeyboardInterrupt()):
            events = []
            result = self.apply_fixture(
                [gpu(1), gpu(2, "2082")], events, publish_error=error
            )
            self.assertEqual(result["completed"], ["CMP driver: cmp170hx"])
            self.assertTrue(result["failed"])
            self.assertIn("pending recovery", " ".join(result["notes"]))
            rendered = render_result(result, color=False)
            self.assertIn("Failed", rendered)
            self.assertIn("CMP driver: cmp170hx", rendered)

    def test_tensor_batch_builds_once_per_backend_and_preserves_armed_receipts(self):
        devices = [gpu(1), gpu(2), gpu(3, "2684"), gpu(4, "2684")]
        state = {
            "schema": tensor.SCHEMA,
            "cards": {
                gpu(1)["pci"]: {
                    "profile": "rtx3070",
                    "device": "2484",
                    "armed_boot_id": "previous-boot",
                    "backend_identity": hashlib.sha256(
                        json.dumps({}, sort_keys=True).encode()
                    ).hexdigest(),
                }
            },
            "files": {},
        }
        write_json(self.tp.state, state)
        with (
            patch.object(tensor, "_preflight"),
            patch.object(tensor, "_trusted"),
            patch.object(tensor, "tensor_devices", return_value=devices),
            patch.object(tensor, "boot_id", return_value="new-boot"),
            patch.object(tensor, "ensure_backend") as ensure,
        ):
            prepared = tensor.prepare_enable_many(devices, self.tp)
        self.assertEqual([c.args[1] for c in ensure.call_args_list], ["ada", "ampere"])
        self.assertEqual(
            prepared.cards[gpu(1)["pci"]]["armed_boot_id"], "previous-boot"
        )
        self.assertEqual(prepared.cards[gpu(2)["pci"]]["armed_boot_id"], "new-boot")
        with patch.object(tensor, "commit_cards") as commit:
            tensor.publish_enable_many(prepared)
        commit.assert_called_once_with(state, prepared.cards, self.tp)
        script = tensor.render_boot_files(prepared.cards, self.tp)[
            self.tp.early
        ].decode()
        for device in devices:
            self.assertEqual(
                script.count(f"add_card {device['pci']} {device['device']}"), 1
            )

    def test_tensor_batch_checks_all_targets_before_backend_build(self):
        with (
            patch.object(tensor, "_preflight"),
            patch.object(tensor, "_trusted"),
            patch.object(tensor, "tensor_devices", return_value=[gpu(1)]),
            patch.object(tensor, "ensure_backend") as ensure,
        ):
            with self.assertRaisesRegex(HostError, "identity changed"):
                tensor.prepare_enable_many([gpu(1), gpu(2)], self.tp)
        ensure.assert_not_called()

    def test_prepared_state_cannot_overwrite_later_changes(self):
        before = tensor.load_state(self.tp)
        prepared = tensor.PreparedTargets(before, {}, self.tp)
        write_json(self.tp.state, {**before, "revision": "changed"})
        with self.assertRaisesRegex(HostError, "state changed"):
            tensor.publish_enable_many(prepared)
        previous = cmp_driver.load_state(self.dp)
        prepared = cmp_driver.PreparedInstall(
            {}, copy.deepcopy(previous), previous, [], self.dp, "cmp170hx", "610.57.04"
        )
        write_json(self.dp.state, {**previous, "profile": "cmp50hx"})
        with self.assertRaisesRegex(HostError, "state changed"):
            cmp_driver.publish_install(prepared)

    def test_dry_run_confirmation_and_menu(self):
        parser = build_parser()
        plan = self.plan([gpu(1)])
        with (
            patch.object(rig_unlock, "plan", return_value=plan),
            patch.object(rig_unlock, "apply") as apply,
            patch("builtins.input", side_effect=AssertionError("dry-run prompted")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(
                command_unlock(
                    parser.parse_args(["unlock", "--all", "--dry-run", "--yes"])
                ),
                0,
            )
        apply.assert_not_called()
        with (
            patch("builtins.input", side_effect=["5"]),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(interactive_argv(), ["unlock", "--all"])
        # CMP 170HX: CMP series, the card, then the single Unlock everything choice.
        with (
            patch("nvparadise.console.menu_state.maintenance", return_value={}),
            patch("builtins.input", side_effect=["4", "1", "1"]),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(interactive_argv(), ["unlock", "--all"])
        result = {
            **plan,
            "status": "rig-unlock-result",
            "completed": ["Tensor targets: 1"],
            "failed": None,
            "reboot_required": True,
        }
        with (
            patch.object(rig_unlock, "plan", return_value=plan),
            patch.object(rig_unlock, "apply", return_value=result),
            patch(
                "nvparadise.cli.operation_lock", return_value=contextlib.nullcontext()
            ),
            patch("builtins.input", side_effect=AssertionError("--yes prompted")),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(
                command_unlock(parser.parse_args(["unlock", "--all", "--yes"])), 10
            )


class NewRigProfilesTests(unittest.TestCase):
    setUp = RigUnlockTests.setUp

    def plan(self, devices, enable_ecc=False):
        return rig_unlock.plan(
            devices, tensor_paths=self.tp, driver_paths=self.dp, enable_ecc=enable_ecc
        )

    def test_multiple_4080_super_and_mixed_backends(self):
        plan = self.plan([gpu(1, "2702"), gpu(2, "2702"), gpu(3, "2684"), gpu(4)])
        self.assertFalse(plan["blockers"])
        self.assertEqual(len(plan["tensor_targets"]), 4)
        self.assertEqual(
            [t["profile"] for t in plan["tensor_targets"][:2]], ["rtx4080super"] * 2
        )

    def test_cmp100_dedicated_rig_and_mixed_refusal(self):
        plan = self.plan([gpu(1, "1d84"), gpu(2, "1df4", "10de:12b8")])
        self.assertFalse(plan["blockers"])
        self.assertEqual(len(plan["cmp100_targets"]), 2)
        self.assertFalse(plan["cmp_profile"])
        for other in (gpu(2), gpu(2, "2082"), gpu(2, "9999")):
            self.assertTrue(self.plan([gpu(1, "1d84"), other])["blockers"])

    def test_cmp100_prepare_failure_has_no_publication(self):
        devices = [gpu(1, "1d84")]
        plan = self.plan(devices)
        with (
            patch.object(rig_unlock, "nvidia_devices", return_value=devices),
            patch.object(cmp100, "prepare", side_effect=HostError("build failed")),
            patch.object(cmp100, "publish") as publish,
            patch.object(cmp_driver, "publish_install") as driver,
        ):
            result = rig_unlock.apply(plan, tensor_paths=self.tp, driver_paths=self.dp)
        publish.assert_not_called()
        driver.assert_not_called()
        self.assertFalse(result["completed"])
        self.assertIn("preparation", result["failed"])

    def test_cmp100_complete_staging_uses_own_workflow(self):
        devices = [gpu(1, "1d84"), gpu(2, "1d84")]
        plan = self.plan(devices)
        with (
            patch.object(rig_unlock, "nvidia_devices", return_value=devices),
            patch.object(cmp100, "prepare", return_value=sentinel.prepared),
            patch.object(cmp100, "publish") as publish,
            patch.object(cmp_driver, "prepare_install") as driver,
        ):
            result = rig_unlock.apply(plan, tensor_paths=self.tp, driver_paths=self.dp)
        publish.assert_called_once_with(sentinel.prepared)
        driver.assert_not_called()
        self.assertEqual(result["completed"], ["CMP100 Tensor + Gen2"])
        self.assertTrue(result["reboot_required"])

    def test_cmp170_pair_stages_p2p_with_the_driver(self):
        single, pair = [gpu(1, "2082")], [gpu(1, "2082"), gpu(2, "2082")]
        self.assertFalse(self.plan(single)["p2p"])
        plan = self.plan(pair)
        self.assertTrue(plan["p2p"])
        self.assertIn("P2P", plan["devices"][0]["reason"])
        self.assertIn("Then verify P2P: sudo nvparadise p2p verify", plan["notes"])
        for p2p_error in (None, HostError("Secure Boot is enabled")):
            events = []

            def enable_p2p(*args):
                events.append(("p2p", args))
                if p2p_error:
                    raise p2p_error

            with (
                patch.object(rig_unlock, "nvidia_devices", return_value=pair),
                patch.object(cmp_driver, "preflight"),
                patch.object(
                    cmp_driver, "prepare_install", return_value=sentinel.driver
                ),
                patch.object(
                    cmp_driver,
                    "publish_install",
                    side_effect=lambda _: events.append("publish-driver"),
                ),
                patch.object(p2p, "set_enabled", side_effect=enable_p2p),
            ):
                result = rig_unlock.apply(
                    plan, tensor_paths=self.tp, driver_paths=self.dp
                )
            self.assertEqual(events, ["publish-driver", ("p2p", (True, self.dp))])
            self.assertIn("CMP driver: cmp170hx", result["completed"])
            if p2p_error:
                self.assertIn("P2P configuration: Secure Boot", result["failed"])
                self.assertNotIn("CMP170 P2P", result["completed"])
            else:
                self.assertIsNone(result["failed"])
                self.assertIn("CMP170 P2P", result["completed"])
                notes = result["notes"]
                self.assertLess(
                    notes.index("Check GPU status after power-on."),
                    notes.index(rig_unlock.SM_TUNING_AFTER_POWER_CYCLE),
                )
        state = cmp_driver.load_state(self.dp)
        state.update(p2p=True, files={str(self.dp.depmod): "a" * 64})
        write_json(self.dp.state, state)
        plan = self.plan(pair)
        self.assertFalse(plan["p2p"])
        self.assertIn("P2P is already on", plan["devices"][0]["reason"])

    def test_ecc_explicit_request_boundary_and_partial_result(self):
        devices = [gpu(1, "2082")]
        self.assertFalse(self.plan(devices)["ecc"])
        self.assertTrue(self.plan([gpu(1, "2702")], True)["blockers"])
        for requested in (False, True):
            plan = self.plan(devices, requested)
            with (
                patch.object(rig_unlock, "nvidia_devices", return_value=devices),
                patch.object(cmp_driver, "preflight"),
                patch.object(
                    cmp_driver, "prepare_install", return_value=sentinel.driver
                ),
                patch.object(cmp_driver, "publish_install") as publish,
                patch.object(
                    ecc, "set_enabled", side_effect=HostError("ECC setting conflict")
                ) as enable,
            ):
                result = rig_unlock.apply(
                    plan, tensor_paths=self.tp, driver_paths=self.dp
                )
            publish.assert_called_once()
            self.assertEqual(bool(result["failed"]), requested)
            self.assertIn("CMP driver: cmp170hx", result["completed"])
            self.assertEqual(enable.call_count, int(requested))
        args = build_parser().parse_args(["unlock", "--all", "--ecc", "--dry-run"])
        self.assertTrue(args.ecc)


if __name__ == "__main__":
    unittest.main()


class OneCommandTuningTests(unittest.TestCase):
    """``unlock --all`` stages, waits for the power cycle, then runs SM tuning."""

    setUp = RigUnlockTests.setUp

    STAGED = {
        "profile": "cmp170hx",
        "changed_files": [],
        "pending_recovery": False,
        "reboot_required": False,
    }

    def plan(self, devices, **kwargs):
        return rig_unlock.plan(
            devices, tensor_paths=self.tp, driver_paths=self.dp, **kwargs
        )

    def run_unlock(
        self,
        argv,
        *,
        driver,
        campaign=None,
        answers=(),
        devices=None,
        armed_boot_id=None,
    ):
        """Run main() with the host faked; return (exit code, start mock, apply mock, stderr)."""
        plan = self.plan(devices or [gpu(1, "2082")])
        applied = {
            **plan,
            "status": "rig-unlock-result",
            "completed": ["CMP driver: cmp170hx"],
            "failed": None,
            "reboot_required": True,
        }
        state = {"auto_tune": campaign} if campaign is not None else {}
        if armed_boot_id is not None:
            state["armed_boot_id"] = armed_boot_id
        stderr = io.StringIO()
        with (
            patch.object(rig_unlock, "plan", return_value=plan),
            patch.object(rig_unlock, "apply", return_value=applied) as apply,
            patch.object(cmp_driver, "status", return_value=driver),
            patch("nvparadise.cli._state_document", return_value=state),
            patch("nvparadise.cli.boot_id", return_value="boot-now"),
            patch("nvparadise.cli.TUNING_CONSENT_PATH", self.root / "consent.json"),
            patch(
                "nvparadise.cli.operation_lock", return_value=contextlib.nullcontext()
            ),
            patch("nvparadise.cli.command_start", return_value=0) as start,
            patch("builtins.input", side_effect=list(answers)),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr),
        ):
            code = main(argv)
        return code, start, apply, stderr.getvalue()

    def consent(self):
        return self.root / "consent.json"

    def record_consent(self, devices=None):
        with patch("nvparadise.cli.TUNING_CONSENT_PATH", self.consent()):
            cli._record_tuning_consent(self.plan(devices or [gpu(1, "2082")]))

    def test_phase_follows_driver_power_cycle_then_tuning(self):
        plan = self.plan([gpu(1, "2082")])
        phase = rig_unlock.tuning_phase
        self.assertEqual(phase({**self.STAGED, "profile": None}, None, plan), "stage")
        self.assertEqual(
            phase({**self.STAGED, "changed_files": ["x"]}, None, plan), "stage"
        )
        self.assertEqual(
            phase({**self.STAGED, "pending_recovery": True}, None, plan), "stage"
        )
        self.assertEqual(
            phase({**self.STAGED, "reboot_required": True}, None, plan), "power-cycle"
        )
        self.assertEqual(phase(self.STAGED, None, plan), "tune")
        self.assertEqual(phase(self.STAGED, {"complete": False}, plan), "tune")
        self.assertEqual(phase(self.STAGED, {"complete": True}, plan), "complete")
        # Anything else the plan still has to stage comes before tuning.
        self.assertEqual(
            phase(self.STAGED, {"complete": True}, {**plan, "pending_stage": True}),
            "stage",
        )

    def test_an_armed_campaign_from_an_earlier_boot_keeps_tuning(self):
        plan = self.plan([gpu(1, "2082")])
        unloaded = {**self.STAGED, "reboot_required": True}
        phase = rig_unlock.tuning_phase
        # Armed campaigns leave the module unloaded until `start` loads it.
        self.assertEqual(phase(unloaded, {"complete": False}, plan), "power-cycle")
        self.assertEqual(
            phase(unloaded, {"complete": False}, plan, booted_since_armed=True), "tune"
        )
        booted = rig_unlock.campaign_booted
        running = {"auto_tune": {"complete": False}, "armed_boot_id": "old"}
        self.assertTrue(booted(running, "new"))
        self.assertFalse(booted(running, "old"))  # Not power cycled yet.
        self.assertFalse(booted(running, None))
        self.assertFalse(
            booted({"auto_tune": {"complete": True}, "armed_boot_id": "old"}, "new")
        )
        self.assertFalse(booted({"armed_boot_id": "old"}, "new"))
        self.assertFalse(booted({"auto_tune": {"complete": False}}, "new"))

    def test_continues_tuning_after_the_power_cycle_that_follows_arming(self):
        driver = {**self.STAGED, "reboot_required": True}
        campaign = {"complete": False, "phase": "descending"}
        self.record_consent()
        code, start, apply, _ = self.run_unlock(
            ["unlock", "--all", "--yes"],
            driver=driver,
            campaign=campaign,
            armed_boot_id="boot-before",
        )
        self.assertEqual(code, 0)
        start.assert_called_once()
        apply.assert_not_called()
        self.assertTrue(start.call_args.args[0].via_unlock)

    def test_waits_again_while_the_armed_boot_has_not_been_power_cycled(self):
        driver = {**self.STAGED, "reboot_required": True}
        campaign = {"complete": False, "phase": "descending"}
        code, start, apply, _ = self.run_unlock(
            ["unlock", "--all", "--yes"],
            driver=driver,
            campaign=campaign,
            armed_boot_id="boot-now",
        )
        self.assertEqual(code, 10)
        start.assert_not_called()
        apply.assert_not_called()

    def test_follow_up_command_names_unlock_when_it_drove_start(self):
        self.assertEqual(
            cli._start_command(argparse.Namespace(via_unlock=True)),
            "sudo nvparadise unlock --all",
        )
        self.assertEqual(
            cli._start_command(argparse.Namespace()), "sudo nvparadise start"
        )

    def test_armed_panels_render_the_after_boot_command(self):
        document = {
            "status": "auto-tune-first-candidate-armed",
            "target_sm": 126,
            "runtime_assets": 27,
            "next": "Fully power off the host, then boot. A warm reboot is not sufficient.",
            "after_boot": "Run: sudo nvparadise unlock --all",
        }
        rendered = render_result(document, color=False)
        self.assertIn("Run: sudo nvparadise unlock --all", rendered)
        self.assertNotIn("Run: sudo nvparadise start", rendered)
        document.pop("after_boot")
        rendered = render_result(document, color=False)
        self.assertIn("Run: sudo nvparadise start", rendered)

    def test_unreadable_tuning_state_still_previews_the_flow(self):
        # A non-root preview cannot read the root-owned tuning state.
        plan = self.plan([gpu(1, "2082")])
        with (
            patch.object(rig_unlock, "plan", return_value=plan),
            patch.object(rig_unlock, "apply") as apply,
            patch.object(cmp_driver, "status", return_value=self.STAGED),
            patch("nvparadise.cli._state_document", side_effect=FileError("denied")),
            patch("nvparadise.cli.TUNING_CONSENT_PATH", self.root / "consent.json"),
            patch("nvparadise.cli.command_start", return_value=0) as start,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            code = main(["unlock", "--all", "--dry-run"])
        self.assertEqual(code, 0)
        apply.assert_not_called()
        start.assert_not_called()

    def test_only_the_170hx_plan_includes_sm_tuning(self):
        plan = self.plan([gpu(1, "2082")])
        self.assertIn("SM tuning", plan["sm_tuning"])
        self.assertIn(rig_unlock.SM_TUNING_AFTER_POWER_CYCLE, plan["notes"])
        self.assertNotIn("Then run SM tuning: sudo nvparadise start", plan["notes"])
        for devices in ([gpu(1)], [gpu(1, "220d", "10de:1555")]):
            other = self.plan(devices)
            self.assertIsNone(other["sm_tuning"])
            self.assertNotIn(rig_unlock.SM_TUNING_AFTER_POWER_CYCLE, other["notes"])

    def test_pending_stage_tracks_work_the_plan_still_has_to_stage(self):
        self.assertTrue(self.plan([gpu(1)])["pending_stage"])  # New Tensor card.
        self.assertFalse(self.plan([gpu(1, "2082")])["pending_stage"])
        self.assertTrue(self.plan([gpu(1, "2082"), gpu(2, "2082")])["pending_stage"])
        self.assertTrue(self.plan([gpu(1, "2082")], enable_ecc=True)["pending_stage"])

    def test_staging_confirms_both_steps_once_and_records_consent(self):
        code, start, apply, stderr = self.run_unlock(
            ["unlock", "--all"], driver={**self.STAGED, "profile": None}, answers=["y"]
        )
        self.assertEqual(code, 10)
        apply.assert_called_once()
        start.assert_not_called()
        self.assertIn("Step 2, after the power cycle", stderr)
        self.assertIn("permanent one-way repair records", stderr)
        record = json.loads(self.consent().read_text())
        self.assertEqual(record["scope"], "cmp170hx-sm-tuning")
        self.assertEqual([d["pci"] for d in record["devices"]], ["0000:01:00.0"])

    def test_declining_or_failing_the_stage_records_no_consent(self):
        driver = {**self.STAGED, "profile": None}
        code, _, apply, _ = self.run_unlock(
            ["unlock", "--all"], driver=driver, answers=["n"]
        )
        self.assertEqual(code, 0)
        apply.assert_not_called()
        self.assertFalse(self.consent().exists())
        plan = self.plan([gpu(1, "2082")])
        failed = {**plan, "status": "rig-unlock-result", "failed": "boom"}
        with (
            patch.object(rig_unlock, "plan", return_value=plan),
            patch.object(rig_unlock, "apply", return_value=failed),
            patch.object(cmp_driver, "status", return_value=driver),
            patch("nvparadise.cli._state_document", return_value={}),
            patch("nvparadise.cli.TUNING_CONSENT_PATH", self.consent()),
            patch(
                "nvparadise.cli.operation_lock", return_value=contextlib.nullcontext()
            ),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(main(["unlock", "--all", "--yes"]), 2)
        self.assertFalse(self.consent().exists())

    def test_yes_confirms_the_whole_flow(self):
        code, _, apply, _ = self.run_unlock(
            ["unlock", "--all", "--yes"], driver={**self.STAGED, "profile": None}
        )
        self.assertEqual(code, 10)
        apply.assert_called_once()
        self.assertTrue(self.consent().is_file())

    def test_waits_for_the_power_cycle_without_changing_anything(self):
        code, start, apply, _ = self.run_unlock(
            ["unlock", "--all", "--yes"],
            driver={**self.STAGED, "reboot_required": True},
        )
        self.assertEqual(code, 10)
        apply.assert_not_called()
        start.assert_not_called()

    def test_continues_with_sm_tuning_on_the_recorded_confirmation(self):
        self.record_consent()
        code, start, apply, stderr = self.run_unlock(
            ["unlock", "--all"], driver=self.STAGED
        )
        self.assertEqual(code, 0)
        apply.assert_not_called()
        start.assert_called_once()
        self.assertTrue(start.call_args.args[0].safety_confirmed)
        self.assertIn("confirmed together with the unlock plan", stderr)

    def test_without_a_valid_confirmation_sm_tuning_asks_for_its_own(self):
        code, start, _, stderr = self.run_unlock(
            ["unlock", "--all"], driver=self.STAGED, answers=["n"]
        )
        self.assertEqual(code, 0)
        start.assert_not_called()
        self.assertIn("permanent one-way repair records", stderr)
        code, start, _, _ = self.run_unlock(
            ["unlock", "--all"], driver=self.STAGED, answers=["y"]
        )
        start.assert_called_once()
        self.assertTrue(start.call_args.args[0].safety_confirmed)

    def test_recorded_confirmation_expires_and_is_bound_to_the_cards(self):
        plan = self.plan([gpu(1, "2082")])
        with patch("nvparadise.cli.TUNING_CONSENT_PATH", self.consent()):
            self.assertFalse(cli._tuning_consent_valid(plan))  # Nothing recorded.
            cli._record_tuning_consent(plan)
            self.assertTrue(cli._tuning_consent_valid(plan))
            other = self.plan([gpu(2, "2082")])
            self.assertFalse(cli._tuning_consent_valid(other))  # Different card.
            record = json.loads(self.consent().read_text())
            for age in (cli.TUNING_CONSENT_DAYS + 1, -1):
                given = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=age)
                write_json(
                    self.consent(), {**record, "consented_utc": given.isoformat()}
                )
                self.assertFalse(cli._tuning_consent_valid(plan), age)
            write_json(self.consent(), {**record, "scope": "something-else"})
            self.assertFalse(cli._tuning_consent_valid(plan))
            self.consent().write_text("not json")
            self.assertFalse(cli._tuning_consent_valid(plan))

    def test_finished_tuning_reports_complete_and_clears_the_confirmation(self):
        self.record_consent()
        code, start, apply, _ = self.run_unlock(
            ["unlock", "--all", "--yes"],
            driver=self.STAGED,
            campaign={"complete": True},
        )
        self.assertEqual(code, 0)
        apply.assert_not_called()
        start.assert_not_called()
        self.assertFalse(self.consent().exists())

    def test_dry_run_and_tensor_only_rigs_keep_the_plain_flow(self):
        code, start, apply, _ = self.run_unlock(
            ["unlock", "--all", "--dry-run"], driver=self.STAGED, devices=[gpu(1)]
        )
        self.assertEqual(code, 0)
        apply.assert_not_called()
        start.assert_not_called()
        code, start, apply, stderr = self.run_unlock(
            ["unlock", "--all"], driver=self.STAGED, answers=["y"], devices=[gpu(1)]
        )
        self.assertEqual(code, 10)
        apply.assert_called_once()
        start.assert_not_called()
        self.assertNotIn("SM tuning", stderr)
        self.assertFalse(self.consent().exists())

    def test_dry_run_previews_the_step_that_is_due(self):
        captured = []
        with patch("nvparadise.cli._print", side_effect=captured.append):
            code, start, apply, _ = self.run_unlock(
                ["unlock", "--all", "--dry-run"], driver=self.STAGED
            )
        self.assertEqual(code, 0)
        apply.assert_not_called()
        start.assert_not_called()
        self.assertFalse(self.consent().exists())
        document = captured[0]
        self.assertEqual(document["status"], "rig-unlock-dry-run")
        self.assertIn("Would continue with SM tuning", document["sm_tuning"])
        self.assertIn("start asks for its own confirmation", document["sm_tuning"])
        self.assertEqual(
            document["notes"], ["Dry run: nothing was changed or measured."]
        )
        self.record_consent()
        captured.clear()
        with patch("nvparadise.cli._print", side_effect=captured.append):
            code, start, apply, _ = self.run_unlock(
                ["unlock", "--all", "--dry-run"], driver=self.STAGED
            )
        self.assertEqual(code, 0)
        self.assertIn("recorded with the ", captured[0]["sm_tuning"])

    def test_dry_run_reports_waiting_and_completion_without_writes(self):
        driver = {**self.STAGED, "reboot_required": True}
        campaign = {"complete": False, "phase": "descending"}
        code, start, apply, _ = self.run_unlock(
            ["unlock", "--all", "--dry-run"], driver=driver, campaign=campaign
        )
        self.assertEqual(code, 10)  # The pending power cycle is still marked.
        apply.assert_not_called()
        start.assert_not_called()
        self.record_consent()
        code, start, apply, _ = self.run_unlock(
            ["unlock", "--all", "--dry-run"],
            driver=self.STAGED,
            campaign={"complete": True},
        )
        self.assertEqual(code, 0)
        self.assertTrue(self.consent().exists())  # A dry run clears nothing.
