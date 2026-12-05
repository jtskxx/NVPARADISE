import base64
import contextlib
import hashlib
import io
import os
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from nvparadise import initramfs, operations, tensor
from nvparadise.branding import render_result
from nvparadise.cli import build_parser, command_tensor, interactive_argv
from nvparadise.files import write_json
from nvparadise.gpu_profiles import PROFILES_BY_ID, tensor_devices
from nvparadise.host import HostError
from tests import requires_build_inputs
from tests.fixtures.drivers import CARD_A, CARD_B, PCI_A, PCI_B, TensorFixture

DEVICE_A = {
    "pci": PCI_A,
    "profile": "rtx3070",
    "device": "2484",
    "name": "GeForce RTX 3070",
    "evidence": "Community hardware reports",
    "driver": "nvidia",
}


class TensorTests(TensorFixture, unittest.TestCase):
    @requires_build_inputs
    def test_pinned_source_contains_licenses_and_every_profile_id(self):
        members = tensor.source_members()
        self.assertIn("licenses/GPL-2.0.txt", list(members))
        self.assertIn("firmware/NOTICE.md", list(members))
        self.assertFalse(any(name.endswith(".bin") for name in members))
        source = b"\n".join(
            payload for name, payload in members.items() if name.endswith(".c")
        ).decode()
        for device, profile in PROFILES_BY_ID.items():
            if profile.backend != "ampere":
                continue
            self.assertTrue(
                "0x" + device in source, f"PCI ID {device} is missing upstream"
            )

    @requires_build_inputs
    def test_default_backend_firmware_verifier_runs_on_python_310(self):
        members = tensor.source_members()
        self.assertNotIn(b"hashlib.file_digest", members["firmware/fetch_artifacts.py"])

    @requires_build_inputs
    def test_default_backend_carrier_points_at_the_live_archive(self):
        members = tensor.source_members()
        manifest = members["firmware/artifacts-610.43.03.json"]
        self.assertNotIn(b"archive.cachyos.org", manifest)
        self.assertIn(b"archive.archlinux.org", manifest)
        # The extracted GSP firmware keeps its own pinned checksum.
        self.assertIn(
            b"572373620a37418f24dc16b5031c39338778c3257e48e8408de9a57291b24f3a",
            manifest,
        )

    @requires_build_inputs
    def test_source_corruption_is_rejected(self):
        with (
            patch.object(tensor, "SOURCE_SHA256", "0" * 64),
            self.assertRaisesRegex(HostError, "checksum mismatch"),
        ):
            tensor.source_members()

    def test_detection_uses_pci_identity_and_display_class(self):
        rows = [
            ("2484", "10de", "030000"),
            ("2204", "10de", "030200"),
            ("2484", "10de", "040300"),
            ("2484", "1002", "030000"),
            ("2082", "10de", "030000"),
            ("2205", "10de", "030000"),
            ("2520", "10de", "030000"),
            ("2882", "10de", "030000"),
        ]
        for index, (device, vendor, device_class) in enumerate(rows):
            path = self.root / f"0000:{index:02x}:00.0"
            path.mkdir()
            for name, value in (
                ("device", device),
                ("vendor", vendor),
                ("class", device_class),
            ):
                (path / name).write_text("0x" + value)
        found = tensor_devices(self.root)
        self.assertEqual(
            [row["profile"] for row in found], ["rtx3070", "rtx3090", "rtx4060"]
        )

    def test_wrong_model_cannot_be_enabled(self):
        with patch.object(tensor, "tensor_devices", return_value=[DEVICE_A]):
            with self.assertRaisesRegex(HostError, "not detected"):
                tensor.select_device("rtx3090", PCI_A)
            self.assertEqual(tensor.select_device("rtx3070", "01:00.0"), DEVICE_A)

    def test_corrupt_state_is_rejected(self):
        for state in (
            [],
            {
                "schema": tensor.SCHEMA,
                "cards": {PCI_A: {"profile": [], "device": "2484"}},
                "files": {},
            },
            {"schema": tensor.SCHEMA, "cards": {}, "files": {"/etc/passwd": "a" * 64}},
        ):
            write_json(self.paths.state, state)
            with self.assertRaises(HostError):
                tensor.load_state(self.paths)

    def test_boot_hook_preserves_udev_dependencies_with_both_variable_spellings(self):
        hook = tensor.render_boot_files({PCI_A: CARD_A}, self.paths)[
            self.paths.hook
        ].decode()
        functions = self.root / "hook-functions"
        functions.write_text('manual_add_modules() { test "$1" = gpu_unlock; }\n')
        hook = hook.replace("/usr/share/initramfs-tools/hook-functions", str(functions))
        hook_path = self.root / "hook.sh"
        hook_path.write_text(hook)
        destination = self.root / "initrd"
        scripts = destination / "scripts/init-top"
        scripts.mkdir(parents=True)
        (scripts / "00-nvparadise-tensor").touch()
        for name in ("PREREQ", "PREREQS"):
            udev = scripts / "udev"
            udev.write_text(
                f'#!/bin/sh -e\n{name}="existing-dependency"\n'
                f'case "$1" in prereqs) echo "${name}"; exit 0;; esac\nexit 9\n'
            )
            subprocess.run(
                ["sh", str(hook_path)],
                env={**os.environ, "DESTDIR": str(destination)},
                check=True,
            )
            result = subprocess.run(
                [str(udev), "prereqs"], capture_output=True, text=True, check=True
            )
            self.assertEqual(
                result.stdout.split(), ["00-nvparadise-tensor", "existing-dependency"]
            )
            self.assertEqual(udev.read_text().splitlines()[0], "#!/bin/sh -e")
            self.assertEqual(subprocess.run([str(udev), "boot"]).returncode, 9)

    def test_boot_loader_targets_only_matching_cards_and_supports_rescue(self):
        early = tensor.render_boot_files({PCI_A: CARD_A, PCI_B: CARD_B}, self.paths)[
            self.paths.early
        ].decode()
        sysfs = self.root / "sysfs"
        for pci, device in ((PCI_A, "2484"), (PCI_B, "2208")):
            (sysfs / pci).mkdir(parents=True)
            (sysfs / pci / "vendor").write_text("0x10de\n")
            (sysfs / pci / "device").write_text("0x" + device + "\n")
        cmdline = self.root / "cmdline"
        cmdline.write_text("quiet")
        log = self.root / "kmsg"
        captured = self.root / "captured"
        binary = self.root / "modprobe"
        binary.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{captured}"\n')
        binary.chmod(0o755)
        early = (
            early.replace("/sys/bus/pci/devices", str(sysfs))
            .replace("/proc/cmdline", str(cmdline))
            .replace("/dev/kmsg", str(log))
        )
        script = self.root / "early.sh"
        script.write_text(early)
        env = {**os.environ, "PATH": str(self.root) + ":" + os.environ["PATH"]}
        subprocess.run(["sh", str(script)], env=env, check=True)
        self.assertEqual(
            captured.read_text().splitlines(), ["gpu_unlock", f"targets={PCI_A}"]
        )
        captured.unlink()
        cmdline.write_text("quiet nvparadise.tensor=off")
        subprocess.run(["sh", str(script)], env=env, check=True)
        self.assertFalse(captured.exists())

    def test_commit_checks_every_boot_image_and_retains_other_cards(self):
        with patch.object(initramfs, "run", side_effect=self.extract_image) as extract:
            self.commit(self.blank_state(), {PCI_A: CARD_A, PCI_B: CARD_B})
        self.assertEqual(
            [call.args[0][1] for call in extract.call_args_list],
            ["/boot/initrd.img-kernel-a", "/boot/initrd.img-kernel-b"],
        )
        state = tensor.load_state(self.paths)
        self.commit(state, {PCI_B: CARD_B})
        self.assertNotIn(PCI_A, self.paths.early.read_text())
        self.assertIn(PCI_B, self.paths.early.read_text())
        self.assertEqual(tensor.load_state(self.paths)["cards"], {PCI_B: CARD_B})
        self.assertFalse(self.paths.journal.exists())

    def test_disabling_last_card_removes_only_managed_boot_files(self):
        self.commit(self.blank_state(), {PCI_A: CARD_A})
        sentinel = self.root / "other-hook"
        sentinel.write_text("existing")
        self.commit(tensor.load_state(self.paths), {})
        self.assertFalse(self.paths.early.exists())
        self.assertFalse(self.paths.hook.exists())
        self.assertEqual(sentinel.read_text(), "existing")
        self.assertEqual(tensor.load_state(self.paths)["cards"], {})

    def test_failed_image_rebuild_restores_prior_state_and_files(self):
        self.commit(self.blank_state(), {PCI_A: CARD_A})
        before = {
            path: path.read_bytes()
            for path in (self.paths.state, self.paths.hook, self.paths.early)
        }
        calls = []

        def fail_once(argv, **kwargs):
            calls.append(argv)
            if len(calls) == 1:
                raise HostError("synthetic rebuild failure")
            return self.successful_run(argv)

        with (
            patch.object(tensor, "_trusted"),
            patch.object(tensor, "run", side_effect=fail_once),
            contextlib.redirect_stderr(io.StringIO()),
            operations.session(),
        ):
            with self.assertRaisesRegex(HostError, "synthetic rebuild failure"):
                tensor.commit_cards(
                    tensor.load_state(self.paths), {PCI_B: CARD_B}, self.paths
                )
        self.assertEqual(len(calls), 2)
        self.assertEqual({path: path.read_bytes() for path in before}, before)
        self.assertFalse(self.paths.journal.exists())

    def test_missing_firmware_in_image_rolls_back(self):
        with (
            patch.object(tensor, "_trusted"),
            patch.object(tensor, "run", side_effect=self.successful_run),
            patch.object(
                tensor,
                "_image_payloads",
                return_value={"lib/firmware/missing.bin": "0" * 64},
            ),
        ):
            with self.assertRaisesRegex(HostError, "missing or stale contents"):
                tensor.commit_cards(self.blank_state(), {PCI_A: CARD_A}, self.paths)
        self.assertFalse(self.paths.early.exists())
        self.assertEqual(tensor.load_state(self.paths)["cards"], {})

    def test_failed_recovery_leaves_journal_for_retry(self):
        with (
            patch.object(tensor, "_trusted"),
            patch.object(tensor, "run", side_effect=HostError("rebuild failed")),
        ):
            with self.assertRaisesRegex(HostError, "recovery is pending"):
                tensor.commit_cards(self.blank_state(), {PCI_A: CARD_A}, self.paths)
        self.assertTrue(self.paths.journal.exists())
        with (
            patch.object(tensor, "_trusted"),
            patch.object(tensor, "run", side_effect=self.successful_run),
        ):
            tensor.recover_transaction(self.paths)
        self.assertFalse(self.paths.journal.exists())
        self.assertEqual(tensor.load_state(self.paths)["cards"], {})

    def test_external_boot_file_is_never_overwritten(self):
        self.paths.hook.write_text("someone else's hook")
        with patch.object(tensor, "_trusted"), patch.object(tensor, "run") as run:
            with self.assertRaisesRegex(HostError, "externally managed"):
                tensor.commit_cards(self.blank_state(), {PCI_A: CARD_A}, self.paths)
        run.assert_not_called()
        self.assertEqual(self.paths.hook.read_text(), "someone else's hook")

    def test_recovery_validates_all_records_before_writing(self):
        self.paths.hook.write_text("old")
        write_json(
            self.paths.journal,
            {
                "schema": "nvparadise.tensor-transaction.v1",
                "state": self.blank_state(),
                "before": {
                    str(self.paths.hook): {
                        "data": base64.b64encode(b"old").decode(),
                        "mode": 0o755,
                    },
                    str(self.paths.early): {"data": "invalid!", "mode": 0o755},
                },
                "after": {str(self.paths.hook): None, str(self.paths.early): None},
            },
        )
        with patch.object(tensor, "_trusted"), patch.object(tensor, "run") as run:
            with self.assertRaisesRegex(HostError, "invalid tensor transaction record"):
                tensor.recover_transaction(self.paths)
        run.assert_not_called()
        self.assertEqual(self.paths.hook.read_text(), "old")

    def test_status_never_treats_configuration_as_hardware_success(self):
        self.commit(self.blank_state(), {PCI_A: CARD_A})
        with (
            patch.object(tensor, "tensor_devices", return_value=[DEVICE_A]),
            patch.object(tensor, "boot_id", return_value="previous"),
            patch.object(
                tensor,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], 0, f"pci {PCI_A}: gpu_unlock: unlocked\n", ""
                ),
            ),
        ):
            result = tensor.status(paths=self.paths)
        self.assertIn("Awaiting cold boot", result["gpus"][0]["observed"])

    def test_status_reports_unbound_or_replaced_gpu(self):
        self.commit(self.blank_state(), {PCI_A: CARD_A})
        with (
            patch.object(
                tensor,
                "tensor_devices",
                return_value=[{**DEVICE_A, "driver": "vfio-pci", "device": "2488"}],
            ),
            patch.object(tensor, "boot_id", return_value="new"),
            patch.object(
                tensor, "run", return_value=subprocess.CompletedProcess([], 1, "", "")
            ),
        ):
            result = tensor.status(paths=self.paths)
        self.assertIn("missing or replaced", result["gpus"][0]["observed"])
        self.assertIn("vfio-pci", result["gpus"][0]["observed"])

    def test_resume_requires_fresh_per_gpu_evidence(self):
        result = tensor.kernel_evidence(
            [
                f"pci {PCI_A}: gpu_unlock: unlocked",
                f"pci {PCI_B}: gpu_unlock: unlocked",
                "PM: suspend entry (deep)",
                f"pci {PCI_A}: gpu_unlock: unlocked again after resume",
            ]
        )
        self.assertIn("confirmed", result[PCI_A])
        self.assertIn("Unverified", result[PCI_B])
        failed = tensor.kernel_evidence(
            [
                f"pci {PCI_A}: gpu_unlock: unlocked",
                f"pci {PCI_A}: gpu_unlock: failed (-5)",
            ]
        )
        self.assertIn("failed", failed[PCI_A])

    def test_status_rejects_receipts_from_another_backend(self):
        self.commit(self.blank_state(), {PCI_A: CARD_A})
        for module, expected in (
            ("nvparadise_ada_unlock", "different Tensor backend"),
            ("gpu_unlock", "Boot unlock confirmed"),
        ):
            with (
                self.subTest(module=module),
                patch.object(tensor, "tensor_devices", return_value=[DEVICE_A]),
                patch.object(tensor, "boot_id", return_value="current"),
                patch.object(
                    tensor,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        [], 0, f"pci {PCI_A}: {module}: unlocked\n", ""
                    ),
                ),
            ):
                result = tensor.status(paths=self.paths)
            self.assertEqual(result["gpus"][0]["setting"], "Enabled for boot")
            self.assertIn(expected, result["gpus"][0]["observed"])

    def test_later_wrong_backend_receipt_invalidates_earlier_success(self):
        result = tensor.kernel_evidence(
            [
                f"pci {PCI_A}: gpu_unlock: unlocked",
                f"pci {PCI_A}: nvparadise_ada_unlock: unlocked",
            ],
            expected_modules={PCI_A: "gpu_unlock"},
        )
        self.assertIn("different Tensor backend", result[PCI_A])

    def test_repeated_enable_preserves_receipt_without_rebuilding_boot_images(self):
        self.commit(self.blank_state(), {PCI_A: CARD_A})
        before = self.paths.state.read_bytes()
        with (
            patch.object(tensor, "_preflight"),
            patch.object(tensor, "_trusted"),
            patch.object(tensor, "tensor_devices", return_value=[DEVICE_A]),
            patch.object(tensor, "_prepare_backends"),
            patch.object(tensor, "boot_id", return_value="current"),
            patch.object(tensor, "commit_cards") as commit,
        ):
            result = tensor.enable("rtx3070", PCI_A, self.paths)
        commit.assert_not_called()
        self.assertFalse(result["changed"])
        self.assertEqual(self.paths.state.read_bytes(), before)

    def test_repairing_missing_boot_configuration_requires_a_new_boot(self):
        self.commit(self.blank_state(), {PCI_A: CARD_A})
        self.paths.early.unlink()
        with (
            patch.object(tensor, "_preflight"),
            patch.object(tensor, "_trusted"),
            patch.object(tensor, "tensor_devices", return_value=[DEVICE_A]),
            patch.object(tensor, "_prepare_backends"),
            patch.object(tensor, "boot_id", return_value="current"),
            patch.object(tensor, "commit_cards") as commit,
        ):
            result = tensor.enable("rtx3070", PCI_A, self.paths)
        self.assertTrue(result["changed"])
        self.assertEqual(commit.call_args.args[1][PCI_A]["armed_boot_id"], "current")

    def test_repeated_enable_repairs_stale_image_and_requires_a_new_boot(self):
        self.commit(self.blank_state(), {PCI_A: CARD_A})
        with (
            patch.object(tensor, "_preflight"),
            patch.object(tensor, "_trusted"),
            patch.object(tensor, "tensor_devices", return_value=[DEVICE_A]),
            patch.object(tensor, "_prepare_backends"),
            patch.object(tensor, "boot_id", return_value="current"),
            patch.object(
                tensor,
                "_verify_images",
                side_effect=HostError("missing or stale contents"),
            ),
            patch.object(tensor, "commit_cards") as commit,
        ):
            result = tensor.enable("rtx3070", PCI_A, self.paths)
        self.assertTrue(result["changed"])
        self.assertEqual(commit.call_args.args[1][PCI_A]["armed_boot_id"], "current")

    def test_enable_refuses_replaced_configured_identity_before_preparing(self):
        self.commit(self.blank_state(), {PCI_A: CARD_B})
        with (
            patch.object(tensor, "_preflight"),
            patch.object(tensor, "_trusted"),
            patch.object(tensor, "tensor_devices", return_value=[DEVICE_A]),
            patch.object(tensor, "_prepare_backends") as prepare,
            patch.object(tensor, "commit_cards") as commit,
        ):
            with self.assertRaisesRegex(
                HostError, "configured Tensor identity differs"
            ):
                tensor.enable("rtx3070", PCI_A, self.paths)
        prepare.assert_not_called()
        commit.assert_not_called()

    def test_enable_rechecks_exact_target_after_backend_preparation(self):
        replacement = {**DEVICE_A, "device": "2488"}
        with (
            patch.object(tensor, "_preflight"),
            patch.object(tensor, "_trusted"),
            patch.object(
                tensor, "tensor_devices", side_effect=[[DEVICE_A], [replacement]]
            ),
            patch.object(tensor, "_prepare_backends"),
            patch.object(tensor, "commit_cards") as commit,
        ):
            with self.assertRaisesRegex(HostError, "identity changed"):
                tensor.enable("rtx3070", PCI_A, self.paths)
        commit.assert_not_called()

    def test_workflow_identity_guard_runs_after_build_and_before_publication(self):
        order = []

        def verify_target():
            order.append("verify")
            raise HostError("same-model GPU UUID changed during build")

        with (
            patch.object(tensor, "_preflight"),
            patch.object(tensor, "_trusted"),
            patch.object(tensor, "tensor_devices", return_value=[DEVICE_A]),
            patch.object(
                tensor,
                "_prepare_backends",
                side_effect=lambda *args: order.append("build"),
            ),
            patch.object(tensor, "commit_cards") as commit,
        ):
            with self.assertRaisesRegex(HostError, "UUID changed"):
                tensor.enable("rtx3070", PCI_A, self.paths, verify_target=verify_target)
        self.assertEqual(order, ["build", "verify"])
        commit.assert_not_called()

    def test_tensor_menu_selects_physical_card(self):
        choices = ["2", "3", "1", "1", "1", "2"]
        with (
            patch("builtins.input", side_effect=choices),
            patch(
                "nvparadise.console.menu.tensor_devices",
                return_value=[DEVICE_A, {**DEVICE_A, "pci": PCI_B}],
            ),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            argv = interactive_argv()
        self.assertEqual(argv, ["tensor", "enable", "--gpu", "rtx3070", "--pci", PCI_B])

    def test_tensor_status_does_not_enter_cmp_pipeline(self):
        args = build_parser().parse_args(["tensor", "status", "--gpu", "rtx3070"])
        with (
            patch.object(
                tensor,
                "status",
                return_value={
                    "status": "tensor-status",
                    "gpus": [],
                    "pending_recovery": False,
                },
            ) as status,
            patch("nvparadise.cli.command_start") as cmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(command_tensor(args), 0)
        status.assert_called_once_with(None, "rtx3070")
        cmp.assert_not_called()

    def test_tensor_result_gives_tensor_next_step(self):
        result = render_result(
            {
                "status": "tensor-enabled",
                "gpu": "GeForce RTX 3070",
                "pci": PCI_A,
                "setting": "Enabled for next cold boot",
                "next": "Check Tensor Core unlock status.",
            },
            color=False,
        )
        self.assertIn("RTX 3070", result)
        self.assertIn("Tensor Core unlock status", result)
        self.assertNotIn("nvparadise start", result)

    def test_backend_builds_all_boot_kernels_and_reuses_verified_modules(self):
        members = {
            "kernel/gpu_unlock/main.c": b"source",
            "kernel/gpu_unlock/dkms.conf": b"dkms",
            "licenses/GPL-2.0.txt": b"license",
        }
        assets = {"firmware.bin": b"firmware", "NVIDIA-LICENSE": b"license"}
        self.paths.cache.mkdir()
        (self.paths.cache / "assets").mkdir()
        for name, payload in assets.items():
            (self.paths.cache / "assets" / name).write_bytes(payload)
        kernels = ["kernel-a", "kernel-b"]
        for kernel in kernels:
            (self.root / kernel).write_bytes(kernel.encode())
        calls = []

        def run(argv, **kwargs):
            calls.append(argv)
            output = ""
            if argv[:3] == ["modinfo", "-F", "version"]:
                output = tensor.MODULE_VERSION
            elif argv[:3] == ["modinfo", "-F", "vermagic"]:
                output = Path(argv[-1]).name + " SMP"
            return subprocess.CompletedProcess(argv, 0, output, "")

        original_is_dir = Path.is_dir

        def is_dir(path):
            return (
                True
                if str(path).startswith("/lib/modules/kernel-") and path.name == "build"
                else original_is_dir(path)
            )

        with (
            patch.object(tensor, "source_members", return_value=members),
            patch.object(
                tensor,
                "_firmware_hashes",
                return_value={
                    name: hashlib.sha256(data).hexdigest()
                    for name, data in assets.items()
                },
            ),
            patch.object(tensor, "_boot_kernels", return_value=kernels),
            patch.object(tensor, "_trusted"),
            patch.object(
                tensor, "_module_path", side_effect=lambda kernel: self.root / kernel
            ),
            patch.object(tensor.shutil, "which", return_value="/usr/bin/tool"),
            patch.object(Path, "is_dir", is_dir),
            patch.object(tensor, "run", side_effect=run),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            tensor.ensure_backend(self.paths)
            self.assertEqual(
                [
                    call[call.index("-k") + 1]
                    for call in calls
                    if call[:2] == ["dkms", "install"]
                ],
                kernels,
            )
            self.assertFalse(
                any(call[0] in {"modprobe", "update-initramfs"} for call in calls)
            )
            calls.clear()
            tensor.ensure_backend(self.paths)
            self.assertEqual(calls, [])
            (self.paths.source / "main.c").write_bytes(b"different installation")
            with self.assertRaisesRegex(HostError, "different gpu-unlock source"):
                tensor.ensure_backend(self.paths)
        self.assertFalse(self.paths.hook.exists())

    @requires_build_inputs
    def test_backend_refuses_missing_headers_before_writing_source_or_boot_files(self):
        with (
            patch.object(
                tensor, "_boot_kernels", return_value=["nvparadise-nonexistent-kernel"]
            ),
            patch.object(tensor, "_trusted"),
            patch.object(tensor.shutil, "which", return_value="/usr/bin/tool"),
            patch.object(tensor, "run") as run,
        ):
            with self.assertRaisesRegex(
                HostError, "Missing headers: nvparadise-nonexistent-kernel"
            ):
                tensor.ensure_backend(self.paths)
        run.assert_not_called()
        self.assertFalse(self.paths.source.exists())
        self.assertFalse(self.paths.hook.exists())


if __name__ == "__main__":
    unittest.main()
