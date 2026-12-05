import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from nvparadise import cmp_driver as driver
from nvparadise import p2p
from nvparadise.cli import (
    _install_or_validate_cmp,
    build_parser,
    command_p2p,
    interactive_argv,
)
from nvparadise.files import write_json
from nvparadise.host import HostError
from tests.fixtures.drivers import CmpDriverFixture


class DriverTests(CmpDriverFixture, unittest.TestCase):
    def commit(self, changes, state=None, **kwargs):
        with patch.object(driver, "trusted"), patch.object(driver, "_refresh"):
            driver.commit(
                changes,
                state or driver.load_state(self.paths),
                ["test-kernel"],
                self.paths,
                **kwargs,
            )

    def test_kernel_hook_uses_working_interpreter_and_quotes_paths(self):
        interpreter = self.root / "isolated python"
        interpreter.write_text(
            '#!/bin/sh\nprintf "%s\\n" "$@" > "$NVPARADISE_HOOK_ARGS"\n'
        )
        interpreter.chmod(0o755)
        manager = self.root / "manager's archive.pyz"
        hook, captured = self.root / "hook", self.root / "arguments"
        with (
            patch.object(driver, "trusted"),
            patch.object(driver.sys, "executable", str(interpreter)),
        ):
            hook.write_text(driver.rebuild_hook(manager))
        subprocess.run(
            ["/bin/sh", str(hook), "6.1.0-test"],
            check=True,
            env={**os.environ, "NVPARADISE_HOOK_ARGS": str(captured)},
        )
        self.assertEqual(
            captured.read_text().splitlines(), [str(manager), "6.1.0-test"]
        )
        missing = subprocess.run(["/bin/sh", str(hook)], capture_output=True)
        self.assertNotEqual(missing.returncode, 0)
        interpreter.chmod(0o644)
        with (
            patch.object(driver, "trusted"),
            self.assertRaisesRegex(HostError, "not executable"),
        ):
            driver.rebuild_hook(manager, interpreter)

    def test_transaction_preserves_original_across_reinstall_and_can_release_ownership(
        self,
    ):
        module = driver.module_dir("test-kernel", self.paths) / "nvidia.ko"
        module.parent.mkdir(parents=True)
        module.write_bytes(b"previous driver")
        self.commit({module: (b"first maintained driver", 0o644)})
        state = driver.load_state(self.paths)
        original = state["originals"][str(module)]
        self.commit({module: (b"updated maintained driver", 0o644)})
        self.assertEqual(
            driver.load_state(self.paths)["originals"][str(module)], original
        )
        with patch.object(driver, "trusted"):
            payload = driver._read_backup(original, self.paths)
        empty = {
            "schema": driver.SCHEMA,
            "files": {},
            "originals": {},
            "kernels": {},
            "p2p": False,
        }
        self.commit({module: payload}, empty, release_ownership=True)
        self.assertEqual(module.read_bytes(), b"previous driver")
        self.assertEqual(driver.load_state(self.paths)["files"], {})
        self.assertEqual(driver.load_state(self.paths)["originals"], {})

    def test_completed_transactions_keep_only_the_original_backup(self):
        module = driver.module_dir("test-kernel", self.paths) / "nvidia.ko"
        module.parent.mkdir(parents=True)
        module.write_bytes(b"previous driver")
        for payload in (b"first", b"second", b"third"):
            self.commit({module: (payload, 0o644)})
        original = Path(
            driver.load_state(self.paths)["originals"][str(module)]["backup"]
        )
        backups = [path for path in self.paths.backups.rglob("*") if path.is_file()]
        self.assertEqual(backups, [original])
        self.assertEqual(original.read_bytes(), b"previous driver")

    def test_boot_rebuild_failure_restores_module_and_configuration(self):
        module = driver.module_dir("test-kernel", self.paths) / "nvidia.ko"
        self.commit({module: (b"old", 0o644), self.paths.depmod: (b"previous", 0o644)})
        before = self.paths.state.read_bytes()
        with (
            patch.object(driver, "trusted"),
            patch.object(
                driver, "_refresh", side_effect=[HostError("rebuild failed"), None]
            ),
        ):
            with self.assertRaisesRegex(HostError, "rebuild failed"):
                driver.commit(
                    {module: (b"new", 0o644), self.paths.depmod: (b"updated", 0o644)},
                    driver.load_state(self.paths),
                    ["test-kernel"],
                    self.paths,
                )
        self.assertEqual(module.read_bytes(), b"old")
        self.assertEqual(self.paths.depmod.read_bytes(), b"previous")
        self.assertEqual(self.paths.state.read_bytes(), before)
        self.assertFalse(self.paths.journal.exists())

    def test_recovery_failure_keeps_journal_and_retry_restores(self):
        with (
            patch.object(driver, "trusted"),
            patch.object(driver, "_refresh", side_effect=HostError("disk full")),
        ):
            with self.assertRaisesRegex(HostError, "Recovery is pending"):
                driver.commit(
                    {self.paths.depmod: (b"new", 0o644)},
                    driver.load_state(self.paths),
                    ["kernel"],
                    self.paths,
                )
        self.assertTrue(self.paths.journal.exists())
        with patch.object(driver, "trusted"), patch.object(driver, "_refresh"):
            driver.recover(self.paths)
        self.assertFalse(self.paths.depmod.exists())
        self.assertFalse(self.paths.journal.exists())

    def test_corrupt_recovery_backup_is_refused_before_any_restore(self):
        module = driver.module_dir("kernel", self.paths) / "nvidia.ko"
        self.commit({module: (b"old", 0o644)})
        with (
            patch.object(driver, "trusted"),
            patch.object(driver, "_refresh", side_effect=HostError("failure")),
        ):
            with self.assertRaises(HostError):
                driver.commit(
                    {module: (b"new", 0o644)},
                    driver.load_state(self.paths),
                    ["kernel"],
                    self.paths,
                )
        journal = json.loads(self.paths.journal.read_text())
        Path(journal["before"][str(module)]["backup"]).write_bytes(b"tampered")
        with (
            patch.object(driver, "trusted"),
            patch.object(driver, "_refresh") as refresh,
        ):
            with self.assertRaisesRegex(HostError, "checksum mismatch"):
                driver.recover(self.paths)
        refresh.assert_not_called()
        self.assertEqual(module.read_bytes(), b"old")

    def test_external_changes_and_unmanaged_configuration_are_not_overwritten(self):
        self.paths.depmod.write_text("existing unrelated config")
        with self.assertRaisesRegex(HostError, "outside NVParadise"):
            self.commit({self.paths.depmod: (b"new", 0o644)})
        self.paths.depmod.unlink()
        self.commit({self.paths.depmod: (b"owned", 0o644)})
        self.paths.depmod.write_text("edited externally")
        with self.assertRaisesRegex(HostError, "changed externally"):
            self.commit({self.paths.depmod: (b"new", 0o644)})

    def test_unexpected_paths_cannot_enter_transaction(self):
        outside = self.root / "unrelated"
        with self.assertRaisesRegex(HostError, "unexpected driver mutation"):
            self.commit({outside: (b"write", 0o644)})
        self.assertFalse(outside.exists())
        self.assertFalse(
            driver.allowed(
                self.paths.modules / "../kernel/updates/cmpunlocker/nvidia.ko",
                self.paths,
            )
        )
        self.assertFalse(
            driver.allowed(
                self.paths.modules / "../updates/cmpunlocker/nvidia.ko", self.paths
            )
        )
        for kernel in (".", "..", "kernel/../../etc"):
            with self.assertRaisesRegex(HostError, "invalid kernel"):
                driver.module_dir(kernel, self.paths)

    def test_malformed_driver_records_fail_with_actionable_errors(self):
        cases = (
            {"kernels": {"kernel": []}},
            {"profile": []},
            {"p2p": "false"},
            {"kernels": {"kernel": {"modules": []}}},
            {"kernels": {"kernel": {"modules": {"nvidia.ko": True}}}},
            {"originals": {str(self.paths.depmod): {"mode": [], "backup": []}}},
        )
        empty = driver.load_state(self.paths)
        for update in cases:
            with self.subTest(update=update):
                write_json(self.paths.state, {**empty, **update})
                with self.assertRaises(HostError):
                    driver.load_state(self.paths)

    def test_malformed_recovery_journal_does_not_restore_any_files(self):
        state = driver.load_state(self.paths)
        self.paths.depmod.write_bytes(b"keep")
        journal = {
            "schema": "nvparadise.driver-transaction.v1",
            "state": state,
            "before": {str(self.paths.depmod): None},
            "after": {str(self.paths.depmod): []},
            "kernels": [],
        }
        for update in ({}, {"after": {str(self.paths.depmod): None}, "kernels": None}):
            write_json(self.paths.journal, {**journal, **update})
            with (
                patch.object(driver, "trusted"),
                patch.object(driver, "_refresh") as refresh,
                self.assertRaises(HostError),
            ):
                driver.recover(self.paths)
            self.assertEqual(self.paths.depmod.read_bytes(), b"keep")
            refresh.assert_not_called()

    def test_failed_module_selection_verification_rolls_back(self):
        with self.assertRaisesRegex(HostError, "selected stock"):
            self.commit(
                {self.paths.depmod: (b"override", 0o644)},
                verify=lambda: (_ for _ in ()).throw(HostError("selected stock")),
            )
        self.assertFalse(self.paths.depmod.exists())

    def test_kernel_update_archive_contains_its_import_dependencies(self):
        with zipfile.ZipFile(io.BytesIO(driver._manager_archive())) as archive:
            self.assertIn("nvparadise/cmp_driver.py", archive.namelist())
            self.assertIn("nvparadise/host.py", archive.namelist())
            self.assertIn("nvparadise/constants.py", archive.namelist())
            self.assertIn(
                "nvparadise/gpus/rtx30/rtx3080/profile.json", archive.namelist()
            )
            self.assertNotIn("nvparadise/_cmpunlocker", archive.namelist())
        executable = self.root / "manager.pyz"
        executable.write_bytes(driver._manager_archive())
        result = subprocess.run(
            [sys.executable, "-I", str(executable)],
            capture_output=True,
            text=True,
            cwd=self.root,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("kernel update requires one kernel release", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_firmware_must_exist_before_driver_can_be_published(self):
        firmware = self.root / "firmware"
        firmware.mkdir()
        dependencies = "nvidia/test/gsp_ga10x.bin\nnvidia/test/ucodes_ga10x.bin\n"
        with patch.object(
            driver,
            "run",
            return_value=subprocess.CompletedProcess([], 0, dependencies, ""),
        ):
            with self.assertRaisesRegex(HostError, "firmware matching"):
                driver.check_firmware(self.root / "nvidia.ko", firmware)
            (firmware / "nvidia/test").mkdir(parents=True)
            (firmware / "nvidia/test/gsp_ga10x.bin").touch()
            (firmware / "nvidia/test/ucodes_ga10x.bin.zst").touch()
            driver.check_firmware(self.root / "nvidia.ko", firmware)

    def test_second_kernel_build_failure_does_not_publish_partial_installation(self):
        for kernel in ("kernel-a", "kernel-b"):
            (self.paths.modules / kernel / "build").mkdir(parents=True)
        with (
            patch.object(driver, "select_profile"),
            patch.object(driver, "preflight"),
            patch.object(driver, "recover"),
            patch.object(driver, "trusted"),
            patch.object(
                driver, "load_source", return_value={"release": "1", "upstream": {}}
            ),
            patch.object(driver, "installed_version", return_value="610.57.04"),
            patch.object(
                driver,
                "prepare_source",
                side_effect=lambda _checkout, workspace, *_args: (
                    workspace.mkdir(),
                    workspace,
                )[1],
            ),
            patch.object(
                driver,
                "_verify_modules",
                return_value={name: b"module" for name in driver.CMP_MODULE_NAMES},
            ),
            patch.object(driver, "check_firmware"),
            patch.object(driver, "commit") as commit,
            patch.object(
                driver, "run", side_effect=[None, HostError("kernel-b build failed")]
            ),
        ):
            with self.assertRaisesRegex(HostError, "kernel-b build failed"):
                driver.install(
                    self.root / "checkout", ["kernel-a", "kernel-b"], self.paths
                )
        commit.assert_not_called()
        self.assertFalse(self.paths.state.exists())
        # Build trees are removed after both the successful and the failed kernel.
        self.assertEqual(list(self.paths.cache.iterdir()), [])

    def test_kernel_hook_recovers_pending_transaction_before_reusing_modules(self):
        state = {
            "checkout": "/owned/sources",
            "bundle_id": "bundle",
            "kernels": {
                "kernel": {
                    "version": "610.57.04",
                    "bundle_id": "bundle",
                    "modules": dict.fromkeys(driver.CMP_MODULE_NAMES, "digest"),
                }
            },
        }
        events = []
        with (
            patch.object(sys, "argv", ["manager.pyz", "kernel"]),
            patch(
                "nvparadise.host.operation_lock", return_value=contextlib.nullcontext()
            ),
            patch.object(driver, "preflight"),
            patch.object(
                driver, "recover", side_effect=lambda: events.append("recover")
            ),
            patch.object(
                driver,
                "load_state",
                side_effect=lambda: (events.append("state"), state)[1],
            ),
            patch.object(driver, "load_source", return_value={}),
            patch.object(driver, "installed_version", return_value="610.57.04"),
            patch.object(driver, "boot_kernels", return_value=["kernel"]),
            patch.object(driver.Path, "is_file", return_value=True),
            patch.object(driver, "sha256_file", return_value="digest"),
            patch.object(driver, "install") as install,
        ):
            self.assertEqual(driver.kernel_update(), 0)
        self.assertEqual(events, ["recover", "state"])
        install.assert_not_called()

    def test_kernel_hook_rebuilds_incomplete_module_manifest(self):
        state = {
            "checkout": "/owned/sources",
            "bundle_id": "bundle",
            "kernels": {
                "kernel": {
                    "version": "610.57.04",
                    "bundle_id": "bundle",
                    "modules": {"nvidia.ko": "digest"},
                }
            },
        }
        with (
            patch.object(sys, "argv", ["manager.pyz", "kernel"]),
            patch(
                "nvparadise.host.operation_lock", return_value=contextlib.nullcontext()
            ),
            patch.object(driver, "preflight"),
            patch.object(driver, "recover"),
            patch.object(driver, "load_state", return_value=state),
            patch.object(driver, "load_source", return_value={}),
            patch.object(driver, "installed_version", return_value="610.57.04"),
            patch.object(driver, "boot_kernels", return_value=["kernel"]),
            patch.object(driver.Path, "is_file", return_value=True),
            patch.object(driver, "sha256_file", return_value="digest"),
            patch.object(driver, "install") as install,
        ):
            self.assertEqual(driver.kernel_update(), 0)
        install.assert_called_once_with(
            Path("/owned/sources"), ["kernel"], profile="cmp170hx"
        )

    def test_partial_version_upgrade_prepares_every_boot_kernel_before_publication(
        self,
    ):
        state = driver.load_state(self.paths)
        state.update(
            version="610.43.03", kernels={"kernel-a": {"version": "610.43.03"}}
        )
        write_json(self.paths.state, state)
        (self.paths.modules / "kernel-b/build").mkdir(parents=True)
        with (
            patch.object(driver, "select_profile"),
            patch.object(driver, "preflight"),
            patch.object(driver, "recover"),
            patch.object(driver, "trusted"),
            patch.object(driver, "boot_kernels", return_value=["kernel-a", "kernel-b"]),
            patch.object(
                driver, "load_source", return_value={"release": "1", "upstream": {}}
            ),
            patch.object(driver, "installed_version", return_value="610.57.04"),
            patch.object(
                driver, "prepare_source", return_value=self.root / "source"
            ) as prepare,
            patch.object(
                driver,
                "_verify_modules",
                return_value=dict.fromkeys(driver.CMP_MODULE_NAMES, b"module"),
            ),
            patch.object(driver, "check_firmware"),
            patch.object(driver, "run"),
        ):
            with self.assertRaisesRegex(HostError, "matching kernel headers"):
                driver.prepare_install(self.root / "checkout", ["kernel-b"], self.paths)
            prepare.assert_not_called()
            (self.paths.modules / "kernel-a/build").mkdir(parents=True)
            prepared = driver.prepare_install(
                self.root / "checkout", ["kernel-b"], self.paths
            )
        self.assertEqual(prepared.kernels, ["kernel-a", "kernel-b"])
        self.assertEqual(
            {m["version"] for m in prepared.state["kernels"].values()}, {"610.57.04"}
        )
        self.assertEqual(driver.load_state(self.paths), state)

    def test_installed_driver_version_requires_matching_pinned_userspace(self):
        library = self.root / "libnvidia-ml.so.610.57.04"
        library.touch()
        link = self.root / "libnvidia-ml.so.1"
        link.symlink_to(library)
        result = subprocess.CompletedProcess(
            [], 0, f"libnvidia-ml.so.1 (libc6,x86-64) => {link}\n", ""
        )
        with patch.object(driver, "run", return_value=result):
            self.assertEqual(
                driver.installed_version({"sources": {"610.57.04": {}}}), "610.57.04"
            )
            with self.assertRaisesRegex(HostError, "not bundled"):
                driver.installed_version({"sources": {"610.43.03": {}}})

    def test_missing_headers_fail_before_compilation_or_publication(self):
        checkout = self.root / "checkout"
        with (
            patch.object(driver, "select_profile"),
            patch.object(driver, "preflight"),
            patch.object(driver, "recover"),
            patch.object(driver, "trusted"),
            patch.object(driver, "load_source", return_value={}),
            patch.object(driver, "installed_version", return_value="610.57.04"),
            patch.object(driver, "prepare_source") as prepare,
            patch.object(driver, "commit") as commit,
        ):
            with self.assertRaisesRegex(HostError, "matching kernel headers"):
                driver.install(checkout, ["missing-kernel"], self.paths)
        prepare.assert_not_called()
        commit.assert_not_called()

    def test_unsafe_and_corrupt_source_archives_are_rejected(self):
        checkout = self.root / "checkout"
        (checkout / "driver").mkdir(parents=True)
        (checkout / "sources").mkdir()
        archive = checkout / "sources/open-gpu-kernel-modules-1.2.3.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            item = tarfile.TarInfo("open-gpu-kernel-modules-1.2.3/../../escape")
            item.size = 1
            tar.addfile(item, io.BytesIO(b"x"))
        spec = {
            "schema": driver.SOURCE_SCHEMA,
            "files": {},
            "patches": [],
            "copies": {},
            "sources": {
                "1.2.3": {
                    "file": archive.name,
                    "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                }
            },
        }
        write_json(checkout / "driver/manifest.json", spec)
        with self.assertRaisesRegex(HostError, "unsafe NVIDIA"):
            driver.prepare_source(checkout, self.root / "extract", "1.2.3")
        self.assertFalse((self.root / "escape").exists())
        archive.write_bytes(b"corrupt")
        with self.assertRaisesRegex(HostError, "checksum mismatch"):
            driver.prepare_source(checkout, self.root / "extract2", "1.2.3")

    def test_cmp_menu_exposes_driver_and_p2p_without_changing_old_actions(self):
        for inputs, expected in (
            (["4", "1", "1"], ["unlock", "--all"]),
            (["4", "1", "3", "5", "2"], ["driver", "status"]),
            (["4", "1", "3", "5", "1"], ["driver", "install", "--gpu", "cmp170hx"]),
            (["4", "1", "3", "2", "3"], ["p2p", "verify"]),
            (["4", "1", "3", "1", "4"], ["rollback"]),
        ):
            with (
                patch("builtins.input", side_effect=inputs),
                patch("nvparadise.console.menu_state.maintenance", return_value={}),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(interactive_argv(), expected)

    def test_live_module_option_reads_sysfs_then_the_proc_registry(self):
        parameters, registry = self.root / "parameters", self.root / "params"
        parameters.mkdir()

        def live():
            return driver.module_option_live(
                "NVreg_Option", "Option", parameters=parameters, registry=registry
            )

        self.assertFalse(live())  # Neither view is readable.
        registry.write_text("Other: 1\nOption: 1\n")
        self.assertTrue(live())
        (parameters / "NVreg_Option").write_text("0\n")
        self.assertFalse(live())  # The loaded module's own value wins.

    def test_p2p_enable_rejects_single_gpu_before_install(self):
        args = build_parser().parse_args(["p2p", "enable"])
        with (
            patch.object(p2p, "eligible", return_value=["0000:01:00.0"]),
            patch.object(driver, "install") as install,
        ):
            with self.assertRaisesRegex(HostError, "at least two"):
                command_p2p(args)
        install.assert_not_called()

    def test_topology_tuning_rejects_pending_or_modified_driver_state(self):
        checkout = self.root / "checkout"
        (checkout / "driver").mkdir(parents=True)
        (checkout / "driver/manifest.json").write_text("{}")
        args = build_parser().parse_args(["start"])
        for report in (
            {"pending_recovery": True, "changed_files": []},
            {"pending_recovery": False, "changed_files": ["module"]},
        ):
            with (
                patch(
                    "nvparadise.cli.embedded_cmpunlocker_checkout",
                    return_value=checkout,
                ),
                patch.object(driver, "status", return_value=report),
                patch("nvparadise.cli.validate_cmp_install") as validate,
            ):
                with self.assertRaisesRegex(HostError, "before topology tuning"):
                    _install_or_validate_cmp(args)
            validate.assert_not_called()

    def test_p2p_disable_preserves_driver_and_sm_configuration(self):
        state = driver.load_state(self.paths)
        state.update({"p2p": True, "kernels": {"kernel": {}}})
        self.commit(
            {self.paths.p2p_config: (b"options nvidia NVreg_NVParadiseP2P=1\n", 0o644)},
            state,
        )
        with (
            patch.object(driver, "preflight"),
            patch.object(driver, "trusted"),
            patch.object(driver, "_refresh"),
            patch.object(
                p2p,
                "run",
                side_effect=lambda *a, **kw: subprocess.CompletedProcess(
                    [],
                    0,
                    self.paths.p2p_config.read_text()
                    if self.paths.p2p_config.exists()
                    else "",
                    "",
                ),
            ),
        ):
            p2p.set_enabled(False, self.paths)
        final = driver.load_state(self.paths)
        self.assertFalse(final["p2p"])
        self.assertIn("kernel", final["kernels"])
        self.assertFalse(self.paths.p2p_config.exists())

    def test_failed_p2p_option_removal_restores_enabled_setting(self):
        state = driver.load_state(self.paths)
        state.update(p2p=True, kernels={"kernel": {}})
        option = "options nvidia NVreg_NVParadiseP2P=1\n"
        self.commit({self.paths.p2p_config: (option.encode(), 0o644)}, state)
        before = self.paths.state.read_bytes()
        with (
            patch.object(driver, "preflight"),
            patch.object(driver, "trusted"),
            patch.object(driver, "_refresh"),
            patch.object(
                p2p, "run", return_value=subprocess.CompletedProcess([], 0, option, "")
            ),
            self.assertRaisesRegex(HostError, "configuration readback failed"),
        ):
            p2p.set_enabled(False, self.paths)
        self.assertEqual(self.paths.p2p_config.read_text(), option)
        self.assertEqual(self.paths.state.read_bytes(), before)
        self.assertFalse(self.paths.journal.exists())

    def test_capabilities_do_not_count_as_verified_transfers(self):
        with (
            patch.object(p2p, "eligible", return_value=["a", "b"]),
            patch.object(p2p, "live_enabled", return_value=True),
            patch.object(
                driver,
                "status",
                return_value={
                    "pending_recovery": False,
                    "changed_files": [],
                    "reboot_required": False,
                },
            ),
        ):
            document = p2p.status(self.paths, self.root / "no-results")
        self.assertIn("Not verified", document["observed"])

    def test_p2p_verify_tests_every_direction_and_stops_on_first_failure(self):
        state = driver.load_state(self.paths)
        state.update({"p2p": True, "bundle_id": "a" * 64})
        write_json(self.paths.state, state)
        cards = ["0000:01:00.0", "0000:02:00.0", "0000:03:00.0"]
        calls = []

        def execute(argv, **kwargs):
            calls.append(argv)
            return subprocess.CompletedProcess(
                argv,
                0,
                '{"passed":true,"stage":"complete","copy_gbps":5,"bytes":16777216,"cuda_error":0,"protocol":2,"sm_reads_verified":true,"sm_writes_verified":true}',
                "",
            )

        with (
            patch.object(driver, "preflight"),
            patch.object(driver, "trusted"),
            patch.object(
                driver,
                "status",
                return_value={
                    "pending_recovery": False,
                    "changed_files": [],
                    "reboot_required": False,
                },
            ),
            patch.object(p2p, "live_enabled", return_value=True),
            patch.object(p2p, "eligible", return_value=cards),
            patch.object(p2p, "gpu_client_processes", return_value=[]),
            patch.object(p2p, "run", side_effect=execute),
        ):
            result = p2p.verify(self.paths, self.root / "result.json")
            self.assertTrue(result["passed"])
            self.assertEqual(len(result["pairs"]), 6)
            self.assertEqual(
                {(item["source"], item["target"]) for item in result["pairs"]},
                {(a, b) for a in cards for b in cards if a != b},
            )
            with patch.object(
                p2p,
                "run",
                side_effect=[
                    subprocess.CompletedProcess([], 0, "", ""),
                    subprocess.CompletedProcess(
                        [], 1, '{"passed":false,"stage":"peer_read_integrity"}', ""
                    ),
                ],
            ):
                failed = p2p.verify(self.paths, self.root / "result.json")
            self.assertFalse(failed["passed"])
            self.assertEqual(len(failed["pairs"]), 1)

    def test_p2p_verification_rejects_incomplete_native_success_and_busy_gpu(self):
        state = driver.load_state(self.paths)
        state.update(p2p=True)
        write_json(self.paths.state, state)
        row = {
            "passed": True,
            "stage": "complete",
            "copy_gbps": 5,
            "bytes": 16777216,
            "cuda_error": 0,
            "protocol": 2,
            "sm_reads_verified": True,
            "sm_writes_verified": True,
        }
        with (
            patch.object(driver, "preflight"),
            patch.object(driver, "trusted"),
            patch.object(
                driver,
                "status",
                return_value={
                    "pending_recovery": False,
                    "changed_files": [],
                    "reboot_required": False,
                },
            ),
            patch.object(p2p, "live_enabled", return_value=True),
            patch.object(p2p, "eligible", return_value=["a", "b"]),
            patch.object(p2p, "gpu_client_processes", return_value=[]),
        ):
            for update in (
                {"cuda_error": 1},
                {"cuda_error": False},
                {"bytes": 0},
                {"copy_gbps": float("nan")},
                {"copy_gbps": float("inf")},
                {"copy_gbps": -1},
                {"copy_gbps": True},
            ):
                with (
                    self.subTest(update=update),
                    patch.object(
                        p2p,
                        "run",
                        return_value=subprocess.CompletedProcess(
                            [], 0, json.dumps({**row, **update}), ""
                        ),
                    ),
                ):
                    result = p2p.verify(self.paths, self.root / "result.json")
                self.assertFalse(result["passed"])
                self.assertEqual(len(result["pairs"]), 1)
            with (
                patch.object(
                    p2p,
                    "gpu_client_processes",
                    return_value=[{"pid": 123, "command": "nvidia-persisted"}],
                ),
                patch.object(
                    p2p, "_is_verified_nvidia_persistenced", return_value=False
                ),
                patch.object(p2p, "run") as run,
                self.assertRaisesRegex(HostError, "stop GPU workloads"),
            ):
                p2p.verify(self.paths, self.root / "result.json")
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
