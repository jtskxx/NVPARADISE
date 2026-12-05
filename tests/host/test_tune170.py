"""170tune integration checks use fake hardware and do not load GPU helpers."""

import contextlib
import hashlib
import io
import json
import os
import subprocess
import tarfile
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from nvparadise import tune170 as tune
from nvparadise.host import HostError

IDENTITY = {
    "pci": "0000:06:00.0",
    "index": "2",
    "uuid": "GPU-abc-123",
    "device": "20c2",
    "serial": "serial42",
    "default_power": "250.00",
}


def result(stdout="", **changes):
    return {
        "stdout": stdout,
        "stderr": "",
        "returncode": 0,
        "timed_out": False,
        "interrupted": False,
        "forced_kill": False,
        **changes,
    }


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.cache = Path(self.directory)
        self.install = self.cache / "install"
        for name in ("require_root", "trusted"):
            self.stack.enter_context(patch.object(tune, name))
        self.stack.enter_context(
            patch.object(tune, "_verify_install", return_value=self.install)
        )
        self.stack.enter_context(
            patch.object(tune, "_executable", return_value=Path("/usr/bin/nvidia-smi"))
        )
        self.stack.enter_context(
            patch.object(tune, "_identity", return_value=IDENTITY.copy())
        )
        self.stack.enter_context(
            patch.object(tune, "gpu_client_processes", return_value=[])
        )
        self.stack.enter_context(
            patch.object(
                tune,
                "mkdir",
                side_effect=lambda p: p.mkdir(parents=True, exist_ok=True),
            )
        )
        self.stock = self.stack.enter_context(
            patch.object(tune, "_stock_file", return_value=self.cache / "missing")
        )
        self.run = self.stack.enter_context(
            patch.object(tune.tuning_runtime, "run", return_value=result())
        )

    def execute(self, action, **kwargs):
        return tune.execute(action, gpu=IDENTITY["pci"], cache=self.cache, **kwargs)

    def test_apply_uses_explicit_point_selected_index_and_clean_environment(self):
        self.run.return_value = result(
            "170hx-oc: GPU 2 (serial42) profile=custom offset=250 clk_max=1400 power_limit=250 W"
        )
        with patch.dict(
            os.environ,
            {
                "BASH_ENV": "/evil",
                "LD_PRELOAD": "/evil",
                "MCLK_RECAL": "1",
                "SWEEP_FRAC": "0.1",
            },
        ):
            output = self.execute("apply", offset=250, clock=1400, power=250)
        self.assertTrue(output["passed"])
        self.assertFalse(output["hardware_qualified"])
        command = self.run.call_args.args[0]
        self.assertEqual(command[1:], ["-i", "2", "apply", "custom", "250", "1400"])
        env = self.run.call_args.kwargs["env"]
        self.assertEqual(env["OC_PL"], "250")
        self.assertEqual(env["GPU_BDF"], IDENTITY["pci"])
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], IDENTITY["uuid"])
        self.assertEqual(env["SWEEP_FRAC"], "0.95")
        self.assertEqual(env["STATE"], str(self.cache / "state" / IDENTITY["uuid"]))
        self.assertNotIn("BASH_ENV", env)
        self.assertNotIn("LD_PRELOAD", env)
        self.assertNotIn("MCLK_RECAL", env)

    def test_refused_write_with_exit_zero_fails_and_restores(self):
        self.run.side_effect = [
            result("GPU 2 (serial42) profile=custom\noffset REFUSED"),
            result("GPU 2 (serial42) profile=stock"),
        ]
        output = self.execute("apply", offset=250, clock=1400, power=250)
        self.assertFalse(output["passed"])
        self.assertTrue(output["recovery"]["passed"])
        self.assertEqual(self.run.call_args.args[0][-1], "reset")

    def test_failed_memory_gate_restores_captured_stock(self):
        self.run.side_effect = [
            result("gate failed", returncode=1),
            result("NVPARADISE_HBM_STOCK_VERIFIED"),
        ]
        output = self.execute("hbm-gate", ndiv=70, timings="wr 25 rc 67", sweeps=8)
        self.assertFalse(output["passed"])
        self.assertTrue(output["recovery"]["passed"])
        self.assertEqual(
            self.run.call_args_list[0].args[0][-6:],
            ["--ndiv", "70", "--sweeps", "8", "--timings", "RC 67 WR 25"],
        )
        self.assertEqual(self.run.call_args.args[0][-1], "nvparadise-hbm-stock")
        self.assertTrue(self.stock.call_args.kwargs["required"])

    def test_timeout_even_after_qualification_marker_is_failure(self):
        self.run.side_effect = [
            result("HBM PROFILE QUALIFIED:", timed_out=True),
            result("restore failed", returncode=1),
        ]
        output = self.execute("mclk-gate", ndiv=70)
        self.assertFalse(output["passed"])
        self.assertFalse(output["recovery"]["passed"])
        self.assertTrue(output["timed_out"])
        self.assertEqual(self.run.call_args_list[0].args[0][3], "hbm-gate")

    def test_successful_gate_requires_marker_and_keeps_workload_qualification_pending(
        self,
    ):
        self.run.side_effect = [
            result("HBM PROFILE QUALIFIED: NDIV 70"),
            result("NDIV 70 (1890 MHz) COEFF 0x0 lock 1 PLM 0x0"),
        ]
        output = self.execute("hbm-gate", ndiv=70)
        self.assertTrue(output["passed"])
        self.assertFalse(output["hardware_qualified"])
        self.assertIsNone(output["recovery"])
        self.assertEqual(self.run.call_count, 2)

    def test_success_marker_with_missing_clock_readback_triggers_rollback(self):
        self.run.side_effect = [
            result("HBM PROFILE QUALIFIED: NDIV 70"),
            result("NDIV ? (COEFF PRI error)"),
            result("NVPARADISE_HBM_STOCK_VERIFIED"),
        ]
        output = self.execute("hbm-gate", ndiv=70)
        self.assertFalse(output["passed"])
        self.assertTrue(output["recovery"]["passed"])

    def test_identity_change_prevents_run(self):
        with patch.object(
            tune, "_identity", side_effect=[IDENTITY, {**IDENTITY, "index": "0"}]
        ):
            with self.assertRaisesRegex(HostError, "changed"):
                self.execute("reset")
        self.run.assert_not_called()

    def test_identity_change_prevents_rollback_on_wrong_gpu(self):
        self.run.return_value = result("failed", returncode=1)
        with patch.object(
            tune,
            "_identity",
            side_effect=[IDENTITY, IDENTITY, {**IDENTITY, "uuid": "GPU-other"}],
        ):
            output = self.execute("apply", offset=250, clock=1400, power=250)
        self.assertFalse(output["recovery"]["attempted"])
        self.run.assert_called_once()

    def test_status_refuses_busy_device_but_preflight_remains_read_only(self):
        clients = [{"pid": 22, "command": "python", "devices": ["/dev/nvidiactl"]}]
        with patch.object(tune, "gpu_client_processes", return_value=clients):
            with self.assertRaisesRegex(HostError, "idle GPU"):
                self.execute("status")
            self.assertTrue(self.execute("preflight")["passed"])
        self.run.assert_called_once()

    def test_known_stock_required_before_snapshot_and_existing_snapshot_preserved(self):
        self.run.return_value = result("NDIV 70 (1890 MHz)")
        with self.assertRaisesRegex(HostError, "factory stock"):
            self.execute("snapshot-stock")
        self.run.assert_called_once()
        self.run.reset_mock()
        self.stock.return_value.touch()
        with self.assertRaisesRegex(HostError, "already exists"):
            self.execute("snapshot-stock")
        self.run.assert_not_called()

    def test_rejects_out_of_bounds_or_shell_timings_before_execute(self):
        for action, kwargs in [
            ("apply", {"offset": 451, "clock": 1400, "power": 250}),
            ("hbm-gate", {"ndiv": 100}),
            ("hbm-gate", {"ndiv": 70, "timings": "RC $(id)"}),
            ("hbm-gate", {"ndiv": 70, "timings": "RC 67 RC 68"}),
            ("mclk-gate", {"ndiv": 70, "timings": "RC 67"}),
            ("recover", {}),
        ]:
            with (
                self.subTest(action=action, kwargs=kwargs),
                self.assertRaises(HostError),
            ):
                self.execute(action, **kwargs)
        self.run.assert_not_called()

    def test_incomplete_new_snapshot_is_removed_so_capture_can_be_retried(self):
        snapshot = self.stock.return_value

        def capture(command, **kwargs):
            if command[-1] == "mclk-status":
                return result("NDIV 64 (1728 MHz) COEFF 0x0 lock 1 PLM 0x0")
            snapshot.write_text("incomplete capture")
            return result("saved incomplete capture")

        self.run.side_effect = capture
        self.stock.side_effect = [snapshot, HostError("missing stock fields")]
        output = self.execute("snapshot-stock")
        self.assertFalse(output["passed"])
        self.assertFalse(snapshot.exists())
        self.assertIn("capture discarded", output["output"])

    def test_restore_requires_readback_marker(self):
        output = self.execute("hbm-stock")
        self.assertFalse(output["passed"])
        self.assertIsNone(output["recovery"])


class SourceTests(unittest.TestCase):
    def test_active_governor_blocks_only_its_selected_card(self):
        with tempfile.TemporaryDirectory() as d:
            modules = Path(d)
            parameters = modules / "gpu_unlock/parameters"
            parameters.mkdir(parents=True)
            (parameters / "targets").write_text(IDENTITY["pci"])
            (parameters / "hbm_governor").write_text("Y")
            with self.assertRaisesRegex(HostError, "governing HBM"):
                tune._require_manual_hbm(IDENTITY["pci"], modules)
            tune._require_manual_hbm("0000:07:00.0", modules)
            (parameters / "hbm_governor").write_text("N")
            tune._require_manual_hbm(IDENTITY["pci"], modules)

    def test_upstream_governor_without_parameter_is_not_assumed_disabled(self):
        with tempfile.TemporaryDirectory() as d:
            modules = Path(d)
            parameters = modules / "gpu_unlock/parameters"
            parameters.mkdir(parents=True)
            (parameters / "targets").write_text("all")
            with self.assertRaisesRegex(HostError, "governing HBM"):
                tune._require_manual_hbm(IDENTITY["pci"], modules)

    def test_identity_resolves_bdf_not_first_nvidia_index(self):
        rows = "0, GPU-other, 00000000:01:00.0, 0x20C210DE, other, 300.00\n2, GPU-abc-123, 00000000:06:00.0, 0x20C210DE, serial42, 250.00\n"
        with patch.object(tune.tuning_runtime, "run", return_value=result(rows)):
            self.assertEqual(
                tune._identity("06:00.0", Path("/usr/bin/nvidia-smi")), IDENTITY
            )

    def test_unsafe_snapshot_shell_is_never_sourced(self):
        with tempfile.TemporaryDirectory() as d, patch.object(tune, "trusted"):
            state = Path(d)
            (state / "stock").mkdir()
            p = state / "stock/serial42.conf"
            timing_values = " ".join(
                f"{field}:10" for field in sorted(tune.FIELDS - {"REFRESH"})
            )
            p.write_text(
                f'STOCK_NDIV=64\nSTOCK_REFRESH=24\nSTOCK_TIMINGS="{timing_values}"\n'
            )
            self.assertEqual(tune._stock_file(state, IDENTITY, required=True), p)
            for malformed in (
                timing_values.replace(":", " "),
                timing_values.replace(" ", ":"),
            ):
                p.write_text(
                    f'STOCK_NDIV=64\nSTOCK_REFRESH=24\nSTOCK_TIMINGS="{malformed}"\n'
                )
                with self.assertRaisesRegex(HostError, "FIELD:VALUE"):
                    tune._stock_file(state, IDENTITY, required=True)
            p.write_text('STOCK_NDIV=64\nSTOCK_REFRESH=24\nSTOCK_TIMINGS="RC:67"\n')
            with self.assertRaisesRegex(HostError, "every supported timing"):
                tune._stock_file(state, IDENTITY, required=True)
            p.write_text("STOCK_NDIV=$(touch /tmp/evil)\n")
            with self.assertRaises(HostError):
                tune._stock_file(state, IDENTITY, required=True)

    def test_real_restore_branch_rejects_empty_clock_without_touching_timings(self):
        script = (
            """
need_root() { :; }
mclk_revert() { :; }
die() { echo "$*" >&2; exit 1; }
HBM_MCLK=/usr/bin/true
FBPA_REGS=/usr/bin/false
STOCK_NDIV=64
STOCK_REFRESH=24
STOCK_TIMINGS=RC:67
case nvparadise-hbm-stock in
"""
            + tune.RESTORE_BRANCH
            + "esac\n"
        )
        completed = subprocess.run(
            ["/usr/bin/bash", "-c", script], capture_output=True, text=True, timeout=5
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("clock readback failed", completed.stderr)
        self.assertNotIn("NVPARADISE_HBM_STOCK_VERIFIED", completed.stdout)

    def test_nested_foreground_timeout_stays_in_cancelled_process_group(self):
        started = time.monotonic()
        completed = tune.tuning_runtime.run(
            ["/usr/bin/bash", "-c", "timeout --foreground 30 sleep 30"], timeout=0.1
        )
        self.assertTrue(completed["timed_out"])
        self.assertLess(time.monotonic() - started, 3)

    def test_clock_readback_requires_lock_success_and_nonempty_value(self):
        self.assertEqual(
            tune._readback_ndiv(result("NDIV 64 (1728 MHz) COEFF 0x0 lock 1 PLM 0x0")),
            64,
        )
        for output in ("", "NDIV ?", "NDIV 64 (1728 MHz) COEFF 0x0 lock 0 PLM 0x0"):
            self.assertIsNone(tune._readback_ndiv(result(output)))

    def test_checksum_failure_prevents_extraction(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(HostError, "checksum"):
                tune._extract(b"untrusted source", Path(d))
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_archive_rejects_links_and_parent_paths(self):
        for name, link in [
            (f"170tune-{tune.COMMIT}/../escape", False),
            (f"170tune-{tune.COMMIT}/link", True),
        ]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as d:
                blob = io.BytesIO()
                with tarfile.open(fileobj=blob, mode="w:gz") as archive:
                    member = tarfile.TarInfo(name)
                    if link:
                        member.type = tarfile.SYMTYPE
                        member.linkname = "/etc/shadow"
                    archive.addfile(member)
                payload = blob.getvalue()
                with (
                    patch.object(
                        tune, "ARCHIVE_SHA256", hashlib.sha256(payload).hexdigest()
                    ),
                    self.assertRaisesRegex(HostError, "unsafe"),
                ):
                    tune._extract(payload, Path(d))

    def test_missing_cuda_stops_prepare_before_download_or_install(self):
        with tempfile.TemporaryDirectory() as d, contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(tune, "require_root"))
            stack.enter_context(patch.object(tune, "trusted"))
            stack.enter_context(
                patch.object(tune, "_executable", return_value=Path("/usr/bin/gcc"))
            )
            stack.enter_context(patch.object(tune.shutil, "which", return_value=None))
            stack.enter_context(patch.object(Path, "is_file", return_value=False))
            download = stack.enter_context(patch.object(tune.urllib.request, "urlopen"))
            run = stack.enter_context(patch.object(tune.tuning_runtime, "run"))
            with self.assertRaisesRegex(HostError, "CUDA toolkit"):
                tune.prepare(cache=Path(d))
            download.assert_not_called()
            run.assert_not_called()

    def test_prepared_manifest_rejects_changed_helper(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(tune, "trusted"),
            patch.object(
                tune.tuning_runtime, "trusted_executable", side_effect=lambda p: p
            ),
        ):
            cache = Path(d)
            install = tune._installation(cache)
            (install / "bin").mkdir(parents=True)
            names = {"170tune", *tune.HELPERS.values()}
            for name in names:
                (install / "bin" / name).write_bytes(b"original")
            digest = hashlib.sha256(b"original").hexdigest()
            (install / "manifest.json").write_text(
                json.dumps(
                    {
                        "commit": tune.COMMIT,
                        "archive_sha256": tune.ARCHIVE_SHA256,
                        "revision": tune.REVISION,
                        "files": dict.fromkeys(names, digest),
                    }
                )
            )
            self.assertEqual(tune._verify_install(cache), install)
            (install / "bin/nvml_oc").write_bytes(b"modified")
            with self.assertRaisesRegex(HostError, "modified helper"):
                tune._verify_install(cache)
