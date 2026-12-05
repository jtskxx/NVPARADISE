"""Console-only progress must not expose child output or interfere with recovery."""

import contextlib
import io
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from nvparadise import host, operations
from nvparadise.branding import render_result
from nvparadise.cli import main


class OperationTests(unittest.TestCase):
    def setUp(self):
        self.messages = io.StringIO()
        redirect = contextlib.redirect_stderr(self.messages)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def test_progress_is_short_and_never_opens_files(self):
        with patch(
            "builtins.open", side_effect=AssertionError("unexpected file access")
        ):
            with operations.session(), operations.stage("Preparing Tensor unlock"):
                with operations.stage("Checking GPU"):
                    pass
                with operations.stage("Checking GPU"):
                    pass
                with operations.stage("Updating boot images"):
                    pass
        self.assertEqual(
            self.messages.getvalue().splitlines(),
            [
                "Preparing Tensor unlock...",
                "Checking GPU...",
                "Updating boot images...",
            ],
        )
        self.assertFalse(operations.active())

    def test_command_output_is_available_to_checks_but_not_printed_or_recorded(self):
        payload = "arbitrary-private-output-7612"
        with operations.session(), operations.stage("Check"):
            completed = host.run(
                [
                    sys.executable,
                    "-c",
                    f"import sys; print({payload!r}); print('private stderr', file=sys.stderr)",
                ]
            )
        self.assertEqual(completed.stdout, payload + "\n")
        self.assertNotIn(payload, self.messages.getvalue())
        self.assertNotIn("private stderr", self.messages.getvalue())
        self.assertNotIn("Diagnostic", self.messages.getvalue())

    def test_command_failure_does_not_echo_arguments_or_output(self):
        payload = "arbitrary-private-value-48291"
        with self.assertRaisesRegex(host.HostError, r"failed \(exit 7\)") as error:
            with operations.session(), operations.stage("Building module"):
                host.run(
                    [
                        sys.executable,
                        "-c",
                        f"import sys; print({payload!r},file=sys.stderr); sys.exit(7)",
                    ]
                )
        self.assertNotIn(payload, str(error.exception))
        self.assertEqual(
            self.messages.getvalue().splitlines(),
            ["Building module...", "Failed: Building module."],
        )

    def test_timeout_never_echoes_command_or_partial_output(self):
        error = subprocess.TimeoutExpired(
            ["worker", "--token", "private-value"],
            1,
            output=b"private stdout",
            stderr=b"private stderr",
        )
        with patch.object(host.subprocess, "Popen", side_effect=error):
            with self.assertRaisesRegex(
                host.HostError, "Command timed out: worker."
            ) as raised:
                host.run(["worker", "--token", "private-value"], timeout=1)
        self.assertNotIn("private", str(raised.exception))
        self.assertEqual(self.messages.getvalue(), "")

    def test_nested_failure_is_reported_once_and_original_error_survives(self):
        error = host.HostError("missing kernel headers")
        with self.assertRaises(host.HostError) as raised:
            with operations.session(), operations.stage("Prepare"):
                with operations.session(), operations.stage("Build module"):
                    raise error
        self.assertIs(raised.exception, error)
        self.assertEqual(self.messages.getvalue().count("Failed:"), 1)
        self.assertIn("Failed: Build module.", self.messages.getvalue())
        self.assertFalse(operations.active())

    def test_closed_console_does_not_break_success_or_recovery(self):
        console = Mock()
        console.write.side_effect = ValueError("closed console")
        with patch.object(operations.sys, "stderr", console):
            with operations.session(), operations.stage("Work"):
                pass
            with self.assertRaisesRegex(host.HostError, "original failure"):
                with operations.session(), operations.stage("Recovery"):
                    raise host.HostError("original failure")
        self.assertFalse(operations.active())

    def test_empty_and_nested_sessions_do_not_write_any_files(self):
        with patch(
            "builtins.open", side_effect=AssertionError("unexpected file access")
        ):
            with operations.session():
                pass
            with operations.session(), operations.session(), operations.stage("Work"):
                pass
        self.assertEqual(self.messages.getvalue(), "Work...\n")

    def test_readonly_and_cancelled_actions_never_create_diagnostic_files(self):
        with (
            patch("nvparadise.cli.command_status", return_value=2),
            patch.object(Path, "mkdir") as mkdir,
        ):
            self.assertEqual(main(["status"]), 2)
        mkdir.assert_not_called()
        with (
            patch("builtins.input", return_value="no"),
            patch("nvparadise.cli.command_start") as start,
        ):
            self.assertEqual(main(["start"]), 0)
        start.assert_not_called()
        self.assertNotIn("Diagnostic", self.messages.getvalue())

    def test_legacy_backend_name_is_relabelled_but_paths_stay_intact(self):
        clean = operations.safe_text(
            "cmpunlocker build failed: /lib/modules/6.8.0/updates/cmpunlocker/nvidia.ko"
        )
        self.assertTrue(clean.startswith("CMP driver build failed"))
        self.assertIn("/updates/cmpunlocker/nvidia.ko", clean)

    def test_sensitive_identifiers_are_hidden_without_damaging_gpu_identity(self):
        text = (
            "password=private-pass api_key: private-key Authorization: Bearer private-token "
            "https://private.example/?token=secret user@private.example "
            "/home/alice/project/file /root/private/file 192.0.2.57 2001:db8::123 "
            "hostname=private-host username=alice serial=ABC123 "
            "GPU-01234567-89ab-cdef-0123-456789abcdef PCI 0000:01:00.0 driver 595.84"
        )
        clean = operations.safe_text(text)
        for value in [
            "private-pass",
            "private-key",
            "private-token",
            "private.example",
            "alice",
            "192.0.2.57",
            "2001:db8::123",
            "private-host",
            "ABC123",
            "01234567",
        ]:
            self.assertNotIn(value, clean)
        self.assertIn("0000:01:00.0", clean)
        self.assertIn("595.84", clean)

    def test_terminal_escape_sequences_are_not_forwarded(self):
        self.assertEqual(
            operations.safe_text("\x1b[31merror\x1b[0m\x1b]0;private-title\x07"),
            "error",
        )

    def test_result_renderer_filters_errors_and_omits_raw_ecc_report(self):
        doc = {
            "status": "ecc-status",
            "setting": "Enabled for boot",
            "live_requested": True,
            "cards": [
                {
                    "pci": "0000:01:00.0",
                    "driver_report": "Hostname: private-machine\nECC Mode\n Current: Enabled\n Pending: Enabled\n",
                }
            ],
            "next": "password=private-pass /home/alice/private",
        }
        rendered = render_result(doc, color=False)
        for value in ["private-machine", "private-pass", "alice"]:
            self.assertNotIn(value, rendered)
        self.assertIn("Current ECC", rendered)
        self.assertIn("Enabled", rendered)
        self.assertIn("Not tested", rendered)

    def test_cli_failure_filters_private_error_details(self):
        with patch(
            "nvparadise.cli.command_status",
            side_effect=host.HostError("password=private-pass /home/alice/private"),
        ):
            self.assertEqual(main(["status"]), 1)
        self.assertNotIn("private-pass", self.messages.getvalue())
        self.assertNotIn("alice", self.messages.getvalue())

    def test_invalid_arguments_are_not_echoed(self):
        for args in (
            ["--private-option", "arbitrary-private-value"],
            ["arbitrary-private-command"],
        ):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                main(args)
        self.assertNotIn("arbitrary-private", self.messages.getvalue())

    def test_quoted_credentials_are_hidden(self):
        clean = operations.safe_text(
            '"password": "private value" api key=private-key user@private-host'
        )
        self.assertNotIn("private", clean)

    def test_private_paths_with_spaces_and_legacy_labels_are_not_displayed(self):
        clean = operations.safe_text(
            "Cannot read '/home/alice/private folder/file' for JETSKI PearlHash"
        )
        for value in ("alice", "private folder", "JETSKI", "PearlHash"):
            self.assertNotIn(value, clean)
        self.assertIn("workload", clean)

    def test_unexpected_exception_does_not_dump_private_values_or_traceback(self):
        with patch(
            "nvparadise.cli.command_status",
            side_effect=ValueError("arbitrary-private-value"),
        ):
            self.assertEqual(main(["status"]), 1)
        self.assertIn("Unexpected ValueError", self.messages.getvalue())
        self.assertNotIn("arbitrary-private-value", self.messages.getvalue())
        self.assertNotIn("Traceback", self.messages.getvalue())


class Terminal(io.StringIO):
    def __init__(self):
        super().__init__()
        import threading

        self.updated = threading.Event()
        self.frames = []

    def isatty(self):
        return True

    def write(self, value):
        result = super().write(value)
        if value.startswith("\r\x1b[2K") and len(value) > 5:
            self.frames.append(value)
            if len(self.frames) >= 2:
                self.updated.set()
        return result


class AnimationTests(unittest.TestCase):
    def test_live_animation_advances_and_stops_before_result(self):
        stream = Terminal()
        with patch.dict("os.environ", {"TERM": "xterm-256color"}):
            with patch(
                "builtins.open", side_effect=AssertionError("unexpected file access")
            ):
                with (
                    operations.session(),
                    operations.stage(
                        "Preparing firmware",
                        animation="tensor",
                        stream=stream,
                        interval_seconds=0.04,
                    ),
                ):
                    self.assertTrue(stream.updated.wait(2))
                    worker = operations._current.get()["animation"].worker
                    self.assertTrue(worker.is_alive())
                self.assertFalse(worker.is_alive())
                print("Prepared — power cycle required", file=stream)
        self.assertNotEqual(stream.frames[0], stream.frames[1])
        self.assertTrue(
            stream.getvalue().endswith(
                "Preparing firmware...\nPrepared — power cycle required\n"
            )
        )
        self.assertNotIn("Verified", stream.getvalue())
        self.assertFalse(operations.active())

    def test_nested_stages_have_only_one_worker_and_resume_the_right_style(self):
        stream = Terminal()
        with patch.dict("os.environ", {"TERM": "xterm"}), operations.session():
            with operations.stage("Preparing ECC", animation="ecc", stream=stream):
                first = operations._current.get()["animation"].worker
                with operations.stage(
                    "Building driver", animation="driver", stream=stream
                ):
                    second = operations._current.get()["animation"].worker
                    self.assertFalse(first.is_alive())
                    self.assertTrue(second.is_alive())
                self.assertFalse(second.is_alive())
                with operations.stage("Updating boot images", stream=stream):
                    self.assertEqual(
                        operations._current.get()["animation"].animation, "ecc"
                    )
        self.assertEqual(
            operations.safe_text(stream.getvalue()).count("Preparing ECC..."), 1
        )

    def test_interrupt_stops_worker_and_preserves_original_exception(self):
        stream = Terminal()
        error = KeyboardInterrupt()
        with (
            patch.dict("os.environ", {"TERM": "xterm"}),
            self.assertRaises(KeyboardInterrupt) as raised,
        ):
            with (
                operations.session(),
                operations.stage("Prepare", animation="tensor", stream=stream),
            ):
                with operations.stage("Build module", stream=stream):
                    worker = operations._current.get()["animation"].worker
                    raise error
        self.assertIs(raised.exception, error)
        self.assertFalse(worker.is_alive())
        self.assertEqual(stream.getvalue().count("Failed:"), 1)
        self.assertTrue(stream.getvalue().endswith("Failed: Build module.\n"))
        self.assertFalse(operations.active())

    def test_redirected_and_dumb_terminals_get_plain_text_without_threads(self):
        for stream, term in ((io.StringIO(), "xterm"), (Terminal(), "dumb")):
            with (
                self.subTest(term=term),
                patch.dict("os.environ", {"TERM": term}),
                patch.object(operations._Animation, "start") as start,
            ):
                with (
                    operations.session(),
                    operations.stage(
                        "Preparing firmware", animation="tensor", stream=stream
                    ),
                ):
                    pass
                self.assertEqual(stream.getvalue(), "Preparing firmware...\n")
                start.assert_not_called()

    def test_transient_status_clears_before_report_and_is_silent_when_redirected(self):
        for stream in (Terminal(), io.StringIO()):
            with patch.dict("os.environ", {"TERM": "xterm"}):
                with (
                    operations.session(),
                    operations.stage(
                        "Checking ECC modes",
                        animation="ecc",
                        stream=stream,
                        transient=True,
                    ),
                ):
                    pass
                if stream.isatty():
                    self.assertTrue(stream.getvalue().endswith("\r\x1b[2K"))
                    self.assertNotIn("Checking ECC modes...", stream.getvalue())
                else:
                    self.assertEqual(stream.getvalue(), "")

    def test_no_color_keeps_motion_without_color_codes(self):
        stream = Terminal()
        with patch.dict("os.environ", {"TERM": "xterm", "NO_COLOR": "1"}):
            with (
                operations.session(),
                operations.stage("Checking transfers", animation="p2p", stream=stream),
            ):
                pass
        self.assertIn("[GPU]", stream.getvalue())
        self.assertNotIn("\x1b[38;", stream.getvalue())

    def test_small_terminal_and_private_details_are_safe_in_every_frame(self):
        import unicodedata

        for style in ("tensor", "driver", "p2p", "ecc"):
            frame = operations.progress_frame(
                "password=secret /home/alice/private\x1b[2J\nChecking GPU",
                style,
                2,
                width=160,
            )
            self.assertNotIn("secret", frame)
            self.assertNotIn("alice", frame)
            self.assertNotIn("\x1b", frame)
            self.assertNotIn("\n", frame)
            frame = operations.progress_frame("GPU 界" * 20, style, 2, width=35)
            self.assertLessEqual(
                sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in frame),
                34,
            )

    def test_broken_terminal_or_unavailable_thread_does_not_fail_the_unlock(self):
        stream = Terminal()
        with (
            patch.dict("os.environ", {"TERM": "xterm"}),
            patch.object(stream, "write", side_effect=BrokenPipeError),
        ):
            with (
                operations.session(),
                operations.stage("Work", animation="driver", stream=stream),
            ):
                pass
        stream = Terminal()
        with (
            patch.dict("os.environ", {"TERM": "xterm"}),
            patch("threading.Thread.start", side_effect=RuntimeError),
        ):
            with (
                operations.session(),
                operations.stage("Work", animation="driver", stream=stream),
            ):
                pass
        self.assertTrue(stream.getvalue().endswith("Work...\n"))
        self.assertFalse(operations.active())
