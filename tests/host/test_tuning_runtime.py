"""External tuning tools get a bounded chance to clean up before termination."""

import signal
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from nvparadise import tuning_runtime as runtime
from nvparadise.host import HostError


class TuningRuntimeTests(unittest.TestCase):
    def test_normal_exit_preserves_output_and_exit_code(self):
        result = runtime.run(
            [
                sys.executable,
                "-c",
                "import sys\nprint('output')\nprint('error', file=sys.stderr)\nsys.exit(3)",
            ]
        )
        self.assertEqual(result["returncode"], 3)
        self.assertEqual(result["stdout"], "output\n")
        self.assertEqual(result["stderr"], "error\n")
        self.assertFalse(result["timed_out"])
        self.assertFalse(result["interrupted"])
        self.assertFalse(result["forced_kill"])

    def test_timeout_allows_real_child_to_finish_cleanup(self):
        script = """
import signal
import sys
import time
def stop(signum, frame):
    print('cleanup complete', flush=True)
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
print('ready', flush=True)
time.sleep(60)
"""
        result = runtime.run([sys.executable, "-c", script], timeout=0.5)
        self.assertEqual(result["returncode"], 0)
        self.assertIn("cleanup complete", result["stdout"])
        self.assertTrue(result["timed_out"])
        self.assertFalse(result["interrupted"])
        self.assertFalse(result["forced_kill"])

    def test_unresponsive_child_is_killed_after_cleanup_deadline(self):
        script = """
import signal
import time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
print('ready', flush=True)
time.sleep(60)
"""
        with patch.object(runtime, "CLEANUP_TIMEOUT", 0.1):
            result = runtime.run([sys.executable, "-c", script], timeout=0.5)
        self.assertEqual(result["returncode"], -signal.SIGKILL)
        self.assertTrue(result["timed_out"])
        self.assertTrue(result["forced_kill"])

    def test_sigterm_is_reported_and_previous_handler_is_restored(self):
        process = Mock()
        process.pid = 1234
        process.returncode = 0

        def terminate(*args, **kwargs):
            signal.raise_signal(signal.SIGTERM)

        calls = iter((terminate, lambda **kwargs: ("cleanup complete", "")))
        process.communicate.side_effect = lambda **kwargs: next(calls)(**kwargs)
        previous = signal.getsignal(signal.SIGTERM)
        with (
            patch.object(runtime.subprocess, "Popen", return_value=process),
            patch.object(runtime.os, "killpg") as kill,
        ):
            result = runtime.run(["/example/tool"])
        self.assertTrue(result["interrupted"])
        self.assertFalse(result["timed_out"])
        self.assertEqual(result["stdout"], "cleanup complete")
        kill.assert_called_once_with(1234, signal.SIGTERM)
        self.assertEqual(signal.getsignal(signal.SIGTERM), previous)

    def test_launch_failure_restores_signal_handler(self):
        previous = signal.getsignal(signal.SIGTERM)
        with self.assertRaises(HostError):
            runtime.run(["/does-not-exist/nvparadise-tuning-tool"])
        self.assertEqual(signal.getsignal(signal.SIGTERM), previous)

    def test_untrusted_and_missing_executables_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tool"
            path.write_text("#!/bin/sh\nexit 0\n")
            path.chmod(0o777)
            with self.assertRaises(HostError):
                runtime.trusted_executable(path)
        with self.assertRaises(HostError):
            runtime.trusted_executable(Path("/does-not-exist/nvparadise-tuning-tool"))


if __name__ == "__main__":
    unittest.main()
