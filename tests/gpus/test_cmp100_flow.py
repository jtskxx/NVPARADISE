"""Exercise the adapted shell runner against the pinned hardware-free fixture."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

from nvparadise import cmp100, cmp100_adapter
from tests import requires_build_inputs


@requires_build_inputs
class CMP100FlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(cls.temporary.name)
        members = cmp100.source_members()
        for name in (
            "tests/test_unlock_flow.py",
            "tests/mocks.sh",
            "sbin/cmp100-unlock",
        ):
            data = members[name]
            if name == "sbin/cmp100-unlock":
                data = cmp100_adapter.adapt(data)
            if name.endswith("test_unlock_flow.py"):
                data = data.replace(b"PASS; log", b"Boot unlock passed")
                data = data.replace(
                    b"'var/lib/cmp100-unlock/manifest.env'",
                    b"'usr/lib/cmp100-unlock/kernels/' + os.uname().release + '/manifest.env'",
                )
                data = data.replace(
                    b"'usr/lib/cmp100-unlock/gv100_nouveau_acr_hook.ko'",
                    b"f'usr/lib/cmp100-unlock/kernels/{os.uname().release}/gv100_nouveau_acr_hook.ko'",
                )
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        spec = importlib.util.spec_from_file_location(
            "cmp100_upstream_fixture", root / "tests/test_unlock_flow.py"
        )
        cls.fixture = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.fixture)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_upstream_control_flow_with_managed_runner(self):
        for name in unittest.defaultTestLoader.getTestCaseNames(self.fixture.Flow):
            if name == "test_marker_from_other_boot_blocks_until_force":
                continue  # NVParadise requires explicit cold-boot recovery, tested below.
            with self.subTest(scenario=name):
                case = self.fixture.Flow(name)
                getattr(case, name)()

    def test_no_same_boot_or_force_retry_after_interruption(self):
        case = self.fixture.Flow()
        for old_boot in ("boot-0", "boot-1"):

            def pre(p, put):
                put("var/lib/cmp100-unlock/in-progress", old_boot)

            for args in ([], ["--force"]):
                with self.subTest(boot=old_boot, args=args):
                    result = case.run_script(args, pre=pre)
                    self.assertNotEqual(result["rc"], 0)
                    self.assertNotIn("unbind", result["ev"])
                    self.assertTrue(result["marker"])

    def test_runner_keeps_recovery_marker_without_diagnostic_file_redirection(self):
        runner = cmp100_adapter.adapt(
            cmp100.source_members()["sbin/cmp100-unlock"]
        ).decode()
        for removed in ("LOGDIR", "$LOG", "tee -a", "run-$(date"):
            self.assertNotIn(removed, runner)
        self.assertIn("MARKER=$STATE_DIR/in-progress", runner)
        self.assertIn("trap cleanup EXIT", runner)
