import hashlib
import subprocess
import unittest
from unittest.mock import patch

from nvparadise import tensor, tensor_ad103
from nvparadise.gpu_profiles import PROFILES_BY_ID
from nvparadise.host import HostError
from tests import requires_build_inputs
from tests.fixtures.drivers import AD102, CARD_A, PCI_A, PCI_B, TensorFixture

SUPER = {"profile": "rtx4080super", "device": "2702", "armed_boot_id": "previous"}


class AD103Tests(TensorFixture, unittest.TestCase):
    def image_listing(self):
        result = super().image_listing()
        for backend, adapter in tensor.BACKEND_ADAPTERS.items():
            result += "\nlib/modules/test/updates/dkms/" + adapter.MODULE + ".ko"
            result += "\n" + "\n".join(
                "usr/lib/firmware/" + adapter.FIRMWARE_PREFIX + "/" + name
                for name in tensor._firmware_hashes(tensor.source_members(backend))
            )
        return result

    @requires_build_inputs
    def test_native_dispatch_exact_2702_multi_gpu_failure_and_bound_skip(self):
        members = tensor.source_members("ad103")
        for name, data in members.items():
            if name.startswith(("kernel/gpu_unlock/", "tests/main_shim/")):
                path = self.root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
        fixture = members["tests/test_main.c"].split(b"int main(void)", 1)[0]
        fixture = fixture.replace(
            b"ad103_experimental = false;",
            b"ad103_experimental = false; rtx4090d_experimental = false;",
        )
        body = b"""int main(void) {
            
            unsigned short excluded[] = {0x2204, 0x2484, 0x2684, 0x2704, 0x2705, 0x2b85};
            for (unsigned i=0; i<sizeof(excluded)/sizeof(excluded[0]); ++i) {
                reset("all"); add("0000:01:00.0", excluded[i], false); run();
                assert(!fake.loads && !fake.started);
            }
            reset(NULL); add("0000:01:00.0", 0x2702, false); run(); assert(!fake.started);
            /* The 0.0.2 early-boot script has no experimental flag. It must
             * still work if publication rolls back after a DKMS upgrade. */
            reset("0000:01:00.0"); add("0000:01:00.0", 0x2702, false);
            fake.expected_concurrent=1; run(); assert(fake.unlocks[0]);
            reset("0000:01:00.0,0000:02:00.0"); ad103_experimental=true; add("0000:01:00.0", 0x2702, false); add("0000:02:00.0", 0x2702, false);
            fake.expected_concurrent=2; run(); assert(fake.unlocks[0] && fake.unlocks[1]);
            reset("0000:01:00.0,0000:02:00.0"); ad103_experimental=true; add("0000:01:00.0", 0x2702, false); add("0000:02:00.0", 0x2702, false);
            fake.fail_unlock[0]=-EIO; fake.expected_concurrent=2; run();
            assert(logged("0000:01:00.0: nvparadise_ad103_unlock: unlock failed"));
            assert(logged("0000:02:00.0: nvparadise_ad103_unlock: unlocked"));
            reset("0000:01:00.0"); ad103_experimental=true; add("0000:01:00.0", 0x2702, true); run(); assert(!fake.unlocks[0]);
            reset("0000:02:00.0"); ad103_experimental=true; add("0000:01:00.0", 0x2702, false); add("0000:02:00.0", 0x2702, false);
            fake.expected_concurrent=1; run(); assert(!fake.unlocks[0] && fake.unlocks[1]);
            return 0;
        }"""
        source = self.root / "tests/test_main.c"
        source.write_bytes(fixture + body)
        binary = self.root / "dispatch"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unused-parameter",
                "-Wno-sign-compare",
                "-pthread",
                "-I",
                str(self.root / "tests/main_shim"),
                str(source),
                "-o",
                str(binary),
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run([str(binary)], check=True, capture_output=True, timeout=15)

    @requires_build_inputs
    def test_source_firmware_profiles_and_python310_verifier(self):
        members = tensor.source_members("ad103")
        self.assertEqual(
            {device for device, p in PROFILES_BY_ID.items() if p.backend == "ad103"},
            {"2702"},
        )
        self.assertIn(b"nvparadise_ad103_unlock", members["kernel/gpu_unlock/Kbuild"])
        self.assertIn("licenses/GPL-2.0.txt", members)
        self.assertFalse(any(n.endswith((".ko", ".bin")) for n in members))
        self.assertEqual(
            tensor._firmware_hashes(members)["v67-ad102-610.43.03-four-plm.bin"],
            "44c36b2d6b3424e53e18f3e55db85c833655de071ce66ce42749588a4a7dc8cb",
        )
        scope = {"__name__": "verifier", "__file__": str(self.root / "fetch.py")}
        exec(compile(members["firmware/fetch_artifacts.py"], "fetch.py", "exec"), scope)
        sample = self.root / "data"
        sample.write_bytes(b"firmware" * 1000000)
        self.assertEqual(
            scope["digest"](sample), hashlib.sha256(sample.read_bytes()).hexdigest()
        )
        with (
            patch.object(tensor_ad103, "SOURCE_SHA256", "0" * 64),
            self.assertRaisesRegex(HostError, "checksum"),
        ):
            tensor.source_members("ad103")

    def test_three_backends_commit_and_remove_only_4080(self):
        cards = {PCI_A: CARD_A, PCI_B: SUPER, "0000:03:00.0": AD102}
        self.commit(self.blank_state(), cards)
        state = tensor.load_state(self.paths)
        self.assertEqual(set(state["backends"]), {"ampere", "ada", "ad103"})
        hook = self.paths.hook.read_text()
        for module in (
            "gpu_unlock",
            "nvparadise_ada_unlock",
            "nvparadise_ad103_unlock",
        ):
            self.assertIn("manual_add_modules " + module, hook)
        cards.pop(PCI_B)
        self.commit(state, cards)
        self.assertNotIn("nvparadise_ad103_unlock", self.paths.hook.read_text())
        self.assertEqual(tensor.load_state(self.paths)["cards"], cards)

    @requires_build_inputs
    def test_unsupported_kernel_refuses_before_install(self):
        with (
            patch.object(tensor, "_trusted"),
            patch.object(tensor, "_boot_kernels", return_value=["5.15.0-test"]),
            patch.object(tensor, "run") as run,
            self.assertRaisesRegex(HostError, "6.1 or newer"),
        ):
            tensor.ensure_backend(self.paths, "ad103")
        run.assert_not_called()

    def test_ad103_evidence_preserves_failures(self):
        evidence = tensor.kernel_evidence(
            [
                f"pci {PCI_A}: nvparadise_ad103_unlock: unlocked",
                f"pci {PCI_B}: nvparadise_ad103_unlock: unlock failed (-5)",
            ]
        )
        self.assertEqual(evidence[PCI_A], "Boot unlock confirmed")
        self.assertIn("failed", evidence[PCI_B])
