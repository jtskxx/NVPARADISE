"""Keep the isolated RTX 4070 Laptop source tied to exact PCI targets."""

import subprocess
import unittest

from nvparadise import tensor, tensor_ada_laptop_backend
from tests import requires_build_inputs
from tests.fixtures.drivers import TensorFixture


class AdaLaptopBackendTests(TensorFixture, unittest.TestCase):
    @requires_build_inputs
    def test_pinned_adaptation_uses_ad106_firmware_and_explicit_target_flag(self):
        members = tensor.source_members("ada_laptop")
        header = members["kernel/gpu_unlock/arch_610.h"]
        dispatch = members["kernel/gpu_unlock/unlock_610.c"]
        main = members["kernel/gpu_unlock/main.c"]
        for symbol, device in tensor_ada_laptop_backend.TARGETS:
            self.assertIn(f"#define {symbol} 0x{device}u".encode(), header)
            self.assertIn(f"case {symbol}:".encode(), dispatch)
            self.assertIn(
                f'{{ {symbol}, &ad106_experimental, true, "AD106M mobile" }}'.encode(),
                main,
            )
        self.assertNotIn(b"0x2684,", main)
        self.assertNotIn(b"GU_AD106_RTX_4060_TI, &ad106_experimental", main)
        self.assertIn(tensor_ada_laptop_backend.FIRMWARE_PREFIX.encode(), dispatch)
        self.assertIn(
            tensor_ada_laptop_backend.MODULE.encode(),
            members["kernel/gpu_unlock/Kbuild"],
        )

        for name, payload in members.items():
            if name.startswith(("kernel/gpu_unlock/", "tests/main_shim/")):
                path = self.root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)

        fixture = members["tests/test_main.c"].split(b"int main(void)", 1)[0]
        fixture = fixture.replace(
            b"ad103_experimental = false;",
            b"ad103_experimental = false; rtx4090d_experimental = false;",
        )
        body = b"""int main(void)
{
    const unsigned short laptops[] = { 0x2820, 0x2860 };
    for (unsigned int i = 0; i < ARRAY_SIZE(laptops); i++) {
        reset("0000:01:00.0");
        add("0000:01:00.0", laptops[i], false);
        run();
        assert(!fake.started);

        reset("all");
        ad106_experimental = true;
        add("0000:01:00.0", laptops[i], false);
        run();
        assert(!fake.started);

        reset("0000:01:00.0");
        ad106_experimental = true;
        add("0000:01:00.0", laptops[i], false);
        add("0000:02:00.0", 0x2803, false);
        fake.expected_concurrent = 1;
        run();
        assert(fake.unlocks[0] && !fake.unlocks[1] && fake.loads == 1);
        assert(logged("nvparadise_ada_laptop_unlock: unlocked"));
    }
    return 0;
}
"""
        source = self.root / "tests/test_main.c"
        source.write_bytes(fixture + body)
        binary = self.root / "dispatch"
        compiled = subprocess.run(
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
            capture_output=True,
        )
        self.assertEqual(compiled.returncode, 0, compiled.stderr.decode())
        subprocess.run([str(binary)], check=True, capture_output=True, timeout=15)
