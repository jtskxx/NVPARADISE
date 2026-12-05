import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests import PROJECT_ROOT


@unittest.skipUnless(shutil.which("cc"), "C compiler required")
class NativeP2PTests(unittest.TestCase):
    def test_default_off_device_boundary_and_trap_restoration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "gpu/nvparadise").mkdir(parents=True)
            (root / "os").mkdir()
            (root / "os/os.h").write_text("")
            shutil.copy2(
                PROJECT_ROOT / "driver/src/nvparadise_p2p.h",
                root / "gpu/nvparadise/p2p.h",
            )
            (root / "gpu/gpu.h").write_text(r"""
#ifndef TEST_GPU_H
#define TEST_GPU_H
#include <stddef.h>
#include <stdint.h>
typedef uint32_t NvU32;
typedef int NvBool;
typedef struct { struct { NvU32 PCIDeviceID; } idInfo; NvU32 pcieP2PReadCaps, pcieP2PWriteCaps; } OBJGPU;
#define NV_OK 0
#define NV_TRUE 1
#define NV_FALSE 0
#define NV_PRINTF(...) ((void)0)
NvU32 mock_read(OBJGPU *, NvU32);
void mock_write(OBJGPU *, NvU32, NvU32);
int osReadRegistryDword(OBJGPU *, const char *, NvU32 *);
#define GPU_REG_RD32 mock_read
#define GPU_REG_WR32 mock_write
#endif
""")
            harness = root / "test.c"
            harness.write_text(r"""
#include <assert.h>
#include <string.h>
#include "gpu/nvparadise/p2p.h"
static NvU32 registers[7], originals[7], enabled, writes, bad_read;
static int index_of(NvU32 address) {
    assert(address >= 0x12247cU && address <= 0x12277cU);
    assert((address - 0x12247cU) % 0x80U == 0);
    return (address - 0x12247cU) / 0x80U;
}
NvU32 mock_read(OBJGPU *gpu, NvU32 address) {
    (void)gpu;
    int index = index_of(address);
    if (bad_read && index == 0 && writes) { bad_read = 0; return 0; }
    return registers[index];
}
void mock_write(OBJGPU *gpu, NvU32 address, NvU32 value) {
    (void)gpu; registers[index_of(address)] = value; ++writes;
}
int osReadRegistryDword(OBJGPU *gpu, const char *name, NvU32 *value) {
    (void)gpu; assert(strcmp(name, "NVParadiseP2P") == 0); *value = enabled; return 0;
}
static void reset(void) {
    for (unsigned i = 0; i < 7; ++i) registers[i] = 100 + i;
    registers[6] = 0xffffffffU;
    memcpy(originals, registers, sizeof(registers)); writes = 0; bad_read = 0;
}
int main(void) {
    OBJGPU gpu = {.idInfo = {.PCIDeviceID = 0x208210deU}, .pcieP2PReadCaps = 7, .pcieP2PWriteCaps = 8};
    CMPUNLOCK_P2P_TRAP_STATE state = {0};
    reset(); enabled = 0;
    nvparadiseP2PForceCaps(&gpu);
    assert(gpu.pcieP2PReadCaps == 7 && gpu.pcieP2PWriteCaps == 8);
    assert(cmpUnlockP2PTrapArm(&gpu, &state) && writes == 0);
    enabled = 1;
    gpu.idInfo.PCIDeviceID = 0x20c210deU;
    assert(!nvparadiseP2PRequested(&gpu));
    assert(cmpUnlockP2PTrapArm(&gpu, &state) && writes == 0);
    gpu.idInfo.PCIDeviceID = 0x208210deU;
    registers[6] = 0;
    nvparadiseP2PForceCaps(&gpu);
    assert(gpu.pcieP2PReadCaps == 7 && gpu.pcieP2PWriteCaps == 8);
    assert(!cmpUnlockP2PTrapArm(&gpu, &state) && writes == 0 && !state.valid);
    reset(); nvparadiseP2PForceCaps(&gpu);
    assert(gpu.pcieP2PReadCaps == 0 && gpu.pcieP2PWriteCaps == 0);
    assert(cmpUnlockP2PTrapArm(&gpu, &state) && state.valid);
    assert(registers[0] == 0x00139000U && registers[4] == 0x00100000U);
    enabled = 0; /* Even if policy changes, restoration must finish. */
    cmpUnlockP2PTrapRestore(&gpu, &state);
    assert(!state.valid && memcmp(originals, registers, sizeof(registers)) == 0);
    reset(); enabled = 1; bad_read = 1;
    assert(!cmpUnlockP2PTrapArm(&gpu, &state));
    assert(!state.valid && memcmp(originals, registers, sizeof(registers)) == 0);
    return 0;
}
""")
            binary = root / "test"
            subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-I",
                    str(root),
                    str(PROJECT_ROOT / "driver/src/nvparadise_p2p.c"),
                    str(harness),
                    "-o",
                    str(binary),
                ],
                check=True,
            )
            subprocess.run([str(binary)], check=True)

    def test_probe_builds_without_cuda_toolkit_and_rejects_invalid_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "probe"
            subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    str(PROJECT_ROOT / "nvparadise/assets/p2p_probe.c"),
                    "-ldl",
                    "-o",
                    str(binary),
                ],
                check=True,
            )
            result = subprocess.run(
                [str(binary), "0000:01:00.0", "0000:01:00.0"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('"passed":false', result.stdout)


if __name__ == "__main__":
    unittest.main()
