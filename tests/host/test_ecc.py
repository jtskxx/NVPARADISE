import subprocess
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

from nvparadise import cmp_driver as driver
from nvparadise import ecc
from nvparadise.branding import render_result
from nvparadise.files import write_json
from nvparadise.host import HostError
from tests import PROJECT_ROOT


class ECCTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.paths = driver.DriverPaths(
            **{f.name: self.root / f.name for f in fields(driver.DriverPaths)}
        )
        self.state = driver.load_state(self.paths)
        self.state.update(
            profile="cmp170hx", kernels={"test": {"ecc": "available-default-off"}}
        )
        write_json(self.paths.state, self.state)

    def test_enable_disable_journal_setting_defaults_and_external_conflicts(self):
        self.assertTrue(ecc.available(self.paths))
        with (
            patch.object(driver, "trusted"),
            patch.object(driver, "preflight"),
            patch.object(driver, "_refresh"),
            patch.object(driver, "status", return_value={"changed_files": []}),
            patch.object(driver, "boot_kernels", return_value=["test"]),
            patch.object(ecc, "eligible", return_value=["0000:01:00.0"]),
            patch.object(
                ecc,
                "run",
                side_effect=lambda *a, **kw: subprocess.CompletedProcess(
                    [],
                    0,
                    self.paths.ecc_config.read_text()
                    if self.paths.ecc_config.exists()
                    else "",
                    "",
                ),
            ),
        ):
            report = ecc.set_enabled(True, self.paths)
            self.assertFalse(report["correction_validated"])
            self.assertIn(b"NVreg_NVParadiseECC=1", self.paths.ecc_config.read_bytes())
            self.assertTrue(driver.load_state(self.paths)["ecc"])
            ecc.set_enabled(False, self.paths)
            self.assertFalse(self.paths.ecc_config.exists())
            self.assertFalse(driver.load_state(self.paths)["ecc"])
        with (
            patch.object(driver, "preflight"),
            patch.object(driver, "recover"),
            patch.object(driver, "status", return_value={"changed_files": []}),
            patch.object(driver, "boot_kernels", return_value=["test"]),
            patch.object(ecc, "eligible", return_value=["0000:01:00.0"]),
            patch.object(
                ecc,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], 0, "options nvidia NVreg_NVParadiseECC=1\n", ""
                ),
            ),
            self.assertRaisesRegex(HostError, "outside"),
        ):
            ecc.set_enabled(True, self.paths)

    def test_unresolved_effective_options_roll_back_the_setting(self):
        before = self.paths.state.read_bytes()
        with (
            patch.object(driver, "trusted"),
            patch.object(driver, "preflight"),
            patch.object(driver, "_refresh"),
            patch.object(driver, "status", return_value={"changed_files": []}),
            patch.object(driver, "boot_kernels", return_value=["test"]),
            patch.object(ecc, "eligible", return_value=["0000:01:00.0"]),
            patch.object(
                ecc, "run", return_value=subprocess.CompletedProcess([], 0, "", "")
            ),
            self.assertRaisesRegex(HostError, "configuration readback failed"),
        ):
            ecc.set_enabled(True, self.paths)
        self.assertFalse(self.paths.ecc_config.exists())
        self.assertFalse(self.paths.journal.exists())
        self.assertEqual(self.paths.state.read_bytes(), before)

    def test_old_driver_build_and_8gb_are_ineligible(self):
        self.state["kernels"]["test"].pop("ecc")
        write_json(self.paths.state, self.state)
        self.assertFalse(ecc.available(self.paths))
        with patch.object(
            ecc, "cmp_devices", return_value=[{"pci": "0000:01:00.0", "device": "20c2"}]
        ):
            self.assertEqual(ecc.eligible(), [])
        with (
            patch.object(driver, "preflight"),
            patch.object(driver, "recover"),
            patch.object(ecc, "eligible", return_value=[]),
            self.assertRaisesRegex(HostError, "2082"),
        ):
            ecc.set_enabled(True, self.paths)

    def test_status_preserves_na_and_never_certifies_correction(self):
        with (
            patch.object(
                driver,
                "status",
                return_value={
                    "changed_files": [],
                    "pending_recovery": False,
                    "reboot_required": False,
                },
            ),
            patch.object(ecc, "live_requested", return_value=True),
            patch.object(ecc, "eligible", return_value=["0000:01:00.0"]),
            patch.object(
                ecc,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], 0, "ECC Mode\n    Current : N/A\n", ""
                ),
            ),
        ):
            status = ecc.status(self.paths)
            self.assertIn("N/A", status["cards"][0]["driver_report"])
            self.assertFalse(status["correction_validated"])
            self.assertTrue(status["reboot_required"])
            self.assertIn("N/A", render_result(status, color=False))

    def test_native_guard_and_hardware_recipe_fail_closed_without_status_spoofing(self):
        (self.root / "gpu/nvparadise").mkdir(parents=True)
        (self.root / "os").mkdir()
        (self.root / "os/os.h").write_text("")
        (self.root / "gpu/nvparadise/ecc.h").write_bytes(
            (PROJECT_ROOT / "driver/src/nvparadise_ecc.h").read_bytes()
        )
        (self.root / "gpu/gpu.h").write_text("""#ifndef GPU_H
#define GPU_H
#include <stddef.h>
#include <stdint.h>
typedef uint32_t NvU32; typedef int NvBool; typedef int NV_STATUS;
typedef struct { struct { NvU32 PCIDeviceID; } idInfo; } OBJGPU;
#define NV_OK 0
#define NV_ERR_INVALID_STATE 9
#define NV_TRUE 1
#define NV_FALSE 0
int osReadRegistryDword(OBJGPU *, const char *, NvU32 *);
#endif
""")
        patch_text = (PROJECT_ROOT / "driver/patches/nvparadise-ecc.patch").read_text()
        self.assertNotIn("ioctl", patch_text)
        self.assertNotIn("scrubComplete", patch_text)
        self.assertIn("NV_DEFINE_REG_ENTRY(NVParadiseECC, 0)", patch_text)
        recipe = "\n".join(
            line[1:]
            for line in patch_text.split("--- a/src/nvidia/src/kernel/gpu/mem_sys")[
                0
            ].splitlines()
            if line.startswith("+") and not line.startswith("+++")
        )
        recipe = recipe[recipe.index("        /* Opt-in") :]
        harness = r"""
#include <assert.h>
#include <string.h>
#include "gpu/nvparadise/ecc.h"
static NvU32 enabled, registry_error, calls, writes, last_addr, last_val, fail_at, bad_read;
static int rebuilt, readout;
static int bEccDisabled;
int osReadRegistryDword(OBJGPU *gpu, const char *name, NvU32 *value) {
    (void)gpu; assert(!strcmp(name,"NVParadiseECC")); *value=enabled; return registry_error;
}
static NvU32 read_reg(NvU32 addr) { return addr==last_addr ? last_val ^ bad_read : 0; }
static int refill(NvU32 addr, NvU32 val) { last_addr=addr; last_val=val; ++calls; return calls==fail_at ? 1 : 0; }
#define GPU_REG_RD32(g,a) read_reg(a)
#define GPU_REG_WR32(g,a,v) ((void)(a),(void)(v),++writes)
#define NV_ARRAY_ELEMENTS(a) (sizeof(a)/sizeof((a)[0]))
#define kgspSec2PostblTimingRefillPayload(g,k,a,v) refill(a,v)
#define kgspExecuteBooterLoad_HAL(g,k,m) 0
#define kgspSec2PostblTimingRebuildStockSignature(g,k) (++rebuilt)
#define kmemsysCheckReadoutEccEnablement(g,k) readout
#define NV_PRINTF(...) ((void)0)
static int program(OBJGPU *pGpu) {
RECIPE
return NV_OK;
}
static void reset(void) {calls=writes=last_addr=last_val=fail_at=bad_read=rebuilt=0; bEccDisabled=1;}
int main(void) {
    OBJGPU gpu={.idInfo={.PCIDeviceID=0x208210deU}};
    reset(); assert(!nvparadiseECCRequested(&gpu)); assert(program(&gpu)==0 && !writes);
    enabled=1; assert(!nvparadiseECCRequested(NULL));
    gpu.idInfo.PCIDeviceID=0x20c210deU; assert(!nvparadiseECCRequested(&gpu));
    assert(program(&gpu)==0 && !writes);
    gpu.idInfo.PCIDeviceID=0x268410deU; assert(!nvparadiseECCRequested(&gpu));
    gpu.idInfo.PCIDeviceID=0x208210deU; registry_error=1; assert(!nvparadiseECCRequested(&gpu));
    registry_error=0; enabled=2; assert(!nvparadiseECCRequested(&gpu)); enabled=1;
    reset(); readout=1; assert(program(&gpu)==0 && calls==14 && !bEccDisabled);
    reset(); readout=0; assert(program(&gpu)==0 && calls==14 && bEccDisabled);
    reset(); fail_at=3; assert(program(&gpu)==NV_ERR_INVALID_STATE && calls==3 && rebuilt==1);
    reset(); bad_read=1; assert(program(&gpu)==NV_ERR_INVALID_STATE && calls==1 && rebuilt==1);
    return 0;
}
""".replace("RECIPE", recipe)
        source = self.root / "test.c"
        source.write_text(harness)
        binary = self.root / "test"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(self.root),
                str(PROJECT_ROOT / "driver/src/nvparadise_ecc.c"),
                str(source),
                "-o",
                str(binary),
            ],
            check=True,
        )
        subprocess.run([str(binary)], check=True)
