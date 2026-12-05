import subprocess
import tempfile
import unittest
from pathlib import Path

from nvparadise import cmp_driver, cmp_profiles
from tests import PROJECT_ROOT


class CMPDiscoveryTests(unittest.TestCase):
    def test_new_patches_are_exclusive_to_exact_cmp50_profile(self):
        spec = cmp_driver.load_source(PROJECT_ROOT)
        for profile in cmp_profiles.CMP_PROFILES:
            selected = cmp_driver.profile_source(spec, profile.key)
            additions = [
                name
                for name in selected["patches"]
                if "mailbox-high" in name or "plx-gen2" in name
            ]
            self.assertEqual(len(additions), 2 if profile.key == "cmp50hx" else 0)
        profile = cmp_profiles.CMP_BY_KEY["cmp50hx"]
        self.assertEqual(profile.versions, ("610.43.03",))
        self.assertEqual(profile.subsystems, ("10de:1554", "1462:371f"))
        self.assertIn(b"NVreg_NVParadiseCmp50PlxGen2", profile.markers)

    def test_plx_native_guard_readback_and_timeout(self):
        patch = (
            PROJECT_ROOT / "driver/patches/cmp50hx-10-nvparadise-plx-gen2.patch"
        ).read_text()
        self.assertIn("NV_DEFINE_REG_ENTRY(NVParadiseCmp50PlxGen2, 0)", patch)
        hunk = patch.split("@@", 2)[2].split("@@", 1)[0]
        applied = "\n".join(
            line[1:] for line in hunk.splitlines() if line.startswith(("+", " "))
        )
        helper = applied[applied.index("/* NVParadise:") :].split("\nstatic void", 1)[0]
        harness = r"""
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
typedef uint32_t NvU32; typedef uint16_t NvU16; typedef int NvBool;
typedef struct {
    struct { NvU32 PCIDeviceID, PCISubDeviceID; } idInfo;
    struct { struct { struct { int valid; void *handle; } addr; NvU32 PCIECapPtr; } upstreamPort; } gpuClData;
} OBJGPU;
#define NV_OK 0
#define NV_TRUE 1
#define NV_FALSE 0
#define NV_PRINTF(...) ((void)0)
#define CMP50_PCIE_LINK_CAP 0x88084U
static NvU32 request, registryError, gpuCap, portId, portCap, reads, writes, delays, completeAfter, refuseTarget;
static NvU16 flags, control, control2, linkStatus;
static int s_isCmp50ComputeUnlock(OBJGPU *g) {
    return g->idInfo.PCIDeviceID == 0x1e0910deU &&
           (g->idInfo.PCISubDeviceID == 0x155410deU || g->idInfo.PCISubDeviceID == 0x371f1462U);
}
static int osReadRegistryDword(OBJGPU *g, const char *key, NvU32 *value) {
    (void)g; assert(!strcmp(key, "NVParadiseCmp50PlxGen2")); *value=request; return registryError;
}
static NvU32 read_gpu(OBJGPU *g, NvU32 address) {
    (void)g; assert(address==CMP50_PCIE_LINK_CAP); ++reads; return gpuCap;
}
#define GPU_REG_RD32(g,a) read_gpu(g,a)
static NvU32 osPciReadDword(void *handle, NvU32 offset) {
    assert(handle==(void *)1); ++reads;
    if (offset==0U) return portId;
    assert(offset==0x4cU); return portCap;
}
static NvU16 osPciReadWord(void *handle, NvU32 offset) {
    assert(handle==(void *)1); ++reads;
    switch (offset) {
        case 0x42: return flags;
        case 0x50: return control;
        case 0x52: return linkStatus;
        case 0x70: return control2;
        default: assert(0); return 0xffff;
    }
}
static void osPciWriteWord(void *handle, NvU32 offset, NvU16 value) {
    assert(handle==(void *)1); ++writes;
    if (offset==0x70U) {
        assert((value & ~0xfU)==0xa500U);
        if (!refuseTarget || (value & 0xfU)!=2U) control2=value;
    } else {
        assert(offset==0x50U && value==(control | 0x20U));
    }
}
static void osDelayUs(unsigned us) {
    assert(us==1000U); ++delays; assert(delays<=40U);
    if (completeAfter && delays==completeAfter) linkStatus=(linkStatus & ~0x80fU) | 2U;
}
HELPER
static void reset(OBJGPU *g) {
    *g=(OBJGPU){.idInfo={0x1e0910deU,0x155410deU}, .gpuClData={{{1,(void *)1},0x40U}}};
    request=1; registryError=0; gpuCap=2; portId=0x874710b5U; portCap=3;
    reads=writes=delays=refuseTarget=0; completeAfter=3;
    flags=0x62; control=0x140; control2=0xa501; linkStatus=0x41;
}
int main(void) {
    OBJGPU g;
    reset(&g); assert(!s_cmp50RetrainPlxGen2(NULL) && !reads && !writes);
    reset(&g); request=0; assert(!s_cmp50RetrainPlxGen2(&g) && !reads && !writes);
    reset(&g); request=2; assert(!s_cmp50RetrainPlxGen2(&g) && !reads && !writes);
    reset(&g); registryError=1; assert(!s_cmp50RetrainPlxGen2(&g) && !reads && !writes);
    reset(&g); g.idInfo.PCIDeviceID=0x220d10deU; assert(!s_cmp50RetrainPlxGen2(&g) && !reads && !writes);
    reset(&g); g.idInfo.PCISubDeviceID=0x999910deU; assert(!s_cmp50RetrainPlxGen2(&g) && !reads && !writes);
    reset(&g); gpuCap=1; assert(!s_cmp50RetrainPlxGen2(&g) && !writes);
    reset(&g); gpuCap=0xffffffffU; assert(!s_cmp50RetrainPlxGen2(&g) && !writes);
    reset(&g); g.gpuClData.upstreamPort.addr.valid=0; assert(!s_cmp50RetrainPlxGen2(&g) && !writes);
    reset(&g); g.gpuClData.upstreamPort.addr.handle=NULL; assert(!s_cmp50RetrainPlxGen2(&g) && !writes);
    reset(&g); g.gpuClData.upstreamPort.PCIECapPtr=0xf0U; assert(!s_cmp50RetrainPlxGen2(&g) && !writes);
    reset(&g); portId=0x12348086U; assert(!s_cmp50RetrainPlxGen2(&g) && !writes);
    reset(&g); flags=0x52; assert(!s_cmp50RetrainPlxGen2(&g) && !writes);
    reset(&g); flags=0x61; assert(!s_cmp50RetrainPlxGen2(&g) && !writes);
    reset(&g); portCap=1; assert(!s_cmp50RetrainPlxGen2(&g) && !writes);
    reset(&g); linkStatus=0x841; assert(!s_cmp50RetrainPlxGen2(&g) && !writes);
    reset(&g); control2=0xffff; assert(!s_cmp50RetrainPlxGen2(&g) && !writes);
    reset(&g); linkStatus=0x42; assert(s_cmp50RetrainPlxGen2(&g) && !writes && !delays);
    reset(&g); assert(s_cmp50RetrainPlxGen2(&g) && writes==2 && delays==3 && control2==0xa502);
    reset(&g); g.idInfo.PCISubDeviceID=0x371f1462U;
    assert(s_cmp50RetrainPlxGen2(&g) && writes==2 && control2==0xa502);
    reset(&g); completeAfter=0;
    assert(!s_cmp50RetrainPlxGen2(&g) && writes==3 && delays==40 && control2==0xa501);
    reset(&g); refuseTarget=1;
    assert(!s_cmp50RetrainPlxGen2(&g) && writes==2 && !delays && control2==0xa501);
    return 0;
}
""".replace("HELPER", helper)
        with tempfile.TemporaryDirectory() as tmp:
            source, binary = Path(tmp) / "test.c", Path(tmp) / "test"
            source.write_text(harness)
            subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    str(source),
                    "-o",
                    str(binary),
                ],
                check=True,
            )
            subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    unittest.main()
