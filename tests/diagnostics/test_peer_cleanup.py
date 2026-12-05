"""Run the native peer probe only against a CPU-only mock CUDA library."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests import PROJECT_ROOT

PROBE = PROJECT_ROOT / "nvparadise/assets/p2p_probe.c"
MOCK_CUDA = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef unsigned long long DevicePointer;
static int downloads, cleanup_mode;
static void *current_context;

static int cleanup(const char *name) {
    if (!cleanup_mode) return 0;
    const char *path = getenv("MOCK_CUDA_TRACE");
    FILE *trace = path ? fopen(path, "a") : NULL;
    if (trace) { fprintf(trace, "%s\n", name); fclose(trace); }
    const char *failure = getenv("MOCK_CUDA_FAIL_CLEANUP");
    return failure && strstr(failure, name) ? 719 : 0;
}

int cuInit(unsigned flags) { (void)flags; return 0; }
int cuDeviceGetCount(int *count) { *count = 2; return 0; }
int cuDeviceGet(int *device, int ordinal) { *device = ordinal; return 0; }
int cuDeviceGetPCIBusId(char *address, int size, int device) {
    snprintf(address, (size_t)size, "0000:%02x:00.0", device + 1); return 0;
}
int cuDeviceGetAttribute(int *value, int attribute, int device) {
    (void)device; *value = attribute == 75 ? 8 : 0; return 0;
}
int cuDeviceCanAccessPeer(int *capable, int target, int source) {
    (void)target; (void)source; *capable = 1; return 0;
}
int cuDevicePrimaryCtxRetain(void **context, int device) {
    *context = (void *)(uintptr_t)(device + 1); return 0;
}
int cuDevicePrimaryCtxRelease_v2(int device) {
    (void)device;
    int code = cleanup("cuDevicePrimaryCtxRelease");
    return code ? code : current_context ? 201 : 0;
}
int cuCtxSetCurrent(void *context) {
    int code = cleanup("cuCtxSetCurrent");
    if (!code) current_context = context;
    return code;
}
int cuCtxEnablePeerAccess(void *context, unsigned flags) { (void)context; (void)flags; return 0; }
int cuCtxDisablePeerAccess(void *context) { (void)context; return cleanup("cuCtxDisablePeerAccess"); }
int cuCtxSynchronize(void) { return 0; }
int cuMemAlloc_v2(DevicePointer *pointer, size_t size) {
    *pointer = (DevicePointer)(uintptr_t)malloc(size); return *pointer ? 0 : 2;
}
int cuMemFree_v2(DevicePointer pointer) {
    int code = cleanup("cuMemFree"); free((void *)(uintptr_t)pointer); return code;
}
int cuMemcpyHtoD_v2(DevicePointer destination, const void *source, size_t size) {
    memcpy((void *)(uintptr_t)destination, source, size); return 0;
}
int cuMemcpyDtoH_v2(void *destination, DevicePointer source, size_t size) {
    memcpy(destination, (void *)(uintptr_t)source, size);
    if (++downloads == 5) cleanup_mode = 1;
    return 0;
}
int cuMemcpyPeerAsync(DevicePointer destination, void *destination_context,
                      DevicePointer source, void *source_context, size_t size, void *stream) {
    (void)destination_context; (void)source_context; (void)stream;
    memcpy((void *)(uintptr_t)destination, (void *)(uintptr_t)source, size); return 0;
}
int cuModuleLoadData(void **module, const void *image) { (void)image; *module = (void *)3; return 0; }
int cuModuleGetFunction(void **function, void *module, const char *name) {
    (void)module; *function = strcmp(name, "peer_write") == 0 ? (void *)5 : (void *)4; return 0;
}
int cuModuleUnload(void *module) { (void)module; return cleanup("cuModuleUnload"); }
int cuLaunchKernel(void *function, unsigned gx, unsigned gy, unsigned gz,
                   unsigned bx, unsigned by, unsigned bz, unsigned shared,
                   void *stream, void **arguments, void **extra) {
    (void)function; (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz;
    (void)shared; (void)stream; (void)extra;
    if (getenv("MOCK_CUDA_FAIL_WORK")) { cleanup_mode = 1; return 700; }
    uint32_t *destination = (uint32_t *)(uintptr_t)*(DevicePointer *)arguments[0];
    uint32_t *source = (uint32_t *)(uintptr_t)*(DevicePointer *)arguments[1];
    unsigned count = *(unsigned *)arguments[2];
    if (function == (void *)5 && getenv("MOCK_CUDA_DROP_WRITES")) {
        cleanup_mode = 1; return 0;
    }
    for (unsigned index = 0; index < count; ++index)
        destination[index] = source[index] ^ (function == (void *)5 ? 0x5a5a5a5aU : 0xa5a5a5a5U);
    return 0;
}
"""


class PeerCleanupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("cc")
        if not compiler:
            raise unittest.SkipTest("C compiler unavailable for native mock regression")
        cls.temporary = tempfile.TemporaryDirectory(prefix="nvparadise-peer-mock-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.directory = Path(cls.temporary.name)
        source = cls.directory / "mock_cuda.c"
        source.write_text(MOCK_CUDA)
        cls.binary = cls.directory / "probe"
        subprocess.run(
            [
                compiler,
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-O2",
                "-shared",
                "-fPIC",
                str(source),
                "-o",
                str(cls.directory / "libcuda.so.1"),
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                compiler,
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-O2",
                str(PROBE),
                "-ldl",
                "-o",
                str(cls.binary),
            ],
            check=True,
            capture_output=True,
        )

    def run_probe(self, failure=None, *, work_failure=False, drop_writes=False):
        trace = self.directory / "cleanup-trace.txt"
        trace.unlink(missing_ok=True)
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith("MOCK_CUDA_") and key != "LD_PRELOAD"
        }
        environment.update(
            LD_LIBRARY_PATH=str(self.directory), MOCK_CUDA_TRACE=str(trace)
        )
        if failure:
            environment["MOCK_CUDA_FAIL_CLEANUP"] = failure
        if work_failure:
            environment["MOCK_CUDA_FAIL_WORK"] = "1"
        if drop_writes:
            environment["MOCK_CUDA_DROP_WRITES"] = "1"
        result = subprocess.run(
            [str(self.binary), "0000:01:00.0", "0000:02:00.0"],
            env=environment,
            text=True,
            capture_output=True,
            timeout=15,
        )
        return result, json.loads(result.stdout), trace.read_text().splitlines()

    def test_normal_integrity_pass_completes_all_teardown(self):
        result, document, trace = self.run_probe()
        self.assertEqual(result.returncode, 0)
        self.assertTrue(document["passed"])
        self.assertEqual(document["stage"], "complete")
        self.assertEqual(document["cuda_error"], 0)
        self.assertEqual(document["protocol"], 2)
        self.assertTrue(document["sm_reads_verified"])
        self.assertTrue(document["sm_writes_verified"])
        self.assertEqual(trace.count("cuCtxSetCurrent"), 3)
        self.assertEqual(trace.count("cuMemFree"), 2)
        self.assertEqual(trace.count("cuDevicePrimaryCtxRelease"), 2)

    def test_dropped_remote_sm_writes_cannot_pass_using_previous_contents(self):
        result, document, _ = self.run_probe(drop_writes=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(document["passed"])
        self.assertEqual(document["stage"], "peer_write_integrity")
        self.assertFalse(document["sm_writes_verified"])

    def test_each_teardown_failure_invalidates_success_and_attempts_releases(self):
        for function in (
            "cuCtxSetCurrent",
            "cuModuleUnload",
            "cuMemFree",
            "cuCtxDisablePeerAccess",
            "cuDevicePrimaryCtxRelease",
        ):
            with self.subTest(function=function):
                result, document, trace = self.run_probe(function)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(document["passed"])
                self.assertEqual(document["stage"], "cleanup_" + function)
                self.assertEqual(document["cuda_error"], 719)
                self.assertEqual(trace.count("cuDevicePrimaryCtxRelease"), 2)
                if function == "cuCtxSetCurrent":
                    self.assertNotIn("cuMemFree", trace)

    def test_first_teardown_failure_is_preserved(self):
        result, document, trace = self.run_probe(
            "cuModuleUnload,cuDevicePrimaryCtxRelease"
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(document["stage"], "cleanup_cuModuleUnload")
        self.assertEqual(trace.count("cuDevicePrimaryCtxRelease"), 2)

    def test_work_failure_is_not_replaced_by_teardown_failure(self):
        result, document, trace = self.run_probe("cuModuleUnload", work_failure=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(document["stage"], "remote_gpu_read")
        self.assertEqual(document["cuda_error"], 700)
        self.assertFalse(document["passed"])
        self.assertEqual(trace.count("cuDevicePrimaryCtxRelease"), 2)


if __name__ == "__main__":
    unittest.main()
