/*
 * NVParadise: bounded, directional CUDA peer-read/write integrity and copy test.
 * Uses the installed CUDA driver API; no CUDA toolkit is needed to build it.
 */
#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef int CUresult;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
#define API(name, args) static CUresult (*name) args
API(cuInit, (unsigned));
API(cuDeviceGetCount, (int *));
API(cuDeviceGet, (CUdevice *, int));
API(cuDeviceGetPCIBusId, (char *, int, CUdevice));
API(cuDeviceGetAttribute, (int *, int, CUdevice));
API(cuDeviceCanAccessPeer, (int *, CUdevice, CUdevice));
API(cuDevicePrimaryCtxRetain, (CUcontext *, CUdevice));
API(cuDevicePrimaryCtxRelease, (CUdevice));
API(cuCtxSetCurrent, (CUcontext));
API(cuCtxEnablePeerAccess, (CUcontext, unsigned));
API(cuCtxDisablePeerAccess, (CUcontext));
API(cuCtxSynchronize, (void));
API(cuMemAlloc, (CUdeviceptr *, size_t));
API(cuMemFree, (CUdeviceptr));
API(cuMemcpyHtoD, (CUdeviceptr, const void *, size_t));
API(cuMemcpyDtoH, (void *, CUdeviceptr, size_t));
API(cuMemcpyPeerAsync, (CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, size_t, CUstream));
API(cuModuleLoadData, (CUmodule *, const void *));
API(cuModuleGetFunction, (CUfunction *, CUmodule, const char *));
API(cuModuleUnload, (CUmodule));
API(cuLaunchKernel, (CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                     unsigned, CUstream, void **, void **));

static const char ptx[] =
    ".version 7.0\n.target sm_61\n.address_size 64\n"
    ".visible .entry peer_read(.param .u64 dst, .param .u64 src, .param .u32 count) {\n"
    ".reg .pred p; .reg .b32 r<7>; .reg .b64 d<5>;\n"
    "ld.param.u64 d0,[dst]; ld.param.u64 d1,[src]; ld.param.u32 r0,[count];\n"
    "mov.u32 r1,%ctaid.x; mov.u32 r2,%ntid.x; mov.u32 r3,%tid.x;\n"
    "mad.lo.u32 r4,r1,r2,r3; setp.ge.u32 p,r4,r0; @p bra done;\n"
    "mul.wide.u32 d2,r4,4; add.u64 d3,d1,d2; add.u64 d4,d0,d2;\n"
    "ld.global.u32 r5,[d3]; xor.b32 r6,r5,0xa5a5a5a5; st.global.u32 [d4],r6;\n"
    "done: ret; }\n"
    ".visible .entry peer_write(.param .u64 dst, .param .u64 src, .param .u32 count) {\n"
    ".reg .pred p; .reg .b32 r<7>; .reg .b64 d<5>;\n"
    "ld.param.u64 d0,[dst]; ld.param.u64 d1,[src]; ld.param.u32 r0,[count];\n"
    "mov.u32 r1,%ctaid.x; mov.u32 r2,%ntid.x; mov.u32 r3,%tid.x;\n"
    "mad.lo.u32 r4,r1,r2,r3; setp.ge.u32 p,r4,r0; @p bra done;\n"
    "mul.wide.u32 d2,r4,4; add.u64 d3,d1,d2; add.u64 d4,d0,d2;\n"
    "ld.global.u32 r5,[d3]; xor.b32 r6,r5,0x5a5a5a5a; st.global.u32 [d4],r6;\n"
    "done: ret; }\n";

static double seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

static uint32_t pattern(uint32_t index, uint32_t salt) {
    uint32_t x = index ^ salt;
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}

static int same_pci(const char *a, const char *b) {
    unsigned ad, ab, as, af, bd, bb, bs, bf;
    return sscanf(a, "%x:%x:%x.%x", &ad, &ab, &as, &af) == 4 &&
           sscanf(b, "%x:%x:%x.%x", &bd, &bb, &bs, &bf) == 4 &&
           ad == bd && ab == bb && as == bs && af == bf;
}

int main(int argc, char **argv) {
    const char *stage = "arguments";
    int error = 1, count = 0, source = -1, target = -1, capable = 0;
    int source_held = 0, target_held = 0, enabled = 0;
    CUcontext source_ctx = NULL, target_ctx = NULL;
    CUmodule module = NULL;
    CUfunction function = NULL, writer = NULL;
    CUdeviceptr source_mem = 0, target_mem = 0;
    const unsigned elements = 4U * 1024U * 1024U;
    const size_t bytes = (size_t)elements * sizeof(uint32_t);
    uint32_t *host = NULL;
    double elapsed = 0;
    void *library = NULL;
    if (argc != 3 || same_pci(argv[1], argv[2])) goto done;
    stage = "load_cuda";
    library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!library) goto done;
#define LOAD(name, symbol) do { *(void **)(&name) = dlsym(library, symbol); if (!name) goto done; } while (0)
    LOAD(cuInit, "cuInit"); LOAD(cuDeviceGetCount, "cuDeviceGetCount");
    LOAD(cuDeviceGet, "cuDeviceGet");
    LOAD(cuDeviceGetPCIBusId, "cuDeviceGetPCIBusId"); LOAD(cuDeviceGetAttribute, "cuDeviceGetAttribute");
    LOAD(cuDeviceCanAccessPeer, "cuDeviceCanAccessPeer");
    LOAD(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
    LOAD(cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2");
    LOAD(cuCtxSetCurrent, "cuCtxSetCurrent"); LOAD(cuCtxEnablePeerAccess, "cuCtxEnablePeerAccess");
    LOAD(cuCtxDisablePeerAccess, "cuCtxDisablePeerAccess"); LOAD(cuCtxSynchronize, "cuCtxSynchronize");
    LOAD(cuMemAlloc, "cuMemAlloc_v2"); LOAD(cuMemFree, "cuMemFree_v2");
    LOAD(cuMemcpyHtoD, "cuMemcpyHtoD_v2"); LOAD(cuMemcpyDtoH, "cuMemcpyDtoH_v2");
    LOAD(cuMemcpyPeerAsync, "cuMemcpyPeerAsync"); LOAD(cuModuleLoadData, "cuModuleLoadData");
    LOAD(cuModuleGetFunction, "cuModuleGetFunction"); LOAD(cuModuleUnload, "cuModuleUnload");
    LOAD(cuLaunchKernel, "cuLaunchKernel");
#define CHECK(call) do { error = (call); if (error != 0) goto done; } while (0)
    stage = "enumeration";
    CHECK(cuInit(0)); CHECK(cuDeviceGetCount(&count));
    for (int i = 0; i < count; ++i) {
        char address[32];
        CUdevice device;
        CHECK(cuDeviceGet(&device, i));
        CHECK(cuDeviceGetPCIBusId(address, sizeof(address), device));
        if (same_pci(address, argv[1])) source = device;
        if (same_pci(address, argv[2])) target = device;
    }
    error = 1;
    if (source < 0 || target < 0) goto done;
    stage = "architecture";
    for (int i = 0; i < 2; ++i) {
        int major = 0, minor = 0;
        CHECK(cuDeviceGetAttribute(&major, 75, i == 0 ? source : target));
        CHECK(cuDeviceGetAttribute(&minor, 76, i == 0 ? source : target));
        if (!((major == 6 && minor == 1) || (major == 7 && minor == 5) ||
              (major == 8 && (minor == 0 || minor == 6 || minor == 9)))) {
            error = 1; goto done;
        }
    }
    stage = "peer_capability";
    CHECK(cuDeviceCanAccessPeer(&capable, target, source));
    if (!capable) { error = 1; goto done; }
    stage = "contexts";
    CHECK(cuDevicePrimaryCtxRetain(&source_ctx, source)); source_held = 1;
    CHECK(cuDevicePrimaryCtxRetain(&target_ctx, target)); target_held = 1;
    CHECK(cuCtxSetCurrent(source_ctx)); CHECK(cuMemAlloc(&source_mem, bytes));
    CHECK(cuCtxSetCurrent(target_ctx)); CHECK(cuMemAlloc(&target_mem, bytes));
    stage = "enable_peer_access";
    error = cuCtxEnablePeerAccess(source_ctx, 0);
    if (error != 0 && error != 704) goto done;
    enabled = error == 0;
    stage = "load_peer_read_kernel";
    CHECK(cuModuleLoadData(&module, ptx)); CHECK(cuModuleGetFunction(&function, module, "peer_read"));
    CHECK(cuModuleGetFunction(&writer, module, "peer_write"));
    host = malloc(bytes);
    if (!host) { error = 1; stage = "host_allocation"; goto done; }
    for (unsigned pass = 0; pass < 2; ++pass) {
        uint32_t salt = 0x9e3779b9U ^ (pass * 0x13579bdfU);
        for (unsigned i = 0; i < elements; ++i) host[i] = pattern(i, salt);
        stage = "source_upload";
        CHECK(cuCtxSetCurrent(source_ctx)); CHECK(cuMemcpyHtoD(source_mem, host, bytes));
        CHECK(cuCtxSetCurrent(target_ctx));
        void *parameters[] = {&target_mem, &source_mem, (void *)&elements};
        stage = "remote_gpu_read";
        CHECK(cuLaunchKernel(function, (elements + 255U) / 256U, 1, 1, 256, 1, 1, 0, NULL, parameters, NULL));
        CHECK(cuCtxSynchronize()); CHECK(cuMemcpyDtoH(host, target_mem, bytes));
        stage = "peer_read_integrity";
        for (unsigned i = 0; i < elements; ++i) {
            if (host[i] != (pattern(i, salt) ^ 0xa5a5a5a5U)) { error = 1; goto done; }
        }
        /* Reverse the pointers without changing the executing context: the
         * target GPU's SM now writes the source GPU's allocation directly.
         * A different XOR makes every result differ from its previous value,
         * so a dropped/no-op remote store cannot pass this check. */
        void *write_parameters[] = {&source_mem, &target_mem, (void *)&elements};
        stage = "remote_gpu_write";
        CHECK(cuLaunchKernel(writer, (elements + 255U) / 256U, 1, 1, 256, 1, 1, 0, NULL, write_parameters, NULL));
        CHECK(cuCtxSynchronize());
        CHECK(cuCtxSetCurrent(source_ctx)); CHECK(cuMemcpyDtoH(host, source_mem, bytes));
        stage = "peer_write_integrity";
        for (unsigned i = 0; i < elements; ++i) {
            if (host[i] != (pattern(i, salt) ^ 0xffffffffU)) { error = 1; goto done; }
        }
        CHECK(cuCtxSetCurrent(target_ctx));
    }
    stage = "peer_copy";
    double started = seconds();
    for (unsigned i = 0; i < 8; ++i) CHECK(cuMemcpyPeerAsync(target_mem, target_ctx, source_mem, source_ctx, bytes, NULL));
    CHECK(cuCtxSynchronize()); elapsed = seconds() - started;
    CHECK(cuMemcpyDtoH(host, target_mem, bytes));
    stage = "peer_copy_integrity";
    for (unsigned i = 0; i < elements; ++i) {
        if (host[i] != (pattern(i, 0x9e3779b9U ^ 0x13579bdfU) ^ 0xffffffffU)) { error = 1; goto done; }
    }
    error = 0; stage = "complete";
done:
#define CLEANUP(call, label) do { \
    int cleanup_error = (call); \
    if (cleanup_error != 0 && error == 0) { error = cleanup_error; stage = "cleanup_" label; } \
} while (0)
    if (target_held) {
        int current = cuCtxSetCurrent(target_ctx);
        CLEANUP(current, "cuCtxSetCurrent");
        if (current == 0) {
            if (module) CLEANUP(cuModuleUnload(module), "cuModuleUnload");
            if (target_mem) CLEANUP(cuMemFree(target_mem), "cuMemFree");
            if (enabled) CLEANUP(cuCtxDisablePeerAccess(source_ctx), "cuCtxDisablePeerAccess");
        }
    }
    if (source_held) {
        int current = cuCtxSetCurrent(source_ctx);
        CLEANUP(current, "cuCtxSetCurrent");
        if (current == 0 && source_mem) CLEANUP(cuMemFree(source_mem), "cuMemFree");
    }
    if (target_held || source_held) CLEANUP(cuCtxSetCurrent(NULL), "cuCtxSetCurrent");
    if (target_held) CLEANUP(cuDevicePrimaryCtxRelease(target), "cuDevicePrimaryCtxRelease");
    if (source_held) CLEANUP(cuDevicePrimaryCtxRelease(source), "cuDevicePrimaryCtxRelease");
    free(host);
    if (library) dlclose(library);
    printf("{\"protocol\":2,\"passed\":%s,\"stage\":\"%s\",\"cuda_error\":%d,\"bytes\":%zu,\"copy_gbps\":%.3f,"
           "\"sm_reads_verified\":%s,\"sm_writes_verified\":%s}\n",
           error == 0 ? "true" : "false", stage, error, bytes,
           error == 0 && elapsed > 0 ? (bytes * 8.0 / elapsed / 1e9) : 0.0,
           error == 0 ? "true" : "false", error == 0 ? "true" : "false");
    return error == 0 ? 0 : 1;
}
