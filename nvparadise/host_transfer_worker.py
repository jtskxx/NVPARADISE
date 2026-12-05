"""Measure synchronous CUDA copies in an isolated process using pinned memory."""

from __future__ import annotations

import ctypes as C
import json
import random
import sys
import time
import uuid
from contextlib import ExitStack

BYTES_PER_COPY = 16 * 1024**2
REPEATS = 5


class CUDA:
    def __init__(self):
        self.library = C.CDLL("libcuda.so.1")
        ptr = C.c_void_p
        device_ptr = C.c_uint64
        signatures = {
            "cuInit": [C.c_uint],
            "cuDeviceGetByPCIBusId": [C.POINTER(C.c_int), C.c_char_p],
            "cuDeviceGetPCIBusId": [C.c_char_p, C.c_int, C.c_int],
            "cuDeviceGetUuid": [ptr, C.c_int],
            "cuCtxCreate_v2": [C.POINTER(ptr), C.c_uint, C.c_int],
            "cuCtxDestroy_v2": [ptr],
            "cuCtxSynchronize": [],
            "cuMemAlloc_v2": [C.POINTER(device_ptr), C.c_size_t],
            "cuMemFree_v2": [device_ptr],
            "cuMemHostAlloc": [C.POINTER(ptr), C.c_size_t, C.c_uint],
            "cuMemFreeHost": [ptr],
            "cuMemcpyHtoD_v2": [device_ptr, ptr, C.c_size_t],
            "cuMemcpyDtoH_v2": [ptr, device_ptr, C.c_size_t],
        }
        for name, arguments in signatures.items():
            function = getattr(self.library, name)
            function.argtypes = arguments
            function.restype = C.c_int

    def call(self, name, *arguments):
        code = getattr(self.library, name)(*arguments)
        if code:
            raise RuntimeError(f"{name} returned CUDA error {code}")


def transfer(cuda, pci):
    device = C.c_int()
    cuda.call("cuInit", 0)
    cuda.call("cuDeviceGetByPCIBusId", C.byref(device), pci.encode("ascii"))
    address = C.create_string_buffer(32)
    cuda.call("cuDeviceGetPCIBusId", address, len(address), device)
    domain, slot = address.value.decode("ascii").lower().split(":", 1)
    if f"{int(domain, 16):04x}:{slot}" != pci:
        raise RuntimeError("CUDA returned a different PCI device")
    device_uuid = C.create_string_buffer(16)
    cuda.call("cuDeviceGetUuid", device_uuid, device)

    context = C.c_void_p()
    host = C.c_void_p()
    gpu = C.c_uint64()
    size = BYTES_PER_COPY
    h2d_ns = d2h_ns = 0
    sequence = random.Random(0)
    with ExitStack() as cleanup:
        cuda.call("cuCtxCreate_v2", C.byref(context), 0, device)
        cleanup.callback(cuda.call, "cuCtxDestroy_v2", context)
        cuda.call("cuMemAlloc_v2", C.byref(gpu), size)
        cleanup.callback(cuda.call, "cuMemFree_v2", gpu)
        cuda.call("cuMemHostAlloc", C.byref(host), size, 0)
        cleanup.callback(cuda.call, "cuMemFreeHost", host)
        for sample in range(REPEATS + 1):
            # Change every sample to catch a stale buffer, even after warm-up.
            expected = sequence.randbytes(size)
            C.memmove(host, expected, size)
            begin = time.perf_counter_ns()
            cuda.call("cuMemcpyHtoD_v2", gpu, host, size)
            cuda.call("cuCtxSynchronize")
            h2d_elapsed = time.perf_counter_ns() - begin

            C.memset(host, 0, size)
            begin = time.perf_counter_ns()
            cuda.call("cuMemcpyDtoH_v2", host, gpu, size)
            cuda.call("cuCtxSynchronize")
            d2h_elapsed = time.perf_counter_ns() - begin
            if C.string_at(host, size) != expected:
                raise RuntimeError("CUDA round-trip data mismatch")
            if sample:
                if min(h2d_elapsed, d2h_elapsed) <= 0:
                    raise RuntimeError("Invalid host-transfer timing")
                h2d_ns += h2d_elapsed
                d2h_ns += d2h_elapsed

    # bytes per nanosecond are decimal GB/s.
    return {
        "pci": pci,
        "gpu_uuid": "GPU-" + str(uuid.UUID(bytes=device_uuid.raw)),
        "integrity_verified": True,
        "bytes_per_copy": size,
        "repeats": REPEATS,
        "host_to_device_gbps": size * REPEATS / h2d_ns,
        "device_to_host_gbps": size * REPEATS / d2h_ns,
    }


if __name__ == "__main__":
    try:
        print(json.dumps(transfer(CUDA(), sys.argv[1])))
    except (OSError, AttributeError, RuntimeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
