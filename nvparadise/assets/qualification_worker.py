#!/usr/bin/env python3
"""Explicit, bounded primary-context GA100 checks; no configuration changes."""
from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import uuid

from nvparadise_memory_mix import CUDA

SCHEMA = "nvparadise.qualification-worker.v1"
MIB = 1024**2
MASK = 2**64 - 1
SALT = 0xA5A5A5A5A5A5A5A5
PTX = br"""
.version 7.0
.target sm_80
.address_size 64
.visible .entry address_pattern(
    .param .u64 buffer, .param .u64 words, .param .u64 offset,
    .param .u64 salt, .param .u32 verify, .param .u64 errors
) {
    .reg .pred p<3>;
    .reg .u32 r<7>;
    .reg .u64 d<13>;
    ld.param.u64 d0, [buffer];
    ld.param.u64 d1, [words];
    ld.param.u64 d2, [offset];
    ld.param.u64 d3, [salt];
    ld.param.u32 r0, [verify];
    ld.param.u64 d4, [errors];
    mov.u32 r1, %ctaid.x;
    mov.u32 r2, %ntid.x;
    mov.u32 r3, %tid.x;
    mad.lo.u32 r4, r1, r2, r3;
    mov.u32 r5, %nctaid.x;
    mul.lo.u32 r6, r5, r2;
    cvt.u64.u32 d5, r4;
    cvt.u64.u32 d6, r6;
loop:
    setp.ge.u64 p0, d5, d1;
    @p0 bra done;
    add.u64 d7, d2, d5;
    xor.b64 d7, d7, d3;
    shl.b64 d8, d5, 3;
    add.u64 d8, d0, d8;
    setp.ne.u32 p1, r0, 0;
    @p1 bra check;
    st.global.wb.u64 [d8], d7;
    bra next;
check:
    ld.global.cg.u64 d9, [d8];
    setp.eq.u64 p2, d9, d7;
    @p2 bra next;
    atom.global.add.u64 d10, [d4], 1;
next:
    add.u64 d5, d5, d6;
    bra loop;
done:
    ret;
}
"""


def normalize_pci(value: str) -> str:
    match = re.fullmatch(r"(?:([0-9a-fA-F]{4,8}):)?([0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7])", value)
    if not match or int(match[1] or "0", 16) > 65535:
        raise ValueError("invalid PCI address")
    return f"{int(match[1] or '0', 16):04x}:{match[2].lower()}"


def pattern_word(index: int, salt: int) -> int:
    return (index ^ salt) & MASK


def coverage(allocated: int, target: int, free: int, total: int, reserve: int) -> dict:
    return {
        "allocated_bytes": allocated, "target_bytes": target,
        "free_before_bytes": free, "cuda_total_bytes": total,
        "reserve_bytes": reserve, "unallocated_target_bytes": target - allocated,
        "percent_cuda_total": allocated * 100 / total if total else 0,
        "percent_target": allocated * 100 / target if target else 0,
        "sufficient": (target > 0 and allocated >= 1024 * MIB
                       and 0 <= target - allocated < 2 * MIB
                       and allocated >= total * 0.90),
        "scope": "All words of simultaneously allocated regions; excludes reserve, driver-reserved and unavailable memory. Not proof of every physical byte.",
    }


class PrimaryCUDA(CUDA):
    def __init__(self) -> None:
        super().__init__()
        signatures = {
            "cuDeviceGetByPCIBusId": [C.POINTER(C.c_int), C.c_char_p],
            "cuDevicePrimaryCtxRetain": [C.POINTER(C.c_void_p), C.c_int],
            "cuDevicePrimaryCtxRelease_v2": [C.c_int],
            "cuCtxSetCurrent": [C.c_void_p],
            "cuCtxGetCurrent": [C.POINTER(C.c_void_p)],
            "cuMemcpyHtoD_v2": [C.c_uint64, C.c_void_p, C.c_size_t],
        }
        self.uuid_function = "cuDeviceGetUuid_v2" if hasattr(self.lib, "cuDeviceGetUuid_v2") else "cuDeviceGetUuid"
        signatures[self.uuid_function] = [C.c_void_p, C.c_int]
        for name, args in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes, function.restype = args, C.c_int

    def identity(self, pci: str) -> tuple[C.c_int, dict]:
        self.call("cuInit", 0)
        device = C.c_int()
        self.call("cuDeviceGetByPCIBusId", C.byref(device), pci.encode())
        # CUdevice handles are CUDA ordinals. Reuse the established GA100 bounds.
        _, info = self.device_info(device.value)
        if normalize_pci(info["pci_bus_id"]) != pci:
            raise RuntimeError("CUDA PCI identity does not match requested device")
        raw_uuid = (C.c_ubyte * 16)()
        self.call(self.uuid_function, C.byref(raw_uuid), device)
        total = C.c_size_t()
        self.call("cuDeviceTotalMem_v2", C.byref(total), device)
        return device, {**info, "pci": pci, "uuid": "GPU-" + str(uuid.UUID(bytes=bytes(raw_uuid))),
                        "advertised_bytes": total.value, "context": "primary"}


def memory_check(cuda: PrimaryCUDA, device: C.c_int, info: dict, repeats: int) -> dict:
    context, module, function = C.c_void_p(), C.c_void_p(), C.c_void_p()
    allocations: list[tuple[C.c_uint64, int, int]] = []
    errors = C.c_uint64()
    result = {"status": "failed", "passed": False, "device": info,
              "ptx_sha256": hashlib.sha256(PTX).hexdigest(), "passes": []}
    retained = False
    try:
        cuda.call("cuDevicePrimaryCtxRetain", C.byref(context), device)
        retained = True
        cuda.call("cuCtxSetCurrent", context)
        cuda.call("cuModuleLoadData", C.byref(module), C.cast(C.c_char_p(PTX), C.c_void_p))
        cuda.call("cuModuleGetFunction", C.byref(function), module, b"address_pattern")
        cuda.call("cuMemAlloc_v2", C.byref(errors), 8)
        free, total = C.c_size_t(), C.c_size_t()
        cuda.call("cuMemGetInfo_v2", C.byref(free), C.byref(total))
        reserve = max(256 * MIB, total.value // 20)
        target = max(0, (free.value - reserve) // (2 * MIB) * (2 * MIB))
        allocated, chunk = 0, 1024 * MIB
        while allocated < target:
            size = min(chunk, target - allocated)
            pointer = C.c_uint64()
            code = cuda.lib.cuMemAlloc_v2(C.byref(pointer), size)
            if code == 2:  # Only CUDA_ERROR_OUT_OF_MEMORY permits a smaller attempt.
                chunk = size // (4 * MIB) * (2 * MIB)
                if chunk < 2 * MIB:
                    break
                continue
            if code:
                raise RuntimeError(f"cuMemAlloc_v2: {cuda.error_name(code)} ({code})")
            allocations.append((pointer, size, allocated // 8))
            allocated += size
        result["coverage"] = coverage(allocated, target, free.value, total.value, reserve)
        result["allocation_count"] = len(allocations)
        if not result["coverage"]["sufficient"]:
            result.update(status="incomplete", reason="Insufficient near-full VRAM coverage; free other GPU allocations and repeat.")
            return result

        def launch(pointer: C.c_uint64, size: int, offset: int, salt: int, verify: bool) -> None:
            values = [pointer, C.c_uint64(size // 8), C.c_uint64(offset), C.c_uint64(salt), C.c_uint(int(verify)), errors]
            arguments = (C.c_void_p * len(values))(*(C.cast(C.byref(v), C.c_void_p) for v in values))
            cuda.call("cuLaunchKernel", function, info["reported_sms"] * 8, 1, 1,
                      256, 1, 1, 0, None, arguments, None)

        # Verify that the GPU mismatch counter actually detects an injected error.
        pointer, _, offset = allocations[0]
        launch(pointer, 8, offset, SALT, False)
        bad = C.c_uint64(pattern_word(offset, SALT) ^ 1)
        cuda.call("cuMemcpyHtoD_v2", pointer, C.byref(bad), 8)
        cuda.call("cuMemsetD8_v2", errors, 0, 8)
        launch(pointer, 8, offset, SALT, True)
        cuda.call("cuCtxSynchronize")
        counter = C.c_uint64()
        cuda.call("cuMemcpyDtoH_v2", C.byref(counter), errors, 8)
        if counter.value != 1:
            raise RuntimeError("Verifier self-test failed to detect exactly one corrupted word")
        result["verifier_self_test"] = True
        for repeat in range(repeats):
            salt = SALT if repeat % 2 == 0 else SALT ^ MASK
            # Keep every region allocated, fill every region, then verify every region.
            for pointer, size, offset in allocations:
                launch(pointer, size, offset, salt, False)
            cuda.call("cuCtxSynchronize")
            cuda.call("cuMemsetD8_v2", errors, 0, 8)
            for pointer, size, offset in allocations:
                launch(pointer, size, offset, salt, True)
            cuda.call("cuCtxSynchronize")
            cuda.call("cuMemcpyDtoH_v2", C.byref(counter), errors, 8)
            host_errors = 0
            for pointer, size, offset in allocations:
                for index in (0, size // 8 - 1):
                    sample = C.c_uint64()
                    cuda.call("cuMemcpyDtoH_v2", C.byref(sample), pointer.value + index * 8, 8)
                    host_errors += sample.value != pattern_word(offset + index, salt)
            result["passes"].append({"salt": f"{salt:016x}", "verified_bytes": allocated,
                                     "mismatched_words": counter.value, "host_sample_errors": host_errors})
            if counter.value or host_errors:
                result["reason"] = "Address pattern corruption or aliasing detected"
                return result
        result.update(status="passed", passed=True)
    except Exception as error:
        result.update(reason=f"{type(error).__name__}: {error}")
    finally:
        cleanup = []
        calls = [("cuMemFree_v2", pointer) for pointer, _, _ in reversed(allocations)]
        if errors.value:
            calls.append(("cuMemFree_v2", errors))
        if module.value:
            calls.append(("cuModuleUnload", module))
        if retained:
            calls.extend([("cuCtxSetCurrent", None), ("cuDevicePrimaryCtxRelease_v2", device)])
        for name, value in calls:
            try:
                cuda.call(name, value)
            except Exception as error:
                cleanup.append(str(error))
        if cleanup:
            result.update(status="failed", passed=False, cleanup_errors=cleanup)
    return result


def torch_check(cuda: PrimaryCUDA, device: C.c_int, info: dict, repeats: int) -> dict:
    result = {"status": "failed", "passed": False, "device": info, "checks": []}
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name == "torch":
            return {**result, "status": "not_tested", "reason": "PyTorch is not installed in the selected interpreter"}
        raise
    result.update(torch_version=torch.__version__, torch_cuda_version=torch.version.cuda,
                  python_executable=sys.executable, python_version=sys.version)
    context = C.c_void_p()
    retained = False
    try:
        if os.environ.get("CUDA_VISIBLE_DEVICES", "").lower() != info["uuid"].lower():
            raise RuntimeError("PyTorch requires exact GPU UUID visibility selection")
        cuda.call("cuDevicePrimaryCtxRetain", C.byref(context), device)
        retained = True
        cuda.call("cuCtxSetCurrent", context)
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("PyTorch cannot initialize the selected CUDA GPU")
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        generator = torch.Generator(device="cpu").manual_seed(170)
        for dtype_name in ("float32", "float16", "bfloat16"):
            dtype = getattr(torch, dtype_name)
            for repeat in range(repeats):
                # Small integers give exact independent CPU FP32 reference sums.
                left = torch.randint(-2, 3, (256, 256), generator=generator, dtype=torch.int32).float()
                right = torch.randint(-2, 3, (256, 256), generator=generator, dtype=torch.int32).float()
                expected = (left @ right).to(dtype).float()
                actual = (left.to(device="cuda", dtype=dtype) @ right.to(device="cuda", dtype=dtype)).float().cpu()
                torch.cuda.synchronize()
                correct = bool(torch.equal(actual, expected))
                result["checks"].append({"dtype": dtype_name, "repeat": repeat,
                                          "elements": 256 * 256, "passed": correct})
                if not correct:
                    raise RuntimeError(f"PyTorch {dtype_name} matrix result differs from CPU reference")
        current = C.c_void_p()
        cuda.call("cuCtxGetCurrent", C.byref(current))
        if current.value != context.value:
            raise RuntimeError("PyTorch did not retain the selected CUDA primary context")
        result.update(status="passed", passed=True, primary_context_confirmed=True)
    except Exception as error:
        result["reason"] = f"{type(error).__name__}: {error}"
    finally:
        if retained:
            try:
                cuda.call("cuCtxSetCurrent", None)
                cuda.call("cuDevicePrimaryCtxRelease_v2", device)
            except Exception as error:
                result.update(status="failed", passed=False, cleanup_errors=[str(error)])
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--pci", required=True)
    parser.add_argument("--check", choices=("memory", "torch"), required=True)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if not args.execute or not 2 <= args.repeats <= 16:
        parser.error("--execute and repeats in 2..16 are required")
    result = {"status": "failed", "passed": False}
    try:
        pci = normalize_pci(args.pci)
        cuda = PrimaryCUDA()
        device, info = cuda.identity(pci)
        result = (memory_check if args.check == "memory" else torch_check)(cuda, device, info, args.repeats)
    except Exception as error:
        result["reason"] = f"{type(error).__name__}: {error}"
    result.update(schema=SCHEMA, check=args.check,
                  worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  python_executable=sys.executable, python_version=sys.version)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
