#!/usr/bin/env python3
"""Bounded offline CUDA integer and random global-memory reliability workload."""

from __future__ import annotations

import argparse
import ctypes as C
import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import sys


THREADS = 128
BLOCKS_PER_SM = 8
RECORD = struct.Struct("<IIII")
INPUT_BYTE = 0xA5
INPUT_WORD = 0xA5A5A5A5
MAX_ITERATIONS = 65_536
MAX_REPEATS = 64
MIN_WORKING_SET_MIB = 16
MAX_WORKING_SET_MIB = 512
MAX_TOTAL_READ_BYTES = 128 * 1024**3
MAX_VALIDATED_THREADS = 512
U32_MASK = 0xFFFFFFFF
GIB = 1024**3
VRAM_CHUNK_BYTES = GIB
VRAM_MIN_CHUNK_BYTES = 64 * 1024**2


PTX = br"""
.version 7.0
.target sm_80
.address_size 64

.visible .entry memory_hash_mix(
    .param .u64 input,
    .param .u64 output,
    .param .u32 word_mask,
    .param .u32 iterations
)
{
    .reg .pred p;
    .reg .u32 r<16>;
    .reg .u64 d<5>;

    ld.param.u64 d0, [input];
    ld.param.u64 d1, [output];
    ld.param.u32 r11, [word_mask];
    ld.param.u32 r12, [iterations];

    mov.u32 r0, %ctaid.x;
    mov.u32 r1, %ntid.x;
    mov.u32 r2, %tid.x;
    mad.lo.u32 r3, r0, r1, r2;
    xor.b32 r4, r3, 2654435769;
    or.b32 r4, r4, 1;
    mov.u32 r5, %smid;
    mov.u32 r6, 0;

loop:
    shl.b32 r7, r4, 13;
    xor.b32 r4, r4, r7;
    shr.u32 r7, r4, 17;
    xor.b32 r4, r4, r7;
    shl.b32 r7, r4, 5;
    xor.b32 r4, r4, r7;
    and.b32 r8, r4, r11;
    mul.wide.u32 d2, r8, 4;
    add.u64 d3, d0, d2;
    ld.global.cg.u32 r9, [d3];
    xor.b32 r4, r4, r9;
    mad.lo.u32 r4, r4, 1664525, 1013904223;
    add.u32 r6, r6, 1;
    setp.lt.u32 p, r6, r12;
    @p bra loop;

    mov.u32 r10, %smid;
    mul.wide.u32 d2, r3, 16;
    add.u64 d4, d1, d2;
    st.global.v4.u32 [d4], {r4, r5, r10, r3};
    ret;
}
"""

VRAM_VERIFY_PTX = br"""
.version 7.0
.target sm_80
.address_size 64

.visible .entry verify_word_pattern(
    .param .u64 input,
    .param .u64 word_count,
    .param .u32 pattern,
    .param .u64 errors
)
{
    .reg .pred p<3>;
    .reg .u32 r<8>;
    .reg .u64 d<10>;

    ld.param.u64 d0, [input];
    ld.param.u64 d1, [word_count];
    ld.param.u32 r0, [pattern];
    ld.param.u64 d2, [errors];

    mov.u32 r1, %ctaid.x;
    mov.u32 r2, %ntid.x;
    mov.u32 r3, %tid.x;
    mad.lo.u32 r4, r1, r2, r3;
    mov.u32 r5, %nctaid.x;
    mul.lo.u32 r6, r5, r2;
    cvt.u64.u32 d3, r4;
    cvt.u64.u32 d4, r6;

verify_loop:
    setp.ge.u64 p0, d3, d1;
    @p0 bra verify_done;
    mul.lo.u64 d5, d3, 4;
    add.u64 d6, d0, d5;
    ld.global.cg.u32 r7, [d6];
    setp.ne.u32 p1, r7, r0;
    @p1 atom.global.add.u64 d7, [d2], 1;
    add.u64 d3, d3, d4;
    bra verify_loop;

verify_done:
    ret;
}
"""


def validate_options(device: int, iterations: int, repeats: int, working_set_mib: int) -> None:
    if not 0 <= device < 1 << 31:
        raise ValueError("device must be a nonnegative signed-32-bit CUDA ordinal")
    if not 1 <= iterations <= MAX_ITERATIONS:
        raise ValueError(f"iterations must be in 1..{MAX_ITERATIONS}")
    if not 1 <= repeats <= MAX_REPEATS:
        raise ValueError(f"repeats must be in 1..{MAX_REPEATS}")
    if not MIN_WORKING_SET_MIB <= working_set_mib <= MAX_WORKING_SET_MIB:
        raise ValueError(
            f"working-set-mib must be in {MIN_WORKING_SET_MIB}..{MAX_WORKING_SET_MIB}"
        )
    if working_set_mib & (working_set_mib - 1):
        raise ValueError("working-set-mib must be a power of two")


def work_plan(sms: int, iterations: int, repeats: int, working_set_mib: int) -> dict:
    validate_options(0, iterations, repeats, working_set_mib)
    if not 1 <= sms <= 128:
        raise ValueError("reported SM count must be in 1..128")
    blocks = sms * BLOCKS_PER_SM
    total_threads = blocks * THREADS
    working_set_bytes = working_set_mib * 1024**2
    bytes_read_per_launch = total_threads * iterations * 4
    if bytes_read_per_launch * (repeats + 1) > MAX_TOTAL_READ_BYTES:
        raise ValueError("requested work exceeds the total memory-read bound")
    return {
        "blocks": blocks,
        "threads_per_block": THREADS,
        "total_threads": total_threads,
        "iterations": iterations,
        "working_set_bytes": working_set_bytes,
        "word_mask": working_set_bytes // 4 - 1,
        "output_bytes": total_threads * RECORD.size,
        "bytes_read_per_launch": bytes_read_per_launch,
        "warmup_launches": 1,
        "measured_launches": repeats,
    }


def expected_state(thread_id: int, iterations: int) -> int:
    state = ((thread_id ^ 0x9E3779B9) | 1) & U32_MASK
    for _ in range(iterations):
        state ^= state << 13 & U32_MASK
        state ^= state >> 17
        state ^= state << 5 & U32_MASK
        state ^= INPUT_WORD
        state = (state * 1_664_525 + 1_013_904_223) & U32_MASK
    return state


def validation_indices(total_threads: int) -> set[int]:
    count = min(total_threads, MAX_VALIDATED_THREADS)
    if count == total_threads:
        return set(range(total_threads))
    return {
        min(total_threads - 1, index * total_threads // count)
        for index in range(count)
    } | {total_threads - 1}


def validate_output(raw: bytes, total_threads: int, iterations: int) -> dict:
    if len(raw) != total_threads * RECORD.size:
        raise ValueError("output length does not match the launch")
    samples = validation_indices(total_threads)
    seen: set[int] = set()
    arithmetic_errors = 0
    identity_errors = 0
    migrations = 0
    invalid_ids = 0
    for index, (state, start, end, identity) in enumerate(RECORD.iter_unpack(raw)):
        if start == U32_MASK or end == U32_MASK:
            invalid_ids += 1
        else:
            seen.update((start, end))
            migrations += start != end
        identity_errors += identity != index
        if index in samples and state != expected_state(index, iterations):
            arithmetic_errors += 1
    return {
        "observed_sm_ids": sorted(seen),
        "observed_sms": len(seen),
        "arithmetic_errors": arithmetic_errors,
        "identity_errors": identity_errors,
        "migrated_threads": migrations,
        "invalid_sm_id_threads": invalid_ids,
        "checked_threads": total_threads,
        "validated_thread_states": len(samples),
    }


def assess_launch(validation: dict, reported_sms: int, elapsed_ms: float, bytes_read: int) -> dict:
    valid_time = math.isfinite(elapsed_ms) and elapsed_ms > 0
    return {
        **validation,
        "elapsed_ms": elapsed_ms,
        "bytes_read": bytes_read,
        "effective_gib_per_second": (
            bytes_read / (elapsed_ms / 1000) / 1024**3 if valid_time else None
        ),
        "passed": (
            valid_time
            and validation["arithmetic_errors"] == 0
            and validation["identity_errors"] == 0
            and validation["invalid_sm_id_threads"] == 0
            and validation["migrated_threads"] == 0
            and validation["observed_sms"] == reported_sms
        ),
    }


class CUDA:
    def __init__(self) -> None:
        self.lib = C.CDLL("libcuda.so.1")
        ptr, u32, u64 = C.c_void_p, C.c_uint, C.c_uint64
        signatures = {
            "cuInit": [u32],
            "cuDeviceGet": [C.POINTER(C.c_int), C.c_int],
            "cuDeviceGetAttribute": [C.POINTER(C.c_int), C.c_int, C.c_int],
            "cuDeviceGetName": [C.c_char_p, C.c_int, C.c_int],
            "cuDeviceGetPCIBusId": [C.c_char_p, C.c_int, C.c_int],
            "cuDriverGetVersion": [C.POINTER(C.c_int)],
            "cuDeviceTotalMem_v2": [C.POINTER(C.c_size_t), C.c_int],
            "cuCtxCreate_v2": [C.POINTER(ptr), u32, C.c_int],
            "cuCtxDestroy_v2": [ptr],
            "cuCtxSynchronize": [],
            "cuModuleLoadData": [C.POINTER(ptr), ptr],
            "cuModuleGetFunction": [C.POINTER(ptr), ptr, C.c_char_p],
            "cuModuleUnload": [ptr],
            "cuMemAlloc_v2": [C.POINTER(u64), C.c_size_t],
            "cuMemFree_v2": [u64],
            "cuMemGetInfo_v2": [C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)],
            "cuMemsetD8_v2": [u64, C.c_ubyte, C.c_size_t],
            "cuMemcpyDtoH_v2": [ptr, u64, C.c_size_t],
            "cuLaunchKernel": [
                ptr, u32, u32, u32, u32, u32, u32, u32, ptr,
                C.POINTER(ptr), C.POINTER(ptr),
            ],
            "cuEventCreate": [C.POINTER(ptr), u32],
            "cuEventDestroy_v2": [ptr],
            "cuEventRecord": [ptr, ptr],
            "cuEventSynchronize": [ptr],
            "cuEventElapsedTime": [C.POINTER(C.c_float), ptr, ptr],
            "cuGetErrorName": [C.c_int, C.POINTER(C.c_char_p)],
        }
        for name, arguments in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes = arguments
            function.restype = C.c_int

    def call(self, name: str, *args: object) -> None:
        code = getattr(self.lib, name)(*args)
        if code:
            error = C.c_char_p()
            self.lib.cuGetErrorName(code, C.byref(error))
            raise RuntimeError(f"{name}: {error.value!r} ({code})")

    def error_name(self, code: int) -> str:
        error = C.c_char_p()
        self.lib.cuGetErrorName(code, C.byref(error))
        return (error.value or b"CUDA_ERROR_UNKNOWN").decode(errors="replace")

    def device_info(self, ordinal: int) -> tuple[C.c_int, dict]:
        self.call("cuInit", 0)
        device = C.c_int()
        self.call("cuDeviceGet", C.byref(device), ordinal)
        values = []
        for attribute in (16, 75, 76):
            value = C.c_int()
            self.call("cuDeviceGetAttribute", C.byref(value), attribute, device)
            values.append(value.value)
        count, major, minor = values
        if (major, minor) != (8, 0) or not 1 <= count <= 128:
            raise ValueError("workload requires compute capability 8.0 and 1..128 reported SMs")
        name = C.create_string_buffer(256)
        pci = C.create_string_buffer(32)
        version = C.c_int()
        self.call("cuDeviceGetName", name, len(name), device)
        self.call("cuDeviceGetPCIBusId", pci, len(pci), device)
        self.call("cuDriverGetVersion", C.byref(version))
        return device, {
            "cuda_ordinal": ordinal,
            "reported_sms": count,
            "compute_capability": [major, minor],
            "device_name": name.value.decode(errors="replace"),
            "pci_bus_id": pci.value.decode(),
            "driver_api_version": version.value,
        }

    def benchmark(
        self, ordinal: int, iterations: int, repeats: int, working_set_mib: int
    ) -> dict:
        validate_options(ordinal, iterations, repeats, working_set_mib)
        device, metadata = self.device_info(ordinal)
        plan = work_plan(metadata["reported_sms"], iterations, repeats, working_set_mib)
        context, module, function, begin, end = (C.c_void_p() for _ in range(5))
        input_memory, output_memory = C.c_uint64(), C.c_uint64()
        mask_arg = C.c_uint(plan["word_mask"])
        iterations_arg = C.c_uint(iterations)
        output = C.create_string_buffer(plan["output_bytes"])
        ptx = C.create_string_buffer(PTX)
        arguments = (C.c_void_p * 4)(
            *[
                C.cast(C.byref(value), C.c_void_p)
                for value in (input_memory, output_memory, mask_arg, iterations_arg)
            ]
        )
        samples: list[dict] = []
        cleanup_errors: list[str] = []
        warmup = None
        try:
            self.call("cuCtxCreate_v2", C.byref(context), 0, device)
            self.call("cuModuleLoadData", C.byref(module), ptx)
            self.call("cuModuleGetFunction", C.byref(function), module, b"memory_hash_mix")
            self.call("cuMemAlloc_v2", C.byref(input_memory), plan["working_set_bytes"])
            self.call("cuMemAlloc_v2", C.byref(output_memory), plan["output_bytes"])
            self.call("cuMemsetD8_v2", input_memory, INPUT_BYTE, plan["working_set_bytes"])
            self.call("cuEventCreate", C.byref(begin), 0)
            self.call("cuEventCreate", C.byref(end), 0)
            for index in range(repeats + 1):
                self.call("cuMemsetD8_v2", output_memory, 0xFF, plan["output_bytes"])
                self.call("cuEventRecord", begin, None)
                self.call(
                    "cuLaunchKernel", function, plan["blocks"], 1, 1,
                    THREADS, 1, 1, 0, None, arguments, None,
                )
                self.call("cuEventRecord", end, None)
                self.call("cuEventSynchronize", end)
                elapsed = C.c_float()
                self.call("cuEventElapsedTime", C.byref(elapsed), begin, end)
                self.call("cuMemcpyDtoH_v2", output, output_memory, plan["output_bytes"])
                validation = validate_output(output.raw, plan["total_threads"], iterations)
                sample = assess_launch(
                    validation,
                    metadata["reported_sms"],
                    elapsed.value,
                    plan["bytes_read_per_launch"],
                )
                sample["launch"] = index
                if index == 0:
                    warmup = sample
                else:
                    samples.append(sample)
                if not sample["passed"]:
                    break
        finally:
            for name, handle in (
                ("cuEventDestroy_v2", end),
                ("cuEventDestroy_v2", begin),
                ("cuMemFree_v2", output_memory),
                ("cuMemFree_v2", input_memory),
                ("cuModuleUnload", module),
                ("cuCtxDestroy_v2", context),
            ):
                if handle.value:
                    try:
                        self.call(name, handle)
                    except RuntimeError as error:
                        cleanup_errors.append(str(error))
        passed = (
            warmup is not None
            and warmup["passed"]
            and len(samples) == repeats
            and all(sample["passed"] for sample in samples)
            and not cleanup_errors
        )
        rates = [sample["effective_gib_per_second"] for sample in samples if sample["passed"]]
        return {
            "cuda": metadata,
            "work": plan,
            "warmup": warmup,
            "samples": samples,
            "median_effective_gib_per_second": statistics.median(rates) if passed else None,
            "passed": passed,
            "cleanup_errors": cleanup_errors,
        }

    def vram_sweep(self, ordinal: int) -> dict:
        """Write and verify two patterns over nearly all allocatable VRAM."""
        device, metadata = self.device_info(ordinal)
        context, module, function = (C.c_void_p() for _ in range(3))
        counter = C.c_uint64()
        allocations: list[tuple[C.c_uint64, int]] = []
        cleanup_errors: list[str] = []
        patterns = (0xA5, 0x5A)
        pattern_results: list[dict] = []
        total = C.c_size_t()
        free = C.c_size_t()
        context_total = C.c_size_t()
        desired_bytes = 0
        allocated_bytes = 0
        allocation_error: str | None = None
        try:
            self.call("cuCtxCreate_v2", C.byref(context), 0, device)
            self.call("cuDeviceTotalMem_v2", C.byref(total), device)
            self.call("cuMemGetInfo_v2", C.byref(free), C.byref(context_total))
            reserve = max(GIB, total.value // 20)
            desired_bytes = max(0, free.value - reserve)
            if desired_bytes < GIB:
                raise RuntimeError(
                    "less than 1 GiB is available for the unlocked-VRAM sweep"
                )

            remaining = desired_bytes
            next_size = min(VRAM_CHUNK_BYTES, remaining)
            while remaining >= VRAM_MIN_CHUNK_BYTES:
                size = min(next_size, remaining)
                allocation = C.c_uint64()
                code = self.lib.cuMemAlloc_v2(C.byref(allocation), size)
                if code:
                    if code != 2:  # Only CUDA_ERROR_OUT_OF_MEMORY permits a smaller attempt.
                        raise RuntimeError(f"cuMemAlloc_v2: {self.error_name(code)} ({code})")
                    if size // 2 >= VRAM_MIN_CHUNK_BYTES:
                        next_size = size // 2
                        continue
                    allocation_error = f"{self.error_name(code)} ({code})"
                    break
                allocations.append((allocation, size))
                allocated_bytes += size
                remaining -= size
                next_size = min(VRAM_CHUNK_BYTES, remaining)

            self.call("cuMemAlloc_v2", C.byref(counter), 8)
            ptx = C.create_string_buffer(VRAM_VERIFY_PTX)
            self.call("cuModuleLoadData", C.byref(module), ptx)
            self.call(
                "cuModuleGetFunction", C.byref(function), module, b"verify_word_pattern"
            )
            blocks = metadata["reported_sms"] * BLOCKS_PER_SM
            threads = 256
            for byte_pattern in patterns:
                word_pattern = byte_pattern * 0x01010101
                for allocation, size in allocations:
                    self.call("cuMemsetD8_v2", allocation, byte_pattern, size)
                self.call("cuCtxSynchronize")
                self.call("cuMemsetD8_v2", counter, 0, 8)
                for allocation, size in allocations:
                    words = C.c_uint64(size // 4)
                    pattern = C.c_uint(word_pattern)
                    arguments = (C.c_void_p * 4)(
                        C.cast(C.byref(allocation), C.c_void_p),
                        C.cast(C.byref(words), C.c_void_p),
                        C.cast(C.byref(pattern), C.c_void_p),
                        C.cast(C.byref(counter), C.c_void_p),
                    )
                    self.call(
                        "cuLaunchKernel", function, blocks, 1, 1,
                        threads, 1, 1, 0, None, arguments, None,
                    )
                self.call("cuCtxSynchronize")
                errors = C.c_uint64()
                self.call("cuMemcpyDtoH_v2", C.byref(errors), counter, 8)
                pattern_results.append(
                    {
                        "byte_pattern": f"0x{byte_pattern:02x}",
                        "verified_bytes": allocated_bytes,
                        "mismatched_words": errors.value,
                        "passed": errors.value == 0,
                    }
                )
        finally:
            for allocation, _size in reversed(allocations):
                try:
                    self.call("cuMemFree_v2", allocation)
                except RuntimeError as error:
                    cleanup_errors.append(str(error))
            for name, handle in (
                ("cuMemFree_v2", counter),
                ("cuModuleUnload", module),
                ("cuCtxDestroy_v2", context),
            ):
                if handle.value:
                    try:
                        self.call(name, handle)
                    except RuntimeError as error:
                        cleanup_errors.append(str(error))

        allocation_complete = (
            0 <= desired_bytes - allocated_bytes < VRAM_MIN_CHUNK_BYTES
        )
        passed = (
            allocation_complete
            and allocation_error is None
            and bool(pattern_results)
            and all(result["passed"] for result in pattern_results)
            and not cleanup_errors
        )
        return {
            "cuda": metadata,
            "advertised_bytes": total.value,
            "free_bytes_before": free.value,
            "reserved_bytes": max(GIB, total.value // 20),
            "desired_test_bytes": desired_bytes,
            "tested_bytes": allocated_bytes,
            "advertised_coverage_percent": round(
                allocated_bytes * 100 / total.value, 3
            ) if total.value else 0.0,
            "allocation_complete": allocation_complete,
            "allocation_error": allocation_error,
            "patterns": pattern_results,
            "cleanup_errors": cleanup_errors,
            "passed": passed,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--iterations", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--working-set-mib", type=int, default=256)
    parser.add_argument("--vram-sweep", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if not args.execute:
        parser.error("--execute is required; this tool runs a bounded CUDA workload")
    try:
        if args.vram_sweep:
            report = CUDA().vram_sweep(args.device)
            evidence = "offline_full_allocatable_vram_two_pattern_sweep"
        else:
            validate_options(args.device, args.iterations, args.repeats, args.working_set_mib)
            report = CUDA().benchmark(
                args.device, args.iterations, args.repeats, args.working_set_mib
            )
            evidence = "offline_random_global_memory_and_integer_mix"
        report.update(
            utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            evidence=evidence,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            ptx_sha256=hashlib.sha256(
                VRAM_VERIFY_PTX if args.vram_sweep else PTX
            ).hexdigest(),
            limitations=[
                "This is an offline reliability workload, not a cryptocurrency miner",
                "Effective bandwidth counts requested loads and is not a calibrated HBM benchmark",
                "No fuse, topology, clock, network, pool, or wallet operation is performed",
            ],
        )
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(
                f"{report['cuda']['device_name']} ({report['cuda']['pci_bus_id']}): "
                f"{report['cuda']['reported_sms']} reported SMs"
            )
            print("PASS" if report["passed"] else "FAIL; use --json for details")
        return 0 if report["passed"] else 2
    except (OSError, ValueError, RuntimeError) as error:
        print(f"nvparadise_memory_mix: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
