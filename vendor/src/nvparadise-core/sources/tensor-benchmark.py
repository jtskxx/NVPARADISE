#!/usr/bin/env python3
"""Bounded, selected-device CUDA SM80 tensor-core execution and validation."""

import argparse
import ctypes as C
import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import subprocess
import sys


THREADS = 128
WARPS_PER_BLOCK = THREADS // 32
BLOCKS_PER_SM = 4
MATRIX_M = 16
MATRIX_N = 16
MATRIX_K = 16
INPUT_VALUES_PER_MATRIX = MATRIX_M * MATRIX_K
INPUT_BYTES_PER_MATRIX = INPUT_VALUES_PER_MATRIX * 2
MAX_ITERATIONS = 1024
MAX_REPEATS = 1024
MAX_TOTAL_FLOPS = 15_000_000_000_000
RECORD = struct.Struct("<256fII8x")


def matrix_inputs():
    a = [1 + ((row + 2 * column) % 15)
         for row in range(MATRIX_M) for column in range(MATRIX_K)]
    b = [1 + ((3 * row + column) % 7)
         for column in range(MATRIX_N) for row in range(MATRIX_K)]
    return a, b


A_VALUES, B_VALUES = matrix_inputs()


def input_bytes(values):
    return struct.pack("<256e", *(float(value) for value in values))


A_BYTES = input_bytes(A_VALUES)
B_BYTES = input_bytes(B_VALUES)


def expected_values(iterations):
    expected = []
    for row in range(MATRIX_M):
        for column in range(MATRIX_N):
            value = sum(A_VALUES[row * MATRIX_K + index] *
                        B_VALUES[column * MATRIX_K + index]
                        for index in range(MATRIX_K))
            expected.append(float(value * iterations))
    return expected


def make_ptx():
    a_registers = ", ".join(f"a{index}" for index in range(8))
    b_registers = ", ".join(f"b{index}" for index in range(8))
    c_registers = ", ".join(f"c{index}" for index in range(8))
    c_zeroes = "\n".join(f"    mov.f32 c{index}, 0f00000000;" for index in range(8))
    return f"""
.version 7.0
.target sm_80
.address_size 64
.visible .entry tensor_core(
    .param .u64 output, .param .u64 input_a,
    .param .u64 input_b, .param .u32 iterations
) {{
    .reg .u32 r<8>;
    .reg .u64 d<4>;
    .reg .b32 a0, a1, a2, a3, a4, a5, a6, a7;
    .reg .b32 b0, b1, b2, b3, b4, b5, b6, b7;
    .reg .f32 c0, c1, c2, c3, c4, c5, c6, c7;
    .reg .pred p;
    ld.param.u64 d0, [output];
    ld.param.u64 d1, [input_a];
    ld.param.u64 d2, [input_b];
    ld.param.u32 r0, [iterations];
    mov.u32 r1, %ctaid.x;
    mov.u32 r2, %ntid.x;
    mov.u32 r3, %tid.x;
    mad.lo.u32 r4, r1, r2, r3;
    shr.u32 r4, r4, 5;
    mov.u32 r5, %smid;
    wmma.load.a.sync.aligned.row.m16n16k16.f16 {{{a_registers}}}, [d1], 16;
    wmma.load.b.sync.aligned.col.m16n16k16.f16 {{{b_registers}}}, [d2], 16;
{c_zeroes}
    mov.u32 r6, 0;
loop:
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {{{c_registers}}}, {{{a_registers}}}, {{{b_registers}}}, {{{c_registers}}};
    add.u32 r6, r6, 1;
    setp.lt.u32 p, r6, r0;
    @p bra loop;
    mov.u32 r7, %smid;
    mul.wide.u32 d3, r4, {RECORD.size};
    add.u64 d0, d0, d3;
    st.global.v2.u32 [d0+1024], {{r5, r7}};
    wmma.store.d.sync.aligned.m16n16k16.row.f32 [d0], {{{c_registers}}}, 16;
    ret;
}}
""".encode()


PTX = make_ptx()


def validate_options(device, iterations, repeats):
    if not 0 <= device < 1 << 31:
        raise ValueError("device must be a nonnegative signed-32-bit CUDA ordinal")
    if not 1 <= iterations <= MAX_ITERATIONS:
        raise ValueError(f"iterations must be in 1..{MAX_ITERATIONS}")
    if not 1 <= repeats <= MAX_REPEATS:
        raise ValueError(f"repeats must be in 1..{MAX_REPEATS}")


def work_plan(sms, iterations, repeats):
    validate_options(0, iterations, repeats)
    if not 1 <= sms <= 128:
        raise ValueError("reported SM count must be in 1..128")
    blocks = sms * BLOCKS_PER_SM
    warps = blocks * WARPS_PER_BLOCK
    flops = warps * iterations * 2 * MATRIX_M * MATRIX_N * MATRIX_K
    if flops * (repeats + 1) > MAX_TOTAL_FLOPS:
        raise ValueError("requested work exceeds the total FLOP bound")
    return dict(blocks=blocks, threads_per_block=THREADS,
                warps_per_block=WARPS_PER_BLOCK, total_warps=warps,
                matrix_shape=[MATRIX_M, MATRIX_N, MATRIX_K],
                iterations=iterations, mmas_per_warp=iterations,
                useful_flops_per_launch=flops,
                output_bytes=warps * RECORD.size, warmup_launches=1,
                measured_launches=repeats)


def validate_output(raw, total_warps, iterations):
    if len(raw) != total_warps * RECORD.size:
        raise ValueError("output length does not match the launch")
    expected = expected_values(iterations)
    seen, errors, migrations, invalid_ids = set(), 0, 0, 0
    for record in RECORD.iter_unpack(raw):
        values, start, end = record[:256], record[256], record[257]
        if start == 0xFFFFFFFF or end == 0xFFFFFFFF:
            invalid_ids += 1
        else:
            seen.update((start, end))
            migrations += start != end
        errors += sum(actual != expected_value
                      for actual, expected_value in zip(values, expected))
    return dict(observed_sm_ids=sorted(seen), observed_sms=len(seen),
                arithmetic_errors=errors, migrated_warps=migrations,
                invalid_sm_id_warps=invalid_ids, checked_warps=total_warps,
                checked_tensor_elements=total_warps * 256)


def assess_launch(validation, reported_sms, elapsed_ms, useful_flops):
    valid_time = math.isfinite(elapsed_ms) and elapsed_ms > 0
    return dict(**validation, elapsed_ms=elapsed_ms,
                useful_flops=useful_flops,
                tflops=useful_flops / (elapsed_ms * 1e9) if valid_time else None,
                passed=(valid_time and validation["arithmetic_errors"] == 0 and
                        validation["invalid_sm_id_warps"] == 0 and
                        validation["migrated_warps"] == 0 and
                        validation["observed_sms"] == reported_sms))


def sample_telemetry(uuid_bytes):
    if len(uuid_bytes) != 32 or any(c not in "0123456789abcdef" for c in uuid_bytes):
        raise ValueError("invalid CUDA UUID for telemetry selection")
    uuid = "GPU-" + "-".join((uuid_bytes[:8], uuid_bytes[8:12], uuid_bytes[12:16],
                              uuid_bytes[16:20], uuid_bytes[20:]))
    fields = ["uuid", "pci.bus_id", "clocks.current.sm", "clocks.max.sm",
              "temperature.gpu", "power.draw", "power.limit"]
    command = ["nvidia-smi", "-i", uuid, "--query-gpu=" + ",".join(fields),
               "--format=csv,noheader,nounits"]
    result = {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "selected_uuid": uuid, "fields": fields}
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=5,
                              check=False)
        result.update(returncode=proc.returncode, output=proc.stdout.strip(),
                      error=proc.stderr.strip())
    except (OSError, subprocess.TimeoutExpired) as error:
        result["error"] = str(error)
    return result


class CUDA:
    def __init__(self):
        self.lib = C.CDLL("libcuda.so.1")
        ptr, u32, u64 = C.c_void_p, C.c_uint, C.c_uint64
        signatures = {
            "cuInit": [u32], "cuDeviceGet": [C.POINTER(C.c_int), C.c_int],
            "cuDeviceGetAttribute": [C.POINTER(C.c_int), C.c_int, C.c_int],
            "cuDeviceGetName": [C.c_char_p, C.c_int, C.c_int],
            "cuDeviceGetPCIBusId": [C.c_char_p, C.c_int, C.c_int],
            "cuDeviceGetUuid": [ptr, C.c_int],
            "cuDriverGetVersion": [C.POINTER(C.c_int)],
            "cuCtxCreate_v2": [C.POINTER(ptr), u32, C.c_int],
            "cuCtxDestroy_v2": [ptr], "cuModuleLoadData": [C.POINTER(ptr), ptr],
            "cuModuleGetFunction": [C.POINTER(ptr), ptr, C.c_char_p],
            "cuModuleUnload": [ptr],
            "cuMemAlloc_v2": [C.POINTER(u64), C.c_size_t], "cuMemFree_v2": [u64],
            "cuMemsetD8_v2": [u64, C.c_ubyte, C.c_size_t],
            "cuMemcpyHtoD_v2": [u64, ptr, C.c_size_t],
            "cuMemcpyDtoH_v2": [ptr, u64, C.c_size_t],
            "cuLaunchKernel": [ptr, u32, u32, u32, u32, u32, u32, u32, ptr,
                               C.POINTER(ptr), C.POINTER(ptr)],
            "cuEventCreate": [C.POINTER(ptr), u32],
            "cuEventDestroy_v2": [ptr], "cuEventRecord": [ptr, ptr],
            "cuEventSynchronize": [ptr],
            "cuEventElapsedTime": [C.POINTER(C.c_float), ptr, ptr],
            "cuGetErrorName": [C.c_int, C.POINTER(C.c_char_p)],
        }
        for name, arguments in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes = arguments
            function.restype = C.c_int

    def call(self, name, *args):
        code = getattr(self.lib, name)(*args)
        if code:
            error = C.c_char_p()
            self.lib.cuGetErrorName(code, C.byref(error))
            raise RuntimeError(f"{name}: {error.value!r} ({code})")

    def device_info(self, ordinal):
        self.call("cuInit", 0)
        device = C.c_int()
        self.call("cuDeviceGet", C.byref(device), ordinal)
        attributes = []
        for attribute in (16, 75, 76):
            value = C.c_int()
            self.call("cuDeviceGetAttribute", C.byref(value), attribute, device)
            attributes.append(value.value)
        count, major, minor = attributes
        if (major, minor) != (8, 0) or not 1 <= count <= 128:
            raise ValueError("benchmark requires compute capability 8.0 and 1..128 reported SMs")
        name, pci = C.create_string_buffer(256), C.create_string_buffer(32)
        uuid, version = (C.c_ubyte * 16)(), C.c_int()
        self.call("cuDeviceGetName", name, len(name), device)
        self.call("cuDeviceGetPCIBusId", pci, len(pci), device)
        self.call("cuDeviceGetUuid", uuid, device)
        self.call("cuDriverGetVersion", C.byref(version))
        return device, dict(cuda_ordinal=ordinal, reported_sms=count,
                            compute_capability=[major, minor],
                            device_name=name.value.decode(errors="replace"),
                            pci_bus_id=pci.value.decode(), uuid_bytes=bytes(uuid).hex(),
                            driver_api_version=version.value)

    def benchmark(self, ordinal, iterations, repeats, telemetry=False):
        validate_options(ordinal, iterations, repeats)
        device, metadata = self.device_info(ordinal)
        plan = work_plan(metadata["reported_sms"], iterations, repeats)
        context, module, function, begin, end = (C.c_void_p() for _ in range(5))
        output_memory, a_memory, b_memory = (C.c_uint64() for _ in range(3))
        iterations_arg = C.c_uint(iterations)
        output = C.create_string_buffer(plan["output_bytes"])
        ptx = C.create_string_buffer(PTX)
        a_host, b_host = C.create_string_buffer(A_BYTES), C.create_string_buffer(B_BYTES)
        args = (C.c_void_p * 4)(*[C.cast(C.byref(value), C.c_void_p)
                                  for value in (output_memory, a_memory, b_memory,
                                                iterations_arg)])
        samples, cleanup_errors = [], []
        warmup = None
        try:
            self.call("cuCtxCreate_v2", C.byref(context), 0, device)
            self.call("cuModuleLoadData", C.byref(module), ptx)
            self.call("cuModuleGetFunction", C.byref(function), module, b"tensor_core")
            self.call("cuMemAlloc_v2", C.byref(output_memory), plan["output_bytes"])
            self.call("cuMemAlloc_v2", C.byref(a_memory), INPUT_BYTES_PER_MATRIX)
            self.call("cuMemAlloc_v2", C.byref(b_memory), INPUT_BYTES_PER_MATRIX)
            self.call("cuMemcpyHtoD_v2", a_memory, a_host, INPUT_BYTES_PER_MATRIX)
            self.call("cuMemcpyHtoD_v2", b_memory, b_host, INPUT_BYTES_PER_MATRIX)
            self.call("cuEventCreate", C.byref(begin), 0)
            self.call("cuEventCreate", C.byref(end), 0)
            for index in range(repeats + 1):
                before = sample_telemetry(metadata["uuid_bytes"]) if telemetry and index else None
                self.call("cuMemsetD8_v2", output_memory, 0xFF, plan["output_bytes"])
                self.call("cuEventRecord", begin, None)
                self.call("cuLaunchKernel", function, plan["blocks"], 1, 1,
                          THREADS, 1, 1, 0, None, args, None)
                self.call("cuEventRecord", end, None)
                self.call("cuEventSynchronize", end)
                elapsed = C.c_float()
                self.call("cuEventElapsedTime", C.byref(elapsed), begin, end)
                after = sample_telemetry(metadata["uuid_bytes"]) if telemetry and index else None
                self.call("cuMemcpyDtoH_v2", output, output_memory, plan["output_bytes"])
                validation = validate_output(output.raw, plan["total_warps"], iterations)
                sample = assess_launch(validation, metadata["reported_sms"], elapsed.value,
                                       plan["useful_flops_per_launch"])
                sample.update(launch=index, telemetry_before=before, telemetry_after=after)
                if index == 0:
                    warmup = sample
                else:
                    samples.append(sample)
                if not sample["passed"]:
                    break
        finally:
            cleanup = (("cuEventDestroy_v2", end), ("cuEventDestroy_v2", begin),
                       ("cuMemFree_v2", output_memory), ("cuMemFree_v2", a_memory),
                       ("cuMemFree_v2", b_memory), ("cuModuleUnload", module),
                       ("cuCtxDestroy_v2", context))
            for name, handle in cleanup:
                if handle.value:
                    try:
                        self.call(name, handle)
                    except RuntimeError as error:
                        cleanup_errors.append(str(error))
        passed = (warmup is not None and warmup["passed"] and len(samples) == repeats and
                  all(sample["passed"] for sample in samples) and not cleanup_errors)
        rates = [sample["tflops"] for sample in samples if sample["passed"]]
        return dict(cuda=metadata, work=plan, warmup=warmup, samples=samples,
                    median_tflops=statistics.median(rates) if passed else None,
                    passed=passed, cleanup_errors=cleanup_errors)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="assigned visible CUDA ordinal")
    parser.add_argument("--execute", action="store_true", help="required opt-in to run kernels")
    parser.add_argument("--iterations", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=128)
    parser.add_argument("--telemetry", action="store_true", help="query only the selected GPU UUID")
    parser.add_argument("--json", action="store_true", help="emit the full machine-readable report")
    args = parser.parse_args(argv)
    if not args.execute:
        parser.error("--execute is required; this tool runs a bounded compute workload")
    try:
        validate_options(args.device, args.iterations, args.repeats)
    except ValueError as error:
        parser.error(str(error))
    try:
        report = CUDA().benchmark(args.device, args.iterations, args.repeats, args.telemetry)
        report.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      evidence="sm80_wmma_fp16_fp32_execution_and_sm_id_validation",
                      source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      ptx_sha256=hashlib.sha256(PTX).hexdigest(),
                      input_a_sha256=hashlib.sha256(A_BYTES).hexdigest(),
                      input_b_sha256=hashlib.sha256(B_BYTES).hexdigest(),
                      hardware_topology_checked=False,
                      limitations=[
                          "WMMA throughput is a tensor-core instruction path, not a full library stack",
                          "Event time includes the whole kernel and useful FLOPs count the WMMA shape",
                          "No fuse reads, topology changes, clock changes, or physical-SM attestation",
                          "SM IDs may be sparse; preemption/migration makes a launch fail validation",
                          "Telemetry is sampled outside timing and is not a kernel clock integral",
                      ])
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(f"{report['cuda']['device_name']} ({report['cuda']['pci_bus_id']}): "
                  f"{report['cuda']['reported_sms']} reported SMs")
            print(f"Median validated WMMA throughput: {report['median_tflops']} TFLOPS")
            print("PASS" if report["passed"] else "FAIL; use --json for retained sample results")
        return 0 if report["passed"] else 2
    except (OSError, ValueError, RuntimeError) as error:
        print(f"tensor_core_benchmark: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
