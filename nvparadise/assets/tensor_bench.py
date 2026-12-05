#!/usr/bin/env python3
"""NVParadise dense Tensor instruction benchmark, using only the CUDA driver API.

FP16/INT8 on Turing, FP16/BF16/INT8/TF32 on Ampere, and plain FP8 additionally
on Ada. SM120 Blackwell keeps its separate FP16/BF16/INT8/FP8 protocol. Independent accumulator chains, CUDA-event timing
and complete output checks support matched before/after Tensor throughput
measurements. This is an instruction benchmark; application gains need separate
measurement.
"""
import argparse
import csv
import ctypes as C
import hashlib
import json
import math
import statistics
import struct
import subprocess
import time

THREADS = 128
BLOCKS_PER_SM = 4
CHAINS = 4
UNROLL = 8
ITERATIONS = 1024
SAMPLES = 7
WARMUP_SECONDS = 3
SAMPLE_MS = 500
KINDS = ("fp16", "bf16", "int8")
PROTOCOL = {"version": 2, "threads": THREADS, "blocks_per_sm": BLOCKS_PER_SM,
            "chains": CHAINS, "unroll": UNROLL, "iterations": ITERATIONS,
            "samples": SAMPLES, "warmup_seconds": WARMUP_SECONDS,
            "sample_ms": SAMPLE_MS, "sparse": False, "operations_per_mac": 2,
            "workloads": {kind: {"matrix": [16, 8, 32 if kind == "int8" else 16],
                                  "accumulator": "int32" if kind == "int8" else "fp32"}
                          for kind in KINDS}}

BLACKWELL_THREADS = 256
BLACKWELL_BLOCKS_PER_SM = 4
BLACKWELL_CHAINS = 8
BLACKWELL_UNROLL = 8
BLACKWELL_ITERATIONS = 1024
BLACKWELL_SAMPLES = 5
BLACKWELL_WARMUP_SECONDS = 1
BLACKWELL_SAMPLE_MS = 250
BLACKWELL_KINDS = ("fp16", "bf16", "int8", "fp8")
BLACKWELL_PROTOCOL = {
    "version": 4,
    "architecture": "sm120",
    "threads": BLACKWELL_THREADS,
    "blocks_per_sm": BLACKWELL_BLOCKS_PER_SM,
    "chains": BLACKWELL_CHAINS,
    "unroll": BLACKWELL_UNROLL,
    "iterations": BLACKWELL_ITERATIONS,
    "samples": BLACKWELL_SAMPLES,
    "warmup_seconds": BLACKWELL_WARMUP_SECONDS,
    "sample_ms": BLACKWELL_SAMPLE_MS,
    "sparse": False,
    "operations_per_mac": 2,
    "validation": "all 32 outputs per thread after every timed batch",
    "workloads": {
        "fp16": {"matrix": [16, 8, 16], "input": "fp16", "accumulator": "fp32", "block_scale": None},
        "bf16": {"matrix": [16, 8, 16], "input": "bf16", "accumulator": "fp32", "block_scale": None},
        "int8": {"matrix": [16, 8, 32], "input": "int8", "accumulator": "int32", "block_scale": None},
        "fp8": {"matrix": [16, 8, 32], "input": "e4m3", "accumulator": "fp32", "block_scale": None},
    },
}


def make_ptx(kind):
    if kind not in KINDS:
        raise ValueError("unsupported Tensor data type")
    integer = kind == "int8"
    dtype = {"fp16": "f16", "bf16": "bf16", "int8": "s8"}[kind]
    accumulator = "s32" if integer else "f32"
    register_type = "b32" if integer else "f32"
    depth = 32 if integer else 16
    initialize = "\n".join(f"add.u32 c{i},r3,{i};" if integer else
                           f"add.u32 r4,r3,{i}; cvt.rn.f32.u32 c{i},r4;" for i in range(16))
    operations = []
    for _ in range(UNROLL):
        for chain in range(CHAINS):
            registers = ",".join(f"c{i}" for i in range(chain * 4, chain * 4 + 4))
            operations.append(f"mma.sync.aligned.m16n8k{depth}.row.col.{accumulator}.{dtype}.{dtype}.{accumulator} "
                              f"{{{registers}}},{{a,a,a,a}},{{b,b}},{{{registers}}};")
    stores = "\n".join(f"st.global.v4.{register_type} [d1+{i*16}],{{c{i*4},c{i*4+1},c{i*4+2},c{i*4+3}}};"
                       for i in range(CHAINS))
    return f""".version 7.0
.target sm_80
.address_size 64
.visible .entry throughput(.param .u64 output, .param .u32 value_a, .param .u32 value_b) {{
.reg .b32 r<5>,a,b; .reg .{register_type} c<16>; .reg .b64 d<3>; .reg .pred p;
ld.param.u64 d0,[output]; ld.param.u32 a,[value_a]; ld.param.u32 b,[value_b];
mov.u32 r0,%ctaid.x; mov.u32 r1,%ntid.x; mov.u32 r2,%tid.x;
mad.lo.u32 r3,r0,r1,r2;
{initialize}
mov.u32 r0,0;
loop:
{chr(10).join(operations)}
add.u32 r0,r0,1; setp.lt.u32 p,r0,{ITERATIONS}; @p bra loop;
mul.wide.u32 d2,r3,64; add.u64 d1,d0,d2;
{stores}
ret;
}}\n""".encode()


def input_words(kind, negative=False):
    values = {"fp16": (0x3c003c00, 0xbc00bc00, 0x38003800),
              "bf16": (0x3f803f80, 0xbf80bf80, 0x3f003f00),
              "int8": (0x01010101, 0xffffffff, 0x02020202)}
    positive, negated, b = values[kind]
    return (negated if negative else positive), b


def expected_increment(negative=False, kind="fp16"):
    # INT8 uses A=±1, B=2 and K=32. Floating types use A=±1, B=0.5, K=16.
    return (-1 if negative else 1) * (64 if kind == "int8" else 8) * UNROLL * ITERATIONS


def operations_per_launch(sms, kind):
    depth = 32 if kind == "int8" else 16
    return sms * BLOCKS_PER_SM * (THREADS // 32) * CHAINS * UNROLL * ITERATIONS * (2 * 16 * 8 * depth)


def check_output(raw, threads, negative=False, kind="fp16"):
    if len(raw) != threads * 64:
        raise ValueError("benchmark output length mismatch")
    increment = expected_increment(negative, kind)
    errors = 0
    for thread, values in enumerate(struct.iter_unpack("<16i" if kind == "int8" else "<16f", raw)):
        errors += sum(value != thread + index + increment for index, value in enumerate(values))
    return errors


def blackwell_properties(kind):
    properties = {
        "fp16": (16, "f16", "f32", "f32", 0x3C003C00, 0xBC00BC00, 0x3C003C00, 16),
        "bf16": (16, "bf16", "f32", "f32", 0x3F803F80, 0xBF80BF80, 0x3F803F80, 16),
        "int8": (32, "s8", "s32", "b32", 0x01010101, 0xFFFFFFFF, 0x02020202, 64),
        "fp8": (32, "e4m3", "f32", "f32", 0x38383838, 0xB8B8B8B8, 0x38383838, 32),
    }
    try:
        return properties[kind]
    except KeyError as error:
        raise ValueError("unsupported Blackwell Tensor data type") from error


def blackwell_report_accumulator(kind):
    return "int32" if blackwell_properties(kind)[2] == "s32" else "fp32"


def make_blackwell_ptx(kind):
    depth, dtype, accumulator, register_type, _, _, value_b, _ = blackwell_properties(kind)
    integer = kind == "int8"
    initialize = "\n".join(
        f"add.u32 c{i},r5,{i};" if integer else f"add.u32 r4,r5,{i}; cvt.rn.f32.u32 c{i},r4;"
        for i in range(BLACKWELL_CHAINS * 4)
    )
    operations = []
    for _ in range(BLACKWELL_UNROLL):
        for chain in range(BLACKWELL_CHAINS):
            registers = ",".join(f"c{i}" for i in range(chain * 4, chain * 4 + 4))
            operations.append(
                f"mma.sync.aligned.m16n8k{depth}.row.col.{accumulator}.{dtype}.{dtype}.{accumulator} "
                f"{{{registers}}},{{a,a,a,a}},{{b,b}},{{{registers}}};"
            )
    stores = "\n".join(
        f"st.global.v4.{register_type} [d1+{i * 16}],"
        f"{{c{i * 4},c{i * 4 + 1},c{i * 4 + 2},c{i * 4 + 3}}};"
        for i in range(BLACKWELL_CHAINS)
    )
    return f""".version 8.7
.target sm_120a
.address_size 64
.visible .entry throughput(.param .u64 output, .param .u32 value_a) {{
.reg .b32 r<6>,a,b;
.reg .{register_type} c<{BLACKWELL_CHAINS * 4}>; .reg .b64 d<3>; .reg .pred p;
ld.param.u64 d0,[output]; ld.param.u32 a,[value_a];
mov.u32 b,{value_b};
mov.u32 r0,%ctaid.x; mov.u32 r1,%ntid.x; mov.u32 r2,%tid.x;
mad.lo.u32 r3,r0,r1,r2; and.b32 r5,r3,255;
{initialize}
mov.u32 r0,0;
loop:
{chr(10).join(operations)}
add.u32 r0,r0,1; setp.lt.u32 p,r0,{BLACKWELL_ITERATIONS}; @p bra loop;
mul.wide.u32 d2,r3,{BLACKWELL_CHAINS * 16}; add.u64 d1,d0,d2;
{stores}
ret;
}}
""".encode()


def blackwell_operations_per_launch(sms, kind):
    depth = blackwell_properties(kind)[0]
    return (sms * BLACKWELL_BLOCKS_PER_SM * (BLACKWELL_THREADS // 32) * BLACKWELL_CHAINS *
            BLACKWELL_UNROLL * BLACKWELL_ITERATIONS * (2 * 16 * 8 * depth))


def check_blackwell_output(raw, threads, kind, negative=False):
    *_, increment_per_mma = blackwell_properties(kind)
    expected_size = threads * BLACKWELL_CHAINS * 16
    if len(raw) != expected_size:
        raise ValueError("Blackwell benchmark output length mismatch")
    increment = (-1 if negative else 1) * increment_per_mma * BLACKWELL_UNROLL * BLACKWELL_ITERATIONS
    errors = 0
    fmt = f"<{BLACKWELL_CHAINS * 4}{'i' if kind == 'int8' else 'f'}"
    for thread, values in enumerate(struct.iter_unpack(fmt, raw)):
        errors += sum(value != (thread & 255) + index + increment for index, value in enumerate(values))
    return errors


def native_workloads(capability):
    capability = tuple(capability)
    if capability not in ((7, 5), (8, 0), (8, 6), (8, 9)):
        raise ValueError("unsupported native Tensor architecture")
    turing = capability == (7, 5)
    result = {
        "fp16": {"matrix": [16, 8, 8 if turing else 16], "input": "fp16", "accumulator": "fp32"},
    }
    if not turing:
        result["bf16"] = {"matrix": [16, 8, 16], "input": "bf16", "accumulator": "fp32"}
    result["int8"] = {"matrix": [8, 8, 16] if turing else [16, 8, 32], "input": "int8", "accumulator": "int32"}
    if not turing:
        result["tf32"] = {"matrix": [16, 8, 8], "input": "tf32", "accumulator": "fp32"}
    if capability == (8, 9):
        result["fp8"] = {"matrix": [16, 8, 32], "input": "e4m3", "accumulator": "fp32",
                         "promotion_interval": 32}
    return result


def native_protocol(capability):
    return {"version": 5, "architecture": "sm" + "".join(map(str, capability)),
            "threads": THREADS, "blocks_per_sm": BLOCKS_PER_SM, "chains": CHAINS,
            "unroll": UNROLL, "iterations": ITERATIONS, "samples": SAMPLES,
            "warmup_seconds": WARMUP_SECONDS, "sample_ms": SAMPLE_MS,
            "sparse": False, "operations_per_mac": 2,
            "validation": "all outputs per thread after every timed batch",
            "workloads": native_workloads(capability)}


def native_input_words(kind, negative=False):
    if kind == "tf32":
        return (0xbf800000 if negative else 0x3f800000), 0x3f000000
    if kind == "fp8":
        return (0xb8b8b8b8 if negative else 0x38383838), 0x30303030
    return input_words(kind, negative)


def make_native_ptx(capability, kind):
    spec = native_workloads(capability)[kind]
    m, n, k = spec["matrix"]
    integer = kind == "int8"
    dtype = {"fp16": "f16", "bf16": "bf16", "int8": "s8", "tf32": "tf32", "fp8": "e4m3"}[kind]
    register_type, accumulator = ("b32", "s32") if integer else ("f32", "f32")
    outputs = m * n // 32
    count = CHAINS * outputs
    packed = 4 if kind in ("int8", "fp8") else 1 if kind == "tf32" else 2
    a_regs, b_regs = m * k // (32 * packed), n * k // (32 * packed)
    initialize = "\n".join(f"add.u32 c{i},r5,{i};" if integer else
                           f"add.u32 r4,r5,{i}; cvt.rn.f32.u32 c{i},r4;" for i in range(count))
    extra_registers, promotion, output_register = "", "", "c"
    if kind == "fp8":
        # Ada's long FP8 chains lose small increments even with .f32 output.
        # Promote each 256-MMA partial sum using scalar FP32, keeping the
        # partial below 4096. Count only the Tensor MACs in reported throughput.
        extra_registers = f".reg .f32 s<{count}>;"
        initialize = "\n".join(f"mov.f32 c{i},0f00000000; add.u32 r4,r5,{i}; cvt.rn.f32.u32 s{i},r4;"
                               for i in range(count))
        promotion = "and.b32 r4,r0,31; setp.ne.u32 p,r4,0; @p bra next;\n" + "\n".join(
            f"add.f32 s{i},s{i},c{i}; mov.f32 c{i},0f00000000;" for i in range(count)) + "\nnext:\n"
        output_register = "s"
    operations = []
    for _ in range(UNROLL):
        for chain in range(CHAINS):
            registers = ",".join(f"c{i}" for i in range(chain * outputs, (chain + 1) * outputs))
            operations.append(f"mma.sync.aligned.m{m}n{n}k{k}.row.col.{accumulator}.{dtype}.{dtype}.{accumulator} "
                              f"{{{registers}}},{{{','.join(['a'] * a_regs)}}},{{{','.join(['b'] * b_regs)}}},{{{registers}}};")
    stores = "\n".join(f"st.global.{register_type} [d1+{i*4}],{output_register}{i};" for i in range(count))
    architecture = "".join(map(str, capability))
    version = "6.5" if tuple(capability) == (7, 5) else ("8.4" if kind == "fp8" else "7.8") if tuple(capability) == (8, 9) else "7.1"
    return f""".version {version}
.target sm_{architecture}
.address_size 64
.visible .entry throughput(.param .u64 output, .param .u32 value_a, .param .u32 value_b) {{
.reg .b32 r<6>,a,b; .reg .{register_type} c<{count}>; .reg .b64 d<3>; .reg .pred p;
{extra_registers}
ld.param.u64 d0,[output]; ld.param.u32 a,[value_a]; ld.param.u32 b,[value_b];
mov.u32 r0,%ctaid.x; mov.u32 r1,%ntid.x; mov.u32 r2,%tid.x;
mad.lo.u32 r3,r0,r1,r2; and.b32 r5,r3,255;
{initialize}
mov.u32 r0,0;
loop:
{chr(10).join(operations)}
add.u32 r0,r0,1;
{promotion}setp.lt.u32 p,r0,{ITERATIONS}; @p bra loop;
mul.wide.u32 d2,r3,{count * 4}; add.u64 d1,d0,d2;
{stores}
ret;
}}\n""".encode()


def native_operations_per_launch(sms, capability, kind):
    m, n, k = native_workloads(capability)[kind]["matrix"]
    return sms * BLOCKS_PER_SM * (THREADS // 32) * CHAINS * UNROLL * ITERATIONS * (2 * m * n * k)


def check_native_output(raw, threads, capability, kind, negative=False):
    m, n, k = native_workloads(capability)[kind]["matrix"]
    count = CHAINS * (m * n // 32)
    if len(raw) != threads * count * 4:
        raise ValueError("native benchmark output length mismatch")
    increment = (-1 if negative else 1) * k * (2 if kind == "int8" else 0.5) * UNROLL * ITERATIONS
    errors = 0
    for thread, values in enumerate(struct.iter_unpack(f"<{count}{'i' if kind == 'int8' else 'f'}", raw)):
        errors += sum(value != (thread & 255) + index + increment for index, value in enumerate(values))
    return errors


def telemetry(uuid):
    fields = ("uuid", "pci.bus_id", "driver_version", "pstate", "clocks.current.sm",
              "clocks.current.memory", "power.limit", "power.draw", "temperature.gpu", "utilization.gpu")
    result = subprocess.run(["nvidia-smi", "-i", uuid, "--query-gpu=" + ",".join(fields),
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
    if result.returncode:
        raise RuntimeError("GPU telemetry failed: " + result.stderr.strip())
    values = next(csv.reader([result.stdout.strip()]))
    if len(values) != len(fields):
        raise RuntimeError("unexpected GPU telemetry format")
    row = dict(zip(fields, (value.strip() for value in values)))
    if row["uuid"] != uuid:
        raise RuntimeError("GPU telemetry identity mismatch")
    for name in fields[4:]:
        row[name] = float(row[name])
        if not math.isfinite(row[name]):
            raise RuntimeError("non-finite GPU telemetry")
    if row["temperature.gpu"] >= 85:
        raise RuntimeError("GPU temperature reached the benchmark's 85 C stop threshold")
    clients = subprocess.run(["nvidia-smi", "-i", uuid, "--query-compute-apps=pid",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
    import os
    if clients.returncode or any(line.strip() != str(os.getpid()) for line in clients.stdout.splitlines() if line.strip()):
        raise RuntimeError("another CUDA workload is active or workload inspection failed")
    return row


class CUDA:
    def __init__(self):
        self.lib = C.CDLL("libcuda.so.1")
        ptr, u32, u64 = C.c_void_p, C.c_uint, C.c_uint64
        signatures = {
            "cuInit": [u32], "cuDeviceGetByPCIBusId": [C.POINTER(C.c_int), C.c_char_p],
            "cuDeviceGetAttribute": [C.POINTER(C.c_int), C.c_int, C.c_int],
            "cuDeviceGetName": [C.c_char_p, C.c_int, C.c_int], "cuDeviceGetUuid": [ptr, C.c_int],
            "cuDriverGetVersion": [C.POINTER(C.c_int)],
            "cuCtxCreate_v2": [C.POINTER(ptr), u32, C.c_int], "cuCtxDestroy_v2": [ptr],
            "cuModuleLoadData": [C.POINTER(ptr), ptr], "cuModuleUnload": [ptr],
            "cuModuleGetFunction": [C.POINTER(ptr), ptr, C.c_char_p],
            "cuMemAlloc_v2": [C.POINTER(u64), C.c_size_t], "cuMemFree_v2": [u64],
            "cuMemsetD8_v2": [u64, C.c_ubyte, C.c_size_t],
            "cuMemcpyDtoH_v2": [ptr, u64, C.c_size_t],
            "cuLaunchKernel": [ptr, u32, u32, u32, u32, u32, u32, u32, ptr, C.POINTER(ptr), ptr],
            "cuEventCreate": [C.POINTER(ptr), u32], "cuEventDestroy_v2": [ptr],
            "cuEventRecord": [ptr, ptr], "cuEventSynchronize": [ptr],
            "cuEventElapsedTime": [C.POINTER(C.c_float), ptr, ptr],
            "cuFuncGetAttribute": [C.POINTER(C.c_int), C.c_int, ptr],
            "cuGetErrorName": [C.c_int, C.POINTER(C.c_char_p)],
        }
        for name, arguments in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes, function.restype = arguments, C.c_int

    def call(self, name, *arguments):
        code = getattr(self.lib, name)(*arguments)
        if code:
            error = C.c_char_p()
            self.lib.cuGetErrorName(code, C.byref(error))
            raise RuntimeError(f"{name}: {error.value!r} ({code})")

    def identify(self, pci):
        self.call("cuInit", 0)
        device, version = C.c_int(), C.c_int()
        self.call("cuDeviceGetByPCIBusId", C.byref(device), pci.encode())
        attributes = []
        for attribute in (16, 75, 76):
            value = C.c_int()
            self.call("cuDeviceGetAttribute", C.byref(value), attribute, device)
            attributes.append(value.value)
        sms, major, minor = attributes
        limits = {(7, 5): 72, (8, 0): 128, (8, 6): 128, (8, 9): 144, (12, 0): 256}
        if (major, minor) not in limits or not 1 <= sms <= limits[(major, minor)]:
            raise RuntimeError("benchmark requires supported Turing, Ampere, Ada or SM120 Blackwell GPU")
        name, uuid = C.create_string_buffer(256), (C.c_ubyte * 16)()
        self.call("cuDeviceGetName", name, len(name), device)
        self.call("cuDeviceGetUuid", uuid, device)
        self.call("cuDriverGetVersion", C.byref(version))
        if (major, minor) == (8, 9) and version.value < 12040:
            raise RuntimeError("Ada FP8 benchmark requires an NVIDIA driver supporting CUDA 12.4 or newer")
        value = bytes(uuid).hex()
        return device, {"name": name.value.decode(), "pci": pci, "sms": sms,
                        "compute_capability": [major, minor], "driver_api": version.value,
                        "uuid": "GPU-" + "-".join((value[:8], value[8:12], value[12:16], value[16:20], value[20:]))}

    def measure(self, device, metadata, kind):
        context, module, function, start, end = (C.c_void_p() for _ in range(5))
        output = C.c_uint64()
        capability = metadata["compute_capability"]
        m, n, _ = native_workloads(capability)[kind]["matrix"]
        values_per_thread = CHAINS * (m * n // 32)
        a, b = map(C.c_uint, native_input_words(kind))
        arguments = (C.c_void_p * 3)(*[C.cast(C.byref(v), C.c_void_p) for v in (output, a, b)])
        blocks = metadata["sms"] * BLOCKS_PER_SM
        threads = blocks * THREADS
        size = threads * values_per_thread * 4
        host = C.create_string_buffer(size)
        operations = native_operations_per_launch(metadata["sms"], capability, kind)
        samples, cleanup_errors = [], []
        ptx = make_native_ptx(capability, kind)

        def batch(count):
            self.call("cuEventRecord", start, None)
            for _ in range(count):
                self.call("cuLaunchKernel", function, blocks, 1, 1, THREADS, 1, 1, 0, None, arguments, None)
            self.call("cuEventRecord", end, None)
            self.call("cuEventSynchronize", end)
            elapsed = C.c_float()
            self.call("cuEventElapsedTime", C.byref(elapsed), start, end)
            if not math.isfinite(elapsed.value) or elapsed.value <= 0:
                raise RuntimeError("invalid CUDA event timing")
            return elapsed.value

        def validate(negative):
            self.call("cuMemcpyDtoH_v2", host, output, size)
            errors = check_native_output(host.raw, threads, capability, kind, negative)
            if errors:
                raise RuntimeError(f"{kind}: {errors} incorrect Tensor output values")
            return threads * values_per_thread

        try:
            self.call("cuCtxCreate_v2", C.byref(context), 0, device)
            self.call("cuModuleLoadData", C.byref(module), C.create_string_buffer(ptx))
            self.call("cuModuleGetFunction", C.byref(function), module, b"throughput")
            attributes = self.function_attributes(function)
            target = capability[0] * 10 + capability[1]
            if attributes["virtual_architecture"] != target or attributes["binary_architecture"] != target:
                raise RuntimeError(f"{kind}: driver JIT did not produce native SM{target} code")
            if attributes["local_bytes"] != 0:
                raise RuntimeError(f"{kind}: driver JIT spilled the register-resident kernel")
            self.call("cuMemAlloc_v2", C.byref(output), size)
            self.call("cuEventCreate", C.byref(start), 0)
            self.call("cuEventCreate", C.byref(end), 0)
            self.call("cuMemsetD8_v2", output, 0xff, size)
            elapsed = batch(1)
            validate(False)
            count = max(1, min(2048, math.ceil(SAMPLE_MS / elapsed)))
            deadline = time.monotonic() + WARMUP_SECONDS
            while time.monotonic() < deadline:
                telemetry(metadata["uuid"])
                elapsed = batch(count)
                count = max(1, min(2048, math.ceil(count * SAMPLE_MS / elapsed)))
            validate(False)
            for sample in range(SAMPLES):
                negative = bool(sample % 2)
                a.value, b.value = native_input_words(kind, negative)
                before = telemetry(metadata["uuid"])
                self.call("cuMemsetD8_v2", output, 0xff, size)
                elapsed = batch(count)
                after = telemetry(metadata["uuid"])
                checked = validate(negative)
                samples.append({"rate": operations * count / (elapsed * 1e9), "elapsed_ms": elapsed,
                                "launches": count, "checked_values": checked, "negative_pattern": negative,
                                "before": before, "after": after})
        finally:
            for name, handle in (("cuEventDestroy_v2", end), ("cuEventDestroy_v2", start),
                                 ("cuMemFree_v2", output), ("cuModuleUnload", module), ("cuCtxDestroy_v2", context)):
                if handle.value:
                    try:
                        self.call(name, handle)
                    except RuntimeError as error:
                        cleanup_errors.append(str(error))
        if cleanup_errors:
            raise RuntimeError("CUDA cleanup failed: " + "; ".join(cleanup_errors))
        rates = [row["rate"] for row in samples]
        return {"passed": True, "median_rate": statistics.median(rates), "min_rate": min(rates),
                "max_rate": max(rates), "unit": "TOP/s" if kind == "int8" else "TFLOP/s",
                "accumulator": "int32" if kind == "int8" else "fp32",
                "cv_percent": statistics.pstdev(rates) / statistics.mean(rates) * 100,
                "samples": samples, "operations_per_launch": operations, "ptx_sha256": hashlib.sha256(ptx).hexdigest(),
                "function_attributes": attributes}

    def function_attributes(self, function):
        result = {}
        for key, number in (("local_bytes", 3), ("registers_per_thread", 4),
                            ("virtual_architecture", 5), ("binary_architecture", 6)):
            value = C.c_int()
            self.call("cuFuncGetAttribute", C.byref(value), number, function)
            result[key] = value.value
        return result

    def measure_blackwell(self, device, metadata, kind):
        context, module, function, start, end = (C.c_void_p() for _ in range(5))
        output = C.c_uint64()
        _, _, _, _, positive, negative_word, _, _ = blackwell_properties(kind)
        value_a = C.c_uint(positive)
        arguments = (C.c_void_p * 2)(C.cast(C.byref(output), C.c_void_p),
                                      C.cast(C.byref(value_a), C.c_void_p))
        blocks = metadata["sms"] * BLACKWELL_BLOCKS_PER_SM
        threads = blocks * BLACKWELL_THREADS
        size = threads * BLACKWELL_CHAINS * 16
        host = C.create_string_buffer(size)
        ptx = make_blackwell_ptx(kind)
        operations = blackwell_operations_per_launch(metadata["sms"], kind)
        samples, cleanup_errors = [], []

        def batch(count):
            self.call("cuEventRecord", start, None)
            for _ in range(count):
                self.call("cuLaunchKernel", function, blocks, 1, 1, BLACKWELL_THREADS, 1, 1,
                          0, None, arguments, None)
            self.call("cuEventRecord", end, None)
            self.call("cuEventSynchronize", end)
            elapsed = C.c_float()
            self.call("cuEventElapsedTime", C.byref(elapsed), start, end)
            if not math.isfinite(elapsed.value) or elapsed.value <= 0:
                raise RuntimeError("invalid CUDA event timing")
            return elapsed.value

        def validate(negative):
            self.call("cuMemcpyDtoH_v2", host, output, size)
            errors = check_blackwell_output(host.raw, threads, kind, negative)
            if errors:
                raise RuntimeError(f"{kind}: {errors} incorrect Tensor output values")
            return threads * BLACKWELL_CHAINS * 4

        try:
            self.call("cuCtxCreate_v2", C.byref(context), 0, device)
            self.call("cuModuleLoadData", C.byref(module), C.create_string_buffer(ptx))
            self.call("cuModuleGetFunction", C.byref(function), module, b"throughput")
            attributes = self.function_attributes(function)
            if attributes["virtual_architecture"] != 120 or attributes["binary_architecture"] != 120:
                raise RuntimeError(f"{kind}: driver JIT did not produce native SM120 code")
            if attributes["local_bytes"] != 0:
                raise RuntimeError(f"{kind}: driver JIT spilled the register-resident kernel")
            self.call("cuMemAlloc_v2", C.byref(output), size)
            self.call("cuEventCreate", C.byref(start), 0)
            self.call("cuEventCreate", C.byref(end), 0)
            elapsed = batch(1)
            validate(False)
            count = max(1, min(2048, math.ceil(BLACKWELL_SAMPLE_MS / elapsed)))
            deadline = time.monotonic() + BLACKWELL_WARMUP_SECONDS
            while time.monotonic() < deadline:
                telemetry(metadata["uuid"])
                elapsed = batch(count)
                count = max(1, min(2048, math.ceil(count * BLACKWELL_SAMPLE_MS / elapsed)))
            for sample in range(BLACKWELL_SAMPLES):
                negative = bool(sample % 2)
                value_a.value = negative_word if negative else positive
                before = telemetry(metadata["uuid"])
                self.call("cuMemsetD8_v2", output, 0xFF, size)
                elapsed = batch(count)
                after = telemetry(metadata["uuid"])
                checked = validate(negative)
                samples.append({"rate": operations * count / (elapsed * 1e9),
                                "elapsed_ms": elapsed, "launches": count,
                                "checked_values": checked, "negative_pattern": negative,
                                "before": before, "after": after})
        finally:
            for name, handle in (("cuEventDestroy_v2", end), ("cuEventDestroy_v2", start),
                                 ("cuMemFree_v2", output), ("cuModuleUnload", module),
                                 ("cuCtxDestroy_v2", context)):
                if handle.value:
                    try:
                        self.call(name, handle)
                    except RuntimeError as error:
                        cleanup_errors.append(str(error))
        if cleanup_errors:
            raise RuntimeError("CUDA cleanup failed: " + "; ".join(cleanup_errors))
        rates = [row["rate"] for row in samples]
        return {"passed": True, "median_rate": statistics.median(rates),
                "min_rate": min(rates), "max_rate": max(rates),
                "unit": "TOP/s" if kind == "int8" else "TFLOP/s",
                "accumulator": blackwell_report_accumulator(kind),
                "cv_percent": statistics.pstdev(rates) / statistics.mean(rates) * 100,
                "samples": samples, "operations_per_launch": operations,
                "ptx_sha256": hashlib.sha256(ptx).hexdigest(),
                "function_attributes": attributes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pci", required=True)
    args = parser.parse_args()
    try:
        cuda = CUDA()
        device, metadata = cuda.identify(args.pci)
        initial = telemetry(metadata["uuid"])
        if metadata["compute_capability"] == [12, 0]:
            protocol = BLACKWELL_PROTOCOL
            results = {kind: cuda.measure_blackwell(device, metadata, kind) for kind in BLACKWELL_KINDS}
        else:
            protocol = native_protocol(metadata["compute_capability"])
            results = {kind: cuda.measure(device, metadata, kind) for kind in protocol["workloads"]}
        report = {"passed": True, "device": metadata, "initial": initial,
                  "protocol": protocol, "metrics": results}
    except Exception as error:
        report = {"passed": False, "error": str(error)}
    print(json.dumps(report, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
