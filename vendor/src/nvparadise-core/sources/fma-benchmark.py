#!/usr/bin/env python3
"""Bounded, selected-device CUDA FP32 FMA throughput and output validation."""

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


CHAINS = 16
UNROLL = 8
THREADS = 128
BLOCKS_PER_SM = 8
MAX_ITERATIONS = 65536
MAX_REPEATS = 10
MAX_TOTAL_FLOPS = 30_000_000_000_000
RECORD = struct.Struct("<II8x16f")


def make_ptx():
    """Keep the multiply operand runtime-supplied, including when its value is 1."""
    initialize = "\n".join(
        f"    add.rn.f32 f{i}, seed, {float(i * 1024):.1f};" for i in range(CHAINS)
    )
    body = "\n".join(
        f"    fma.rn.f32 f{i}, f{i}, multiplier, {float(i + 1):.1f};"
        for _ in range(UNROLL) for i in range(CHAINS)
    )
    stores = "\n".join(
        "    st.global.v4.f32 [d2+%d], {%s};" %
        (16 + i * 4, ", ".join(f"f{j}" for j in range(i, i + 4)))
        for i in range(0, CHAINS, 4)
    )
    return f"""
.version 7.0
.target sm_80
.address_size 64
.visible .entry sm_fma(
    .param .u64 output, .param .u32 iterations, .param .f32 multiply_value
) {{
    .reg .u32 r<10>;
    .reg .u64 d<3>;
    .reg .f32 f<{CHAINS}>;
    .reg .f32 seed, multiplier;
    .reg .pred p;
    ld.param.u64 d0, [output];
    ld.param.u32 r8, [iterations];
    ld.param.f32 multiplier, [multiply_value];
    mov.u32 r0, %ctaid.x;
    mov.u32 r1, %ntid.x;
    mov.u32 r2, %tid.x;
    mad.lo.u32 r3, r0, r1, r2;
    and.b32 r9, r3, 1023;
    cvt.rn.f32.u32 seed, r9;
{initialize}
    mov.u32 r4, %smid;
    mov.u32 r6, 0;
loop:
{body}
    add.u32 r6, r6, 1;
    setp.lt.u32 p, r6, r8;
    @p bra loop;
    mov.u32 r7, %smid;
    mul.wide.u32 d1, r3, {RECORD.size};
    add.u64 d2, d0, d1;
    st.global.v2.u32 [d2], {{r4, r7}};
{stores}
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
    threads = blocks * THREADS
    fmas = threads * iterations * UNROLL * CHAINS
    # Include the warmup in the work bound; exclude it from measured statistics.
    if 2 * fmas * (repeats + 1) > MAX_TOTAL_FLOPS:
        raise ValueError("requested work exceeds the total FLOP bound")
    return dict(blocks=blocks, threads_per_block=THREADS, total_threads=threads,
                iterations=iterations, independent_chains=CHAINS, unroll=UNROLL,
                fmas_per_launch=fmas, useful_flops_per_launch=2 * fmas,
                output_bytes=threads * RECORD.size, warmup_launches=1,
                measured_launches=repeats)


def validate_output(raw, total_threads, iterations):
    if len(raw) != total_threads * RECORD.size:
        raise ValueError("output length does not match the launch")
    seen, errors, migrations, invalid_ids = set(), 0, 0, 0
    for index, record in enumerate(RECORD.iter_unpack(raw)):
        start, end, *values = record
        if start == 0xFFFFFFFF or end == 0xFFFFFFFF:
            invalid_ids += 1
        else:
            seen.update((start, end))
            migrations += start != end
        seed = index & 1023
        for chain, actual in enumerate(values):
            expected = seed + chain * 1024 + iterations * UNROLL * (chain + 1)
            if actual != expected:  # Includes NaN/Inf and exact missing-store sentinels.
                errors += 1
    return dict(observed_sm_ids=sorted(seen), observed_sms=len(seen),
                arithmetic_errors=errors, migrated_threads=migrations,
                invalid_sm_id_threads=invalid_ids, checked_threads=total_threads,
                checked_accumulators=total_threads * CHAINS)


def assess_launch(validation, reported_sms, elapsed_ms, useful_flops):
    valid_time = math.isfinite(elapsed_ms) and elapsed_ms > 0
    return dict(**validation, elapsed_ms=elapsed_ms,
                useful_flops=useful_flops,
                tflops=useful_flops / (elapsed_ms * 1e9) if valid_time else None,
                passed=(valid_time and validation["arithmetic_errors"] == 0 and
                        validation["invalid_sm_id_threads"] == 0 and
                        validation["migrated_threads"] == 0 and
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
        memory, iterations_arg, multiplier = C.c_uint64(), C.c_uint(iterations), C.c_float(1.0)
        output, ptx = C.create_string_buffer(plan["output_bytes"]), C.create_string_buffer(PTX)
        args = (C.c_void_p * 3)(*[C.cast(C.byref(x), C.c_void_p)
                                 for x in (memory, iterations_arg, multiplier)])
        samples, cleanup_errors = [], []
        warmup = None
        try:
            self.call("cuCtxCreate_v2", C.byref(context), 0, device)
            self.call("cuModuleLoadData", C.byref(module), ptx)
            self.call("cuModuleGetFunction", C.byref(function), module, b"sm_fma")
            self.call("cuMemAlloc_v2", C.byref(memory), plan["output_bytes"])
            self.call("cuEventCreate", C.byref(begin), 0)
            self.call("cuEventCreate", C.byref(end), 0)
            for index in range(repeats + 1):
                before = sample_telemetry(metadata["uuid_bytes"]) if telemetry and index else None
                self.call("cuMemsetD8_v2", memory, 0xFF, plan["output_bytes"])
                self.call("cuEventRecord", begin, None)
                self.call("cuLaunchKernel", function, plan["blocks"], 1, 1,
                          THREADS, 1, 1, 0, None, args, None)
                self.call("cuEventRecord", end, None)
                self.call("cuEventSynchronize", end)
                elapsed = C.c_float()
                self.call("cuEventElapsedTime", C.byref(elapsed), begin, end)
                after = sample_telemetry(metadata["uuid_bytes"]) if telemetry and index else None
                self.call("cuMemcpyDtoH_v2", output, memory, plan["output_bytes"])
                validation = validate_output(output.raw, plan["total_threads"], iterations)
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
            # Attempt every cleanup even when an earlier cleanup reports an error.
            for name, handle in (("cuEventDestroy_v2", end), ("cuEventDestroy_v2", begin),
                                 ("cuMemFree_v2", memory), ("cuModuleUnload", module),
                                 ("cuCtxDestroy_v2", context)):
                if handle.value:
                    try:
                        self.call(name, handle)
                    except RuntimeError as error:
                        cleanup_errors.append(str(error))
        passed = (warmup is not None and warmup["passed"] and len(samples) == repeats and
                  all(s["passed"] for s in samples) and not cleanup_errors)
        rates = [s["tflops"] for s in samples if s["passed"]]
        return dict(cuda=metadata, work=plan, warmup=warmup, samples=samples,
                    median_tflops=statistics.median(rates) if passed else None,
                    passed=passed, cleanup_errors=cleanup_errors)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="assigned visible CUDA ordinal")
    parser.add_argument("--execute", action="store_true", help="required opt-in to run kernels")
    parser.add_argument("--iterations", type=int, default=16384)
    parser.add_argument("--repeats", type=int, default=5)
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
                      evidence="fp32_fma_throughput_and_sm_id_execution",
                      source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      ptx_sha256=hashlib.sha256(PTX).hexdigest(),
                      hardware_topology_checked=False,
                      limitations=[
                          "FLOP count includes only FP32 FMA work; event time includes the whole kernel",
                          "No fuse reads, topology changes, clock changes, or physical-SM attestation",
                          "SM IDs may be sparse; preemption/migration makes a launch fail validation",
                          "Telemetry is sampled outside timing and is not a kernel clock integral",
                          "Throughput depends on clocks, power, scheduling and instruction issue policy",
                      ])
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(f"{report['cuda']['device_name']} ({report['cuda']['pci_bus_id']}): "
                  f"{report['cuda']['reported_sms']} reported SMs")
            print(f"Median validated FP32 FMA throughput: {report['median_tflops']} TFLOPS")
            print("PASS" if report["passed"] else "FAIL; use --json for retained sample results")
        return 0 if report["passed"] else 2
    except (OSError, ValueError, RuntimeError) as error:
        print(f"sm_fma_benchmark: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
