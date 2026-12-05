#!/usr/bin/env python3
"""Inspect CMP/GA100 SMs using BAR0 or container-friendly CUDA execution evidence."""

import argparse
import ctypes as C
import datetime
import json
import mmap
import os
from pathlib import Path
import re
import struct
import sys


REGISTERS = {
    "boot": 0x00000000,
    "max_gpcs": 0x00022430,
    "max_tpcs_per_gpc": 0x00022434,
    "gpc_disable": 0x00820350,
    "gpc_defective": 0x008205C4,
    "gpc_status": 0x00820C1C,
    "gpc_ctrl": 0x0082081C,
    "ring_gpcs": 0x00120078,
    "fusectrl": 0x00820000,
    "enable_sw_override": 0x00820040,
    "iff_record": 0x00820050,
    "disable_sw_override": 0x00820084,
    "iff_sw_fusing": 0x00820088,
    "reconfig_plm": 0x008200D8,
    "opt_plm": 0x008200FC,
    "compute_readout": 0x00823818,
}
TPC_REGISTERS = {
    "opt": 0x00820760,
    "ctrl": 0x00820838,
    "status": 0x00820C38,
    "override": 0x00820A40,
}

PTX = b"""
.version 7.0
.target sm_80
.address_size 64
.visible .entry sm_probe(.param .u64 output) {
    .reg .u32 r<10>;
    .reg .u64 d<3>;
    .reg .f32 f;
    .reg .pred p;
    ld.param.u64 d0, [output];
    mov.u32 r0, %ctaid.x;
    mov.u32 r1, %ntid.x;
    mov.u32 r2, %tid.x;
    mad.lo.u32 r3, r0, r1, r2;
    mov.u32 r4, %smid;
    mov.u32 r5, r3;
    mov.u32 r6, 0;
    mov.f32 f, 0f00000000;
loop:
    mad.lo.u32 r5, r5, 1664525, 1013904223;
    add.rn.f32 f, f, 0f3f800000;
    add.u32 r6, r6, 1;
    setp.lt.u32 p, r6, 2048;
    @p bra loop;
    mov.u32 r7, %smid;
    mov.b32 r8, f;
    mul.wide.u32 d1, r3, 16;
    add.u64 d2, d0, d1;
    st.global.v4.u32 [d2], {r4, r7, r5, r8};
    ret;
}
"""


def select_device(bdf):
    root = Path("/sys/bus/pci/devices")
    if bdf:
        if not re.fullmatch(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", bdf):
            raise ValueError("--pci must be a full PCI address, for example 0000:06:00.0")
        paths = [root / bdf.lower()]
    else:
        paths = sorted(root.iterdir())
    matches = []
    for path in paths:
        if (path / "vendor").read_text().strip() == "0x10de" and (
            path / "device"
        ).read_text().strip() in ("0x2082", "0x20c2"):
            matches.append(path)
    if len(matches) != 1:
        raise ValueError("select exactly one CMP 170HX with --pci")
    return matches[0]


def read_topology(device):
    fd = os.open(device / "resource0", os.O_RDONLY | os.O_SYNC)
    try:
        with mmap.mmap(fd, 0x1000000, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ) as bar:
            def read(address):
                value = struct.unpack_from("<I", bar, address)[0]
                if value & 0xFFFF0000 == 0xBADF0000:
                    raise ValueError(f"PRI error at 0x{address:08x}: 0x{value:08x}")
                return value

            regs = {name: read(address) for name, address in REGISTERS.items()}
            if (regs["boot"], regs["max_gpcs"], regs["max_tpcs_per_gpc"]) != (0x170000A1, 8, 8):
                raise ValueError("unexpected GA100 identity or topology scalars")
            tpcs = [
                {name: read(base + 4 * gpc) for name, base in TPC_REGISTERS.items()}
                for gpc in range(8)
            ]
    finally:
        os.close(fd)
    return regs, tpcs


def summarize(regs, tpcs):
    for key in ("gpc_disable", "gpc_defective", "gpc_status", "gpc_ctrl"):
        if not 0 <= regs[key] <= 0xFF:
            raise ValueError(f"invalid {key} mask")
    rows = []
    for gpc, masks in enumerate(tpcs):
        if any(not 0 <= value <= 0xFF for value in masks.values()):
            raise ValueError(f"invalid TPC mask for GPC{gpc}")
        active = not bool(regs["gpc_status"] & (1 << gpc))
        defective = bool(regs["gpc_defective"] & (1 << gpc))
        # A candidate is not proof of recovery; STATUS must actually change at boot.
        candidate = masks["status"] & ~masks["opt"] & ~masks["ctrl"] & 0xFF
        if not active or defective:
            candidate = 0
        rows.append(dict(gpc=gpc, active=active, defective=defective, **masks,
                         candidate=candidate,
                         sms=(8 - masks["status"].bit_count()) * 2 if active else 0))
    return {
        "gpcs": rows,
        "hardware_sms": sum(row["sms"] for row in rows),
        "candidate_extra_sms": sum(row["candidate"].bit_count() * 2 for row in rows),
        "opt_masked_tpcs_in_active_gpcs": sum(
            (row["status"] & row["opt"]).bit_count() for row in rows if row["active"]
        ),
        "active_gpcs": sum(row["active"] for row in rows),
    }


class CUDA:
    def __init__(self):
        self.lib = C.CDLL("libcuda.so.1")
        u32, ptr, u64 = C.c_uint, C.c_void_p, C.c_uint64
        signatures = {
            "cuInit": [u32],
            "cuDeviceGet": [C.POINTER(C.c_int), C.c_int],
            "cuDeviceGetByPCIBusId": [C.POINTER(C.c_int), C.c_char_p],
            "cuDeviceGetName": [C.c_char_p, C.c_int, C.c_int],
            "cuDeviceGetPCIBusId": [C.c_char_p, C.c_int, C.c_int],
            "cuDeviceGetUuid": [ptr, C.c_int],
            "cuDeviceTotalMem_v2": [C.POINTER(C.c_size_t), C.c_int],
            "cuDriverGetVersion": [C.POINTER(C.c_int)],
            "cuDeviceGetAttribute": [C.POINTER(C.c_int), C.c_int, C.c_int],
            "cuCtxCreate_v2": [C.POINTER(ptr), u32, C.c_int],
            "cuCtxDestroy_v2": [ptr],
            "cuModuleLoadData": [C.POINTER(ptr), ptr],
            "cuModuleGetFunction": [C.POINTER(ptr), ptr, C.c_char_p],
            "cuModuleUnload": [ptr],
            "cuMemAlloc_v2": [C.POINTER(u64), C.c_size_t],
            "cuMemFree_v2": [u64],
            "cuMemsetD8_v2": [u64, C.c_ubyte, C.c_size_t],
            "cuLaunchKernel": [ptr, u32, u32, u32, u32, u32, u32, u32, ptr,
                               C.POINTER(ptr), C.POINTER(ptr)],
            "cuCtxSynchronize": [],
            "cuMemcpyDtoH_v2": [ptr, u64, C.c_size_t],
            "cuGetErrorName": [C.c_int, C.POINTER(C.c_char_p)],
        }
        for name, args in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes = args
            function.restype = C.c_int

    def call(self, name, *args):
        code = getattr(self.lib, name)(*args)
        if code:
            error = C.c_char_p()
            self.lib.cuGetErrorName(code, C.byref(error))
            raise RuntimeError(f"{name}: {error.value!r} ({code})")

    def inspect(self, bdf, execute, minimum_rounds=1, ordinal=0,
                skip_module_unload=False, skip_memory_free=False):
        self.call("cuInit", 0)
        device, count, major, minor = (C.c_int() for _ in range(4))
        if bdf is None:
            self.call("cuDeviceGet", C.byref(device), ordinal)
        else:
            self.call("cuDeviceGetByPCIBusId", C.byref(device), bdf.encode())
        for attribute, out in ((16, count), (75, major), (76, minor)):
            self.call("cuDeviceGetAttribute", C.byref(out), attribute, device)
        name, pci, uuid = C.create_string_buffer(256), C.create_string_buffer(32), (C.c_ubyte * 16)()
        total_memory, driver_api = C.c_size_t(), C.c_int()
        self.call("cuDeviceGetName", name, len(name), device)
        self.call("cuDeviceGetPCIBusId", pci, len(pci), device)
        self.call("cuDeviceGetUuid", uuid, device)
        self.call("cuDeviceTotalMem_v2", C.byref(total_memory), device)
        self.call("cuDriverGetVersion", C.byref(driver_api))
        result = {"reported_sms": count.value, "compute_capability": [major.value, minor.value],
                  "device_name": name.value.decode(errors="replace"),
                  "pci_bus_id": pci.value.decode(), "uuid_bytes": bytes(uuid).hex(),
                  "cuda_ordinal": device.value, "total_memory_bytes": total_memory.value,
                  "driver_api_version": driver_api.value}
        if not execute:
            return result
        if (major.value, minor.value) != (8, 0) or not 1 <= count.value <= 128:
            raise ValueError("unexpected CUDA device; execution probe requires GA100")
        context, module, function = (C.c_void_p() for _ in range(3))
        memory = C.c_uint64()
        threads, blocks = 128, count.value * 8
        size = threads * blocks * 16
        output = C.create_string_buffer(size)
        ptx = C.create_string_buffer(PTX)
        mul, add = 1, 0
        for _ in range(2048):
            mul = mul * 1664525 & 0xFFFFFFFF
            add = (add * 1664525 + 1013904223) & 0xFFFFFFFF
        expected_float = struct.unpack("<I", struct.pack("<f", 2048.0))[0]
        seen, errors, rounds = set(), 0, 0
        try:
            self.call("cuCtxCreate_v2", C.byref(context), 0, device)
            self.call("cuModuleLoadData", C.byref(module), ptx)
            self.call("cuModuleGetFunction", C.byref(function), module, b"sm_probe")
            self.call("cuMemAlloc_v2", C.byref(memory), size)
            args = (C.c_void_p * 1)(C.cast(C.byref(memory), C.c_void_p))
            for rounds in range(1, max(8, minimum_rounds) + 1):
                self.call("cuMemsetD8_v2", memory, 0xFF, size)
                self.call("cuLaunchKernel", function, blocks, 1, 1, threads, 1, 1, 0, None, args, None)
                self.call("cuCtxSynchronize")
                self.call("cuMemcpyDtoH_v2", output, memory, size)
                for index, (start, end, checksum, fp) in enumerate(struct.iter_unpack("<IIII", output.raw)):
                    if checksum != (index * mul + add) & 0xFFFFFFFF or fp != expected_float:
                        errors += 1
                    elif start == 0xFFFFFFFF or end == 0xFFFFFFFF:
                        errors += 1
                    else:
                        seen.update((start, end))
                if errors or (len(seen) >= count.value and rounds >= minimum_rounds):
                    break
        finally:
            # A cleanup error must not prevent release of the remaining
            # resources, especially the context owned by this probe.
            try:
                if memory.value and not skip_memory_free:
                    self.call("cuMemFree_v2", memory)
            finally:
                try:
                    if module.value and not skip_module_unload:
                        self.call("cuModuleUnload", module)
                finally:
                    if context.value:
                        self.call("cuCtxDestroy_v2", context)
        result.update(observed_sm_ids=sorted(seen), observed_sms=len(seen),
                     arithmetic_errors=errors, rounds=rounds,
                     checked_threads=rounds * blocks * threads,
                     cleanup_mode=(
                         "context-destroy-only"
                         if skip_memory_free and skip_module_unload
                         else "context-only"
                         if skip_module_unload
                         else "explicit-memory-free-and-module-unload"))
        return result


def cuda_execution_checks(cuda, expected_sms=None):
    """Assess observed execution separately from a driver's advertised SM count."""
    return (cuda.get("observed_sms", 0) == cuda["reported_sms"] and
            cuda.get("observed_sms", 0) > 0 and cuda.get("arithmetic_errors") == 0 and
            (expected_sms is None or cuda["observed_sms"] == expected_sms))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pci", help="PCI address; required if multiple CMP 170HX cards exist")
    parser.add_argument("--cuda-only", action="store_true",
                        help="skip sysfs/BAR0; supports CUDA-enabled containers without root")
    parser.add_argument("--device", type=int, help="visible CUDA ordinal, with --cuda-only (default: 0)")
    parser.add_argument("--execute", action="store_true", help="run a short integer/FP32 execution probe")
    parser.add_argument("--rounds", type=int, default=1, help="minimum execution rounds (1-10000)")
    parser.add_argument("--expect-sm", type=int, help="require this many SMs; does not change topology")
    parser.add_argument("--skip-module-unload", action="store_true",
                        help="diagnostic only: let context destruction clean the module")
    parser.add_argument("--skip-memory-free", action="store_true",
                        help="diagnostic only: let context destruction clean device memory")
    parser.add_argument("--json", action="store_true", help="emit a machine-readable report")
    args = parser.parse_args(argv)
    if not 1 <= args.rounds <= 10000 or (args.rounds != 1 and not args.execute):
        parser.error("--rounds requires --execute and a value from 1 to 10000")
    if args.device is not None and (not args.cuda_only or args.pci or not 0 <= args.device < 1 << 31):
        parser.error("--device requires --cuda-only, a nonnegative signed-32-bit ordinal, and no --pci")
    if args.cuda_only and args.expect_sm is not None and not args.execute:
        parser.error("--cuda-only --expect-sm requires --execute to check observed SMs")
    try:
        if args.cuda_only:
            cuda = CUDA().inspect(
                args.pci, args.execute, args.rounds, args.device or 0,
                args.skip_module_unload, args.skip_memory_free)
            report = {
                "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "evidence": "cuda_execution" if args.execute else "cuda_metadata_only",
                "hardware_topology_checked": False,
                "cuda": cuda, "expected_sms": args.expect_sm,
                "passed": cuda_execution_checks(cuda, args.expect_sm) if args.execute else None,
                "limitations": ["No fuse/topology readback; device metadata comes from the driver",
                                "Observed SM IDs are execution evidence, not a throughput benchmark",
                                "Incomplete coverage can require rerunning on an idle GPU"],
            }
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                print(f"{cuda['device_name']} ({cuda['pci_bus_id']}): CUDA reports {cuda['reported_sms']} SM")
                if args.execute:
                    print(f"Observed {cuda['observed_sms']} SM IDs; "
                          f"{cuda['checked_threads']} threads checked; {cuda['arithmetic_errors']} arithmetic errors")
                    print("PASS (CUDA execution only)" if report["passed"] else "FAIL (coverage, arithmetic, or expected SM mismatch)")
                else:
                    print("Metadata only; no SM execution or hardware topology was checked")
            return 2 if report["passed"] is False else 0
        device = select_device(args.pci)
        # Initialize the driver before accessing BAR0.
        cuda = CUDA().inspect(
            device.name, args.execute, args.rounds,
            skip_module_unload=args.skip_module_unload,
            skip_memory_free=args.skip_memory_free)
        regs, tpcs = read_topology(device)
        report = summarize(regs, tpcs)
        checks = [report["hardware_sms"] == cuda["reported_sms"],
                  report["active_gpcs"] == regs["ring_gpcs"]]
        if args.execute:
            checks.append(cuda_execution_checks(cuda))
        if args.expect_sm is not None:
            checks.append(report["hardware_sms"] == args.expect_sm)
        report.update(pci=device.name, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      registers=regs, cuda=cuda, expected_sms=args.expect_sm, passed=all(checks))
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(f"{device.name}: hardware={report['hardware_sms']} SM, CUDA={cuda['reported_sms']} SM")
            print("GPC active defective OPT  CTRL STATUS OVR  candidate SMs")
            for row in report["gpcs"]:
                print(f"{row['gpc']:3} {str(row['active']):6} {str(row['defective']):9} "
                      f"{row['opt']:02x}   {row['ctrl']:02x}   {row['status']:02x}     "
                      f"{row['override']:02x}   {row['candidate']:02x}        {row['sms']}")
            print(f"Reconfiguration candidates: +{report['candidate_extra_sms']} SM (unproven until applied)")
            print(f"Remaining OPT-masked TPCs in active GPCs: "
                  f"{report['opt_masked_tpcs_in_active_gpcs']} (health unknown)")
            print(f"Software override: EN=0x{regs['enable_sw_override']:x}, "
                  f"DIS_SW_OVR=0x{regs['disable_sw_override']:x}, "
                  f"OPT_PLM=0x{regs['opt_plm']:08x}, "
                  f"IFF_SW_FUSING=0x{regs['iff_sw_fusing']:x}")
            if args.execute:
                print(f"Executed on {cuda['observed_sms']} distinct SM IDs; "
                      f"{cuda['checked_threads']} threads checked; {cuda['arithmetic_errors']} arithmetic errors")
            if args.expect_sm is not None:
                print(f"Expected: {args.expect_sm} SM")
            print("PASS" if report["passed"] else "FAIL (count, coverage, arithmetic, or expected SM mismatch)")
        return 0 if report["passed"] else 2
    except (OSError, ValueError, RuntimeError) as error:
        print(f"sm_probe: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
