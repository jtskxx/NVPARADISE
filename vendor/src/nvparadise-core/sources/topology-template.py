#!/usr/bin/env python3
"""Apply the stable alternate driverless SM124 topology before loading NVIDIA modules."""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
BDF = "0000:06:00.0"
PACKAGE_ROOT = ROOT / "extracted/pkg-120sm-unlock/pkg-120sm-unlock"
PLAN_PATH = ROOT / "tools/pkg120_sm124_gpc7_tpc7_tp5_disabled_v1_plan.py"
REFIRE_PATH = PACKAGE_ROOT / "refire_chain_v9.py"
BOOTER_IMAGE_PATH = PACKAGE_ROOT / "booter_load_580_image.bin"
BOOTER_SIGNATURE_PATH = PACKAGE_ROOT / "booter_load_580_sig.bin"
OUTPUT_ROOT = ROOT / "logs/sm-reconfig/persistent-sm124-pearl"

SCALAR_REGISTERS = (
    ("boot", 0x00000000),
    ("max_gpcs", 0x00022430),
    ("max_tpcs", 0x00022434),
    ("fusectrl", 0x00820000),
    ("fuseaddr", 0x00820004),
    ("fusewdata", 0x0082000C),
    ("iff_record", 0x00820050),
    ("en", 0x00820040),
    ("iff", 0x00820088),
    ("dsov", 0x00820084),
    ("gpc_disable", 0x00820350),
    ("gpc_defective", 0x008205C4),
    ("gpc_status", 0x00820C1C),
    ("gpc_ctrl", 0x0082081C),
    ("packed_pes_disable", 0x00820690),
    ("ring_gpcs", 0x00120078),
)
PER_GPC_REGISTERS = (
    ("pes_status", tuple(0x00820DBC + 4 * gpc for gpc in range(8))),
    ("tpc_opt", tuple(0x00820760 + 4 * gpc for gpc in range(8))),
    ("tpc_ctrl", tuple(0x00820838 + 4 * gpc for gpc in range(8))),
    ("tpc_override", tuple(0x00820A40 + 4 * gpc for gpc in range(8))),
    ("tpc_reconfig", (
        0x00820788, 0x0082078C, 0x00820790, 0x00820794,
        0x00820798, 0x0082079C, 0x00820B94, 0x00820B90)),
    ("tpc_status", tuple(0x00820C38 + 4 * gpc for gpc in range(8))),
)

DEVICE_CONTROL_PREVALUE = 0x2930
DEVICE_CONTROL_WRITE = 0xA930
POST_FLR_QUIET_SECONDS = 0.100
PCI_RESCAN_TIMEOUT_SECONDS = 20
IFF_REQUEST_TIMEOUT_SECONDS = 0.050


class ApplyError(RuntimeError):
    """The SM124 boot boundary differs from the proven sequence."""


def load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ApplyError(f"cannot load module {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_command(command: list[str], *, timeout: int, label: str) -> subprocess.CompletedProcess[str]:
    try:
        completed = subprocess.run(
            command,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ApplyError(f"{label} failed: {error}") from error
    if completed.returncode:
        detail = (completed.stderr or completed.stdout).strip()
        raise ApplyError(f"{label} exited {completed.returncode}: {detail}")
    return completed


def read_text(path: Path) -> str:
    return path.read_text().strip()


def require_pci_device(bdf: str) -> None:
    path = Path(f"/sys/bus/pci/devices/{bdf}")
    if not path.is_dir():
        raise ApplyError(f"PCI device is absent: {bdf}")
    if read_text(path / "vendor") != "0x10de" or read_text(path / "device") != "0x2082":
        raise ApplyError(f"PCI identity is not 10de:2082 at {bdf}")


def restore_pci_command(bdf: str) -> None:
    run_command(
        ["setpci", "-s", bdf, "04.w=0x0006"],
        timeout=10,
        label="PCI Command restore before BAR0",
    )


def require_driverless() -> list[str]:
    modules = read_text(Path("/proc/modules")).splitlines()
    loaded = [line.split()[0] for line in modules if line.startswith(("nvidia", "nouveau"))]
    if loaded:
        raise ApplyError(f"driver is loaded before SM124 boot apply: {loaded}")
    return loaded


def capture_snapshot(bar, plan) -> dict[str, int]:
    snapshot = {name: bar.rd(address) for name, address in SCALAR_REGISTERS}
    for name, addresses in PER_GPC_REGISTERS:
        for gpc, address in enumerate(addresses):
            snapshot[f"{name}_{gpc}"] = bar.rd(address)
    if set(snapshot) != set(plan.DRIVERLESS_OBSERVER_KEYS):
        raise ApplyError("driverless observer key set differs from the plan")
    return snapshot


def is_target_snapshot(snapshot: dict[str, int], plan) -> bool:
    source = (
        snapshot["gpc_disable"],
        snapshot["packed_pes_disable"],
        tuple(snapshot[f"tpc_opt_{gpc}"] for gpc in range(8)),
    )
    status = (
        snapshot["gpc_status"],
        tuple(snapshot[f"tpc_status_{gpc}"] for gpc in range(8)),
        tuple(snapshot[f"pes_status_{gpc}"] for gpc in range(8)),
        snapshot["ring_gpcs"],
    )
    return source == (
        plan.TARGET_GPC_DISABLE,
        plan.TARGET_PACKED_PES_DISABLE,
        plan.TARGET_TPC_OPT,
    ) and status == (
        plan.TARGET_GPC_DISABLE,
        plan.TARGET_DRIVERLESS_TPC_STATUS,
        plan.TARGET_PES_STATUS,
        plan.TARGET_RING_GPCS,
    )


def is_runtime_recoverable_snapshot(snapshot: dict[str, int], plan) -> bool:
    source = (
        snapshot["gpc_disable"],
        snapshot["packed_pes_disable"],
        tuple(snapshot[f"tpc_opt_{gpc}"] for gpc in range(8)),
    )
    if source != (
            plan.TARGET_GPC_DISABLE,
            plan.TARGET_PACKED_PES_DISABLE,
            plan.TARGET_TPC_OPT,
    ):
        return False
    if snapshot["gpc_status"] != plan.TARGET_GPC_DISABLE or snapshot["ring_gpcs"] != plan.TARGET_RING_GPCS:
        return False
    if any(snapshot[f"pes_status_{gpc}"] != 0 for gpc in range(8)):
        return False
    if any(snapshot[f"tpc_ctrl_{gpc}"] != 0 for gpc in range(8)):
        return False
    expected_status = list(plan.TARGET_DRIVERLESS_TPC_STATUS)
    expected_override = [0] * 8
    expected_reconfig = [0] * 8
    for gpc in (4, 5):
        expected_status[gpc] = 1
        expected_reconfig[gpc] = 1
    observed_status = [snapshot[f"tpc_status_{gpc}"] for gpc in range(8)]
    observed_override = [snapshot[f"tpc_override_{gpc}"] for gpc in range(8)]
    observed_reconfig = [snapshot[f"tpc_reconfig_{gpc}"] for gpc in range(8)]
    return (
        observed_status == expected_status and
        observed_override == expected_override and
        observed_reconfig == expected_reconfig
    )


def require_apply_entry(snapshot: dict[str, int], plan) -> bool:
    if is_target_snapshot(snapshot, plan):
        return "exact"
    if is_runtime_recoverable_snapshot(snapshot, plan):
        return "mode1-recoverable"
    expected = {
        "boot": plan.EXPECTED_BOOT,
        "max_gpcs": plan.EXPECTED_MAX_GPCS,
        "max_tpcs": plan.EXPECTED_MAX_TPCS,
        "fusectrl": plan.EXPECTED_FUSECTRL_IDLE,
        "fusewdata": 0,
        "iff_record": plan.EXPECTED_IFF_RECORD,
        "dsov": 0,
        "gpc_defective": plan.GPC_DEFECTIVE,
        "gpc_ctrl": 0,
    }
    errors = [
        f"{key}={snapshot[key]:#x}, expected {value:#x}"
        for key, value in expected.items()
        if snapshot[key] != value
    ]
    if any(snapshot[f"tpc_ctrl_{gpc}"] != 0 for gpc in range(8)):
        errors.append("TPC CTRL is not zero")
    if snapshot["en"] not in (0, 1) or snapshot["iff"] not in (0, 1):
        errors.append("EN/IFF is outside the binary domain")
    if errors:
        raise ApplyError("entry topology is not a valid driverless source: " + "; ".join(errors))
    return "stock"


def stage_window(bar, refire, context, plan) -> list[dict[str, int]]:
    words = list(plan.build_trial_words())

    def land(writes):
        refire.run(
            bar,
            context,
            writes,
            clear_wpr1=False,
            verbose=False,
        )

    land([(plan.EN_SW_OVERRIDE, 1), (0x00820088, 0)])
    for row, value in enumerate(words, start=plan.START_ROW):
        land([
            (0x00820004, row),
            (0x0082000C, value),
            (0x00820088, 1),
        ])

    readback = []
    for row in range(plan.START_ROW, plan.END_ROW + 1):
        land([(0x00820004, row), (0x00820000, 1)])
        readback.append(bar.rd(0x00820008))
    if readback != words:
        raise ApplyError(
            f"staged IFF window does not read back exactly: "
            f"observed={readback!r}, expected={words!r}"
        )
    return readback


def read_device_control(bdf: str) -> int:
    completed = run_command(
        ["setpci", "-s", bdf, "CAP_EXP+08.w"],
        timeout=10,
        label="Device Control read",
    )
    value = completed.stdout.strip()
    if not re.fullmatch(r"^[0-9a-fA-F]{4}$", value):
        raise ApplyError(f"Device Control readback is malformed: {value!r}")
    return int(value, 16)


def pci_remove_rescan_and_restore_command(bdf: str) -> None:
    remove_path = Path(f"/sys/bus/pci/devices/{bdf}/remove")
    rescan_path = Path("/sys/bus/pci/rescan")
    try:
        remove_path.write_text("1\n")
    except OSError as error:
        raise ApplyError(f"PCI remove failed: {error}") from error
    time.sleep(0.100)
    try:
        rescan_path.write_text("1\n")
    except OSError as error:
        raise ApplyError(f"PCI rescan failed: {error}") from error

    deadline = time.monotonic() + PCI_RESCAN_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        try:
            require_pci_device(bdf)
            break
        except ApplyError:
            time.sleep(0.100)
    else:
        raise ApplyError(f"PCI device did not return after rescan: {bdf}")

    run_command(
        ["setpci", "-s", bdf, "04.w=0x0006"],
        timeout=10,
        label="PCI Command restore",
    )


def atomic_json(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    payload = (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()
    with temporary.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pci", default=BDF)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if os.geteuid() != 0:
        raise ApplyError("run as root")

    plan = load_module(PLAN_PATH, "pkg120_sm124_gpc7_tpc7_tp5_disabled_v1_plan")
    refire = load_module(REFIRE_PATH, "refire_chain_v9")
    started_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    require_driverless()
    require_pci_device(args.pci)
    restore_pci_command(args.pci)

    bar, context = refire.prepare(
        args.pci,
        imgpath=str(BOOTER_IMAGE_PATH),
        sigpath=str(BOOTER_SIGNATURE_PATH),
    )
    try:
        entry_snapshot = capture_snapshot(bar, plan)
        entry_mode = require_apply_entry(entry_snapshot, plan)
        already_target = entry_mode != "stock"
        staged_window = [] if already_target else stage_window(bar, refire, context, plan)
    finally:
        bar.mm.close()

    if already_target:
        device_control = {"before": read_device_control(args.pci), "flr": False}
        post_flr_snapshot = entry_snapshot
    else:
        before = read_device_control(args.pci)
        if before != DEVICE_CONTROL_PREVALUE:
            raise ApplyError(f"Device Control prevalue differs: {before:#06x}")
        run_command(
            ["setpci", "-s", args.pci, f"CAP_EXP+08.w=0x{DEVICE_CONTROL_WRITE:04x}"],
            timeout=10,
            label="Device Control FLR",
        )
        time.sleep(POST_FLR_QUIET_SECONDS)
        after = read_device_control(args.pci)
        if after & 0x8000:
            raise ApplyError("Device Control FLR bit did not self-clear")
        pci_remove_rescan_and_restore_command(args.pci)
        require_pci_device(args.pci)

        bar = refire.Bar0(args.pci)
        try:
            post_flr_snapshot = capture_snapshot(bar, plan)
        finally:
            bar.mm.close()
        device_control = {"before": before, "write": DEVICE_CONTROL_WRITE, "after": after, "flr": True}

    plan_classification = plan.classify_driverless_snapshot(post_flr_snapshot)
    runtime_recoverable = is_runtime_recoverable_snapshot(post_flr_snapshot, plan)
    if plan_classification["runtime_permitted"] is not True and not runtime_recoverable:
        raise ApplyError(f"post-FLR topology is not SM124: {plan_classification}")
    classification = {
        "schema": "cmpunlocker.sm124-persistent-boot-apply.classification.v1",
        "driverless_plan_classification": plan_classification,
        "runtime_recoverable": runtime_recoverable,
        "runtime_permitted": True,
        "outcome": (
            "sm124-source-mode1-recoverable" if runtime_recoverable
            else "exact-sm124-driverless"
        ),
    }

    result = {
        "schema": "cmpunlocker.sm124-persistent-boot-apply.v1",
        "started_utc": started_utc,
        "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "boot_id": read_text(Path("/proc/sys/kernel/random/boot_id")),
        "pci": args.pci,
        "entry_mode": entry_mode,
        "already_target": already_target,
        "staged_window": staged_window,
        "device_control": device_control,
        "post_flr_snapshot": post_flr_snapshot,
        "classification": classification,
        "stream_le_u32_sha256": plan.stream_sha256(),
        "passed": True,
    }
    output_path = OUTPUT_ROOT / f"boot-{int(time.time())}.json"
    atomic_json(output_path, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ApplyError as error:
        print(f"apply_sm124_boot: {error}", file=sys.stderr)
        raise SystemExit(1)
