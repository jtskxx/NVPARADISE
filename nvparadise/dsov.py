from __future__ import annotations

import datetime as dt
import fcntl
import mmap
import os
import stat
import struct
import time
from pathlib import Path
from typing import Protocol

from .files import write_json
from .host import HostError, normalize_bdf, pci_memory_decode

# These are the two persistent records proven by the supplied CMP 170HX 10 GB
# validation sequence. They repair the primary and redundant copies of DSOV bit 5. RIR is
# one-way: a programmed record cannot be erased.
RIR_RECORDS = (
    {"name": "primary", "row": 0, "record": 0x0015, "absolute_bit": 5},
    {"name": "redundant", "row": 1, "record": 0x0095, "absolute_bit": 37},
)

FUSECTRL = 0x00820000
FUSEADDR = 0x00820004
FUSERDATA = 0x00820008
FUSEWDATA = 0x0082000C
DEBUGCTRL = 0x00820060
DSOV = 0x00820084
DEBUGCTRL_PLM = 0x008200E0
FUSE_ACCESS_PLM = 0x008200F8

COMMAND_MASK = 0x00000003
ROW_MASK = 0x000001FF
STATE_MASK = 0x001F0000
IDLE_STATE = 4
READ_COMMAND = 1
PROGRAM_COMMAND = 2
RIR_ENABLE = 0x00000002
EXPECTED_FUSECTRL_IDLE = 0xE0040000
EXPECTED_PLM = 0xFFFFFFFF
BAR0_LENGTH = 0x01000000

NVPARADISE_SEQUENCE_SHA256 = (
    "9ababb45ab46313ae701accc416481add997b72466a617941bc3adb1a6463c1f"
)
NVPARADISE_SEQUENCE_SCHEMA = "nvparadise.dsov-sequence-proof.v1"


class RegisterIO(Protocol):
    def read32(self, address: int) -> int: ...

    def write32(self, address: int, value: int) -> None: ...


class MmapRegisterIO:
    def __init__(self, bar: mmap.mmap):
        self.bar = bar

    def read32(self, address: int) -> int:
        return struct.unpack_from("<I", self.bar, address)[0]

    def write32(self, address: int, value: int) -> None:
        struct.pack_into("<I", self.bar, address, value & 0xFFFFFFFF)


def validate_stock_dsov_boundary(registers: dict[str, int]) -> None:
    """Require the immutable pre-clear identity and controller boundary."""
    expected = {
        "boot": 0x170000A1,
        "max_gpcs": 8,
        "max_tpcs": 8,
        "fusectrl": EXPECTED_FUSECTRL_IDLE,
        "dsov": 1,
    }
    errors = [
        f"{name}=0x{registers.get(name, -1):x}, expected 0x{value:x}"
        for name, value in expected.items()
        if registers.get(name) != value
    ]
    if errors:
        raise HostError(
            "GPU does not match the proven stock DSOV=1 boundary: " + "; ".join(errors)
        )


def _field_write(io: RegisterIO, address: int, mask: int, value: int) -> None:
    before = io.read32(address)
    io.write32(address, (before & ~mask) | (value & mask))


def _poll_idle(io: RegisterIO, label: str) -> None:
    deadline = time.monotonic_ns() + 200_000_000
    while True:
        value = io.read32(FUSECTRL)
        command = value & COMMAND_MASK
        state = (value & STATE_MASK) >> 16
        if command == 0 and state == IDLE_STATE:
            return
        if time.monotonic_ns() >= deadline:
            raise HostError(
                f"{label} did not become idle: 0x{value:08x} "
                f"(command={command}, state={state})"
            )
        time.sleep(0.0001)


def _select_row(io: RegisterIO, row: int) -> None:
    _field_write(io, FUSEADDR, ROW_MASK, row)
    observed = io.read32(FUSEADDR) & ROW_MASK
    if observed != row:
        raise HostError(f"RIR selector readback differs: {observed} != {row}")


def _read_row(io: RegisterIO, row: int, label: str) -> int:
    _select_row(io, row)
    _field_write(io, FUSECTRL, COMMAND_MASK, READ_COMMAND)
    _poll_idle(io, f"{label} READ")
    return io.read32(FUSERDATA)


def _read_row_twice(io: RegisterIO, row: int, label: str) -> int:
    first = _read_row(io, row, f"{label} pass 1")
    second = _read_row(io, row, f"{label} pass 2")
    if first != second:
        raise HostError(
            f"{label} returned inconsistent RIR values: 0x{first:08x}, 0x{second:08x}"
        )
    return first


def _program_row(io: RegisterIO, row: int, record: int, label: str) -> None:
    _select_row(io, row)
    io.write32(FUSEWDATA, record)
    _field_write(io, FUSECTRL, COMMAND_MASK, PROGRAM_COMMAND)
    _poll_idle(io, f"{label} PROGRAM")
    verified = _read_row_twice(io, row, f"{label} verification")
    if verified != record:
        raise HostError(
            f"{label} RIR readback differs: 0x{verified:08x}, expected 0x{record:08x}"
        )


def _initial_snapshot(io: RegisterIO) -> dict[str, int]:
    return {
        "fusectrl": io.read32(FUSECTRL),
        "fuseaddr": io.read32(FUSEADDR),
        "debugctrl": io.read32(DEBUGCTRL),
        "debugctrl_plm": io.read32(DEBUGCTRL_PLM),
        "fuse_access_plm": io.read32(FUSE_ACCESS_PLM),
        "dsov": io.read32(DSOV),
    }


def _validate_controller_snapshot(snapshot: dict[str, int]) -> None:
    expected = {
        "fusectrl": EXPECTED_FUSECTRL_IDLE,
        "debugctrl": 0,
        "debugctrl_plm": EXPECTED_PLM,
        "fuse_access_plm": EXPECTED_PLM,
        "dsov": 1,
    }
    errors = [
        f"{name}=0x{snapshot.get(name, -1):08x}, expected 0x{value:08x}"
        for name, value in expected.items()
        if snapshot.get(name) != value
    ]
    if errors:
        raise HostError("DSOV controller preflight failed: " + "; ".join(errors))


def _classify_rows(rows: dict[str, int]) -> str:
    primary = rows["primary"]
    redundant = rows["redundant"]
    primary_expected = RIR_RECORDS[0]["record"]
    redundant_expected = RIR_RECORDS[1]["record"]
    if primary == 0 and redundant == 0:
        return "blank"
    if primary == primary_expected and redundant == 0:
        return "primary-armed"
    if primary == primary_expected and redundant == redundant_expected:
        return "both-armed"
    raise HostError(
        "DSOV RIR rows are neither blank nor an exact resumable NVParadise state: "
        f"row0=0x{primary:08x}, row1=0x{redundant:08x}; refusing a permanent write"
    )


def run_dsov_controller(
    io: RegisterIO,
    *,
    bdf: str,
    execute: bool,
    receipt_path: Path | None = None,
) -> dict:
    """Audit or provision the two validated rows using an already locked BAR."""
    initial = _initial_snapshot(io)
    _validate_controller_snapshot(initial)
    saved_selector = initial["fuseaddr"] & ROW_MASK
    result = {
        "schema": "nvparadise.dsov-provision.v1",
        "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "pci": normalize_bdf(bdf),
        "persistent": True,
        "irreversible": True,
        "nvparadise_validation": {
            "sequence_sha256": NVPARADISE_SEQUENCE_SHA256,
            "proof_schema": NVPARADISE_SEQUENCE_SCHEMA,
        },
        "initial": {name: f"0x{value:08x}" for name, value in initial.items()},
        "rows_before": {},
        "programmed": [],
        "rows_after": {},
        "state_before": None,
        "passed": False,
    }
    operation_complete = False
    primary_error: Exception | None = None
    cleanup_error: Exception | None = None
    try:
        _field_write(io, DEBUGCTRL, RIR_ENABLE, RIR_ENABLE)
        if io.read32(DEBUGCTRL) != RIR_ENABLE:
            raise HostError("RIR window enable readback differs")
        rows_before = {
            record["name"]: _read_row_twice(
                io, int(record["row"]), f"{record['name']} preflight"
            )
            for record in RIR_RECORDS
        }
        result["rows_before"] = {
            name: f"0x{value:08x}" for name, value in rows_before.items()
        }
        result["state_before"] = _classify_rows(rows_before)
        if receipt_path is not None:
            write_json(receipt_path, result)

        if execute:
            for record in RIR_RECORDS:
                name = str(record["name"])
                expected = int(record["record"])
                if rows_before[name] == expected:
                    continue
                _program_row(io, int(record["row"]), expected, name)
                result["programmed"].append(name)
                if receipt_path is not None:
                    write_json(receipt_path, result)

        rows_after = {
            record["name"]: _read_row_twice(
                io, int(record["row"]), f"{record['name']} final"
            )
            for record in RIR_RECORDS
        }
        result["rows_after"] = {
            name: f"0x{value:08x}" for name, value in rows_after.items()
        }
        if execute:
            _classify_rows(rows_after)
            if any(
                rows_after[str(record["name"])] != int(record["record"])
                for record in RIR_RECORDS
            ):
                raise HostError("final DSOV RIR verification is incomplete")
        operation_complete = True
    except Exception as error:
        primary_error = error
        result["error"] = str(error)
    finally:
        try:
            _field_write(io, FUSEADDR, ROW_MASK, saved_selector)
            _field_write(io, DEBUGCTRL, RIR_ENABLE, 0)
            if io.read32(DEBUGCTRL) != 0:
                raise HostError("cleanup left the RIR window enabled")
        except Exception as error:  # retain the original failure when there is one
            cleanup_error = error
        try:
            result["final_dsov"] = f"0x{io.read32(DSOV):08x}"
        except Exception as error:
            if cleanup_error is None:
                cleanup_error = error
            result["final_dsov"] = None
        result["cleanup"] = {
            "passed": cleanup_error is None,
            "error": str(cleanup_error) if cleanup_error is not None else None,
        }
        result["passed"] = operation_complete and cleanup_error is None
        if receipt_path is not None:
            try:
                write_json(receipt_path, result)
            except Exception as error:
                if primary_error is None and cleanup_error is None:
                    primary_error = error
    if primary_error is not None:
        if cleanup_error is not None:
            raise HostError(
                f"DSOV operation failed ({primary_error}); controller cleanup also failed: "
                f"{cleanup_error}"
            ) from primary_error
        raise primary_error
    if cleanup_error is not None:
        raise HostError(
            f"DSOV controller cleanup failed: {cleanup_error}"
        ) from cleanup_error
    return result


def _lock_descriptor(lock_path: Path) -> int:
    descriptor: int | None = None
    try:
        lock_path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(lock_path, flags, 0o600)
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
            raise HostError(f"unsafe DSOV transaction lock metadata: {lock_path}")
        fcntl.flock(descriptor, fcntl.LOCK_EX)
    except OSError as error:
        if descriptor is not None:
            os.close(descriptor)
        raise HostError(
            f"cannot open DSOV transaction lock {lock_path}: {error}"
        ) from error
    except HostError:
        if descriptor is not None:
            os.close(descriptor)
        raise
    return descriptor


def _verify_sysfs_identity(bdf: str, sysfs_root: Path) -> Path:
    device_root = sysfs_root / normalize_bdf(bdf)
    try:
        vendor = (device_root / "vendor").read_text(encoding="ascii").strip().lower()
        device = (device_root / "device").read_text(encoding="ascii").strip().lower()
    except OSError as error:
        raise HostError(f"cannot revalidate PCI identity for {bdf}: {error}") from error
    if vendor != "0x10de" or device != "0x2082":
        raise HostError(
            f"refusing DSOV provisioning on {bdf}: identity is {vendor}:{device}, "
            "expected 0x10de:0x2082"
        )
    driver = device_root / "driver"
    if driver.exists() or driver.is_symlink():
        try:
            driver_name = driver.resolve().name
        except OSError:
            driver_name = "unknown"
        raise HostError(
            f"refusing DSOV provisioning on {bdf}: PCI function is bound to {driver_name}; "
            "it must be unbound"
        )
    return device_root / "resource0"


def access_dsov_rir(
    bdf: str,
    *,
    execute: bool,
    receipt_path: Path | None = None,
    sysfs_root: Path = Path("/sys/bus/pci/devices"),
    lock_path: Path = Path("/run/lock/nvparadise-dsov-rir.lock"),
) -> dict:
    """Open BAR0 under the shared transaction lock and audit/provision DSOV."""
    bdf = normalize_bdf(bdf)
    lock_descriptor = _lock_descriptor(lock_path)
    try:
        with pci_memory_decode(bdf, sysfs_root):
            resource_path = _verify_sysfs_identity(bdf, sysfs_root)
            try:
                resource = os.open(
                    resource_path,
                    os.O_RDWR | os.O_SYNC | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0),
                )
            except OSError as error:
                raise HostError(
                    f"cannot open {bdf} BAR0 for DSOV provisioning: {error}"
                ) from error
            try:
                _verify_sysfs_identity(bdf, sysfs_root)
                resource_info = os.fstat(resource)
                if resource_info.st_size < BAR0_LENGTH:
                    raise HostError(
                        f"{bdf} BAR0 is too small: {resource_info.st_size} bytes, "
                        f"expected at least {BAR0_LENGTH}"
                    )
                with mmap.mmap(
                    resource,
                    BAR0_LENGTH,
                    flags=mmap.MAP_SHARED,
                    prot=mmap.PROT_READ | mmap.PROT_WRITE,
                ) as bar:
                    return run_dsov_controller(
                        MmapRegisterIO(bar),
                        bdf=bdf,
                        execute=execute,
                        receipt_path=receipt_path,
                    )
            except OSError as error:
                raise HostError(
                    f"cannot map {bdf} BAR0 for DSOV provisioning: {error}"
                ) from error
            finally:
                os.close(resource)
    finally:
        os.close(lock_descriptor)
