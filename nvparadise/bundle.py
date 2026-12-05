from __future__ import annotations

import datetime as dt
import importlib.resources as resources
import json
import os
import re
import stat
import tarfile
from pathlib import Path, PurePosixPath

from .constants import (
    CORE_ASSETS,
    CORE_BUNDLE_SHA256,
    HELPER_ASSETS,
    HELPER_BUNDLE_SHA256,
    LOCAL_RUNTIME_ASSETS,
    TARGETS,
    RuntimeAsset,
)
from .files import FileError, atomic_write, read_json, sha256_bytes, sha256_file


class BundleError(RuntimeError):
    pass


RUNTIME_MANIFEST_SCHEMA = "nvparadise.runtime-manifest.v2"
EMBEDDED_RUNTIME_SCHEMA = "nvparadise.embedded-runtime.v1"
EMBEDDED_INSTALL_SCHEMA = "nvparadise.runtime-manifest.v3"

# Earlier archives contain the same runtime assets. Recognize their exact
# pairs only when checking manifests for already-installed v2 runtimes.
PREVIOUS_RUNTIME_BUNDLE_PAIRS = (
    (
        "90f1a5b3a9f27d6e7f33cbfe730d0c4af4c7eecd0b9430e147d04d28c2fa28cf",
        "38f0c32333c39fd361c9e29a0e975859a44904c38585059540d7f3af21a540a5",
    ),
    (
        "67e89405bc1fcb33d067fa8915e93e6014e6c49d4c70475708401909a7ab00ab",
        "90b2930db729d7c2fb258282eb636329e98058afe168fb0b4c1a8ff31a7a0c98",
    ),
)


def _expected_runtime_modes() -> dict[str, int]:
    expected = {
        asset.destination: asset.mode
        for asset in (*CORE_ASSETS, *HELPER_ASSETS)
        if asset.install
    }
    expected.update(
        {f"tools/nvparadise_sm{target}_plan.py": 0o644 for target in TARGETS}
    )
    expected.update({profile.applier: 0o755 for profile in TARGETS.values()})
    expected.update(
        {destination: mode for _, destination, mode in LOCAL_RUNTIME_ASSETS}
    )
    return expected


def _local_runtime_payloads() -> dict[str, tuple[bytes, int]]:
    root = resources.files("nvparadise")
    payloads: dict[str, tuple[bytes, int]] = {}
    for source_name, destination, mode in LOCAL_RUNTIME_ASSETS:
        resource = root
        for part in PurePosixPath(source_name).parts:
            resource = resource.joinpath(part)
        try:
            payload = resource.read_bytes()
        except (FileNotFoundError, OSError) as error:
            raise BundleError(
                f"cannot read NVParadise runtime asset {source_name}: {error}"
            ) from error
        payloads[destination] = (payload, mode)
    return payloads


def _prepare_install_directories(install_root: Path) -> None:
    directories = {install_root}
    for relative_name in _expected_runtime_modes():
        parent = (install_root / relative_name).parent
        while parent != install_root:
            directories.add(parent)
            parent = parent.parent
    for directory in sorted(directories, key=lambda item: len(item.parts)):
        if directory.is_symlink():
            raise BundleError(f"refusing symlinked runtime directory: {directory}")
        directory.mkdir(mode=0o755, parents=True, exist_ok=True)
        if not directory.is_dir():
            raise BundleError(f"runtime directory is not a directory: {directory}")
        info = directory.stat()
        if os.geteuid() == 0 and info.st_uid != 0:
            raise BundleError(f"runtime directory is not owned by root: {directory}")
        os.chmod(directory, 0o755)


def _normal_name(name: str) -> str:
    while name.startswith("./"):
        name = name[2:]
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise BundleError(f"unsafe archive member: {name!r}")
    return str(path)


def _read_assets(archive: Path, assets: tuple[RuntimeAsset, ...]) -> dict[str, bytes]:
    if not archive.is_file():
        raise BundleError(f"archive not found: {archive}")
    wanted = {(asset.size, asset.sha256): asset for asset in assets}
    if len(wanted) != len(assets):
        raise BundleError("runtime asset identities must be unique")
    found: dict[str, bytes] = {}
    try:
        bundle = tarfile.open(archive, "r:gz")
    except (OSError, tarfile.TarError) as error:
        raise BundleError(f"cannot open runtime archive {archive}: {error}") from error
    with bundle:
        for member in bundle:
            name = _normal_name(member.name)
            candidates = tuple(asset for asset in assets if asset.size == member.size)
            if not candidates:
                continue
            if not member.isfile() or member.issym() or member.islnk():
                continue
            source = bundle.extractfile(member)
            if source is None:
                raise BundleError(f"cannot read archive member: {name}")
            payload = source.read(member.size + 1)
            if len(payload) != member.size:
                raise BundleError(f"short or oversized read for archive member: {name}")
            actual = sha256_bytes(payload)
            asset = wanted.get((member.size, actual))
            if asset is None:
                continue
            if asset.key in found:
                raise BundleError(f"duplicate runtime asset: {asset.key}")
            found[asset.key] = payload
    missing = sorted(asset.key for asset in assets if asset.key not in found)
    if missing:
        raise BundleError(
            f"archive is missing required runtime assets: {', '.join(missing)}"
        )
    return found


def _replace_assignment(text: str, name: str, expression: str) -> str:
    text, count = re.subn(
        rf"(?m)^{re.escape(name)}\s*=.*$",
        f"{name} = {expression}",
        text,
        count=1,
    )
    if count != 1:
        raise BundleError(
            f"NVParadise topology template has no unique {name} assignment"
        )
    return text


def _derive_applier(template: bytes, target: int) -> bytes:
    try:
        text = template.decode("utf-8")
    except UnicodeDecodeError as error:
        raise BundleError("NVParadise topology template is not UTF-8") from error
    assignments = {
        "PACKAGE_ROOT": 'ROOT / "runtime/nvparadise_helper"',
        "PLAN_PATH": f'ROOT / "tools/nvparadise_sm{target}_plan.py"',
        "REFIRE_PATH": 'PACKAGE_ROOT / "nvparadise_refire.py"',
        "BOOTER_IMAGE_PATH": 'PACKAGE_ROOT / "nvparadise_booter_image.bin"',
        "BOOTER_SIGNATURE_PATH": 'PACKAGE_ROOT / "nvparadise_booter_signature.bin"',
        "OUTPUT_ROOT": f'ROOT / "logs/nvparadise/sm{target}"',
    }
    for name, expression in assignments.items():
        text = _replace_assignment(text, name, expression)

    module_loads = (
        (
            r'plan\s*=\s*load_module\(PLAN_PATH,\s*"[^"]+"\)',
            f'plan = load_module(PLAN_PATH, "nvparadise_sm{target}_plan")',
        ),
        (
            r'refire\s*=\s*load_module\(REFIRE_PATH,\s*"[^"]+"\)',
            'refire = load_module(REFIRE_PATH, "nvparadise_refire")',
        ),
    )
    for pattern, replacement in module_loads:
        text, count = re.subn(pattern, replacement, text, count=1)
        if count != 1:
            raise BundleError(
                "NVParadise topology template has an unexpected module loader"
            )

    # HiveOS images do not consistently ship pciutils/setpci.  Use the
    # kernel's bounded PCI configuration resource directly so the boot path is
    # self-contained and every write has an in-process readback.
    import_marker = "import subprocess\n"
    if text.count(import_marker) != 1:
        raise BundleError("NVParadise topology template has unexpected imports")
    text = text.replace(
        import_marker,
        "import errno\nimport fcntl\nimport stat\nimport struct\n" + import_marker,
        1,
    )

    old_pci_command = """def restore_pci_command(bdf: str) -> None:
    run_command(
        ["setpci", "-s", bdf, "04.w=0x0006"],
        timeout=10,
        label="PCI Command restore before BAR0",
    )
"""
    new_pci_command = """def pci_config_path(bdf: str) -> Path:
    return Path(f"/sys/bus/pci/devices/{bdf}/config")


def read_pci_config(bdf: str, offset: int, size: int, label: str) -> bytes:
    if size not in (1, 2) or offset < 0 or offset + size > 0x1000:
        raise ApplyError(f"{label} requested an invalid PCI configuration range")
    require_pci_device(bdf)
    descriptor = None
    try:
        flags = os.O_RDONLY | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(pci_config_path(bdf), flags)
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != 0:
            raise ApplyError(f"{label} opened an unsafe PCI configuration resource")
        payload = os.pread(descriptor, size, offset)
    except OSError as error:
        raise ApplyError(f"{label} failed: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if len(payload) != size:
        raise ApplyError(f"{label} returned a short PCI configuration read")
    return payload


def read_pci_config_u8(bdf: str, offset: int, label: str) -> int:
    return read_pci_config(bdf, offset, 1, label)[0]


def read_pci_config_u16(bdf: str, offset: int, label: str) -> int:
    return struct.unpack("<H", read_pci_config(bdf, offset, 2, label))[0]


def write_pci_config_u16(
    bdf: str,
    offset: int,
    value: int,
    label: str,
    *,
    verify: bool = True,
) -> None:
    if offset < 0 or offset + 2 > 0x1000 or not 0 <= value <= 0xFFFF:
        raise ApplyError(f"{label} requested an invalid PCI configuration write")
    require_driverless()
    require_pci_device(bdf)
    descriptor = None
    try:
        flags = os.O_RDWR | os.O_SYNC | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(pci_config_path(bdf), flags)
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != 0:
            raise ApplyError(f"{label} opened an unsafe PCI configuration resource")
        written = os.pwrite(descriptor, struct.pack("<H", value), offset)
        if written != 2:
            raise ApplyError(f"{label} returned a short PCI configuration write")
        if verify:
            payload = os.pread(descriptor, 2, offset)
            observed = struct.unpack("<H", payload)[0] if len(payload) == 2 else -1
            if observed != value:
                raise ApplyError(
                    f"{label} readback differs: "
                    f"{observed & 0xffff:#06x}, expected {value:#06x}"
                )
    except OSError as error:
        raise ApplyError(f"{label} failed: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)


def pcie_capability_offset(bdf: str) -> int:
    status = read_pci_config_u16(bdf, 0x06, "PCI Status read")
    if status == 0xFFFF or not status & 0x0010:
        raise ApplyError("PCI Express capability list is unavailable")
    pointer = read_pci_config_u8(bdf, 0x34, "PCI capability pointer read") & 0xFC
    visited = set()
    while pointer:
        if pointer < 0x40 or pointer > 0xFC or pointer in visited:
            raise ApplyError(f"PCI capability list is malformed at {pointer:#04x}")
        visited.add(pointer)
        capability_id = read_pci_config_u8(
            bdf, pointer, "PCI capability identifier read"
        )
        next_pointer = read_pci_config_u8(
            bdf, pointer + 1, "PCI capability next-pointer read"
        ) & 0xFC
        if capability_id == 0x10:
            return pointer
        pointer = next_pointer
    raise ApplyError("PCI Express capability was not found")


def restore_pci_command(bdf: str) -> None:
    write_pci_config_u16(
        bdf, 0x04, 0x0006, "PCI Command restore before BAR0"
    )
"""
    if text.count(old_pci_command) != 1:
        raise BundleError(
            "NVParadise topology template has an unexpected PCI command helper"
        )
    text = text.replace(old_pci_command, new_pci_command, 1)

    capture_marker = "\n\ndef capture_snapshot(bar, plan) -> dict[str, int]:\n"
    if text.count(capture_marker) != 1:
        raise BundleError(
            "NVParadise topology template has an unexpected snapshot helper"
        )
    i1500_helper = """

def close_i1500_gate(bar) -> dict[str, int | bool]:
    boot = bar.rd(0x00000000)
    if boot == 0xFFFFFFFF or boot & 0xFFFF0000 == 0xBADF0000:
        raise ApplyError(
            f"BAR0 is inaccessible while securing IEEE-1500: boot={boot:#010x}"
        )
    address = 0x009A3C80
    opened = 0xFFFFFFFF
    closed = 0xFFFFFFCF
    before = bar.rd(address)
    if before & 0xFFFF0000 == 0xBADF0000:
        raise ApplyError(f"IEEE-1500 gate returned a PRI error: {before:#010x}")
    changed = before == opened
    if changed:
        bar.wr(address, closed)
    after = bar.rd(address)
    if changed and after != closed:
        raise ApplyError(
            f"IEEE-1500 gate close did not read back: "
            f"{after:#010x}, expected {closed:#010x}"
        )
    return {"before": before, "after": after, "changed": changed}


def apply_package_tpc_recovery(bar) -> dict:
    reconfig_addresses = (
        0x00820788, 0x0082078C, 0x00820790, 0x00820794,
        0x00820798, 0x0082079C, 0x00820B94, 0x00820B90,
    )
    status_addresses = tuple(0x00820C38 + 4 * gpc for gpc in range(8))
    opt_addresses = tuple(0x00820760 + 4 * gpc for gpc in range(8))
    override_addresses = tuple(0x00820A40 + 4 * gpc for gpc in range(8))

    before = [bar.rd(address) for address in status_addresses]
    opt = [bar.rd(address) for address in opt_addresses]
    reconfig = [bar.rd(address) for address in reconfig_addresses]
    override = [bar.rd(address) for address in override_addresses]
    observed = [*before, *opt, *reconfig, *override]
    if any(value & 0xFFFF0000 == 0xBADF0000 for value in observed):
        raise ApplyError("package TPC recovery returned a PRI decode sentinel")
    if any(not 0 <= value <= 0xFF for value in observed):
        raise ApplyError("package TPC recovery observed a non-8-bit topology value")

    recovery = [reconfig[gpc] & ~opt[gpc] & 0xFF for gpc in range(8)]
    writes = []
    for gpc in range(6):
        if recovery[gpc]:
            value = override[gpc] | recovery[gpc]
            bar.wr(override_addresses[gpc], value)
            writes.append({
                "gpc": gpc,
                "address": override_addresses[gpc],
                "value": value,
            })
    union67 = recovery[6] | recovery[7]
    if union67:
        for gpc in (6, 7):
            value = override[gpc] | union67
            bar.wr(override_addresses[gpc], value)
            writes.append({
                "gpc": gpc,
                "address": override_addresses[gpc],
                "value": value,
            })

    after = [bar.rd(address) for address in status_addresses]
    expected = [before[gpc] & ~recovery[gpc] for gpc in range(6)]
    expected.extend((
        before[6] & ~(union67 & ~opt[6]),
        before[7] & ~(union67 & ~opt[7]),
    ))
    if after != expected:
        for gpc in range(8):
            bar.wr(override_addresses[gpc], override[gpc])
        restored = [bar.rd(address) for address in status_addresses]
        raise ApplyError(
            "package TPC recovery verification failed and overrides were restored: "
            f"observed={after!r}, expected={expected!r}, restored={restored!r}"
        )
    return {
        "formula": "RECONFIG & ~OPT_DISABLE",
        "reconfig": reconfig,
        "opt": opt,
        "recovery": recovery,
        "gpc67_union": union67,
        "status_before": before,
        "status_after": after,
        "writes": writes,
    }
"""
    text = text.replace(capture_marker, i1500_helper + capture_marker, 1)

    old_device_control = """def read_device_control(bdf: str) -> int:
    completed = run_command(
        ["setpci", "-s", bdf, "CAP_EXP+08.w"],
        timeout=10,
        label="Device Control read",
    )
    value = completed.stdout.strip()
    if not re.fullmatch(r"^[0-9a-fA-F]{4}$", value):
        raise ApplyError(f"Device Control readback is malformed: {value!r}")
    return int(value, 16)
"""
    new_device_control = """def read_device_control(bdf: str) -> int:
    return read_pci_config_u16(
        bdf,
        pcie_capability_offset(bdf) + 0x08,
        "Device Control read",
    )
"""
    if text.count(old_device_control) != 1:
        raise BundleError(
            "NVParadise topology template has an unexpected Device Control helper"
        )
    text = text.replace(old_device_control, new_device_control, 1)

    rescan_restore = """    run_command(
        ["setpci", "-s", bdf, "04.w=0x0006"],
        timeout=10,
        label="PCI Command restore",
    )
"""
    if text.count(rescan_restore) != 1:
        raise BundleError(
            "NVParadise topology template has an unexpected rescan restore"
        )
    text = text.replace(
        rescan_restore,
        '    write_pci_config_u16(bdf, 0x04, 0x0006, "PCI Command restore")\n',
        1,
    )

    old_remove_rescan = """def pci_remove_rescan_and_restore_command(bdf: str) -> None:
    remove_path = Path(f"/sys/bus/pci/devices/{bdf}/remove")
    rescan_path = Path("/sys/bus/pci/rescan")
    try:
        remove_path.write_text("1\\n")
    except OSError as error:
        raise ApplyError(f"PCI remove failed: {error}") from error
    time.sleep(0.100)
    try:
        rescan_path.write_text("1\\n")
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

    write_pci_config_u16(bdf, 0x04, 0x0006, "PCI Command restore")
"""
    new_remove_rescan = """def pci_remove_rescan_and_restore_command(bdf: str) -> None:
    device_path = Path(f"/sys/bus/pci/devices/{bdf}")
    remove_path = device_path / "remove"
    rescan_path = Path("/sys/bus/pci/rescan")
    remove_enodev = None
    try:
        remove_path.write_text("1\\n")
    except OSError as error:
        # sysfs can return ENODEV after the remove store has already committed.
        # Treat it as success only after the exact BDF has disappeared.
        if error.errno != errno.ENODEV:
            raise ApplyError(f"PCI remove failed: {error}") from error
        remove_enodev = error

    removal_deadline = time.monotonic() + 5.0
    while device_path.exists() and time.monotonic() < removal_deadline:
        time.sleep(0.050)
    if device_path.exists():
        detail = f": {remove_enodev}" if remove_enodev is not None else ""
        raise ApplyError(f"PCI device remained present after remove{detail}")

    try:
        rescan_path.write_text("1\\n")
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

    write_pci_config_u16(bdf, 0x04, 0x0006, "PCI Command restore")
"""
    if text.count(old_remove_rescan) != 1:
        raise BundleError(
            "NVParadise topology template has an unexpected PCI remove helper"
        )
    text = text.replace(old_remove_rescan, new_remove_rescan, 1)

    flr_write = """        run_command(
            ["setpci", "-s", args.pci, f"CAP_EXP+08.w=0x{DEVICE_CONTROL_WRITE:04x}"],
            timeout=10,
            label="Device Control FLR",
        )
"""
    if text.count(flr_write) != 1:
        raise BundleError("NVParadise topology template has an unexpected FLR write")
    text = text.replace(
        flr_write,
        """        write_pci_config_u16(
            args.pci,
            pcie_capability_offset(args.pci) + 0x08,
            flr_write,
            "Device Control FLR",
            verify=False,
        )
""",
        1,
    )

    # Device Control policy bits are platform-owned.  The package capture used
    # 0x2930, while Hive kernels can legitimately leave No-Snoop disabled and
    # expose 0x2130.  Preserve every current bit and add only the FLR request;
    # exact topology validation after the reset remains the safety boundary.
    old_flr_prevalue = """        before = read_device_control(args.pci)
        if before != DEVICE_CONTROL_PREVALUE:
            raise ApplyError(f"Device Control prevalue differs: {before:#06x}")
        write_pci_config_u16(
"""
    new_flr_prevalue = """        before = read_device_control(args.pci)
        if before == 0xFFFF:
            raise ApplyError("Device Control is inaccessible before FLR")
        if before & 0x8000:
            raise ApplyError(
                f"Device Control FLR is already pending: {before:#06x}"
            )
        flr_write = before | 0x8000
        write_pci_config_u16(
"""
    if text.count(old_flr_prevalue) != 1:
        raise BundleError(
            "NVParadise topology template has an unexpected FLR prevalue gate"
        )
    text = text.replace(old_flr_prevalue, new_flr_prevalue, 1)
    old_device_control_receipt = (
        '        device_control = {"before": before, "write": '
        'DEVICE_CONTROL_WRITE, "after": after, "flr": True}\n'
    )
    new_device_control_receipt = (
        '        device_control = {"before": before, "write": '
        'flr_write, "after": after, "flr": True}\n'
    )
    if text.count(old_device_control_receipt) != 1:
        raise BundleError("NVParadise topology template has an unexpected FLR receipt")
    text = text.replace(old_device_control_receipt, new_device_control_receipt, 1)

    # A cold CMP 170HX can expose 0 in the pre-initialization GPC-defective
    # shadow even though the same register becomes the proven 0x80 value after
    # the topology FLR.  This is an entry-only allowance: the plan's strict
    # post-FLR classifier below is deliberately left unchanged.
    expected_gpc_line = '        "gpc_defective": plan.GPC_DEFECTIVE,\n'
    if text.count(expected_gpc_line) != 1:
        raise BundleError(
            "NVParadise topology template has an unexpected GPC entry boundary"
        )
    text = text.replace(expected_gpc_line, "", 1)
    tpc_boundary = (
        '    ]\n    if any(snapshot[f"tpc_ctrl_{gpc}"] != 0 for gpc in range(8)):\n'
    )
    if text.count(tpc_boundary) != 1:
        raise BundleError(
            "NVParadise topology template has an unexpected TPC entry boundary"
        )
    text = text.replace(
        tpc_boundary,
        (
            "    ]\n"
            '    if not 0 <= snapshot["gpc_defective"] <= 0xFF:\n'
            "        errors.append(\n"
            "            f\"gpc_defective={snapshot['gpc_defective']:#x}, \"\n"
            '            "expected an 8-bit per-die GPC shadow"\n'
            "        )\n"
            '    if any(snapshot[f"tpc_ctrl_{gpc}"] != 0 for gpc in range(8)):\n'
        ),
        1,
    )

    # The topology stream must be staged through the signed writer before the
    # first topology FLR in a physical-power cycle. Use only the exact audited
    # package stream and only on its proven source topology. Deriving a stream
    # from a requested SM count is unsafe: register readback alone does not
    # prove that GSP, CUDA, or a sustained workload can initialize it.
    old_stage_window = """def stage_window(bar, refire, context, plan) -> list[dict[str, int]]:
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
"""
    new_stage_window = """def permute_gpc_mask(value: int, permutation: tuple[int, ...]) -> int:
    return sum(
        ((value >> source) & 1) << destination
        for source, destination in enumerate(permutation)
    )


def permute_packed_pes(value: int, permutation: tuple[int, ...]) -> int:
    return sum(
        ((value >> (3 * source)) & 0x7) << (3 * destination)
        for source, destination in enumerate(permutation)
    )


def permute_gpc_values(values, permutation: tuple[int, ...]) -> list[int]:
    if len(values) != 8:
        raise ApplyError("GPC vector must contain exactly eight values")
    result = [0] * 8
    for source, destination in enumerate(permutation):
        result[destination] = values[source]
    return result


def gpc_fingerprints(
        *, gpc_disable: int, packed_pes_disable: int, tpc_opt, tpc_reconfig
):
    return tuple(
        (
            (gpc_disable >> gpc) & 1,
            (packed_pes_disable >> (3 * gpc)) & 0x7,
            tpc_opt[gpc],
            tpc_reconfig[gpc],
        )
        for gpc in range(8)
    )


def derive_exact_gpc_permutations(
        entry_snapshot: dict[str, int], *, gpc_defective: int,
        gpc_disable: int, packed_pes_disable: int, tpc_opt, tpc_reconfig
):
    reference = gpc_fingerprints(
        gpc_disable=gpc_disable,
        packed_pes_disable=packed_pes_disable,
        tpc_opt=tuple(tpc_opt),
        tpc_reconfig=tuple(tpc_reconfig),
    )
    observed = gpc_fingerprints(
        gpc_disable=entry_snapshot["gpc_disable"],
        packed_pes_disable=entry_snapshot["packed_pes_disable"],
        tpc_opt=tuple(entry_snapshot[f"tpc_opt_{gpc}"] for gpc in range(8)),
        tpc_reconfig=tuple(
            entry_snapshot.get(f"tpc_reconfig_{gpc}", 0) for gpc in range(8)
        ),
    )
    if sorted(reference) != sorted(observed):
        return None

    observed_defective_mask = entry_snapshot["gpc_defective"]
    if not 0 <= observed_defective_mask <= 0xFF:
        return None
    reference_defective = tuple(
        gpc for gpc in range(8) if gpc_defective & (1 << gpc)
    )
    observed_defective = tuple(
        gpc for gpc in range(8)
        if observed_defective_mask & (1 << gpc)
    )
    if len(reference_defective) != 1 or len(observed_defective) > 1:
        return None
    fixed = {}
    if observed_defective:
        source = reference_defective[0]
        destination = observed_defective[0]
        if reference[source] != observed[destination]:
            return None
        fixed[source] = destination

    permutations = []

    def visit(source: int, permutation: list[int], used: set[int]) -> None:
        if source == 8:
            permutations.append(tuple(permutation))
            return
        if source in fixed:
            destinations = (fixed[source],)
        else:
            destinations = tuple(
                destination for destination in range(8)
                if destination not in used
                and destination not in fixed.values()
                and observed[destination] == reference[source]
            )
        for destination in destinations:
            if destination in used or observed[destination] != reference[source]:
                continue
            visit(source + 1, [*permutation, destination], used | {destination})

    visit(0, [], set())
    return tuple(permutations) if permutations else None


def derive_exact_gpc_permutation(
        entry_snapshot: dict[str, int], *, gpc_defective: int,
        gpc_disable: int, packed_pes_disable: int, tpc_opt, tpc_reconfig
):
    permutations = derive_exact_gpc_permutations(
        entry_snapshot,
        gpc_defective=gpc_defective,
        gpc_disable=gpc_disable,
        packed_pes_disable=packed_pes_disable,
        tpc_opt=tpc_opt,
        tpc_reconfig=tpc_reconfig,
    )
    if permutations is None:
        return None
    return permutations[0], len(permutations)


def derive_card_variants(entry_snapshot: dict[str, int], plan) -> list[dict]:
    entry_gpc = entry_snapshot["gpc_disable"]
    entry_pes = entry_snapshot["packed_pes_disable"]
    entry_tpc = tuple(entry_snapshot[f"tpc_opt_{gpc}"] for gpc in range(8))
    entry_reconfig = tuple(
        entry_snapshot.get(f"tpc_reconfig_{gpc}", 0) for gpc in range(8)
    )
    if not 0 <= entry_gpc <= 0xFF:
        raise ApplyError("entry GPC source is outside the 8-bit domain")
    if not 0 <= entry_pes <= 0xFFFFFF:
        raise ApplyError("entry PES source is outside the 24-bit domain")
    if any(not 0 <= mask <= 0xFF for mask in entry_tpc):
        raise ApplyError("entry TPC source contains a value outside the 8-bit domain")
    if any(not 0 <= mask <= 0xFF for mask in entry_reconfig):
        raise ApplyError("entry TPC RECONFIG source contains a value outside the 8-bit domain")

    permutations = None
    package_reference_entry = derive_exact_gpc_permutations(
        entry_snapshot,
        gpc_defective=0x80,
        gpc_disable=0x85,
        packed_pes_disable=0x00E001C7,
        tpc_opt=(0xFF, 0x01, 0xFF, 0x01, 0x00, 0x00, 0x01, 0xFF),
        tpc_reconfig=(0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x00, 0x00),
    )
    if package_reference_entry is not None:
        permutations = package_reference_entry
    elif (
        hasattr(plan, "GPC_DEFECTIVE") and
        hasattr(plan, "ENTRY_GPC_DISABLE") and
        hasattr(plan, "ENTRY_PACKED_PES_DISABLE") and
        hasattr(plan, "ENTRY_TPC_OPT") and
        hasattr(plan, "ENTRY_TPC_RECONFIG")
    ):
        permutations = derive_exact_gpc_permutations(
            entry_snapshot,
            gpc_defective=plan.GPC_DEFECTIVE,
            gpc_disable=plan.ENTRY_GPC_DISABLE,
            packed_pes_disable=plan.ENTRY_PACKED_PES_DISABLE,
            tpc_opt=plan.ENTRY_TPC_OPT,
            tpc_reconfig=plan.ENTRY_TPC_RECONFIG,
        )

    if permutations is None:
        raise ApplyError(
            "this GPU source topology does not match an audited NVParadise package "
            f"entry for {plan.EXPECTED_RUNTIME_SMS} SM; no synthesized stream was applied"
        )

    # Equivalent source permutations can collapse to the same target register
    # tuple.  Keep only materially distinct audited targets.  The canonical
    # greedy mapping remains variant zero for backwards compatibility; all
    # remaining variants are stable in lexicographic permutation order.
    variants = []
    signatures = set()
    for permutation in permutations:
        target = card_target_from_permutation(
            entry_snapshot,
            plan,
            (permutation, len(permutations)),
            source_state="package-source",
        )
        signature = (
            target["gpc_disable"],
            target["packed_pes_disable"],
            tuple(target["tpc_opt"]),
            tuple(target["pes_status"]),
        )
        if signature in signatures:
            continue
        signatures.add(signature)
        variants.append(target)

    catalog = []
    for index, target in enumerate(variants):
        target["mapping_variant"] = index
        target["unique_topology_variants"] = len(variants)
        catalog.append({
            "mapping_variant": index,
            "profile": target["profile"],
            "gpc_permutation": list(target["gpc_permutation"]),
            "gpc_disable": target["gpc_disable"],
            "tpc_opt": list(target["tpc_opt"]),
            "disabled_tpcs_by_gpc": [
                8 if target["gpc_disable"] & (1 << gpc)
                else target["tpc_opt"][gpc].bit_count()
                for gpc in range(8)
            ],
        })
    for target in variants:
        target["variant_catalog"] = catalog
    return variants


def derive_card_target(
        entry_snapshot: dict[str, int], plan, mapping_variant: int = 0
) -> dict:
    if type(mapping_variant) is not int or mapping_variant < 0:
        raise ApplyError("mapping variant must be a non-negative integer")
    variants = derive_card_variants(entry_snapshot, plan)
    if mapping_variant >= len(variants):
        raise ApplyError(
            f"mapping variant {mapping_variant} is unavailable; "
            f"this die has {len(variants)} distinct audited target mapping(s)"
        )
    return variants[mapping_variant]


def card_target_from_permutation(
        entry_snapshot: dict[str, int], plan, matched, *, source_state: str
) -> dict:
    permutation, equivalent_permutations = matched
    identity = permutation == tuple(range(8))
    profile_name = (
        "package-reference"
        if identity
        else "package-isomorphic-" + "".join(map(str, permutation))
    )
    return {
            "schema": "nvparadise.card-target.v1",
            "mode": "audited-package-stream",
            "profile": profile_name,
            "source_state": source_state,
            "gpc_permutation": list(permutation),
            "mapping_policy": (
                "defect-shadow-then-stable-order"
                if entry_snapshot["gpc_defective"]
                else "stable-order-within-identical-signatures"
            ),
            "equivalent_permutations": equivalent_permutations,
            "gpc_defective_shadow": entry_snapshot["gpc_defective"],
            "defective_mapping": (
                "single-bit-shadow-tie-break"
                if entry_snapshot["gpc_defective"]
                else "zero-shadow-structural-equivalence"
            ),
            "gpc_disable": permute_gpc_mask(
                plan.TARGET_GPC_DISABLE, permutation
            ),
            "packed_pes_disable": permute_packed_pes(
                plan.TARGET_PACKED_PES_DISABLE, permutation
            ),
            "tpc_opt": permute_gpc_values(plan.TARGET_TPC_OPT, permutation),
            "ring_gpcs": plan.TARGET_RING_GPCS,
            "pes_status": permute_gpc_values(plan.TARGET_PES_STATUS, permutation),
            "expected_runtime_sms": plan.EXPECTED_RUNTIME_SMS,
    }


def derive_applied_card_target(
        entry_snapshot: dict[str, int], plan, mapping_variant: int = 0
):
    if not hasattr(plan, "ENTRY_TPC_RECONFIG"):
        return None
    matched = None
    for reference_reconfig in (plan.ENTRY_TPC_RECONFIG, (0,) * 8):
        matched = derive_exact_gpc_permutation(
            entry_snapshot,
            gpc_defective=plan.GPC_DEFECTIVE,
            gpc_disable=plan.TARGET_GPC_DISABLE,
            packed_pes_disable=plan.TARGET_PACKED_PES_DISABLE,
            tpc_opt=plan.TARGET_TPC_OPT,
            tpc_reconfig=reference_reconfig,
        )
        if matched is not None:
            break
    if matched is None:
        return None
    target = card_target_from_permutation(
        entry_snapshot, plan, matched, source_state="already-applied-target"
    )
    target["mapping_variant"] = mapping_variant
    candidates = adaptive_recovery_candidates(entry_snapshot, plan, target)
    if candidates is None:
        return None
    target["recovery_candidates"] = candidates
    return target


def build_adaptive_words(
        entry_snapshot: dict[str, int], plan, mapping_variant: int = 0
) -> tuple[list[int], list[dict[str, int]], dict]:
    target = derive_card_target(entry_snapshot, plan, mapping_variant)
    if target["mode"] == "audited-package-stream":
        reference_words = list(plan.build_trial_words())
        if len(reference_words) != 20:
            raise ApplyError("audited package stream must contain exactly ten records")
        permutation = tuple(target["gpc_permutation"])
        words = []
        records = []
        for index in range(10):
            opcode, address = plan.decode_direct_header(reference_words[2 * index])
            if opcode != plan.DIRECT_WRITE_OPCODE:
                raise ApplyError(f"reference record {index} has an invalid opcode")
            value = reference_words[2 * index + 1]
            if address == plan.EN_SW_OVERRIDE:
                if value != 1:
                    raise ApplyError("audited SW override record has an invalid value")
                mapped_address, mapped_value = address, value
            elif address == plan.OPT_GPC_DISABLE:
                mapped_address = address
                mapped_value = permute_gpc_mask(value, permutation)
            elif address == plan.PACKED_PES_DISABLE:
                mapped_address = address
                mapped_value = permute_packed_pes(value, permutation)
            elif (
                    plan.OPT_TPC_DISABLE_BASE <= address <
                    plan.OPT_TPC_DISABLE_BASE + 8 * 4 and
                    (address - plan.OPT_TPC_DISABLE_BASE) % 4 == 0):
                source_gpc = (address - plan.OPT_TPC_DISABLE_BASE) // 4
                mapped_address = (
                    plan.OPT_TPC_DISABLE_BASE + 4 * permutation[source_gpc]
                )
                mapped_value = value
            else:
                raise ApplyError(
                    f"reference record {index} writes an unaudited address {address:#x}"
                )
            words.extend((plan.encode_direct_header(mapped_address), mapped_value))
            records.append({
                "phase": "adaptive-record",
                "record": index,
                "source_address": address,
                "address": mapped_address,
                "value": mapped_value,
                "reason": (
                    "audited-package-record"
                    if tuple(target["gpc_permutation"]) == tuple(range(8))
                    else "audited-package-record-permuted"
                ),
            })
        return words, records, target

    raise ApplyError("internal error: package target did not select its audited stream")


def stage_window(
        bar, refire, context, plan, entry_snapshot: dict[str, int],
        mapping_variant: int = 0
) -> tuple[list[dict[str, int]], dict]:
    words, record_receipts, target = build_adaptive_words(
        entry_snapshot, plan, mapping_variant
    )
    scratch = 0x000014FC
    canary = 0x534D14FC
    canary_before = bar.rd(scratch)
    if canary_before == canary:
        raise ApplyError(
            "signed-transport scratch already contains the canary; "
            "fully remove GPU power before retrying"
        )

    refire.run(
        bar, context, [(scratch, canary)], clear_wpr1=False, verbose=False
    )
    canary_set = bar.rd(scratch)
    if canary_set != canary:
        reset_plm = bar.fr(0x3C4)
        raise ApplyError(
            "signed topology transport is unavailable in this power cycle: "
            f"scratch remained {canary_set:#010x}, reset_plm={reset_plm:#04x}; "
            "fully power off the host and remove GPU power before retrying"
        )

    refire.run(
        bar, context, [(scratch, canary_before)], clear_wpr1=False, verbose=False
    )
    canary_restored = bar.rd(scratch)
    if canary_restored != canary_before:
        raise ApplyError(
            "signed-transport scratch restoration failed: "
            f"observed {canary_restored:#010x}, expected {canary_before:#010x}"
        )

    def land(writes, label: str) -> None:
        refire.run(
            bar, context, writes, clear_wpr1=False, verbose=False
        )
        if bar.fr(0x3C4) != 0xFF:
            raise ApplyError(f"{label} left SEC2 reset_plm outside 0xff")

    land([(plan.EN_SW_OVERRIDE, 1), (0x00820088, 0)], "IFF gate arm")
    if bar.rd(plan.EN_SW_OVERRIDE) != 1 or bar.rd(0x00820088) != 0:
        raise ApplyError("IFF gate arm did not read back exactly")

    receipts = [*record_receipts, {
        "phase": "transport-canary",
        "address": scratch,
        "before": canary_before,
        "set": canary_set,
        "restored": canary_restored,
    }]
    for row, value in enumerate(words, start=plan.START_ROW):
        started_ns = time.monotonic_ns()
        land([
            (0x00820004, row),
            (0x0082000C, value),
            (0x00820088, 1),
        ], f"IFF row {row} stage")
        selector = bar.rd(0x00820004)
        request = bar.rd(0x00820088)
        if selector != row or request != 0:
            raise ApplyError(
                f"IFF row {row} stage did not settle: "
                f"selector={selector:#x}, request={request:#x}"
            )
        receipts.append({
            "phase": "stage",
            "row": row,
            "word": value,
            "selector_readback": selector,
            "elapsed_ns": time.monotonic_ns() - started_ns,
        })

    readback = []
    for row in range(plan.START_ROW, plan.END_ROW + 1):
        land(
            [(0x00820004, row), (0x00820000, 1)],
            f"IFF row {row} readback",
        )
        readback.append(bar.rd(0x00820008))
    if readback != words:
        raise ApplyError(
            "signed IFF window readback differs: "
            f"observed={readback!r}, expected={words!r}"
        )
    if bar.rd(plan.EN_SW_OVERRIDE) != 1 or bar.rd(0x00820084) != 0:
        raise ApplyError("EN/DSOV gate tuple changed after signed staging")
    return receipts, target
"""
    if text.count(old_stage_window) != 1:
        raise BundleError(
            "NVParadise topology template has an unexpected IFF stage helper"
        )
    text = text.replace(old_stage_window, new_stage_window, 1)
    parse_args_marker = """    parser.add_argument("--pci", default=BDF)
    return parser.parse_args()
"""
    if text.count(parse_args_marker) != 1:
        raise BundleError(
            "NVParadise topology template has an unexpected argument parser"
        )
    text = text.replace(
        parse_args_marker,
        """    parser.add_argument("--pci", default=BDF)
    parser.add_argument("--mapping-variant", type=int, default=0)
    return parser.parse_args()
""",
        1,
    )
    stage_call = (
        "        staged_window = [] if already_target else "
        "stage_window(bar, refire, context, plan)\n"
    )
    if text.count(stage_call) != 1:
        raise BundleError(
            "NVParadise topology template has an unexpected IFF stage call"
        )
    text = text.replace(
        stage_call,
        """        applied_target = derive_applied_card_target(
            entry_snapshot, plan, args.mapping_variant
        )
        if applied_target is not None:
            entry_mode = "mapped-target"
            already_target = True
            staged_window = []
            card_target = applied_target
            _FAILURE_CONTEXT["card_target"] = card_target
        elif already_target:
            raise ApplyError(
                "target-like entry could not be mapped to an audited package target"
            )
        else:
            staged_window, card_target = stage_window(
                bar, refire, context, plan, entry_snapshot,
                args.mapping_variant
            )
            _FAILURE_CONTEXT["card_target"] = card_target
""",
        1,
    )

    main_args_marker = """    args = parse_args()
    if os.geteuid() != 0:
"""
    if text.count(main_args_marker) != 1:
        raise BundleError("NVParadise topology template has an unexpected main parser")
    text = text.replace(
        main_args_marker,
        """    args = parse_args()
    _FAILURE_CONTEXT["requested_mapping_variant"] = args.mapping_variant
    if os.geteuid() != 0:
""",
        1,
    )

    # Some cold 10 GB cards retain the pre-initialization zero shadows after
    # the topology FLR.  Admit that lifecycle only when the complete target
    # source/status tuple has landed and every other controller invariant is
    # exact.  This is deliberately separate from the broader entry allowance
    # and from the measured mode-1 recovery form.
    entry_marker = (
        "\n\ndef require_apply_entry(snapshot: dict[str, int], plan) -> bool:\n"
    )
    if text.count(entry_marker) != 1:
        raise BundleError("NVParadise topology template has an unexpected entry helper")
    preinit_helper = """

def is_preinit_target_snapshot(snapshot: dict[str, int], plan) -> bool:
    expected = {
        "boot": plan.EXPECTED_BOOT,
        "max_gpcs": plan.EXPECTED_MAX_GPCS,
        "max_tpcs": plan.EXPECTED_MAX_TPCS,
        "fusectrl": plan.EXPECTED_FUSECTRL_IDLE,
        "fusewdata": 0,
        "iff_record": plan.EXPECTED_IFF_RECORD,
        "dsov": 0,
        "gpc_defective": 0,
        "gpc_ctrl": 0,
    }
    if any(snapshot[key] != value for key, value in expected.items()):
        return False
    if snapshot["en"] not in (0, 1) or snapshot["iff"] not in (0, 1):
        return False
    if not is_target_snapshot(snapshot, plan):
        return False
    if any(snapshot[f"tpc_ctrl_{gpc}"] != 0 for gpc in range(8)):
        return False
    if any(snapshot[f"tpc_override_{gpc}"] != 0 for gpc in range(8)):
        return False
    if any(snapshot[f"tpc_reconfig_{gpc}"] != 0 for gpc in range(8)):
        return False
    return True


def adaptive_recovery_candidates(
        snapshot: dict[str, int], plan, card_target: dict | None = None
) -> list[int] | None:
    target = card_target or {
        "gpc_disable": plan.TARGET_GPC_DISABLE,
        "packed_pes_disable": plan.TARGET_PACKED_PES_DISABLE,
        "tpc_opt": list(plan.TARGET_TPC_OPT),
        "ring_gpcs": plan.TARGET_RING_GPCS,
        "pes_status": list(plan.TARGET_PES_STATUS),
    }
    expected = {
        "boot": plan.EXPECTED_BOOT,
        "max_gpcs": plan.EXPECTED_MAX_GPCS,
        "max_tpcs": plan.EXPECTED_MAX_TPCS,
        "fusectrl": plan.EXPECTED_FUSECTRL_IDLE,
        "fusewdata": 0,
        "iff_record": plan.EXPECTED_IFF_RECORD,
        "dsov": 0,
        "gpc_ctrl": 0,
        "gpc_disable": target["gpc_disable"],
        "gpc_status": target["gpc_disable"],
        "packed_pes_disable": target["packed_pes_disable"],
        "ring_gpcs": target["ring_gpcs"],
    }
    if any(snapshot[key] != value for key, value in expected.items()):
        return None
    if not 0 <= snapshot["gpc_defective"] <= 0xFF:
        return None
    if snapshot["en"] not in (0, 1) or snapshot["iff"] not in (0, 1):
        return None
    if not 0 <= snapshot["fuseaddr"] <= 511:
        return None

    candidates = []
    unavailable_gpcs = snapshot["gpc_disable"]
    if card_target is None:
        unavailable_gpcs |= snapshot["gpc_defective"]
    target_pes_status = target.get("pes_status")
    for gpc, target_opt in enumerate(target["tpc_opt"]):
        opt = snapshot[f"tpc_opt_{gpc}"]
        status = snapshot[f"tpc_status_{gpc}"]
        ctrl = snapshot[f"tpc_ctrl_{gpc}"]
        override = snapshot[f"tpc_override_{gpc}"]
        reconfig = snapshot[f"tpc_reconfig_{gpc}"]
        pes = snapshot[f"pes_status_{gpc}"]
        if any(not 0 <= value <= 0xFF for value in (
                opt, status, ctrl, override, reconfig, pes)):
            return None
        if opt != target_opt or ctrl != 0:
            return None
        # This CMP lifecycle can leave PES status unmaterialized until the
        # mode-1 driver consumes the exact TPC source masks.  Higher targets
        # naturally expect zero here; recovery targets such as SM118 can have
        # a nonzero final PES value.  Admit only the cold zero shadow or the
        # exact planned value, while keeping every source and controller
        # invariant strict.  CUDA/runtime qualification remains mandatory.
        if target_pes_status is None:
            if not 0 <= pes <= 0x7:
                return None
        elif pes not in (0, target_pes_status[gpc]):
            return None
        if status & target_opt != target_opt:
            return None
        if override & target_opt:
            return None
        candidate = status & ~target_opt & 0xFF
        if candidate and unavailable_gpcs & (1 << gpc):
            return None
        candidates.append(candidate)
    return candidates


def adaptive_target_mismatches(snapshot: dict[str, int], target: dict) -> list[str]:
    mismatches = []
    scalar_expected = {
        "gpc_disable": target["gpc_disable"],
        "gpc_status": target["gpc_disable"],
        "packed_pes_disable": target["packed_pes_disable"],
        "ring_gpcs": target["ring_gpcs"],
    }
    for name, expected in scalar_expected.items():
        observed = snapshot[name]
        if observed != expected:
            mismatches.append(
                f"{name}={observed:#x}, expected card target {expected:#x}"
            )
    expected_opt = list(target["tpc_opt"])
    observed_opt = [snapshot[f"tpc_opt_{gpc}"] for gpc in range(8)]
    if observed_opt != expected_opt:
        mismatches.append(
            f"tpc_opt={observed_opt!r}, expected card target {expected_opt!r}"
        )
    if any(snapshot[f"tpc_ctrl_{gpc}"] != 0 for gpc in range(8)):
        mismatches.append("TPC CTRL did not settle to zero")
    return mismatches


def post_flr_target_ready(
        snapshot: dict[str, int], plan, card_target: dict
) -> bool:
    classification = plan.classify_driverless_snapshot(snapshot)
    return (
        classification["runtime_permitted"] is True or
        is_runtime_recoverable_snapshot(snapshot, plan) or
        is_preinit_target_snapshot(snapshot, plan) or
        adaptive_recovery_candidates(snapshot, plan, card_target) is not None
    )


def capture_settled_post_flr(
        bar, plan, card_target: dict, *, timeout_seconds: float = 3.0,
        interval_seconds: float = 0.1
) -> tuple[dict[str, int], dict[str, int | float | bool]]:
    if timeout_seconds <= 0 or interval_seconds <= 0:
        raise ApplyError("post-FLR settling bounds must be positive")
    started = time.monotonic()
    deadline = started + timeout_seconds
    attempts = 0
    while True:
        snapshot = capture_snapshot(bar, plan)
        attempts += 1
        settled = post_flr_target_ready(snapshot, plan, card_target)
        now = time.monotonic()
        if settled or now >= deadline:
            return snapshot, {
                "attempts": attempts,
                "elapsed_seconds": round(now - started, 3),
                "timeout_seconds": timeout_seconds,
                "interval_seconds": interval_seconds,
                "settled": settled,
            }
        time.sleep(min(interval_seconds, max(0.0, deadline - now)))


def compact_topology_snapshot(snapshot: dict[str, int]) -> str:
    def vector(prefix: str) -> str:
        return "[" + ",".join(
            f"{snapshot[f'{prefix}_{gpc}']:#x}" for gpc in range(8)
        ) + "]"

    return (
        f"gpc_defective={snapshot['gpc_defective']:#x}, "
        f"gpc_source/status={snapshot['gpc_disable']:#x}/"
        f"{snapshot['gpc_status']:#x}, "
        f"tpc_opt={vector('tpc_opt')}, "
        f"tpc_status={vector('tpc_status')}, "
        f"tpc_override={vector('tpc_override')}, "
        f"tpc_reconfig={vector('tpc_reconfig')}, "
        f"pes_status={vector('pes_status')}, "
        f"ring_gpcs={snapshot['ring_gpcs']:#x}"
    )
"""
    text = text.replace(entry_marker, preinit_helper + entry_marker, 1)

    already_target_snapshot = "        post_flr_snapshot = entry_snapshot\n"
    if text.count(already_target_snapshot) != 1:
        raise BundleError(
            "NVParadise topology template has an unexpected already-target snapshot"
        )
    text = text.replace(
        already_target_snapshot,
        already_target_snapshot
        + """        post_flr_settle = {
            "attempts": 1,
            "elapsed_seconds": 0.0,
            "timeout_seconds": 0.0,
            "interval_seconds": 0.0,
            "settled": True,
        }
""",
        1,
    )

    old_post_flr_capture = """        bar = refire.Bar0(args.pci)
        try:
            post_flr_snapshot = capture_snapshot(bar, plan)
        finally:
            bar.mm.close()
"""
    new_post_flr_capture = """        bar = refire.Bar0(args.pci)
        try:
            post_flr_snapshot, post_flr_settle = capture_settled_post_flr(
                bar, plan, card_target
            )
            _FAILURE_CONTEXT["post_flr_settle"] = post_flr_settle
        finally:
            bar.mm.close()
"""
    if text.count(old_post_flr_capture) != 1:
        raise BundleError(
            "NVParadise topology template has an unexpected post-FLR capture"
        )
    text = text.replace(old_post_flr_capture, new_post_flr_capture, 1)

    old_post_flr_gate = """    plan_classification = plan.classify_driverless_snapshot(post_flr_snapshot)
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
"""
    new_post_flr_gate = """    plan_classification = plan.classify_driverless_snapshot(post_flr_snapshot)
    runtime_recoverable = is_runtime_recoverable_snapshot(post_flr_snapshot, plan)
    preinit_target = is_preinit_target_snapshot(post_flr_snapshot, plan)
    recovery_candidates = adaptive_recovery_candidates(
        post_flr_snapshot, plan, card_target
    )
    adaptive_target = recovery_candidates is not None
    if (
            plan_classification["runtime_permitted"] is not True and
            not runtime_recoverable and
            not preinit_target and
            not adaptive_target):
        adaptive_errors = adaptive_target_mismatches(
            post_flr_snapshot, card_target
        )
        settle_detail = (
            f" after {post_flr_settle['attempts']} observations over "
            f"{post_flr_settle['elapsed_seconds']:.3f}s"
            if not post_flr_settle["settled"] else ""
        )
        raise ApplyError(
            f"post-FLR adaptive target did not settle{settle_detail}: "
            f"{'; '.join(adaptive_errors) or 'card target invariant failed'}; "
            f"observed {compact_topology_snapshot(post_flr_snapshot)}; "
            f"reference classifier: {'; '.join(plan_classification['errors'])}"
        )
    classification = {
        "schema": "cmpunlocker.sm124-persistent-boot-apply.classification.v1",
        "driverless_plan_classification": plan_classification,
        "runtime_recoverable": runtime_recoverable,
        "preinit_target": preinit_target,
        "adaptive_target": adaptive_target,
        "adaptive_recovery_candidates": recovery_candidates,
        "card_target": card_target,
        "runtime_permitted": True,
        "outcome": (
            "exact-sm124-driverless"
            if plan_classification["runtime_permitted"] is True
            else "sm124-adaptive-target" if adaptive_target
            else "sm124-preinit-target" if preinit_target
            else "sm124-source-mode1-recoverable" if runtime_recoverable
            else "sm124-unclassified-target"
        ),
    }

    # The package performs TPC status recovery from inside the NVIDIA mode-1
    # initialization path, after GSP is available.  The driverless status
    # shadow is evidence for that later recovery, not a writable interface at
    # this point: on some valid die permutations an override write is inert
    # until the driver reaches the package recovery hook.  Record the exact
    # candidates, secure IEEE-1500, and let the matched driver patch apply and
    # verify them at the proven lifecycle point.
    package_recovery = {
        "formula": "RECONFIG & ~OPT_DISABLE",
        "deferred_to_mode1_driver": True,
        "candidates": recovery_candidates,
        "profile": card_target["profile"],
    }
    _FAILURE_CONTEXT["package_tpc_recovery"] = package_recovery
    post_recovery_snapshot = post_flr_snapshot
    i1500_bar = refire.Bar0(args.pci)
    try:
        i1500_gate = close_i1500_gate(i1500_bar)
    finally:
        i1500_bar.mm.close()
"""
    if text.count(old_post_flr_gate) != 1:
        raise BundleError(
            "NVParadise topology template has an unexpected post-FLR gate"
        )
    text = text.replace(old_post_flr_gate, new_post_flr_gate, 1)

    result_entry = '        "entry_mode": entry_mode,\n'
    if text.count(result_entry) != 1:
        raise BundleError("NVParadise topology template has an unexpected result entry")
    text = text.replace(
        result_entry,
        result_entry
        + '        "entry_snapshot": entry_snapshot,\n'
        + '        "card_target": card_target,\n',
        1,
    )
    result_device_control = '        "device_control": device_control,\n'
    if text.count(result_device_control) != 1:
        raise BundleError("NVParadise topology template has an unexpected result body")
    text = text.replace(
        result_device_control,
        result_device_control
        + '        "post_flr_settle": post_flr_settle,\n'
        + '        "package_tpc_recovery": package_recovery,\n'
        + '        "post_recovery_snapshot": post_recovery_snapshot,\n'
        + '        "i1500_gate": i1500_gate,\n',
        1,
    )
    result_stream_hash = '        "stream_le_u32_sha256": plan.stream_sha256(),\n'
    if text.count(result_stream_hash) != 1:
        raise BundleError("NVParadise topology template has an unexpected stream hash")
    text = text.replace(
        result_stream_hash,
        """        "stream_le_u32_sha256": plan.stream_sha256(
            tuple(
                item["word"] for item in staged_window
                if item.get("phase") == "stage"
            )
        ) if staged_window else plan.stream_sha256(),
""",
        1,
    )

    # CUDA initialization may invoke the modprobe install hook repeatedly.
    # Serialize every GPU boot applier and stop identical same-boot retries
    # after the first recorded failure; a retry after an FLR is not equivalent
    # to a new physical-power boundary.
    main_marker = """def main() -> int:
    args = parse_args()
"""
    boot_guard = """_BOOT_LOCK_DESCRIPTOR = None
_FAILURE_CONTEXT = {}


def acquire_boot_lock() -> None:
    global _BOOT_LOCK_DESCRIPTOR
    lock_directory = Path("/var/lib/nvparadise")
    lock_path = lock_directory / "topology.lock"
    descriptor = None
    try:
        if lock_directory.is_symlink():
            raise ApplyError(f"unsafe topology lock directory: {lock_directory}")
        lock_directory.mkdir(mode=0o755, parents=True, exist_ok=True)
        directory_info = lock_directory.stat()
        if (
                not stat.S_ISDIR(directory_info.st_mode) or
                directory_info.st_uid != 0 or
                stat.S_IMODE(directory_info.st_mode) & 0o022):
            raise ApplyError(f"unsafe topology lock directory: {lock_directory}")
        flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(lock_path, flags, 0o600)
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != 0:
            raise ApplyError(f"unsafe topology lock resource: {lock_path}")
        os.fchmod(descriptor, 0o600)
        deadline = time.monotonic() + 180
        while True:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as error:
                if time.monotonic() >= deadline:
                    raise ApplyError(
                        "timed out waiting for another NVParadise topology apply"
                    ) from error
                time.sleep(0.1)
    except OSError as error:
        if descriptor is not None:
            os.close(descriptor)
        raise ApplyError(f"cannot acquire topology lock: {error}") from error
    _BOOT_LOCK_DESCRIPTOR = descriptor


def require_no_same_boot_failure() -> None:
    try:
        boot_id = read_text(Path("/proc/sys/kernel/random/boot_id"))
    except OSError as error:
        raise ApplyError(f"cannot read the current boot identity: {error}") from error
    try:
        receipts = sorted(OUTPUT_ROOT.glob("failure-*.json"), reverse=True)
    except OSError as error:
        raise ApplyError(f"cannot inspect prior boot receipts: {error}") from error
    for receipt in receipts:
        try:
            document = json.loads(receipt.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (
                isinstance(document, dict) and
                document.get("schema") == "nvparadise.sm124-boot-failure.v1" and
                document.get("boot_id") == boot_id and
                document.get("passed") is False):
            raise ApplyError(
                "same-boot retry blocked after an earlier topology failure; "
                f"fully remove GPU power before retrying (receipt={receipt})"
            )


def main() -> int:
    global _FAILURE_CONTEXT
    args = parse_args()
    if os.geteuid() != 0:
        raise ApplyError("run as root")
    acquire_boot_lock()
    require_no_same_boot_failure()
"""
    if text.count(main_marker) != 1:
        raise BundleError("NVParadise topology template has an unexpected main entry")
    text = text.replace(main_marker, boot_guard, 1)

    entry_capture = "        entry_snapshot = capture_snapshot(bar, plan)\n"
    if text.count(entry_capture) != 1:
        raise BundleError(
            "NVParadise topology template has an unexpected entry capture"
        )
    text = text.replace(
        entry_capture,
        entry_capture + '        _FAILURE_CONTEXT["entry_snapshot"] = entry_snapshot\n',
        1,
    )
    classification_start = (
        "    plan_classification = "
        "plan.classify_driverless_snapshot(post_flr_snapshot)\n"
    )
    if text.count(classification_start) != 1:
        raise BundleError("NVParadise topology template has an unexpected classifier")
    text = text.replace(
        classification_start,
        '    _FAILURE_CONTEXT["post_flr_snapshot"] = post_flr_snapshot\n'
        + classification_start,
        1,
    )

    # Boot-time stderr is easy to lose behind modprobe.  Persist a small,
    # current-boot failure receipt so the CLI can explain why CUDA never saw a
    # device instead of returning only CUDA_ERROR_NO_DEVICE.
    old_footer = """if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ApplyError as error:
        print(f"apply_sm124_boot: {error}", file=sys.stderr)
        raise SystemExit(1)
"""
    new_footer = f"""if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        # The helper and plan raise RuntimeError, ValueError and OSError as
        # well as ApplyError; every failure must quiesce and leave a receipt.
        failure_pci = BDF
        try:
            option_index = sys.argv.index("--pci")
            failure_pci = sys.argv[option_index + 1]
        except (ValueError, IndexError):
            pass
        try:
            failure_boot_id = read_text(Path("/proc/sys/kernel/random/boot_id"))
        except OSError:
            failure_boot_id = None
        lock_busy = str(error).startswith(
            "timed out waiting for another NVParadise topology apply"
        )
        try:
            if lock_busy:
                raise ApplyError("another topology apply owns the GPU")
            require_driverless()
            require_pci_device(failure_pci)
            command_before = read_pci_config_u16(
                failure_pci, 0x04, "failure PCI Command read"
            )
            if command_before == 0xFFFF:
                raise ApplyError("failure PCI configuration is inaccessible")
            command_after = command_before & ~0x0005
            if command_after != command_before:
                write_pci_config_u16(
                    failure_pci,
                    0x04,
                    command_after,
                    "failure PCI Command quiesce",
                )
            failure_quiesce = {{
                "before": command_before,
                "after": command_after,
                "changed": command_after != command_before,
            }}
        except Exception as quiesce_error:
            failure_quiesce = {{"error": str(quiesce_error)}}
        failure = {{
            "schema": "nvparadise.sm{target}-boot-failure.v1",
            "failed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "boot_id": failure_boot_id,
            "pci": failure_pci,
            "target_sm": {target},
            "error": str(error),
            "diagnostics": _FAILURE_CONTEXT,
            "pci_command_quiesce": failure_quiesce,
            "passed": False,
        }}
        receipt = OUTPUT_ROOT / f"failure-{{int(time.time())}}.json"
        if lock_busy or str(error).startswith("same-boot retry blocked"):
            receipt_note = ""
        else:
            try:
                atomic_json(receipt, failure)
                receipt_note = f"; receipt={{receipt}}"
            except OSError as receipt_error:
                receipt_note = f"; failure receipt could not be written: {{receipt_error}}"
        print(f"nvparadise_sm{target}_boot: {{error}}{{receipt_note}}", file=sys.stderr)
        raise SystemExit(1)
"""
    if text.count(old_footer) != 1:
        raise BundleError("NVParadise topology template has an unexpected error footer")
    text = text.replace(old_footer, new_footer, 1)

    schemas = iter(
        (
            f'"schema": "nvparadise.sm{target}-boot.classification.v1"',
            f'"schema": "nvparadise.sm{target}-boot.v1"',
        )
    )

    def replace_schema(_match: re.Match[str]) -> str:
        try:
            return next(schemas)
        except StopIteration as error:
            raise BundleError(
                "NVParadise topology template has extra result schemas"
            ) from error

    text, schema_count = re.subn(
        r'"schema"\s*:\s*"cmpunlocker\.[^"]+"', replace_schema, text
    )
    if schema_count != 2:
        raise BundleError(
            "NVParadise topology template has an unexpected result schema count"
        )
    text = text.replace("stable alternate", "NVParadise candidate")
    text = text.replace("SM124", f"SM{target}").replace("sm124", f"sm{target}")
    return text.encode("utf-8")


def _brand_plan(payload: bytes, target: int) -> bytes:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise BundleError("NVParadise topology plan is not UTF-8") from error
    schema_names = iter(
        (
            f"nvparadise.sm{target}.stream.v1",
            f"nvparadise.sm{target}.driverless-classification.v1",
            f"nvparadise.sm{target}.runtime-classification.v1",
            f"nvparadise.sm{target}.plan.v1",
        )
    )

    def replace_schema(match: re.Match[str]) -> str:
        try:
            name = next(schema_names)
        except StopIteration as error:
            raise BundleError("NVParadise topology plan has extra schemas") from error
        return f'{match.group(1)}"{name}"'

    text, schema_count = re.subn(r'("schema"\s*:\s*)"[^"]+"', replace_schema, text)
    if schema_count != 4:
        raise BundleError("NVParadise topology plan has an unexpected schema count")
    text, name_count = re.subn(
        r'("name"\s*:\s*)"[^"]+"',
        rf'\1"nvparadise-sm{target}-topology"',
        text,
        count=1,
    )
    if name_count != 1:
        raise BundleError("NVParadise topology plan has no unique profile name")
    text = text.replace(
        "TPC override is not the expected 112-SM driverless vector",
        "TPC override is not the expected target driverless vector",
    )
    text += "\n# Exact stream extracted from the hash-validated NVParadise research bundle.\n"
    text += "NVPARADISE_AUDITED_PACKAGE_PLAN = True\n"
    return text.encode("utf-8")


def _brand_helper(payload: bytes) -> bytes:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise BundleError("NVParadise runtime helper is not UTF-8") from error
    text = re.sub(r"\brefire_chain(?:_v\d+)?\b", "nvparadise_refire", text)
    text = re.sub(
        r"\bbooter_[a-z0-9_]+_image\.bin",
        "nvparadise_booter_image.bin",
        text,
    )
    text = re.sub(
        r"\bbooter_[a-z0-9_]+_sig\.bin",
        "nvparadise_booter_signature.bin",
        text,
    )
    text = re.sub(
        r"""(?<=["'])/home/(?:[^/"'\r\n]+/)+verified_hs/""",
        "/opt/nvparadise/runtime/nvparadise_helper/",
        text,
    )
    return text.encode("utf-8")


def _instrument_sm_probe(payload: bytes) -> bytes:
    """Add diagnostics to the verified probe without changing its CUDA kernel."""
    asset = next(asset for asset in CORE_ASSETS if asset.key == "sm-probe")
    if sha256_bytes(payload) != asset.sha256:
        raise BundleError("SM probe diagnostics require the exact audited source")
    text = payload.decode("utf-8")
    replacements = (
        (
            "        seen, errors, rounds = set(), 0, 0\n",
            "        seen, errors, rounds = set(), 0, 0\n"
            "        error_samples, errors_by_observed_sm = [], {}\n"
            "        arithmetic_errors, invalid_sm_records, unwritten_records = 0, 0, 0\n",
        ),
        (
            """                    if checksum != (index * mul + add) & 0xFFFFFFFF or fp != expected_float:
                        errors += 1
                    elif start == 0xFFFFFFFF or end == 0xFFFFFFFF:
                        errors += 1
                    else:
                        seen.update((start, end))
""",
            """                    expected_checksum = (index * mul + add) & 0xFFFFFFFF
                    bad_math = checksum != expected_checksum or fp != expected_float
                    bad_sm_id = start == 0xFFFFFFFF or end == 0xFFFFFFFF
                    unwritten = (start, end, checksum, fp) == (0xFFFFFFFF,) * 4
                    if bad_math or bad_sm_id:
                        errors += 1
                        arithmetic_errors += int(bad_math and not unwritten)
                        invalid_sm_records += int(bad_sm_id and not unwritten)
                        unwritten_records += int(unwritten)
                        observed_id = start if start != 0xFFFFFFFF else end
                        key = str(observed_id) if observed_id != 0xFFFFFFFF else "unknown"
                        errors_by_observed_sm[key] = errors_by_observed_sm.get(key, 0) + 1
                        if len(error_samples) < 16:
                            error_samples.append({
                                "round": rounds, "thread_index": index,
                                "observed_start_sm": start, "observed_end_sm": end,
                                "checksum": checksum, "expected_checksum": expected_checksum,
                                "fp_bits": fp, "expected_fp_bits": expected_float,
                            })
                    else:
                        seen.update((start, end))
""",
        ),
        (
            """            # A cleanup error must not prevent release of the remaining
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
""",
            """            # Preserve the first failure; cleanup may repeat a sticky CUDA error.
            primary_error = sys.exc_info()[1]
            cleanup_errors = []
            for name, handle, enabled in (
                ("cuMemFree_v2", memory, not skip_memory_free),
                ("cuModuleUnload", module, not skip_module_unload),
                ("cuCtxDestroy_v2", context, True),
            ):
                if handle.value and enabled:
                    try:
                        self.call(name, handle)
                    except RuntimeError as error:
                        cleanup_errors.append(str(error))
            if primary_error is not None:
                primary_error.probe_cleanup_errors = cleanup_errors
            elif cleanup_errors:
                error = RuntimeError(cleanup_errors[0])
                error.probe_cleanup_errors = cleanup_errors[1:]
                raise error
""",
        ),
        (
            "                     arithmetic_errors=errors, rounds=rounds,\n",
            "                     arithmetic_errors=arithmetic_errors, rounds=rounds,\n"
            "                     validation_errors=errors, invalid_sm_records=invalid_sm_records,\n"
            "                     unwritten_records=unwritten_records,\n"
            "                     error_samples=error_samples,\n"
            "                     errors_by_observed_sm=errors_by_observed_sm,\n",
        ),
        (
            'cuda.get("arithmetic_errors") == 0 and',
            'cuda.get("validation_errors", cuda.get("arithmetic_errors")) == 0 and',
        ),
        (
            """    except (OSError, ValueError, RuntimeError) as error:
        print(f"sm_probe: {error}", file=sys.stderr)
""",
            """    except (OSError, ValueError, RuntimeError) as error:
        if args.json:
            print(json.dumps({
                "passed": False, "probe_error": str(error),
                "cleanup_errors": getattr(error, "probe_cleanup_errors", []),
                "diagnostics_schema": "nvparadise.sm-probe-diagnostics.v1",
            }))
        print(f"sm_probe: {error}", file=sys.stderr)
""",
        ),
    )
    for before, after in replacements:
        if text.count(before) != 1:
            raise BundleError(
                "SM probe diagnostic patch does not match the audited source"
            )
        text = text.replace(before, after, 1)
    compile(text, "nvparadise_sm_probe.py", "exec")
    return text.encode("utf-8")


def embedded_runtime_info() -> dict | None:
    """Return the release's signed-by-build runtime manifest when embedded."""
    try:
        root = resources.files("nvparadise").joinpath("_runtime")
        manifest_resource = root.joinpath("manifest.json")
        if not manifest_resource.is_file():
            return None
        manifest = json.loads(manifest_resource.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, TypeError, json.JSONDecodeError) as error:
        raise BundleError(
            f"cannot read the embedded NVParadise runtime: {error}"
        ) from error
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema") != EMBEDDED_RUNTIME_SCHEMA
        or not isinstance(manifest.get("bundle_id"), str)
        or len(manifest["bundle_id"]) != 64
        or not isinstance(manifest.get("files"), list)
    ):
        raise BundleError("the embedded NVParadise runtime manifest is invalid")
    return manifest


def install_embedded_runtime(install_root: Path) -> dict:
    """Install the complete hash-validated runtime carried by the release binary."""
    manifest = embedded_runtime_info()
    if manifest is None:
        raise BundleError(
            "this NVParadise executable does not contain its runtime assets; "
            "install the official release binary"
        )
    expected_modes = _expected_runtime_modes()
    records: dict[str, dict] = {}
    payloads: dict[str, bytes] = {}
    runtime_root = resources.files("nvparadise").joinpath("_runtime")
    files_root = runtime_root.joinpath("files")
    for entry in manifest["files"]:
        if not isinstance(entry, dict):
            raise BundleError("embedded runtime contains a non-object file record")
        path_value = entry.get("path")
        digest = entry.get("sha256")
        mode = entry.get("mode")
        if (
            not isinstance(path_value, str)
            or not isinstance(digest, str)
            or not isinstance(mode, int)
        ):
            raise BundleError("embedded runtime contains an incomplete file record")
        relative = PurePosixPath(path_value)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise BundleError(f"unsafe embedded runtime path: {path_value!r}")
        if path_value in records:
            raise BundleError(f"embedded runtime repeats an asset: {path_value}")
        resource = files_root
        for part in relative.parts:
            resource = resource.joinpath(part)
        try:
            payload = resource.read_bytes()
        except (FileNotFoundError, OSError) as error:
            raise BundleError(
                f"cannot read embedded runtime asset {path_value}: {error}"
            ) from error
        if sha256_bytes(payload) != digest:
            raise BundleError(f"embedded runtime hash mismatch: {path_value}")
        records[path_value] = entry
        payloads[path_value] = payload

    if set(records) != set(expected_modes):
        raise BundleError(
            "embedded runtime asset set differs from the application contract"
        )
    for path_value, expected_mode in expected_modes.items():
        if records[path_value]["mode"] != expected_mode:
            raise BundleError(f"embedded runtime mode differs for {path_value}")

    identity = sha256_bytes(
        "".join(
            f"{path_value}\0{records[path_value]['sha256']}\0"
            f"{records[path_value]['mode']:o}\n"
            for path_value in sorted(records)
        ).encode()
    )
    if identity != manifest["bundle_id"]:
        raise BundleError("embedded runtime bundle identity mismatch")

    _prepare_install_directories(install_root)
    installed = {
        "schema": EMBEDDED_INSTALL_SCHEMA,
        "installed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "embedded_runtime_id": identity,
        "assets": [],
    }
    for path_value in sorted(records):
        destination = install_root / path_value
        atomic_write(destination, payloads[path_value], records[path_value]["mode"])
        installed["assets"].append(
            {
                "path": str(destination),
                "sha256": records[path_value]["sha256"],
                "mode": oct(records[path_value]["mode"]),
            }
        )
    atomic_write(
        install_root / "runtime-manifest.json",
        (json.dumps(installed, indent=2, sort_keys=True) + "\n").encode(),
        0o644,
    )
    return installed


def install_runtime(core_bundle: Path, helper_bundle: Path, install_root: Path) -> dict:
    try:
        core_bundle_hash = sha256_file(core_bundle)
        helper_bundle_hash = sha256_file(helper_bundle)
    except OSError as error:
        raise BundleError(f"cannot hash supplied runtime bundle: {error}") from error
    if core_bundle_hash != CORE_BUNDLE_SHA256:
        raise BundleError(
            f"core bundle hash mismatch: got {core_bundle_hash}, "
            f"expected {CORE_BUNDLE_SHA256}"
        )
    if helper_bundle_hash != HELPER_BUNDLE_SHA256:
        raise BundleError(
            f"helper bundle hash mismatch: got {helper_bundle_hash}, "
            f"expected {HELPER_BUNDLE_SHA256}"
        )
    core_payloads = _read_assets(core_bundle, CORE_ASSETS)
    helper_payloads = _read_assets(helper_bundle, HELPER_ASSETS)
    _prepare_install_directories(install_root)
    manifest = {
        "schema": RUNTIME_MANIFEST_SCHEMA,
        "installed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "core_bundle_sha256": core_bundle_hash,
        "helper_bundle_sha256": helper_bundle_hash,
        "assets": [],
    }
    for asset in (*CORE_ASSETS, *HELPER_ASSETS):
        if not asset.install:
            continue
        payloads = core_payloads if asset in CORE_ASSETS else helper_payloads
        payload = payloads[asset.key]
        if asset.destination.endswith("_plan.py"):
            target = int(asset.key.removeprefix("sm").removesuffix("-plan"))
            payload = _brand_plan(payload, target)
        elif asset.key == "refire-helper":
            payload = _brand_helper(payload)
        elif asset.key == "sm-probe":
            payload = _instrument_sm_probe(payload)
        destination = install_root / asset.destination
        try:
            destination.resolve().relative_to(install_root.resolve())
        except ValueError as error:
            raise BundleError(
                f"asset destination escapes install root: {destination}"
            ) from error
        atomic_write(destination, payload, asset.mode)
        manifest["assets"].append(
            {
                "path": str(destination),
                "sha256": sha256_bytes(payload),
                "mode": oct(asset.mode),
            }
        )
    template = core_payloads["topology-template"]
    for target, profile in TARGETS.items():
        payload = _derive_applier(template, target)
        destination = install_root / profile.applier
        atomic_write(destination, payload, 0o755)
        manifest["assets"].append(
            {
                "path": str(destination),
                "sha256": sha256_bytes(payload),
                "mode": oct(0o755),
            }
        )
    for path_value, (payload, mode) in _local_runtime_payloads().items():
        destination = install_root / path_value
        atomic_write(destination, payload, mode)
        manifest["assets"].append(
            {
                "path": str(destination),
                "sha256": sha256_bytes(payload),
                "mode": oct(mode),
            }
        )
    atomic_write(
        install_root / "runtime-manifest.json",
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(),
        0o644,
    )
    return manifest


def validate_runtime(install_root: Path) -> dict:
    """Validate the complete installed runtime against its recorded hashes."""
    manifest_path = install_root / "runtime-manifest.json"
    if install_root.is_symlink() or not install_root.is_dir():
        raise BundleError(f"runtime root is missing or unsafe: {install_root}")
    try:
        root_info = install_root.stat()
    except OSError as error:
        raise BundleError(
            f"cannot inspect runtime root {install_root}: {error}"
        ) from error
    if stat.S_IMODE(root_info.st_mode) & 0o022:
        raise BundleError(f"runtime root is group/other writable: {install_root}")
    if os.geteuid() == 0 and root_info.st_uid != 0:
        raise BundleError(f"runtime root is not owned by root: {install_root}")
    try:
        manifest = read_json(manifest_path)
    except FileError as error:
        raise BundleError(str(error)) from error
    if not isinstance(manifest, dict):
        raise BundleError(
            f"runtime manifest is missing or not a JSON object: {manifest_path}"
        )
    try:
        manifest_info = manifest_path.stat()
    except OSError as error:
        raise BundleError(
            f"cannot inspect runtime manifest {manifest_path}: {error}"
        ) from error
    if (
        manifest_info.st_uid != root_info.st_uid
        or stat.S_IMODE(manifest_info.st_mode) != 0o644
    ):
        raise BundleError(
            f"runtime manifest has unsafe ownership/mode: {manifest_path}"
        )
    schema = manifest.get("schema")
    embedded = embedded_runtime_info()
    if schema == RUNTIME_MANIFEST_SCHEMA:
        if embedded is not None:
            raise BundleError(
                "runtime was installed by an older external-bundle release"
            )
        bundle_hashes = (
            manifest.get("core_bundle_sha256"),
            manifest.get("helper_bundle_sha256"),
        )
        if bundle_hashes not in (
            (CORE_BUNDLE_SHA256, HELPER_BUNDLE_SHA256),
            *PREVIOUS_RUNTIME_BUNDLE_PAIRS,
        ):
            raise BundleError(
                "runtime manifest has an unexpected core/helper bundle hash pair"
            )
    elif schema == EMBEDDED_INSTALL_SCHEMA:
        source_id = manifest.get("embedded_runtime_id")
        if not isinstance(source_id, str) or len(source_id) != 64:
            raise BundleError(
                "runtime manifest has an invalid embedded runtime identity"
            )
        if embedded is not None and source_id != embedded["bundle_id"]:
            raise BundleError("a newer embedded NVParadise runtime is available")
    else:
        raise BundleError(f"unsupported runtime manifest schema: {schema!r}")

    assets = manifest.get("assets")
    if not isinstance(assets, list):
        raise BundleError("runtime manifest assets must be a list")
    expected_modes = _expected_runtime_modes()
    records: dict[str, dict] = {}
    for entry in assets:
        if not isinstance(entry, dict):
            raise BundleError("runtime manifest contains a non-object asset record")
        raw_path = entry.get("path")
        digest = entry.get("sha256")
        mode = entry.get("mode")
        if not all(isinstance(value, str) for value in (raw_path, digest, mode)):
            raise BundleError("runtime manifest contains an incomplete asset record")
        path = Path(raw_path)
        try:
            relative = path.relative_to(install_root)
        except ValueError as error:
            raise BundleError(f"runtime asset escapes install root: {path}") from error
        relative_name = relative.as_posix()
        if relative_name in records:
            raise BundleError(f"runtime manifest repeats asset: {relative_name}")
        records[relative_name] = entry

    if set(records) != set(expected_modes):
        missing = sorted(set(expected_modes) - set(records))
        unexpected = sorted(set(records) - set(expected_modes))
        details = []
        if missing:
            details.append("missing=" + ",".join(missing))
        if unexpected:
            details.append("unexpected=" + ",".join(unexpected))
        raise BundleError("runtime manifest asset set differs: " + "; ".join(details))

    checked_directories: set[Path] = set()
    for relative_name, expected_mode in expected_modes.items():
        entry = records[relative_name]
        path = install_root / relative_name
        parent = path.parent
        while parent != install_root:
            if parent not in checked_directories:
                if parent.is_symlink() or not parent.is_dir():
                    raise BundleError(f"runtime asset directory is unsafe: {parent}")
                parent_info = parent.stat()
                if (
                    parent_info.st_uid != root_info.st_uid
                    or stat.S_IMODE(parent_info.st_mode) & 0o022
                ):
                    raise BundleError(
                        f"runtime asset directory has unsafe ownership/mode: {parent}"
                    )
                checked_directories.add(parent)
            parent = parent.parent
        if path.is_symlink() or not path.is_file():
            raise BundleError(f"runtime asset is missing or not regular: {path}")
        try:
            actual_hash = sha256_file(path)
            asset_info = path.stat()
            actual_mode = stat.S_IMODE(asset_info.st_mode)
            recorded_mode = int(entry["mode"], 8)
        except (OSError, ValueError) as error:
            raise BundleError(
                f"cannot validate runtime asset {path}: {error}"
            ) from error
        if actual_hash != entry["sha256"]:
            raise BundleError(f"runtime asset hash mismatch: {path}")
        if asset_info.st_uid != root_info.st_uid:
            raise BundleError(f"runtime asset owner differs from runtime root: {path}")
        if recorded_mode != expected_mode or actual_mode != expected_mode:
            raise BundleError(
                f"runtime asset mode mismatch: {path} is {oct(actual_mode)}, "
                f"expected {oct(expected_mode)}"
            )
    return manifest
