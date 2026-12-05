"""Pinned CMP100 boot service, firmware restoration and transactional installation.

The GPL runner performs serial Nouveau handoffs only at boot. Installation does
not unbind, reset, write GPU registers, flash ROM or alter NVIDIA module files.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import lzma
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path, PurePosixPath

from . import cmp100_adapter, operations
from . import cmp_driver as driver
from .files import (
    FileError,
    atomic_write,
    read_backend_source,
    read_json,
    sha256_file,
    write_json,
)
from .gpu_profiles import nvidia_devices
from .gpus.catalog import CMP100_DEVICE_IDS as IDS
from .gpus.catalog import CMP100_VBIOS as VBIOS
from .host import (
    HostError,
    boot_id,
    operation_lock,
    require_root,
    require_secure_boot_disabled,
    run,
)

REVISION = "8abaad2fe2903c8ea10fe88c04c2acc8778aebf2"
SOURCE_NAME = "cmp100-unlock-8abaad2.tar.gz"
SOURCE_SHA256 = "43502fa12594303fbf0a8cb587402baede2bac691f02b31172b563b73ae1646c"
SCHEMA = "nvparadise.cmp100.v1"
DRIVER = "550.163.01"
KERNEL = "6.8.0-138-generic"
STOCK = {
    "fecs_sig.bin": (
        "gr/fecs_sig.bin",
        "8b636da582662995aa5ed3b8f530299a8aca801934657c85e6a031fb8fd1eab1",
    ),
    "bl.bin": (
        "acr/bl.bin",
        "01326cc997716bebb0eab9fe1f463fffa0ee586079e4ca0e5bb096ab6fcfedab",
    ),
    "ucode_load.bin": (
        "acr/ucode_load.bin",
        "b349f0355548716770531eb9082544bb84de059f17bbf3952fb09dd27d8673d4",
    ),
}
PAYLOADS = {
    "fecs_sig.candidate-c-504.bin": "0c6916d57cd46780261bdf4e9dd5c81691f3c1685d1b1e5ea8b266e14d2ea95e",
    "bl.load-candidate-c.bin": "7ede4b56759a5e4276604c7bd7e7d6c82016192c019d6d9244e6b2002dbcaa9c",
    "ucode_load.tensor-success-lsb-restore.bin": "5bb3828d1b3e8782749b3a9bfcbfc746e88f4ff3ca041c87eea8b4a1eb003b33",
    "ucode_load.pcie-policy-88610-1.bin": "f5827fe768a62289fc8080877eb01eacb271b030dbf15c1b43e702f17dacf524",
    "ucode_load.pcie-vector-8872c-6.bin": "4c658410b734a022d603e766429b1779647850dbd04e9fde3963e378e024d4e2",
}


@dataclass(frozen=True)
class Paths:
    state: Path = Path("/var/lib/nvparadise/cmp100.json")
    journal: Path = Path("/var/lib/nvparadise/cmp100-transaction.json")
    runtime: Path = Path("/var/lib/nvparadise/cmp100")
    lib: Path = Path("/usr/lib/nvparadise/cmp100")
    cache: Path = Path("/var/cache/nvparadise/cmp100")
    unit: Path = Path("/etc/systemd/system/nvparadise-cmp100.service")
    wants: Path = Path("/etc/systemd/system/multi-user.target.d/nvparadise-cmp100.conf")
    modprobe: Path = Path("/etc/modprobe.d/zz-nvparadise-cmp100.conf")
    kernel_hook: Path = Path("/etc/kernel/postinst.d/zz-nvparadise-cmp100")
    headers_hook: Path = Path("/etc/kernel/header_postinst.d/zz-nvparadise-cmp100")
    firmware: Path = Path("/lib/firmware/nvidia/gv100")
    modules: Path = Path("/lib/modules")


PATHS = Paths()


def _source_bytes() -> bytes:
    payload = read_backend_source(files("nvparadise"), SOURCE_NAME)
    if hashlib.sha256(payload).hexdigest() != SOURCE_SHA256:
        raise HostError("embedded CMP100 source checksum mismatch")
    return payload


def source_members() -> dict[str, bytes]:
    payload = _source_bytes()
    result = {}
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts:
                raise HostError("unsafe CMP100 source path")
            if member.isdir():
                continue
            if not member.isfile() or member.size > 2**20 or member.name in result:
                raise HostError("invalid CMP100 source member")
            result[member.name] = archive.extractfile(member).read()
    return result


def select(devices=None) -> list[dict]:
    devices = nvidia_devices() if devices is None else devices
    if not isinstance(devices, list) or any(
        not isinstance(d, dict) or not isinstance(d.get("device"), str) for d in devices
    ):
        raise HostError("invalid CMP100 inventory")
    cards = [d for d in devices if d["device"] in IDS]
    if not cards:
        raise HostError("no CMP 100-210 GPU detected")
    if len(cards) != len(devices):
        raise HostError(
            "CMP100 requires a dedicated NVIDIA CMP100 rig; its system-wide driver handoff cannot coexist with other NVIDIA GPUs"
        )
    for card in cards:
        if not isinstance(card.get("pci"), str) or not re.fullmatch(
            r"0000:[0-9a-f]{2}:00\.0", card["pci"]
        ):
            raise HostError("CMP100 hook requires PCI domain 0000 and device 00.0")
        if card["device"] == "1df4" and card.get("subsystem") != "10de:12b8":
            raise HostError("CMP100 1df4 currently requires subsystem 10de:12b8")
    return sorted(cards, key=lambda d: d["pci"])


def identities(cards) -> list[dict]:
    return [
        {k: c.get(k, "unknown") for k in ("pci", "device", "subsystem")} for c in cards
    ]


def allowed(path: Path, paths: Paths) -> bool:
    return (
        path.is_absolute()
        and ".." not in path.parts
        and (
            path
            in {
                paths.unit,
                paths.wants,
                paths.modprobe,
                paths.kernel_hook,
                paths.headers_hook,
            }
            or paths.lib in path.parents
            or paths.runtime / "stock" in path.parents
        )
    )


def validate_state(state, paths=PATHS):
    if not isinstance(state, dict) or state.get("schema") != SCHEMA:
        raise HostError("invalid CMP100 state")
    if (
        not isinstance(state.get("files"), dict)
        or not isinstance(state.get("kernels"), dict)
        or not isinstance(state.get("cards"), list)
        or type(state.get("enabled")) is not bool
    ):
        raise HostError("incomplete CMP100 state")
    for name, digest in state["files"].items():
        if (
            not allowed(Path(name), paths)
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise HostError("invalid managed CMP100 path/hash")
    for kernel, digest in state["kernels"].items():
        driver.valid_kernel(kernel)
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise HostError("invalid CMP100 kernel checksum")
    if not isinstance(state.get("firmware", {}), dict):
        raise HostError("invalid CMP100 firmware records")
    if state["enabled"]:
        if (
            type(state.get("pcie")) is not int
            or state["pcie"] not in {0, 2, 3}
            or state.get("revision") != REVISION
            or not state["kernels"]
            or not isinstance(state.get("armed_boot_id"), str)
        ):
            raise HostError("incomplete enabled CMP100 state")
        if identities(select(state["cards"])) != state["cards"] or len(
            {c["pci"] for c in state["cards"]}
        ) != len(state["cards"]):
            raise HostError("invalid CMP100 card records")
        if set(state.get("firmware", {})) != set(STOCK):
            raise HostError("incomplete CMP100 firmware records")
    for name, record in state.get("firmware", {}).items():
        if (
            name not in STOCK
            or not isinstance(record, dict)
            or type(record.get("present")) is not bool
            or not isinstance(record.get("path"), str)
            or not Path(record["path"]).is_absolute()
            or ".." in Path(record["path"]).parts
        ):
            raise HostError("invalid CMP100 firmware record")
    return state


def load_state(paths=PATHS) -> dict:
    return validate_state(
        read_json(
            paths.state,
            {
                "schema": SCHEMA,
                "files": {},
                "kernels": {},
                "cards": [],
                "enabled": False,
            },
        ),
        paths,
    )


def trust_runtime(paths=PATHS):
    for path in (
        paths.state,
        paths.journal,
        paths.runtime / "in-progress",
        paths.runtime / "last-boot.json",
    ):
        driver.trusted(path)
    driver.trusted(paths.runtime, True)
    driver.trusted(paths.lib, True)


def _refresh(kernels):
    run(["systemctl", "daemon-reload"])
    for kernel in kernels:
        run(["update-initramfs", "-u", "-k", driver.valid_kernel(kernel)], timeout=900)


def recover_transaction(paths=PATHS):
    trust_runtime(paths)
    if not paths.journal.exists():
        return
    driver.trusted(paths.journal)
    journal = read_json(paths.journal)
    if (
        not isinstance(journal, dict)
        or journal.get("schema") != SCHEMA
        or not isinstance(journal.get("before"), dict)
        or not isinstance(journal.get("after"), dict)
        or set(journal["before"]) != set(journal["after"])
        or not isinstance(journal.get("kernels"), list)
    ):
        raise HostError("invalid CMP100 transaction")
    validate_state(journal.get("state"), paths)
    for kernel in journal["kernels"]:
        driver.valid_kernel(kernel)
    restored = {}
    for name, old in journal["before"].items():
        path = Path(name)
        if not allowed(path, paths):
            raise HostError("unexpected CMP100 recovery path")
        driver.trusted(path)
        if old is not None and (
            not isinstance(old, dict) or not isinstance(old.get("data"), str)
        ):
            raise HostError("invalid CMP100 recovery snapshot")
        after = journal["after"][name]
        if after is not None and (
            not isinstance(after, str) or not re.fullmatch(r"[0-9a-f]{64}", after)
        ):
            raise HostError("invalid CMP100 recovery checksum")
        payload = base64.b64decode(old["data"], validate=True) if old else None
        digest = hashlib.sha256(payload).hexdigest() if old else None
        if old and old.get("mode") not in {0o600, 0o644, 0o755}:
            raise HostError("invalid CMP100 recovery mode")
        if path.exists() and sha256_file(path) not in {digest, journal["after"][name]}:
            raise HostError(f"CMP100 file changed during recovery: {path}")
        restored[path] = (payload, old["mode"]) if old else None
    for path, old in restored.items():
        if old is None:
            path.unlink(missing_ok=True)
        else:
            atomic_write(path, *old)
    _refresh(journal["kernels"])
    write_json(paths.state, journal["state"], 0o644)
    paths.journal.unlink()


def commit(changes, state, kernels, paths=PATHS):
    trust_runtime(paths)
    validate_state(state, paths)
    kernels = [driver.valid_kernel(k) for k in kernels]
    old = load_state(paths)
    before, after = {}, {}
    for path, value in changes.items():
        if not allowed(path, paths):
            raise HostError("unexpected CMP100 install path")
        driver.trusted(path)
        if path.exists() and sha256_file(path) != old["files"].get(str(path)):
            raise HostError(f"CMP100 path already exists or was modified: {path}")
        before[str(path)] = (
            {
                "data": base64.b64encode(path.read_bytes()).decode(),
                "mode": path.stat().st_mode & 0o777,
            }
            if path.exists()
            else None
        )
        after[str(path)] = hashlib.sha256(value[0]).hexdigest() if value else None
    driver.mkdir(paths.state.parent)
    write_json(
        paths.journal,
        {
            "schema": SCHEMA,
            "state": old,
            "before": before,
            "after": after,
            "kernels": kernels,
        },
    )
    try:
        for path, value in changes.items():
            if value:
                atomic_write(path, *value)
                state["files"][str(path)] = after[str(path)]
            else:
                path.unlink(missing_ok=True)
                state["files"].pop(str(path), None)
        _refresh(kernels)
        write_json(paths.state, state, 0o644)
        paths.journal.unlink()
    except BaseException as error:
        try:
            recover_transaction(paths)
        except Exception as recovery:
            raise HostError(
                f"CMP100 installation failed: {error}; recovery pending: {recovery}. Run cmp100 disable before rebooting."
            ) from error
        raise


def preflight(paths=PATHS):
    require_root()
    for path in (
        paths.state,
        paths.journal,
        paths.unit,
        paths.wants,
        paths.modprobe,
        paths.kernel_hook,
        paths.headers_hook,
    ):
        driver.trusted(path)
    for path in (paths.lib, paths.runtime, paths.cache):
        driver.trusted(path, True)
    for command in (
        "make",
        "gcc",
        "modinfo",
        "modprobe",
        "update-initramfs",
        "systemctl",
        "busybox",
        "setpci",
        "fuser",
        "nvidia-smi",
    ):
        if shutil.which(command) is None:
            raise HostError(f"CMP100 requires {command}; install prerequisites first")
    if "devmem" not in run(["busybox", "--list"]).stdout.split():
        raise HostError("CMP100 requires BusyBox built with the devmem applet")
    require_secure_boot_disabled()
    if os.uname().machine != "x86_64":
        raise HostError("CMP100 requires x86_64")
    if driver.load_state()["files"]:
        raise HostError(
            "roll back the maintained open CMP driver before installing CMP100"
        )
    if read_json(Path("/var/lib/nvparadise/tensor.json"), {}).get("cards"):
        raise HostError(
            "disable the existing Tensor boot configuration before installing CMP100"
        )
    for legacy in (
        "/etc/cmp100-unlock.conf",
        "/etc/modprobe.d/cmp100-unlock.conf",
        "/etc/systemd/system/cmp100-unlock.service",
        "/usr/local/sbin/cmp100-unlock",
    ):
        if Path(legacy).exists():
            raise HostError(
                "remove the standalone CMP100 installation before NVParadise takes ownership"
            )
    for unit in (
        "cmp100-tensor-unlock.service",
        "cmp100-pcie-gen2.service",
        "cmp100-firmware-prepare.service",
    ):
        if run(["systemctl", "is-enabled", unit], check=False).returncode == 0:
            raise HostError(f"disable the conflicting legacy service first: {unit}")


def check_driver(cards, kernels):
    for kernel in kernels:
        if kernel != KERNEL:
            raise HostError(
                f"CMP100 currently requires the reviewed Nouveau kernel {KERNEL}; other kernels need qualification"
            )
        if (
            run(["modinfo", "-k", kernel, "-F", "version", "nvidia"]).stdout.strip()
            != DRIVER
            or run(["modinfo", "-k", kernel, "-F", "license", "nvidia"]).stdout.strip()
            != "NVIDIA"
        ):
            raise HostError(
                f"CMP100 requires proprietary NVIDIA {DRIVER} for every boot kernel"
            )
    output = run(
        [
            "nvidia-smi",
            "--query-gpu=pci.bus_id,driver_version,vbios_version",
            "--format=csv,noheader",
        ],
        timeout=30,
    ).stdout
    rows = {}
    for line in output.splitlines():
        values = [v.strip().lower() for v in line.split(",")]
        if len(values) == 3:
            rows[values[0][-12:]] = values[1:]
    for card in cards:
        if rows.get(card["pci"]) != [DRIVER, VBIOS[card["device"]]]:
            raise HostError(
                f"CMP100 driver/VBIOS mismatch at {card['pci']}; expected {DRIVER} / {VBIOS[card['device']]}"
            )


def check_topology(cards, pcie, sysfs=Path("/sys/bus/pci/devices")):
    if not pcie:
        return
    for card in cards:
        endpoint = (sysfs / card["pci"]).resolve()
        if not endpoint.is_dir():
            raise HostError("CMP100 endpoint disappeared")
        siblings = {
            p
            for p in endpoint.parent.iterdir()
            if re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", p.name)
        }
        if siblings != {endpoint} or not re.fullmatch(
            r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", endpoint.parent.name
        ):
            raise HostError(
                "CMP100 PCIe changes require an isolated downstream port; select --pcie 0 for this topology"
            )


def firmware_inputs(paths=PATHS):
    result, records = {}, {}
    for name, (relative, expected) in STOCK.items():
        path = paths.firmware / relative
        resolved = path.resolve()
        driver.trusted(resolved)
        present = path.is_file()
        if present:
            data = path.read_bytes()
        elif Path(str(path) + ".zst").is_file():
            compressed = Path(str(path) + ".zst").resolve()
            driver.trusted(compressed)
            data = subprocess.run(
                ["zstd", "-dc", str(compressed)],
                check=True,
                capture_output=True,
                timeout=30,
            ).stdout
        elif Path(str(path) + ".xz").is_file():
            compressed = Path(str(path) + ".xz").resolve()
            driver.trusted(compressed)
            data = lzma.decompress(compressed.read_bytes())
        else:
            raise HostError(
                f"missing stock GV100 firmware: {path}; install linux-firmware"
            )
        if hashlib.sha256(data).hexdigest() != expected:
            raise HostError(f"CMP100 stock firmware checksum mismatch: {name}")
        result[name] = data
        records[name] = {"path": str(resolved), "present": present}
    return result, records


def manager_archive():
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in (*driver.manager_source_names(), "cmp100.py", "cmp100_adapter.py"):
            archive.writestr(
                "nvparadise/" + name, files("nvparadise").joinpath(name).read_bytes()
            )
        archive.writestr(
            "nvparadise/assets/" + SOURCE_NAME,
            _source_bytes(),
        )
        archive.writestr(
            "__main__.py",
            "from nvparadise.cmp100 import manager_main\nraise SystemExit(manager_main())\n",
        )
    return output.getvalue()


@dataclass
class Prepared:
    state: dict
    previous: dict
    changes: dict
    kernels: list
    paths: Paths


@operations.staged("Checking CMP100 requirements")
def prepare(pcie=2, paths=PATHS, kernels=None) -> Prepared:
    if pcie not in {0, 2, 3}:
        raise HostError("CMP100 PCIe mode must be 0, 2 or 3")
    preflight(paths)
    recover_transaction(paths)
    previous = load_state(paths)
    if (paths.runtime / "in-progress").exists():
        raise HostError(
            "interrupted CMP100 hardware run; cold boot and run cmp100 recover first"
        )
    cards = select()
    check_topology(cards, pcie)
    kernels = sorted(
        set(driver.valid_kernel(k) for k in (kernels or driver.boot_kernels()))
    )
    check_driver(cards, kernels)
    inputs, firmware = firmware_inputs(paths)
    state = copy.deepcopy(previous)
    state.update(
        cards=identities(cards),
        pcie=pcie,
        enabled=True,
        revision=REVISION,
        firmware=previous.get("firmware", firmware),
        armed_boot_id=boot_id(),
    )
    source = source_members()
    changes = {}
    driver.mkdir(paths.cache)
    with tempfile.TemporaryDirectory(dir=paths.cache) as temporary:
        workspace = Path(temporary)
        for name, data in source.items():
            p = workspace / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        for name, data in inputs.items():
            (workspace / name).write_bytes(data)
            changes[paths.runtime / "stock" / name] = (data, 0o644)
        out = workspace / "payloads"
        run(
            [
                sys.executable,
                str(workspace / "tools/build_payloads.py"),
                "--fecs",
                str(workspace / "fecs_sig.bin"),
                "--bl",
                str(workspace / "bl.bin"),
                "--ucode",
                str(workspace / "ucode_load.bin"),
                "--output",
                str(out),
            ]
        )
        for name, expected in PAYLOADS.items():
            if sha256_file(out / name) != expected:
                raise HostError("CMP100 payload derivation checksum mismatch")
            changes[paths.lib / "payloads" / name] = ((out / name).read_bytes(), 0o644)
        manifest = dict(
            zip(
                ("STOCK_FECS_SHA", "STOCK_BL_SHA", "STOCK_UCODE_SHA"),
                [v[1] for v in STOCK.values()],
            )
        )
        manifest.update(
            zip(
                (
                    "CUSTOM_FECS_SHA",
                    "CUSTOM_BL_SHA",
                    "CUSTOM_UCODE_SHA",
                    "PCIE_POLICY_UCODE_SHA",
                    "PCIE_VECTOR_UCODE_SHA",
                ),
                PAYLOADS.values(),
            )
        )
        for kernel in kernels:
            headers = paths.modules / kernel / "build"
            if not headers.is_dir():
                raise HostError(f"missing CMP100 build headers for {kernel}")
            driver.trusted(headers.resolve(), True)
            run(["make", "-C", str(workspace / "src"), f"KDIR={headers}", "clean"])
            compiler = shutil.which("gcc-12")
            if compiler is None:
                raise HostError(
                    "CMP100 on the reviewed Ubuntu 6.8 kernel requires gcc-12"
                )
            run(
                [
                    "make",
                    "-C",
                    str(workspace / "src"),
                    f"KDIR={headers}",
                    f"CC={compiler}",
                ],
                timeout=300,
            )
            module = workspace / "src/gv100_nouveau_acr_hook.ko"
            if (
                run(["modinfo", "-F", "vermagic", str(module)]).stdout.split()[0]
                != kernel
            ):
                raise HostError("CMP100 hook kernel mismatch")
            data = module.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            state["kernels"][kernel] = digest
            directory = paths.lib / "kernels" / kernel
            changes[directory / module.name] = (data, 0o644)
            values = {**manifest, "HOOK_SHA": digest, "HOOK_KVER": kernel}
            changes[directory / "manifest.env"] = (
                "".join(f"{key}={value}\n" for key, value in values.items()).encode(),
                0o600,
            )
    manager = paths.lib / "manager.pyz"
    interpreter = Path(sys.executable).resolve()
    driver.trusted(interpreter)
    if not os.access(interpreter, os.X_OK):
        raise HostError("CMP100 Python interpreter is not executable")
    # A target drop-in avoids modifying or taking ownership of enable symlinks.
    unit = f'''[Unit]
Description=NVParadise CMP 100-210 Tensor and PCIe unlock
After=systemd-modules-load.service systemd-udev-settle.service
Wants=systemd-udev-settle.service
Before=display-manager.service nvidia-persistenced.service docker.service containerd.service ollama.service systemd-user-sessions.service
ConditionKernelCommandLine=!cmp100.skip
[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart="{interpreter}" "{manager}" boot
# Do not kill an uninterruptible Nouveau bind/unbind while firmware is staged.
TimeoutStartSec=infinity
TimeoutStopSec=infinity
'''
    hook = (
        "#!/bin/sh\nset -eu\nexec "
        + shlex.quote(str(interpreter))
        + " "
        + shlex.quote(str(manager))
        + ' rebuild "${1:?kernel required}"\n'
    )
    config = f"CMP100_BDFS='{' '.join(c['pci'] for c in cards)}'\nCMP100_PCIE={pcie}\nCMP100_RETRAIN_ATTEMPTS=3\nCMP100_STOP_SERVICES=''\n"
    changes.update(
        {
            paths.lib / "runner": (
                cmp100_adapter.adapt(source["sbin/cmp100-unlock"]),
                0o755,
            ),
            paths.lib / "config": (config.encode(), 0o600),
            manager: (manager_archive(), 0o644),
            paths.lib / SOURCE_NAME: (
                _source_bytes(),
                0o644,
            ),
            paths.lib / "LICENSE": (source["LICENSE"], 0o644),
            paths.unit: (unit.encode(), 0o644),
            paths.wants: (b"[Unit]\nWants=nvparadise-cmp100.service\n", 0o644),
            paths.modprobe: (
                b"# Managed CMP100 boot handoff\nblacklist nouveau\noptions nouveau modeset=0\nblacklist nvidia_drm\n",
                0o644,
            ),
            paths.kernel_hook: (hook.encode(), 0o755),
            paths.headers_hook: (hook.encode(), 0o755),
        }
    )
    return Prepared(state, previous, changes, kernels, paths)


@operations.staged("Installing boot setup")
def publish(prepared: Prepared):
    paths = prepared.paths
    if load_state(paths) != prepared.previous or paths.journal.exists():
        raise HostError("CMP100 configuration changed during preparation")
    if identities(select()) != prepared.state["cards"]:
        raise HostError("CMP100 inventory changed during preparation")
    commit(prepared.changes, prepared.state, prepared.kernels, paths)
    return {
        "status": "cmp100-enabled",
        "cards": prepared.state["cards"],
        "pcie": prepared.state["pcie"],
        "setting": "Enabled for next cold boot",
        "hardware_qualified": False,
        "next": "Power off and on, then check CMP100 status. Rescue option: cmp100.skip",
    }


def enable(pcie=2, paths=PATHS):
    return publish(prepare(pcie, paths))


def restore_firmware(state, paths=PATHS, removing=False):
    restores = []
    for name, record in state.get("firmware", {}).items():
        if name not in STOCK:
            raise HostError("invalid CMP100 firmware record")
        path = Path(record["path"])
        if path != (paths.firmware / STOCK[name][0]).resolve():
            raise HostError("CMP100 firmware link changed")
        driver.trusted(path)
        if path.exists() and sha256_file(path) not in {
            STOCK[name][1],
            *PAYLOADS.values(),
        }:
            raise HostError(f"CMP100 firmware changed externally: {path}")
        stock = paths.runtime / "stock" / name
        driver.trusted(stock)
        if sha256_file(stock) != STOCK[name][1]:
            raise HostError("CMP100 recovery firmware checksum mismatch")
        restores.append((path, stock.read_bytes(), removing and not record["present"]))
    # Validate the entire set before changing any shared firmware file.
    for path, payload, remove in restores:
        if remove:
            path.unlink(missing_ok=True)
        elif not path.exists() or path.read_bytes() != payload:
            atomic_write(path, payload)


def disable(paths=PATHS):
    require_root()
    recover_transaction(paths)
    state = load_state(paths)
    if not (
        state["files"] or state["kernels"] or state.get("firmware") or state["enabled"]
    ):
        return {
            "status": "cmp100-disabled",
            "changed": False,
            "setting": "No NVParadise CMP100 unlock is configured",
        }
    restore_firmware(state, paths, removing=True)
    changes = {Path(name): None for name in state["files"]}
    new = {"schema": SCHEMA, "files": {}, "kernels": {}, "cards": [], "enabled": False}
    commit(changes, new, sorted(state["kernels"]), paths)
    return {
        "status": "cmp100-disabled",
        "next": "Power off and on to finish disabling the unlock.",
    }


@operations.staged("Restoring firmware")
def recover_hardware(paths=PATHS):
    require_root()
    trust_runtime(paths)
    recover_transaction(paths)
    state = load_state(paths)
    marker = paths.runtime / "in-progress"
    driver.trusted(marker)
    if marker.exists() and marker.read_text().strip() == boot_id():
        raise HostError(
            "power off and boot with cmp100.skip before clearing this boot's interrupted run"
        )
    restore_firmware(state, paths)
    marker.unlink(missing_ok=True)
    return {
        "status": "cmp100-recovered",
        "next": "Firmware restored. Check status before retrying.",
    }


def state_identity(state):
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


def status(paths=PATHS):
    state = load_state(paths)
    changed = [
        name
        for name, digest in state["files"].items()
        if not Path(name).is_file() or sha256_file(Path(name)) != digest
    ]
    receipt = read_json(paths.runtime / "last-boot.json", {})
    if not isinstance(receipt, dict):
        raise HostError("invalid CMP100 boot receipt")
    confirmed = (
        state["enabled"]
        and not changed
        and not paths.journal.exists()
        and not (paths.runtime / "in-progress").exists()
        and receipt.get("boot_id") == boot_id()
        and receipt.get("state_identity") == state_identity(state)
        and receipt.get("passed") is True
        and receipt.get("kernel") == os.uname().release
        and identities(nvidia_devices()) == state["cards"]
        and state.get("armed_boot_id") != boot_id()
    )
    return {
        "status": "cmp100-status",
        "setting": "Enabled for boot" if state["enabled"] else "Disabled",
        "cards": state["cards"],
        "pcie": state.get("pcie"),
        "kernels": sorted(state["kernels"]),
        "changed_files": changed,
        "pending_recovery": paths.journal.exists()
        or (paths.runtime / "in-progress").exists(),
        "observed": "Boot unlock confirmed; performance not tested"
        if confirmed
        else "No current successful boot receipt",
        "last_boot": receipt,
        "hardware_qualified": False,
    }


def boot(paths=PATHS):
    trust_runtime(paths)
    state = load_state(paths)
    if (
        not state["enabled"]
        or "cmp100.skip" in Path("/proc/cmdline").read_text().split()
    ):
        return
    if state.get("armed_boot_id") == boot_id():
        raise HostError(
            "CMP100 setup requires a new cold boot; live application is not supported"
        )
    if paths.journal.exists() or status(paths)["changed_files"]:
        raise HostError("CMP100 installation is changed or has pending recovery")
    for name in state["files"]:
        driver.trusted(Path(name))
    cards = select()
    if identities(cards) != state["cards"]:
        raise HostError("CMP100 inventory changed; rebuild the boot configuration")
    kernel = os.uname().release
    if kernel not in state["kernels"]:
        raise HostError("CMP100 hook has not been built for this kernel")
    required = {paths.lib / name for name in ("runner", "config", "manager.pyz")}
    required.update(
        paths.lib / "kernels" / kernel / name
        for name in ("manifest.env", "gv100_nouveau_acr_hook.ko")
    )
    required.update(paths.lib / "payloads" / name for name in PAYLOADS)
    required.update(paths.runtime / "stock" / name for name in STOCK)
    if not required.issubset({Path(name) for name in state["files"]}):
        raise HostError(
            "CMP100 boot files are not completely recorded in the installation state"
        )
    check_driver(cards, [kernel])
    check_topology(cards, state["pcie"])
    restore_firmware(state, paths)
    if (paths.runtime / "in-progress").exists():
        raise HostError(
            "unfinished CMP100 run; cold boot with cmp100.skip, then run cmp100 recover"
        )
    environment = {
        "PATH": "/usr/sbin:/usr/bin:/sbin:/bin",
        "LANG": "C.UTF-8",
        "CMP100_CONF": str(paths.lib / "config"),
        "CMP100_STATE_DIR": str(paths.runtime),
        "CMP100_LIB_DIR": str(paths.lib),
    }
    receipt = {
        "boot_id": boot_id(),
        "cards": state["cards"],
        "pcie": state["pcie"],
        "kernel": kernel,
        "state_identity": state_identity(state),
        "passed": False,
    }
    write_json(paths.runtime / "last-boot.json", receipt, 0o644)
    # A timeout cannot cancel D-state sysfs I/O safely. Retain the marker if a
    # host hangs; use a cold boot with cmp100.skip for manual recovery.
    result = run(
        ["bash", str(paths.lib / "runner")], env=environment, check=False, timeout=None
    )
    receipt.update(exit_code=result.returncode)
    write_json(paths.runtime / "last-boot.json", receipt, 0o644)
    restore_firmware(state, paths)
    receipt["passed"] = (
        result.returncode == 0 and not (paths.runtime / "in-progress").exists()
    )
    write_json(paths.runtime / "last-boot.json", receipt, 0o644)
    if not receipt["passed"]:
        raise HostError(
            "CMP100 boot unlock failed; cold boot with cmp100.skip, then run cmp100 recover"
        )


def manager_main():
    try:
        if not (
            sys.argv[1:] == ["boot"] or len(sys.argv) == 3 and sys.argv[1] == "rebuild"
        ):
            raise HostError("invalid CMP100 manager action")
        with operation_lock():
            if sys.argv[1:] == ["boot"]:
                boot()
            elif len(sys.argv) == 3 and sys.argv[1] == "rebuild":
                state = load_state()
                if state["enabled"]:
                    publish(
                        prepare(
                            state["pcie"], kernels=[driver.valid_kernel(sys.argv[2])]
                        )
                    )
            else:
                raise HostError("invalid CMP100 manager action")
        return 0
    except (HostError, FileError, OSError, ValueError, KeyError) as error:
        print("NVParadise CMP100: " + operations.safe_text(error), file=sys.stderr)
        return 1
