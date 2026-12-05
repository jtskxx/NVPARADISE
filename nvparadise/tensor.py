"""Per-card, reversible boot setup for pinned Ampere and experimental Ada modules.

No live register writes, NVIDIA driver replacement, or CMP/DSOV operations
are performed by this adapter. The GPL module is built as a separate program.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import platform
import re
import shutil
import stat
import sys
import tarfile
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import Callable

from . import (
    initramfs,
    operations,
    tensor_ad103,
    tensor_ada,
    tensor_ada_laptop,
    tensor_ada_laptop_backend,
    tensor_mobile,
    tensor_turing,
)
from .files import atomic_write, read_backend_source, read_json, sha256_file, write_json
from .gpu_profiles import PROFILES_BY_KEY, tensor_devices
from .host import (
    HostError,
    boot_id,
    normalize_bdf,
    require_root,
    require_secure_boot_disabled,
    run,
)
from .tensor_source import firmware_inputs

BACKEND_ADAPTERS = {
    "ada": tensor_ada,
    "ada_laptop": tensor_ada_laptop_backend,
    "ad103": tensor_ad103,
    "turing": tensor_turing,
    "mobile": tensor_mobile,
}
MANUAL_ADAPTERS = {
    tensor_mobile.PROFILE: tensor_mobile,
    tensor_ada_laptop.PROFILE: tensor_ada_laptop,
}

UPSTREAM_REVISION = "4189b17711bd487d9ea4a8ff0055e6d58d19d6d3"
SOURCE_NAME = "gpu-unlock-4189b17.tar.gz"
SOURCE_SHA256 = "f6f3d6078d3f041fa5f8907084d0ce877de73b9536e5ade377e3e6d6ab5f0dbf"
MODULE_VERSION = "1.0.0"
FIRMWARE_VERSION = "610.43.03"
SCHEMA = "nvparadise.tensor.v1"


@dataclass(frozen=True)
class TensorPaths:
    state: Path = Path("/var/lib/nvparadise/tensor.json")
    journal: Path = Path("/var/lib/nvparadise/tensor-transaction.json")
    backend: Path = Path("/var/lib/nvparadise/tensor-backend.json")
    cache: Path = Path("/var/cache/nvparadise/tensor")
    source: Path = Path("/usr/src/gpu-unlock-1.0.0")
    firmware: Path = Path("/usr/lib/firmware/gpu-unlock/610.43.03")
    hook: Path = Path("/etc/initramfs-tools/hooks/nvparadise-tensor")
    early: Path = Path("/etc/initramfs-tools/scripts/init-top/00-nvparadise-tensor")
    backend_ada: Path = Path("/var/lib/nvparadise/tensor-ada-backend.json")
    cache_ada: Path = Path("/var/cache/nvparadise/tensor-ada")
    source_ada: Path = Path("/usr/src/nvparadise-ada-unlock-1.1.1.nvp2")
    firmware_ada: Path = Path("/usr/lib/firmware/nvparadise-ada-unlock/610.43.03")
    backend_ada_laptop: Path = Path(
        "/var/lib/nvparadise/tensor-ada-laptop-backend.json"
    )
    cache_ada_laptop: Path = Path("/var/cache/nvparadise/tensor-ada-laptop")
    source_ada_laptop: Path = Path("/usr/src/nvparadise-ada-laptop-unlock-1.0.0.nvp1")
    firmware_ada_laptop: Path = Path(
        "/usr/lib/firmware/nvparadise-ada-laptop-unlock/610.43.03"
    )
    backend_ad103: Path = Path("/var/lib/nvparadise/tensor-ad103-backend.json")
    cache_ad103: Path = Path("/var/cache/nvparadise/tensor-ad103")
    source_ad103: Path = Path("/usr/src/nvparadise-ad103-unlock-1.1.1.nvp2")
    firmware_ad103: Path = Path("/usr/lib/firmware/nvparadise-ad103-unlock/610.43.03")
    backend_turing: Path = Path("/var/lib/nvparadise/tensor-turing-backend.json")
    cache_turing: Path = Path("/var/cache/nvparadise/tensor-turing")
    source_turing: Path = Path("/usr/src/nvparadise-turing-unlock-2.0.0.nvp1")
    firmware_turing: Path = Path("/usr/lib/firmware/nvparadise-turing-unlock/610.43.03")
    backend_mobile: Path = Path("/var/lib/nvparadise/tensor-mobile-backend.json")
    cache_mobile: Path = Path("/var/cache/nvparadise/tensor-mobile")
    source_mobile: Path = Path("/usr/src/nvparadise-omen-unlock-1.0.0.nvp1")
    firmware_mobile: Path = Path("/usr/lib/firmware/nvparadise-omen-unlock/610.43.03")


PATHS = TensorPaths()


def source_members(backend: str = "ampere") -> dict[str, bytes]:
    if backend not in {"ampere", *BACKEND_ADAPTERS}:
        raise HostError("unknown Tensor backend")
    adapter = BACKEND_ADAPTERS.get(backend)
    name = adapter.SOURCE_NAME if adapter else SOURCE_NAME
    expected = adapter.SOURCE_SHA256 if adapter else SOURCE_SHA256
    payload = read_backend_source(files("nvparadise"), name)
    if hashlib.sha256(payload).hexdigest() != expected:
        raise HostError("embedded gpu-unlock source checksum mismatch")
    members = {}
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts:
                raise HostError("unsafe path in gpu-unlock source")
            if member.isdir():
                continue
            if (
                not member.isfile()
                or member.size > 8 * 1024 * 1024
                or member.name in members
            ):
                raise HostError("invalid member in gpu-unlock source")
            members[member.name] = archive.extractfile(member).read()
    if adapter:
        return adapter.adapt(members)
    # The default backend has no adapter; keep its firmware inputs usable on
    # supported hosts like every adapted backend.
    return firmware_inputs(members)


def card_backends(cards: dict[str, dict]) -> set[str]:
    backends = set()
    for pci, card in cards.items():
        profile = PROFILES_BY_KEY.get(card.get("profile"))
        if (
            normalize_bdf(pci) != pci
            or profile is None
            or card.get("device") not in profile.device_ids
        ):
            raise HostError("invalid tensor boot target")
        if profile.manual_only:
            MANUAL_ADAPTERS[profile.key].validate_record(
                card.get("platform"), card.get("device")
            )
        backends.add(profile.backend)
    return backends


def _trusted(path: Path, *, directory: bool = False) -> None:
    """Reject writable or linked root execution/state paths before using them."""
    if not path.is_absolute():
        raise HostError(f"tensor path must be absolute: {path}")
    for item in (*reversed(path.parents), path):
        try:
            info = item.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode):
            # /lib and /usr/lib are handled by using resolved module filenames,
            # never by accepting links in our managed configuration paths.
            raise HostError(f"linked tensor path is not supported: {item}")
        if info.st_uid != 0 or info.st_mode & 0o022:
            raise HostError(
                f"tensor path must be root-owned and not writable by others: {item}"
            )
        expected_dir = item != path or directory
        if not (
            stat.S_ISDIR(info.st_mode) if expected_dir else stat.S_ISREG(info.st_mode)
        ):
            raise HostError(f"unexpected tensor path type: {item}")


def _mkdir(path: Path) -> None:
    _trusted(path, directory=True)
    path.mkdir(parents=True, exist_ok=True, mode=0o755)


def _validate_state(state: dict, paths: TensorPaths) -> dict:
    if not isinstance(state, dict) or state.get("schema") != SCHEMA:
        raise HostError("invalid Tensor Core unlock state")
    cards, records = state.get("cards"), state.get("files")
    if not isinstance(cards, dict) or not isinstance(records, dict):
        raise HostError("incomplete Tensor Core unlock state")
    if set(records) - {str(paths.hook), str(paths.early)}:
        raise HostError("unexpected managed tensor boot path")
    if any(
        not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
        for value in records.values()
    ):
        raise HostError("invalid tensor boot file checksum")
    for pci, card in cards.items():
        if (
            not isinstance(pci, str)
            or not isinstance(card, dict)
            or normalize_bdf(pci) != pci
        ):
            raise HostError("invalid tensor GPU entry")
        key = card.get("profile")
        profile = PROFILES_BY_KEY.get(key) if isinstance(key, str) else None
        if profile is None or card.get("device") not in profile.device_ids:
            raise HostError("invalid tensor GPU profile/PCI identity")
        if profile.manual_only:
            MANUAL_ADAPTERS[key].validate_record(
                card.get("platform"), card.get("device")
            )
    return state


def load_state(paths: TensorPaths = PATHS) -> dict:
    return _validate_state(
        read_json(paths.state, {"schema": SCHEMA, "cards": {}, "files": {}}), paths
    )


def select_device(profile_key: str, pci: str) -> dict:
    pci = normalize_bdf(pci)
    profile = PROFILES_BY_KEY[profile_key]
    device = next((item for item in tensor_devices() if item["pci"] == pci), None)
    if device is None or device["profile"] != profile_key:
        raise HostError(
            f"{profile.name} with a supported PCI ID was not detected at {pci}"
        )
    return device


def render_boot_files(
    cards: dict[str, dict], paths: TensorPaths = PATHS
) -> dict[Path, bytes]:
    if not cards:
        return {}
    backends = card_backends(cards)
    # manual_add_modules includes MODULE_FIRMWARE declarations and dependencies.
    # This hook also makes udev depend on our loader in the generated image;
    # ordering is explicit, rather than relying on lexicographic script order.
    hook = """#!/bin/sh
set -eu
case "${1:-}" in prereqs) exit 0;; esac
. /usr/share/initramfs-tools/hook-functions
@MODULES@
test -f "$DESTDIR/scripts/init-top/udev"
test -f "$DESTDIR/scripts/init-top/00-nvparadise-tensor"
udev="$DESTDIR/scripts/init-top/udev"
{
    head -n 1 "$udev"
    printf '%s\\n' 'case "${1:-}" in prereqs) echo 00-nvparadise-tensor;; esac'
    tail -n +2 "$udev"
} > "$udev.nvparadise"
chmod 755 "$udev.nvparadise"
mv "$udev.nvparadise" "$udev"
"""
    early = """#!/bin/sh
case "${1:-}" in prereqs) exit 0;; esac
# Rescue opt-out: append nvparadise.tensor=off in the bootloader.
case " $(cat /proc/cmdline) " in *" nvparadise.tensor=off "*) exit 0;; esac
targets=""
add_card() {
    pci="$1"; expected="$2"
    vendor=$(cat "/sys/bus/pci/devices/$pci/vendor" 2>/dev/null) || return 0
    device=$(cat "/sys/bus/pci/devices/$pci/device" 2>/dev/null) || return 0
    if [ "$vendor:$device" != "0x10de:0x$expected" ]; then
        echo "nvparadise_tensor: $pci identity changed; skipped" > /dev/kmsg
        return 0
    fi
    targets="${targets:+$targets,}$pci"
}
"""
    modules = []
    if any(PROFILES_BY_KEY[card["profile"]].manual_only for card in cards.values()):
        # The AC device must exist before the fail-closed laptop guard runs.
        modules.append("manual_add_modules ac")
        early += "modprobe ac 2>/dev/null || true\n"
    if any(card["profile"] == tensor_mobile.PROFILE for card in cards.values()):
        modules.append("manual_add_modules hp_wmi")
        early += "modprobe hp_wmi 2>/dev/null || true\n"
    for backend in sorted(backends):
        module = (
            BACKEND_ADAPTERS[backend].MODULE
            if backend in BACKEND_ADAPTERS
            else "gpu_unlock"
        )
        modules.append(f"manual_add_modules {module}")
        early += 'targets=""\n'
        selected = {
            pci: card
            for pci, card in cards.items()
            if PROFILES_BY_KEY[card["profile"]].backend == backend
        }
        for pci, card in sorted(selected.items()):
            if PROFILES_BY_KEY[card["profile"]].manual_only:
                early += MANUAL_ADAPTERS[card["profile"]].boot_guard(
                    pci, card["platform"]
                )
            else:
                early += f"add_card {pci} {card['device']}\n"
        flags = (
            BACKEND_ADAPTERS[backend].OPTIONS_BY_ID
            if backend in BACKEND_ADAPTERS
            else {}
        )
        options = "".join(
            " " + flag + "=1"
            for flag in sorted(
                {
                    flags[card["device"]]
                    for card in selected.values()
                    if card["device"] in flags
                }
            )
        )
        early += f'''if [ -n "$targets" ]; then
    echo "nvparadise_tensor: {module} requested $targets" > /dev/kmsg
    modprobe {module} "targets=$targets"{options} || \\
        echo "nvparadise_tensor: {module} load failed" > /dev/kmsg
fi
'''
    early += "exit 0\n"
    hook = hook.replace("@MODULES@", "\n".join(modules))
    return {paths.hook: hook.encode(), paths.early: early.encode()}


def _validate_managed(state: dict, paths: TensorPaths) -> None:
    for path in (paths.hook, paths.early):
        _trusted(path)
        if path.exists() and sha256_file(path) != state["files"].get(str(path)):
            raise HostError(
                f"tensor boot file is externally managed or changed: {path}"
            )


def _preflight(paths: TensorPaths, *, enabling: bool = False) -> None:
    require_root()
    if enabling and read_json(Path("/var/lib/nvparadise/cmp100.json"), {}).get(
        "enabled"
    ):
        raise HostError(
            "disable the separate CMP100 boot workflow before staging consumer Tensor targets"
        )
    for path in (
        paths.state,
        paths.journal,
        paths.backend,
        paths.backend_ada,
        paths.backend_ada_laptop,
        paths.backend_ad103,
        paths.backend_turing,
        paths.backend_mobile,
        paths.hook,
        paths.early,
    ):
        _trusted(path)
    for command in (
        "update-initramfs",
        "unmkinitramfs",
        "modinfo",
        "modprobe",
        "depmod",
    ):
        if shutil.which(command) is None:
            raise HostError(
                "Tensor boot setup currently requires Debian/Ubuntu initramfs-tools "
                f"and kmod; missing {command}"
            )
    if not Path("/usr/share/initramfs-tools/scripts/init-top/udev").is_file():
        raise HostError("the initramfs-tools udev boot script is required for ordering")
    if not enabling:
        return
    if platform.machine() != "x86_64":
        raise HostError("Tensor boot setup currently supports x86_64 hosts")
    require_secure_boot_disabled()
    cmdline = Path("/proc/cmdline").read_text()
    if re.search(
        r"(?:gpu[-_]unlock|turing[-_]unlock|nvparadise[-_](?:ada|ada[-_]laptop|ad103|turing|omen)[-_]unlock)\.",
        cmdline,
    ):
        raise HostError(
            "remove existing Tensor module boot options before NVParadise manages targets"
        )
    config = run(["modprobe", "--showconfig"]).stdout
    if re.search(
        r"^(?:options|install|softdep)\s+(?:gpu[-_]unlock|turing[-_]unlock|nvparadise[-_](?:ada|ada[-_]laptop|ad103|turing|omen)[-_]unlock)\b",
        config,
        re.M,
    ):
        raise HostError(
            "existing Tensor module modprobe settings need removal before NVParadise manages targets"
        )


def _firmware_hashes(members: dict[str, bytes]) -> dict[str, str]:
    manifest = json.loads(members["firmware/artifacts-610.43.03.json"])
    if "tu102_payload" in manifest:
        binary = manifest["source_artifacts"][1]
        return {
            **manifest["derived_assets"],
            "gsp_tu10x.bin": binary["firmware"][0]["sha256"],
            "v67-tu102-610.43.03.bin": manifest["tu102_payload"]["sha256"],
            "NVIDIA-LICENSE": binary["notice"]["sha256"],
        }
    hashes = {
        **manifest["derived_assets"],
        "gsp_ga10x.bin": manifest["source_artifacts"][2]["firmware"][0]["sha256"],
        "v67-ga102-610.43.03.bin": manifest["generated_payload"]["sha256"],
        "NVIDIA-LICENSE": manifest["source_artifacts"][2]["notice"]["sha256"],
    }
    if "firmware/ada-610.43.03.json" in members:
        ada = json.loads(members["firmware/ada-610.43.03.json"])
        hashes.update(ada["derived_assets"])
        hashes[ada["payload"]["filename"]] = ada["payload"]["sha256"]
    return hashes


def _module_path(kernel: str, module: str = "gpu_unlock") -> Path:
    value = run(["modinfo", "-k", kernel, "-n", module]).stdout.strip()
    path = Path(value).resolve()
    root = (Path("/lib/modules") / kernel).resolve()
    if root not in path.parents:
        raise HostError(f"{module} module is outside the selected kernel's module tree")
    _trusted(path)
    return path


def _boot_kernels() -> list[str]:
    running = platform.release()
    if not (Path("/boot") / f"initrd.img-{running}").is_file():
        raise HostError(
            "an initramfs-tools image for the running kernel is required in /boot"
        )
    kernels = {running}
    kernels.update(
        path.name.removeprefix("initrd.img-")
        for path in Path("/boot").glob("initrd.img-*")
        if path.is_file()
    )
    kernels.update(
        path.name
        for path in Path("/var/lib/initramfs-tools").glob("*")
        if path.is_file()
    )
    if any(not re.fullmatch(r"[A-Za-z0-9_.+-]+", kernel) for kernel in kernels):
        raise HostError("invalid kernel release in boot image list")
    return sorted(kernels)


def ensure_backend(paths: TensorPaths = PATHS, backend: str = "ampere") -> None:
    """Install exact source/firmware, then build the separate DKMS module."""
    members = source_members(backend)
    revision, package, version = UPSTREAM_REVISION, "gpu-unlock", MODULE_VERSION
    module_args = ()
    if backend in BACKEND_ADAPTERS:
        adapter = BACKEND_ADAPTERS[backend]
        paths = adapter.backend_paths(paths)
        revision, package, version = adapter.REVISION, adapter.PACKAGE, adapter.VERSION
        module_args = (adapter.MODULE,)
    _trusted(paths.backend)
    firmware_hashes = _firmware_hashes(members)
    kernels = _boot_kernels()
    minimum = getattr(BACKEND_ADAPTERS.get(backend), "MIN_KERNEL", None)
    if minimum:
        for kernel in kernels:
            version_match = re.match(r"^(\d+)\.(\d+)", kernel)
            if not version_match or tuple(map(int, version_match.groups())) < minimum:
                raise HostError(
                    f"{backend} Tensor backend requires kernel {minimum[0]}.{minimum[1]} or newer"
                )
    prefix = getattr(
        BACKEND_ADAPTERS.get(backend), "KERNEL_PREFIX", "kernel/gpu_unlock/"
    )
    module_files = {
        paths.source / PurePosixPath(name).name: payload
        for name, payload in members.items()
        if name.startswith(prefix)
    }
    # Do not replace a differently patched source/firmware installation.
    for path, payload in module_files.items():
        _trusted(path)
        if path.exists() and path.read_bytes() != payload:
            raise HostError(f"different gpu-unlock source is already installed: {path}")
    for name, expected in firmware_hashes.items():
        path = paths.firmware / name
        _trusted(path)
        if path.exists() and sha256_file(path) != expected:
            raise HostError(
                f"different gpu-unlock firmware is already installed: {path}"
            )
    receipt = read_json(paths.backend, {})
    modules = (
        receipt.get("modules", {})
        if isinstance(receipt, dict) and receipt.get("revision") == revision
        else {}
    )
    if not isinstance(modules, dict):
        raise HostError("invalid tensor backend receipt")
    pending = list(kernels)
    if all(path.is_file() for path in module_files) and all(
        (paths.firmware / name).is_file() for name in firmware_hashes
    ):
        for kernel in kernels:
            try:
                if sha256_file(_module_path(kernel, *module_args)) == modules.get(
                    kernel
                ):
                    pending.remove(kernel)
            except HostError:
                pass
    if not pending:
        return
    missing = [
        name for name in ("make", "cc", "dkms", "zstd") if shutil.which(name) is None
    ]
    no_headers = [
        kernel
        for kernel in pending
        if not (Path("/lib/modules") / kernel / "build").is_dir()
    ]
    if missing or no_headers:
        raise HostError(
            "Install build tools, DKMS, zstd and headers for all installed boot kernels first. "
            + ("Missing tools: " + ", ".join(missing) + ". " if missing else "")
            + ("Missing headers: " + ", ".join(no_headers) if no_headers else "")
        )
    _mkdir(paths.cache)
    source = paths.cache / revision
    _mkdir(source)
    for name, payload in members.items():
        path = source / name
        _mkdir(path.parent)
        _trusted(path)
        atomic_write(path, payload, 0o644)
    assets = paths.cache / "assets"
    _mkdir(assets)
    _mkdir(paths.cache / "inputs")
    for name in firmware_hashes:
        _trusted(assets / name)
    have_assets = all(
        (assets / name).is_file() and sha256_file(assets / name) == expected
        for name, expected in firmware_hashes.items()
    )
    if not have_assets:
        with operations.stage("Preparing firmware", animation="tensor"):
            run(
                [
                    "make",
                    "-C",
                    str(source),
                    "assets",
                    f"PYTHON={sys.executable}",
                    f"INPUTS={paths.cache / 'inputs'}",
                    f"ASSETS={assets}",
                ],
                timeout=3600,
            )
    for name, expected in firmware_hashes.items():
        if sha256_file(assets / name) != expected:
            raise HostError(f"generated tensor firmware checksum mismatch: {name}")
    for path, payload in module_files.items():
        _mkdir(path.parent)
        atomic_write(path, payload)
    _mkdir(paths.firmware)
    for name in firmware_hashes:
        atomic_write(paths.firmware / name, (assets / name).read_bytes())
    notices = paths.source / "licenses"
    _mkdir(notices)
    for name, payload in members.items():
        if name.startswith("licenses/") or name == "firmware/NOTICE.md":
            atomic_write(notices / PurePosixPath(name).name, payload)
    registered = run(["dkms", "status", "-m", package, "-v", version]).stdout.strip()
    if not registered:
        run(["dkms", "add", "-m", package, "-v", version])
    for kernel in pending:
        with operations.stage(f"Building Tensor module ({kernel})", animation="tensor"):
            for action in ("build", "install"):
                run(
                    [
                        "dkms",
                        action,
                        "-m",
                        package,
                        "-v",
                        version,
                        "-k",
                        kernel,
                        "--force",
                    ],
                    timeout=1800,
                )
            run(["depmod", "-a", kernel])
            installed = _module_path(kernel, *module_args)
            _verify_module_identity(installed, kernel, version)
            modules[kernel] = sha256_file(installed)
    _mkdir(paths.backend.parent)
    write_json(paths.backend, {"revision": revision, "modules": modules})


def _verify_module_identity(path: Path, kernel: str, version: str) -> None:
    actual = run(["modinfo", "-F", "version", str(path)]).stdout.strip()
    vermagic = run(["modinfo", "-F", "vermagic", str(path)]).stdout.split()
    if actual != version or not vermagic or vermagic[0] != kernel:
        raise HostError(f"installed Tensor module version/kernel mismatch: {path}")


def _image_payloads(kernel: str, cards: dict) -> dict[str, str]:
    """Match the selected installed modules and their declared firmware exactly.

    Read declarations from the installed module so recovery also supports an
    interrupted transaction created by an earlier NVParadise release.
    """
    expected = {}
    for backend in sorted(card_backends(cards)):
        adapter = BACKEND_ADAPTERS.get(backend)
        module = adapter.MODULE if adapter else "gpu_unlock"
        prefix = (
            adapter.FIRMWARE_PREFIX if adapter else f"gpu-unlock/{FIRMWARE_VERSION}"
        )
        installed = _module_path(kernel, module)
        expected[str(installed).lstrip("/")] = sha256_file(installed)
        names = run(["modinfo", "-F", "firmware", str(installed)]).stdout.splitlines()
        if not names:
            raise HostError(f"Tensor module has no firmware declarations: {module}")
        for name in names:
            relative = PurePosixPath(name)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or not name.startswith(prefix + "/")
            ):
                raise HostError(f"unexpected Tensor firmware declaration: {name}")
            path = (Path("/lib/firmware") / name).resolve()
            _trusted(path)
            expected[f"lib/firmware/{name}"] = sha256_file(path)
    return expected


def _verify_images(cards: dict, paths: TensorPaths) -> None:
    loader = "scripts/init-top/00-nvparadise-tensor"
    udev = "scripts/init-top/udev"
    marker = b'case "${1:-}" in prereqs) echo 00-nvparadise-tensor;; esac\n'
    for kernel in _boot_kernels():
        with operations.stage(f"Checking boot image ({kernel})", animation="tensor"):
            if cards:
                expected = _image_payloads(kernel, cards)
                expected[loader] = sha256_file(paths.early)
                initramfs.verify(
                    kernel, expected, executable=(loader, udev), contains={udev: marker}
                )
            else:
                initramfs.verify(
                    kernel,
                    {},
                    absent=(loader,),
                    forbidden={udev: b"00-nvparadise-tensor"},
                )


def _restore_files(snapshot: dict, paths: TensorPaths) -> None:
    for path in (paths.hook, paths.early):
        record = snapshot[str(path)]
        if record is None:
            path.unlink(missing_ok=True)
        else:
            atomic_write(
                path, base64.b64decode(record["data"], validate=True), record["mode"]
            )


def recover_transaction(paths: TensorPaths = PATHS) -> None:
    """Restore a transaction interrupted while generating the boot image."""
    if not paths.journal.exists():
        return
    _trusted(paths.journal)
    journal = read_json(paths.journal)
    if (
        not isinstance(journal, dict)
        or journal.get("schema") != "nvparadise.tensor-transaction.v1"
    ):
        raise HostError("invalid pending tensor transaction")
    expected_paths = {str(paths.hook), str(paths.early)}
    if any(
        not isinstance(journal.get(key), dict) or set(journal[key]) != expected_paths
        for key in ("before", "after")
    ):
        raise HostError("invalid tensor transaction file set")
    _validate_state(journal.get("state"), paths)
    for path in (paths.hook, paths.early):
        _trusted(path)
        before = journal["before"][str(path)]
        try:
            if before is not None and (
                not isinstance(before, dict) or before.get("mode") not in {0o644, 0o755}
            ):
                raise ValueError("invalid boot script permissions")
            old_hash = (
                hashlib.sha256(
                    base64.b64decode(before["data"], validate=True)
                ).hexdigest()
                if before
                else None
            )
            new_hash = journal["after"][str(path)]
            if new_hash is not None and (
                not isinstance(new_hash, str)
                or not re.fullmatch(r"[0-9a-f]{64}", new_hash)
            ):
                raise ValueError("invalid checksum")
        except (KeyError, TypeError, ValueError) as error:
            raise HostError(f"invalid tensor transaction record: {error}") from error
        current = sha256_file(path) if path.exists() else None
        if current not in {old_hash, journal["after"][str(path)]}:
            raise HostError(f"tensor transaction file changed externally: {path}")
    with operations.stage("Restoring boot settings", animation="tensor"):
        _restore_files(journal["before"], paths)
    run(["update-initramfs", "-u", "-k", "all"], timeout=600)
    _verify_images(journal["state"]["cards"], paths)
    write_json(paths.state, journal["state"], mode=0o644)
    paths.journal.unlink()


def commit_cards(state: dict, cards: dict, paths: TensorPaths = PATHS) -> None:
    _validate_managed(state, paths)
    rendered = render_boot_files(cards, paths)
    before = {}
    for path in (paths.hook, paths.early):
        before[str(path)] = (
            {
                "data": base64.b64encode(path.read_bytes()).decode(),
                "mode": stat.S_IMODE(path.stat().st_mode),
            }
            if path.exists()
            else None
        )
    after = {
        str(path): hashlib.sha256(rendered[path]).hexdigest()
        if path in rendered
        else None
        for path in (paths.hook, paths.early)
    }
    _mkdir(paths.state.parent)
    write_json(
        paths.journal,
        {
            "schema": "nvparadise.tensor-transaction.v1",
            "state": state,
            "before": before,
            "after": after,
        },
    )
    try:
        for path in (paths.hook, paths.early):
            if path in rendered:
                _mkdir(path.parent)
                atomic_write(path, rendered[path], 0o755)
            else:
                path.unlink(missing_ok=True)
        with operations.stage("Updating boot images", animation="tensor"):
            run(["update-initramfs", "-u", "-k", "all"], timeout=600)
        _verify_images(cards, paths)
        revisions = {
            key: BACKEND_ADAPTERS[key].REVISION
            if key in BACKEND_ADAPTERS
            else UPSTREAM_REVISION
            for key in card_backends(cards)
        }
        write_json(
            paths.state,
            {
                "schema": SCHEMA,
                "revision": UPSTREAM_REVISION,
                "backends": revisions,
                "cards": cards,
                "files": {key: value for key, value in after.items() if value},
            },
            mode=0o644,
        )
        paths.journal.unlink()
    except BaseException as error:
        try:
            recover_transaction(paths)
        except Exception as recovery_error:
            raise HostError(
                f"Tensor boot setup failed: {error}; recovery is pending: {recovery_error}. "
                "Do not reboot until tensor disable successfully completes."
            ) from error
        raise


def enable(
    profile: str,
    pci: str,
    paths: TensorPaths = PATHS,
    *,
    verify_target: Callable[[], None] | None = None,
) -> dict:
    _preflight(paths, enabling=True)
    device = select_device(profile, pci)
    platform_identity = (
        MANUAL_ADAPTERS[profile].qualify(device)
        if PROFILES_BY_KEY[profile].manual_only
        else None
    )
    recover_transaction(paths)
    state = load_state(paths)
    _validate_managed(state, paths)
    cards = copy.deepcopy(state["cards"])
    address, current_boot = device["pci"], boot_id()
    previous = cards.get(address)
    if previous and any(previous[key] != device[key] for key in ("profile", "device")):
        raise HostError(
            f"configured Tensor identity differs at {address}; resolve the old setting first"
        )
    cards.setdefault(
        address,
        {"profile": profile, "device": device["device"], "armed_boot_id": current_boot},
    )
    if platform_identity and cards[address].get("platform") != platform_identity:
        cards[address].update(platform=platform_identity, armed_boot_id=current_boot)
    # A regenerated loader may contain changed checks even when its backend is
    # unchanged. Keep receipts only when the previous boot files still match.
    boot_files_current = _boot_files_current(state["cards"], paths)
    if not boot_files_current:
        for card in cards.values():
            card["armed_boot_id"] = current_boot
    card_backends(cards)
    _prepare_backends(cards, paths)
    current = select_device(profile, pci)
    if any(current[key] != device[key] for key in ("pci", "profile", "device")):
        raise HostError(
            f"Tensor GPU identity changed at {address} while preparing the backend"
        )
    if (
        platform_identity
        and MANUAL_ADAPTERS[profile].qualify(current) != platform_identity
    ):
        raise HostError(
            "laptop platform identity changed while preparing the Tensor backend"
        )
    if load_state(paths) != state or paths.journal.exists():
        raise HostError("Tensor state changed during preparation; detect the rig again")
    if verify_target is not None:
        verify_target()
    changed = cards != state["cards"] or not boot_files_current
    if not changed:
        try:
            _verify_images(cards, paths)
        except HostError:
            # Re-enabling also repairs missing or stale images. A repaired
            # image needs a new boot before it can be called verified.
            changed = True
            for card in cards.values():
                card["armed_boot_id"] = current_boot
    if changed:
        commit_cards(state, cards, paths)
    return {
        "status": "tensor-enabled",
        "gpu": device["name"],
        "pci": address,
        "changed": changed,
        "setting": "Enabled for next cold boot"
        if changed
        else "Already enabled for boot",
        "evidence": device["evidence"],
        "next": "Power off and on, then check Tensor status."
        if changed
        else "Check Tensor status for this boot.",
    }


def _boot_files_current(cards: dict, paths: TensorPaths) -> bool:
    expected = render_boot_files(cards, paths)
    return all(
        (
            path.is_file()
            and path.read_bytes() == expected[path]
            and stat.S_IMODE(path.stat().st_mode) == 0o755
        )
        if path in expected
        else not path.exists()
        for path in (paths.hook, paths.early)
    )


@dataclass
class PreparedTargets:
    state: dict
    cards: dict
    paths: TensorPaths


def prepare_enable_many(
    targets: list[dict], paths: TensorPaths = PATHS
) -> PreparedTargets:
    """Validate the whole group and prepare each backend once, before arming it."""
    _preflight(paths, enabling=True)
    if paths.journal.exists():
        raise HostError(
            "Tensor recovery is pending; resolve it before automatic unlock"
        )
    state = load_state(paths)
    _validate_managed(state, paths)
    devices = {item["pci"]: item for item in tensor_devices()}
    cards = copy.deepcopy(state["cards"])
    current_boot = boot_id()
    for target in targets:
        profile = PROFILES_BY_KEY.get(target.get("profile"))
        if profile and profile.manual_only:
            raise HostError(
                "laptop Tensor profiles require explicit per-card enable; automatic staging is disabled"
            )
        pci = normalize_bdf(target["pci"])
        device = devices.get(pci)
        if device is None or any(
            device[key] != target[key] for key in ("profile", "device")
        ):
            raise HostError(
                f"Tensor GPU identity changed at {pci}; detect the rig again"
            )
        old = cards.get(pci)
        if old and any(old[key] != target[key] for key in ("profile", "device")):
            raise HostError(
                f"configured Tensor identity differs at {pci}; resolve the old setting first"
            )
        cards.setdefault(
            pci,
            {
                "profile": target["profile"],
                "device": target["device"],
                "armed_boot_id": current_boot,
            },
        )
    _prepare_backends(cards, paths)
    return PreparedTargets(state, cards, paths)


def _prepare_backends(cards: dict, paths: TensorPaths) -> None:
    """Prepare every backend referenced by the new image, including upgrades."""
    current_boot = boot_id()
    for backend in sorted(card_backends(cards)):
        receipt = (
            BACKEND_ADAPTERS[backend].backend_paths(paths).backend
            if backend in BACKEND_ADAPTERS
            else paths.backend
        )
        before = read_json(receipt, {})
        ensure_backend(paths, backend)
        after = read_json(receipt, {})
        identity = hashlib.sha256(
            json.dumps(after, sort_keys=True).encode()
        ).hexdigest()
        for card in cards.values():
            if PROFILES_BY_KEY[card["profile"]].backend != backend:
                continue
            if before != after or card.get("backend_identity") != identity:
                card["armed_boot_id"] = current_boot
            card["backend_identity"] = identity


def publish_enable_many(prepared: PreparedTargets) -> None:
    if load_state(prepared.paths) != prepared.state or prepared.paths.journal.exists():
        raise HostError("Tensor state changed during preparation; detect the rig again")
    commit_cards(prepared.state, prepared.cards, prepared.paths)


def disable(
    pci: str,
    paths: TensorPaths = PATHS,
    *,
    verify_target: Callable[[], None] | None = None,
) -> dict:
    _preflight(paths)
    pci = normalize_bdf(pci)
    recover_transaction(paths)
    state = load_state(paths)
    cards = copy.deepcopy(state["cards"])
    card = cards.pop(pci, None)
    if card is None:
        return {
            "status": "tensor-disabled",
            "pci": pci,
            "setting": "No NVParadise Tensor unlock is configured",
        }
    _prepare_backends(cards, paths)
    if load_state(paths) != state or paths.journal.exists():
        raise HostError("Tensor state changed during preparation; detect the rig again")
    if verify_target is not None:
        verify_target()
    commit_cards(state, cards, paths)
    return {
        "status": "tensor-disabled",
        "pci": pci,
        "gpu": PROFILES_BY_KEY[card["profile"]].name,
        "setting": "Disabled for next cold boot",
        "next": "Power off and on to finish disabling this GPU.",
    }


def kernel_evidence(
    lines: list[str], *, expected_modules: dict[str, str] | None = None
) -> dict[str, str]:
    evidence = {}
    for line in lines:
        if "PM: suspend entry" in line or "PM: hibernation" in line:
            evidence = {pci: "Unverified after suspend/hibernation" for pci in evidence}
        match = re.search(
            r"\b([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]): (gpu_unlock|nvparadise_ada_unlock|nvparadise_ada_laptop_unlock|nvparadise_ad103_unlock|nvparadise_turing_unlock|nvparadise_omen_unlock): (.+)",
            line,
        )
        if not match:
            continue
        pci, module, message = (
            match.group(1).lower(),
            match.group(2),
            match.group(3).strip(),
        )
        if expected_modules is not None and expected_modules.get(pci) != module:
            # A later operation by another module also invalidates an earlier
            # matching receipt: it may have changed the same physical GPU.
            evidence[pci] = "Receipt from a different Tensor backend; unlock unverified"
            continue
        if message in {
            "unlocked",
            "unlocked again after resume",
            "still unlocked after resume",
        }:
            evidence[pci] = "Boot unlock confirmed"
        elif "already unlocked (PLM open at entry)" in message:
            evidence[pci] = "Permission gate already open; Tensor rate unverified"
        elif "failed" in message or "left as is" in message:
            evidence[pci] = "Unlock failed or was skipped; power off and retry"
    return evidence


def status(
    pci: str | None = None, profile: str | None = None, paths: TensorPaths = PATHS
) -> dict:
    state = load_state(paths)
    devices = {device["pci"]: device for device in tensor_devices()}
    expected_modules = {}
    for address, target in {**devices, **state["cards"]}.items():
        backend = PROFILES_BY_KEY[target["profile"]].backend
        expected_modules[address] = (
            BACKEND_ADAPTERS[backend].MODULE
            if backend in BACKEND_ADAPTERS
            else "gpu_unlock"
        )
    requested = normalize_bdf(pci) if pci else None
    evidence, log_available = {}, False
    for command in (
        ["journalctl", "-k", "-b", "--no-pager", "-o", "cat"],
        ["dmesg", "--color=never"],
    ):
        try:
            result = run(command, check=False)
        except HostError:
            continue
        if result.returncode == 0 and result.stdout.strip():
            evidence = kernel_evidence(
                result.stdout.splitlines(), expected_modules=expected_modules
            )
            log_available = True
            break
    rows = []
    for address in sorted(set(devices) | set(state["cards"])):
        device = devices.get(address)
        card = state["cards"].get(address)
        key = card["profile"] if card else device["profile"]
        if requested and requested != address or profile and profile != key:
            continue
        setting = "Enabled for boot" if card else "Disabled"
        observed = evidence.get(
            address,
            "No successful unlock receipt this boot"
            if log_available
            else "Kernel log unavailable; unlock unverified",
        )
        if card and (not device or device["device"] != card["device"]):
            observed = (
                "Configured GPU missing or replaced; boot helper skips changed identity"
            )
        elif card and card.get("armed_boot_id") == boot_id():
            observed = "Awaiting cold boot; new setting has not been verified"
        elif not card and address in evidence:
            observed += "; configuration is disabled for future boots"
        if card and PROFILES_BY_KEY[key].manual_only and device:
            try:
                current_platform = MANUAL_ADAPTERS[key].qualify(device)
                if current_platform != card["platform"]:
                    raise HostError("saved laptop platform identity changed")
            except HostError as error:
                observed = "Mobile unlock unverified: " + str(error)
        if device and device["driver"] != "nvidia":
            observed += f"; NVIDIA driver is not bound (driver: {device['driver']})"
        if card and any(
            not path.is_file() or sha256_file(path) != state["files"].get(str(path))
            for path in (paths.hook, paths.early)
        ):
            observed += "; boot configuration is missing or changed"
        rows.append(
            {
                "pci": address,
                "gpu": PROFILES_BY_KEY[key].name,
                "setting": setting,
                "observed": observed,
            }
        )
    return {
        "status": "tensor-status",
        "gpus": rows,
        "next": "Run a benchmark to check performance.",
        "pending_recovery": paths.journal.exists(),
    }
