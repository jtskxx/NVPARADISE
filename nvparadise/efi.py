"""Prepare pinned EFI boot media without changing the host's boot configuration.

This adapter stages a complete, verified upstream runtime into a new ordinary
directory. The loader enforces the explicit PCI selector. It is a separate
backend: EFI evidence never expands the Linux module's identity allowlists.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import io
import json
import os
import re
import shutil
import stat
import struct
import tarfile
import tempfile
import uuid
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path, PurePosixPath

from .gpu_profiles import nvidia_devices
from .gpus.catalog import EFI_PROFILES as PROFILES
from .host import HostError, normalize_bdf

SCHEMA = "nvparadise.efi-media.v1"
MANIFEST_NAME = "nvparadise-efi.json"
SELECTOR_NAME = "tx-select-bdf.txt"
GUIDE_NAME = "NVPARADISE-BOOT.txt"
ASSET_MANIFEST = "efi-release.json"
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
MAX_RUNTIME_BYTES = 256 * 1024 * 1024
MAX_FILE_BYTES = 128 * 1024 * 1024
MAX_MANIFEST_BYTES = 256 * 1024


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _relative(name: str) -> str:
    if not isinstance(name, str) or not name or "\\" in name:
        raise HostError("invalid EFI runtime path")
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or str(path) != name
        or any(
            not re.fullmatch(r"[A-Za-z0-9_.-]+", part) or part in {".", ".."}
            for part in path.parts
        )
    ):
        raise HostError("unsafe EFI runtime path")
    return name


def _json(payload: bytes, description: str) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    try:
        result = json.loads(payload, object_pairs_hook=unique)
        if not isinstance(result, dict):
            raise ValueError("expected object")
        return result
    except (ValueError, UnicodeError) as error:
        raise HostError(f"invalid {description}") from error


def _record(record: dict) -> None:
    if (
        not isinstance(record, dict)
        or not isinstance(record.get("sha256"), str)
        or not re.fullmatch(r"[a-f0-9]{64}", record["sha256"])
        or type(record.get("bytes")) is not int
        or not 0 < record["bytes"] <= MAX_FILE_BYTES
    ):
        raise HostError("invalid pinned EFI file record")


def _release() -> dict:
    try:
        payload = files("nvparadise").joinpath("assets", ASSET_MANIFEST).read_bytes()
    except OSError as error:
        raise HostError("the pinned EFI runtime manifest is missing") from error
    if len(payload) > MAX_MANIFEST_BYTES:
        raise HostError("EFI runtime manifest is oversized")
    spec = _json(payload, "EFI runtime manifest")
    if (
        spec.get("schema") != "nvparadise.efi-release.v1"
        or not isinstance(spec.get("version"), str)
        or not isinstance(spec.get("revision"), str)
        or not re.fullmatch(r"[a-f0-9]{40}", spec["revision"])
    ):
        raise HostError("unsupported EFI runtime manifest")
    archive = spec.get("runtime_archive")
    if not isinstance(archive, dict):
        raise HostError("missing pinned EFI runtime archive")
    _relative(archive.get("name"))
    if "/" in archive["name"] or not archive["name"].endswith(".tar.gz"):
        raise HostError("invalid EFI runtime archive name")
    if (
        not isinstance(archive.get("sha256"), str)
        or not re.fullmatch(r"[a-f0-9]{64}", archive["sha256"])
        or type(archive.get("bytes")) is not int
        or not 0 < archive["bytes"] <= MAX_ARCHIVE_BYTES
    ):
        raise HostError("invalid pinned EFI runtime archive")
    records = spec.get("files")
    if not isinstance(records, dict) or not records or len(records) > 256:
        raise HostError("invalid pinned EFI runtime inventory")
    seen = set()
    for name, record in records.items():
        _relative(name)
        if name.lower() in seen or name.lower() in {
            MANIFEST_NAME.lower(),
            SELECTOR_NAME.lower(),
            GUIDE_NAME.lower(),
            "i_know_what_i_am_doing.txt",
        }:
            raise HostError("duplicate or reserved EFI runtime path")
        seen.add(name.lower())
        _record(record)
    if any(
        str(parent).lower() in seen
        for name in records
        for parent in PurePosixPath(name).parents
    ):
        raise HostError("conflicting EFI runtime file and directory paths")
    if (
        "EFI/BOOT/BOOTX64.EFI" not in records
        or sum(r["bytes"] for r in records.values()) > MAX_RUNTIME_BYTES
    ):
        raise HostError("incomplete or oversized EFI runtime inventory")
    return spec


def _dmi(root: Path = Path("/sys/class/dmi/id")) -> dict:
    result = {}
    for key in ("sys_vendor", "product_name", "board_name", "bios_version"):
        try:
            result[key] = (root / key).read_text().strip()
        except OSError:
            result[key] = "unknown"
    return result


def _platform_blockers(
    profile: dict, target: dict, platform: dict, platform_profile: str | None
) -> list[str]:
    if not profile.get("platform_profile"):
        return (
            ["this desktop EFI target does not use a mobile platform profile"]
            if platform_profile is not None
            else []
        )
    blockers = []
    if platform_profile != profile["platform_profile"]:
        blockers.append(
            "mobile EFI target requires --platform-profile "
            + profile["platform_profile"]
        )
    if target.get("subsystem") != profile["subsystem"]:
        blockers.append("mobile subsystem does not match the reviewed platform")
    for key in ("sys_vendor", "product_name", "board_name", "bios_version"):
        if platform.get(key) != profile[key]:
            blockers.append(f"mobile system {key} does not match the reviewed platform")
    return blockers


def catalog(devices: list[dict] | None = None) -> dict:
    spec = _release()
    devices = nvidia_devices() if devices is None else devices
    result = []
    for device in devices:
        profile = PROFILES.get(device.get("device"))
        result.append(
            {
                "pci": device.get("pci"),
                "device": device.get("device"),
                "name": profile["name"]
                if profile
                else device.get("name", "NVIDIA GPU"),
                "candidate": profile is not None,
                "platform_profile": profile.get("platform_profile")
                if profile
                else None,
                "evidence": "Upstream EFI evidence; NVParadise hardware qualification pending"
                if profile
                else "No reviewed EFI profile in this release",
            }
        )
    return {
        "status": "efi-catalog",
        "release": spec["version"],
        "devices": result,
        "profiles": [{"device": key, **profile} for key, profile in PROFILES.items()],
        "experimental": True,
        "linux_allowlist_changed": False,
    }


def _path(path: Path, *, new: bool = False) -> Path:
    path = Path(path).expanduser()
    if ".." in path.parts:
        raise HostError("EFI destination must not contain '..'")
    path = path.absolute()
    for item in (*reversed(path.parents), path):
        if item.is_symlink():
            raise HostError(f"EFI paths must not contain symlinks: {item}")
    if new and os.path.lexists(path):
        raise HostError("EFI destination already exists; choose a new directory")
    if not path.parent.is_dir():
        raise HostError("EFI destination parent directory must already exist")
    if any(
        path == protected or protected in path.parents
        for protected in (
            Path("/boot"),
            Path("/efi"),
            Path("/sys"),
            Path("/proc"),
            Path("/dev"),
        )
    ):
        raise HostError(
            "prepare EFI files in an ordinary staging directory, outside boot/system paths"
        )
    # Preparation is deliberately separate from writing the actual FAT boot
    # volume. This also excludes normally mounted EFI System Partitions.
    try:
        mounts = Path("/proc/self/mountinfo").read_text().splitlines()
    except OSError:
        mounts = []
    for line in mounts:
        before, separator, after = line.partition(" - ")
        fields, details = before.split(), after.split()
        if not separator or len(fields) < 5 or not details:
            continue
        mountpoint = Path(
            re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4])
        )
        if details[0] in {"vfat", "msdos", "exfat"} and (
            path == mountpoint or mountpoint in path.parents
        ):
            raise HostError(
                "stage EFI files outside mounted FAT/EFI volumes; copy the verified tree separately"
            )
    return path


def plan(
    destination: Path,
    pci: str,
    *,
    experimental: bool = False,
    platform_profile: str | None = None,
    devices: list[dict] | None = None,
    dmi_root: Path = Path("/sys/class/dmi/id"),
) -> dict:
    destination = _path(destination, new=True)
    spec = _release()
    pci = normalize_bdf(pci)
    devices = nvidia_devices() if devices is None else devices
    matches = [
        d for d in devices if d.get("pci") == pci and d.get("vendor", "10de") == "10de"
    ]
    if len(matches) != 1:
        raise HostError(
            "exactly one NVIDIA GPU must match the requested EFI PCI target"
        )
    target = matches[0]
    profile = PROFILES.get(target.get("device"))
    if not profile:
        raise HostError("no reviewed EFI profile for this exact PCI identity")
    platform = _dmi(dmi_root)
    blockers = []
    if not experimental:
        blockers.append("EFI support requires explicit --experimental acknowledgement")
    blockers.extend(_platform_blockers(profile, target, platform, platform_profile))
    return {
        "status": "efi-plan",
        "ready": not blockers,
        "blockers": blockers,
        "destination": str(destination),
        "release": spec["version"],
        "revision": spec["revision"],
        "target": {k: target.get(k, "unknown") for k in ("pci", "device", "subsystem")},
        "profile": target["device"],
        "platform_profile": platform_profile,
        "platform": platform,
        "selector": f"{pci}\n",
        "runtime_sha256": spec["runtime_archive"]["sha256"],
        "notes": [
            "The EFI loader targets the PCI address in tx-select-bdf.txt; recheck it after topology changes.",
            "Boot through the firmware one-time menu; this operation does not edit ESP files or NVRAM.",
            "Unsigned EFI loader requires a compatible Secure Boot policy.",
            "The mobile platform key explicitly attests dGPU-direct display routing; this tool cannot measure the MUX setting.",
            "Preparation is not evidence of a successful unlock. Verify in the OS and compare matched benchmarks.",
            "Power loss, sleep or D3cold can clear the unlock.",
        ],
    }


def _pe(payload: bytes) -> None:
    if len(payload) < 0x40 or payload[:2] != b"MZ":
        raise HostError("EFI loader is not a PE executable")
    offset = struct.unpack_from("<I", payload, 0x3C)[0]
    if offset > len(payload) - 96 or payload[offset : offset + 4] != b"PE\0\0":
        raise HostError("invalid EFI PE header")
    machine, optional_size = (
        struct.unpack_from("<H", payload, offset + 4)[0],
        struct.unpack_from("<H", payload, offset + 20)[0],
    )
    optional = offset + 24
    if (
        machine != 0x8664
        or optional_size < 70
        or optional + optional_size > len(payload)
        or struct.unpack_from("<H", payload, optional)[0] != 0x20B
        or struct.unpack_from("<H", payload, optional + 68)[0] != 10
    ):
        raise HostError("EFI loader must be an x86-64 PE32+ EFI application")


def _runtime(spec: dict, package: Path | None) -> dict[str, bytes]:
    archive = spec["runtime_archive"]
    try:
        if package is None:
            payload = (
                files("nvparadise").joinpath("assets", archive["name"]).read_bytes()
            )
        else:
            path = Path(package)
            if (
                path.is_symlink()
                or not path.is_file()
                or path.stat().st_size != archive["bytes"]
            ):
                raise HostError("EFI package must be the pinned regular archive file")
            payload = path.read_bytes()
    except OSError as error:
        raise HostError("cannot read the pinned EFI runtime package") from error
    if len(payload) != archive["bytes"] or _digest(payload) != archive["sha256"]:
        raise HostError("EFI runtime package checksum mismatch")
    members = {}
    directory_names = {
        str(parent)
        for name in spec["files"]
        for parent in PurePosixPath(name).parents
        if str(parent) != "."
    }
    seen = set()
    try:
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
            for member in tar:
                name = _relative(
                    member.name.rstrip("/") if member.isdir() else member.name
                )
                if name.lower() in seen:
                    raise HostError("duplicate EFI archive member")
                seen.add(name.lower())
                if member.isdir() and name in directory_names:
                    continue
                record = spec["files"].get(name)
                if (
                    not member.isfile()
                    or record is None
                    or member.size != record["bytes"]
                ):
                    raise HostError("unexpected EFI archive member or size")
                stream = tar.extractfile(member)
                if stream is None:
                    raise HostError("unreadable EFI archive member")
                content = stream.read(record["bytes"] + 1)
                if (
                    len(content) != record["bytes"]
                    or _digest(content) != record["sha256"]
                ):
                    raise HostError("EFI runtime member checksum mismatch")
                members[name] = content
    except (tarfile.TarError, OSError, EOFError) as error:
        raise HostError("invalid EFI runtime archive") from error
    if set(members) != set(spec["files"]):
        raise HostError("EFI runtime archive is incomplete")
    _pe(members["EFI/BOOT/BOOTX64.EFI"])
    return members


def _guide(spec: dict, state: dict) -> bytes:
    return (
        f"NVParadise EFI preparation: upstream {spec['version']}\n"
        f"Target PCI: {state['target']['pci']} (10de:{state['target']['device']})\n"
        "Copy the complete contents of this verified directory to a separate FAT32 boot volume.\n"
        "Keep all firmware files and tx-select-bdf.txt together with EFI/BOOT/BOOTX64.EFI.\n"
        "Use the firmware one-time boot menu. This package changes no boot order or host ESP.\n"
        "The unsigned loader requires a compatible Secure Boot policy and interactive confirmation.\n"
        "To recover, power off fully, remove the boot volume, and boot the normal OS entry.\n"
        "Recheck the target PCI address after firmware or PCI topology changes.\n"
        "A prepared package does not establish a successful unlock or hardware qualification.\n"
        "Use benchmark before/after --mode configuration for this PCI address and test your application.\n"
        "Turing requires a compatible GSP-RM driver/configuration; driver resets can erase the effect.\n"
        "Sleep, power loss and D3cold may clear the unlock.\n"
    ).encode()


def _rename_new(source: Path, destination: Path) -> None:
    """Publish without ever replacing even a concurrently created empty folder."""
    libc = ctypes.CDLL(None, use_errno=True)
    function = getattr(libc, "renameat2", None)
    if function is None:
        raise HostError("atomic no-replace publication requires Linux renameat2")
    function.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    function.restype = ctypes.c_int
    if function(-100, os.fsencode(source), -100, os.fsencode(destination), 1):
        error = ctypes.get_errno()
        if error in (errno.EEXIST, errno.ENOTEMPTY):
            raise HostError(
                "EFI destination appeared during preparation; it was not replaced"
            )
        raise HostError(f"cannot publish EFI staging directory: {os.strerror(error)}")


def prepare(
    destination: Path,
    pci: str,
    *,
    package: Path | None = None,
    experimental: bool = False,
    platform_profile: str | None = None,
    devices: list[dict] | None = None,
    dmi_root: Path = Path("/sys/class/dmi/id"),
) -> dict:
    planned = plan(
        destination,
        pci,
        experimental=experimental,
        platform_profile=platform_profile,
        devices=devices,
        dmi_root=dmi_root,
    )
    if planned["blockers"]:
        raise HostError("; ".join(planned["blockers"]))
    destination = Path(planned["destination"])
    spec = _release()
    members = _runtime(spec, package)
    state = {
        "schema": SCHEMA,
        "release": spec["version"],
        "revision": spec["revision"],
        "runtime_sha256": spec["runtime_archive"]["sha256"],
        "target": planned["target"],
        "profile": planned["profile"],
        "platform_profile": platform_profile,
        "platform": planned["platform"],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    members[SELECTOR_NAME] = planned["selector"].encode()
    members[GUIDE_NAME] = _guide(spec, state)
    state["files"] = {
        name: {"sha256": _digest(data), "bytes": len(data)}
        for name, data in members.items()
    }
    if (
        shutil.disk_usage(destination.parent).free
        < sum(len(data) for data in members.values()) + 2 * 1024 * 1024
    ):
        raise HostError("not enough free space for EFI staging")
    stage = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.prepare-", dir=destination.parent)
    )
    try:
        for name, content in members.items():
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            target.chmod(0o644)
        manifest = (json.dumps(state, indent=2, sort_keys=True) + "\n").encode()
        with (stage / MANIFEST_NAME).open("xb") as stream:
            stream.write(manifest)
            stream.flush()
            os.fsync(stream.fileno())
        (stage / MANIFEST_NAME).chmod(0o644)
        verify(stage)
        _rename_new(stage, destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return {
        **planned,
        "status": "efi-prepared",
        "verified": True,
        "hardware_verified": False,
        "files": len(state["files"]),
        "manifest": str(destination / MANIFEST_NAME),
    }


def verify(destination: Path) -> dict:
    destination = _path(destination)
    if not destination.is_dir():
        raise HostError("EFI staging directory does not exist")
    spec = _release()
    path = destination / MANIFEST_NAME
    try:
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size > MAX_MANIFEST_BYTES
        ):
            raise HostError("not an NVParadise EFI staging directory")
        state = _json(path.read_bytes(), "EFI media manifest")
    except OSError as error:
        raise HostError("cannot read EFI media manifest") from error
    target = state.get("target")
    if (
        state.get("schema") != SCHEMA
        or state.get("release") != spec["version"]
        or state.get("revision") != spec["revision"]
        or state.get("runtime_sha256") != spec["runtime_archive"]["sha256"]
        or not isinstance(target, dict)
        or not isinstance(target.get("device"), str)
        or target["device"] not in PROFILES
        or state.get("profile") != target.get("device")
        or not isinstance(target.get("pci"), str)
        or normalize_bdf(target["pci"]) != target["pci"]
    ):
        raise HostError("EFI media identity does not match the pinned release")
    if not isinstance(state.get("platform"), dict) or _platform_blockers(
        PROFILES[target["device"]],
        target,
        state["platform"],
        state.get("platform_profile"),
    ):
        raise HostError("EFI media platform does not match the reviewed profile")
    expected = {
        name: {"sha256": record["sha256"], "bytes": record["bytes"]}
        for name, record in spec["files"].items()
    }
    for name, content in (
        (SELECTOR_NAME, (target["pci"] + "\n").encode()),
        (GUIDE_NAME, _guide(spec, state)),
    ):
        expected[name] = {"sha256": _digest(content), "bytes": len(content)}
    if state.get("files") != expected:
        raise HostError(
            "EFI media inventory does not match the pinned release and target"
        )
    allowed = {*expected, MANIFEST_NAME}
    directories = {
        str(parent)
        for name in allowed
        for parent in PurePosixPath(name).parents
        if str(parent) != "."
    }
    observed = set()
    for item in destination.rglob("*"):
        name = item.relative_to(destination).as_posix()
        info = item.lstat()
        if stat.S_ISLNK(info.st_mode):
            raise HostError("EFI staging directory contains a symlink")
        if stat.S_ISDIR(info.st_mode) and name in directories:
            continue
        if not stat.S_ISREG(info.st_mode) or name not in allowed:
            raise HostError(
                f"EFI staging directory contains an unmanaged entry: {name}"
            )
        observed.add(name)
        if name in expected:
            record = expected[name]
            if (
                info.st_size != record["bytes"]
                or _digest(item.read_bytes()) != record["sha256"]
            ):
                raise HostError(f"EFI staged file checksum mismatch: {name}")
    if observed != allowed:
        raise HostError("EFI staging directory is incomplete")
    return {
        "status": "efi-verified",
        "verified": True,
        "hardware_verified": False,
        "destination": str(destination),
        "release": spec["version"],
        "revision": spec["revision"],
        "target": target,
        "files": len(expected),
        "recovery": "Power off fully, remove the EFI boot volume, and choose the normal OS boot entry.",
    }


def remove(destination: Path) -> dict:
    destination = _path(destination)
    verified = verify(destination)
    quarantine = destination.with_name(f".{destination.name}.remove-{uuid.uuid4().hex}")
    _rename_new(destination, quarantine)
    try:
        verify(quarantine)
    except BaseException:
        _rename_new(quarantine, destination)
        raise
    # Delete only the verified inventory. A newly added foreign file must survive
    # even if it appears after the second verification, so never recursively
    # delete this tree during removal.
    names = {*_release()["files"], SELECTOR_NAME, GUIDE_NAME, MANIFEST_NAME}
    directories = {
        parent
        for name in names
        for parent in PurePosixPath(name).parents
        if str(parent) != "."
    }
    try:
        for name in sorted(names):
            (quarantine / name).unlink()
        for directory in sorted(
            directories, key=lambda value: len(value.parts), reverse=True
        ):
            (quarantine / str(directory)).rmdir()
        quarantine.rmdir()
    except OSError as error:
        raise HostError(
            f"EFI cleanup stopped; remaining files were preserved in {quarantine}"
        ) from error
    return {
        "status": "efi-removed",
        "destination": str(destination),
        "target": verified["target"],
        "boot_configuration_changed": False,
    }
