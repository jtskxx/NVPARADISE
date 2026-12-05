"""NVParadise-owned, offline CMP driver build and transactional installation."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import stat
import sys
import tarfile
import time
import zipfile
from dataclasses import dataclass
from importlib import resources
from pathlib import Path, PurePosixPath

from . import initramfs, operations
from .cmp_profiles import CMP_BY_KEY, select_profile
from .files import FileError, atomic_write, read_json, sha256_file, write_json
from .gpus import profile_source_names
from .host import (
    CMP_MODULE_NAMES,
    HostError,
    boot_id,
    embedded_cmpunlocker_checkout,
    kernel_release,
    require_root,
    require_secure_boot_disabled,
    run,
)

SCHEMA = "nvparadise.driver.v1"


def module_option_live(
    parameter: str,
    registry_name: str,
    *,
    parameters: Path = Path("/sys/module/nvidia/parameters"),
    registry: Path = Path("/proc/driver/nvidia/params"),
) -> bool:
    """Read a loaded NVIDIA module option, or its /proc registry view."""
    try:
        return (parameters / parameter).read_text().strip() == "1"
    except OSError:
        # NVIDIA exposes some module parameters only in its proc registry view.
        try:
            text = registry.read_text()
        except OSError:
            return False
        return re.search(rf"^{registry_name}:\s*1\s*$", text, re.M) is not None


SOURCE_SCHEMA = "nvparadise.driver-source.v1"
PARAMETER = "NVreg_NVParadiseP2P"
MODULE_FILES = (
    *CMP_MODULE_NAMES,
    "driver_version",
    "card_profile",
    "nvparadise_source_id",
    "nvparadise_upstream.json",
    "nvparadise_driver.json",
)
KERNEL_PATTERN = r"[A-Za-z0-9_.+-]+"


class DriverRebootRequired(HostError):
    pass


@dataclass(frozen=True)
class DriverPaths:
    state: Path = Path("/var/lib/nvparadise/driver.json")
    journal: Path = Path("/var/lib/nvparadise/driver-transaction.json")
    backups: Path = Path("/var/lib/nvparadise/driver-backups")
    cache: Path = Path("/var/cache/nvparadise/driver-build")
    modules: Path = Path("/lib/modules").resolve()
    depmod: Path = Path("/etc/depmod.d/nvparadise-driver.conf")
    kernel_hook: Path = Path("/etc/kernel/postinst.d/zz-nvparadise-driver")
    headers_hook: Path = Path("/etc/kernel/header_postinst.d/zz-nvparadise-driver")
    manager: Path = Path("/usr/lib/nvparadise/driver-manager.pyz")
    p2p_config: Path = Path("/etc/modprobe.d/zz-nvparadise-p2p.conf")
    ecc_config: Path = Path("/etc/modprobe.d/zz-nvparadise-ecc.conf")
    pcie_config: Path = Path("/etc/modprobe.d/zz-nvparadise-pcie.conf")


PATHS = DriverPaths()


def trusted(path: Path, directory: bool = False) -> None:
    if not path.is_absolute() or ".." in path.parts:
        raise HostError(f"unsafe driver path: {path}")
    for entry in (*reversed(path.parents), path):
        try:
            info = entry.lstat()
        except FileNotFoundError:
            continue
        is_dir = directory or entry != path
        if (
            info.st_uid != 0
            or info.st_mode & 0o022
            or not (
                stat.S_ISDIR(info.st_mode) if is_dir else stat.S_ISREG(info.st_mode)
            )
        ):
            raise HostError(
                f"driver path must be a root-owned, non-writable-by-others {'directory' if is_dir else 'file'}: {entry}"
            )


def mkdir(path: Path) -> None:
    trusted(path, True)
    path.mkdir(parents=True, exist_ok=True, mode=0o755)


def valid_kernel(kernel: str) -> str:
    if (
        not isinstance(kernel, str)
        or kernel in {".", ".."}
        or not re.fullmatch(KERNEL_PATTERN, kernel)
    ):
        raise HostError("invalid kernel release")
    return kernel


def module_dir(kernel: str, paths: DriverPaths = PATHS) -> Path:
    return paths.modules / valid_kernel(kernel) / "updates/cmpunlocker"


def boot_kernels() -> list[str]:
    kernels = {kernel_release()}
    kernels.update(
        p.name for p in Path("/var/lib/initramfs-tools").glob("*") if p.is_file()
    )
    return sorted(valid_kernel(kernel) for kernel in kernels)


def load_source(checkout: Path) -> dict:
    spec = read_json(checkout / "driver/manifest.json")
    if not isinstance(spec, dict) or spec.get("schema") != SOURCE_SCHEMA:
        raise HostError("NVParadise driver source manifest is missing or invalid")
    for collection in ("files", "sources", "copies"):
        if not isinstance(spec.get(collection), dict):
            raise HostError(f"driver manifest has no {collection}")
    for name, expected in spec["files"].items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise HostError("unsafe driver source member")
        path = checkout / "driver" / name
        if path.is_symlink() or not path.is_file() or sha256_file(path) != expected:
            raise HostError(f"driver source checksum mismatch: {name}")
    for version, record in spec["sources"].items():
        if (
            not re.fullmatch(r"\d+\.\d+\.\d+", version)
            or not isinstance(record, dict)
            or record.get("file") != f"open-gpu-kernel-modules-{version}.tar.gz"
        ):
            raise HostError("invalid pinned NVIDIA source entry")
    return spec


def profile_source(spec: dict, profile: str = "cmp170hx") -> dict:
    if profile not in CMP_BY_KEY:
        raise HostError(f"unknown CMP driver profile: {profile}")
    if profile == "cmp170hx":
        return spec  # Preserve the original source manifest and recovery build.
    record = spec.get("profiles", {}).get(profile)
    if (
        not isinstance(record, dict)
        or tuple(record.get("versions", ())) != CMP_BY_KEY[profile].versions
    ):
        raise HostError(f"missing or invalid source profile: {profile}")
    for name in record.get("patches", []):
        if Path(name).name != name or f"patches/{name}" not in spec["files"]:
            raise HostError("untracked driver profile patch")
    if not record.get("patches"):
        raise HostError("empty driver profile patch set")
    return {
        **spec,
        "patches": record["patches"],
        "copies": {},
        "sources": {v: spec["sources"][v] for v in record["versions"]},
        "upstream": record["upstream"],
    }


def prepare_source(
    checkout: Path, destination: Path, version: str, profile: str = "cmp170hx"
) -> Path:
    """Prepare a fresh tree from embedded bytes; never download or reuse patched output."""
    spec = profile_source(load_source(checkout), profile)
    if version not in spec["sources"]:
        raise HostError(
            f"driver {version} is not bundled; supported: {', '.join(spec['sources'])}"
        )
    record = spec["sources"][version]
    archive = checkout / "sources" / record["file"]
    if archive.is_symlink() or sha256_file(archive) != record["sha256"]:
        raise HostError(f"NVIDIA {version} source checksum mismatch")
    if destination.exists():
        raise HostError("driver preparation requires a fresh destination")
    destination.mkdir(parents=True)
    prefix = f"open-gpu-kernel-modules-{version}"
    seen = set()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            relative = PurePosixPath(member.name)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or not relative.parts
                or relative.parts[0] != prefix
                or not (member.isdir() or member.isfile())
                or member.size > 128 * 1024 * 1024
                or member.name in seen
            ):
                raise HostError("unsafe NVIDIA source archive member")
            seen.add(member.name)
            target = destination.joinpath(*relative.parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True, mode=0o755)
            else:
                target.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
                with tar.extractfile(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
                target.chmod(0o755 if member.mode & 0o111 else 0o644)
    source = destination / prefix
    for name in spec["patches"]:
        if f"patches/{name}" not in spec["files"] or Path(name).name != name:
            raise HostError("untracked driver patch")
        run(
            [
                "patch",
                "--batch",
                "--forward",
                "--fuzz=0",
                "-p1",
                "-d",
                str(source),
                "-i",
                str(checkout / "driver/patches" / name),
            ]
        )
    for name, target in spec["copies"].items():
        relative = PurePosixPath(target)
        if (
            name not in spec["files"]
            or relative.is_absolute()
            or ".." in relative.parts
        ):
            raise HostError("untracked driver source overlay")
        output = source / target
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes((checkout / "driver" / name).read_bytes())
        output.chmod(0o644)
    return source


def installed_version(spec: dict) -> str:
    """Require an unambiguous installed NVIDIA userspace version, even driverless."""
    versions = set()
    listing = run(["ldconfig", "-p"]).stdout
    for line in listing.splitlines():
        if "libnvidia-ml.so.1 " in line and "x86-64" in line and "=>" in line:
            library = Path(line.split("=>", 1)[1].strip()).resolve()
            match = re.search(r"\.so\.(\d+\.\d+\.\d+)$", library.name)
            if match:
                versions.add(match.group(1))
    if len(versions) != 1:
        raise HostError(
            "cannot identify one installed NVIDIA NVML library version; install matching NVIDIA userspace first"
        )
    version = versions.pop()
    if version not in spec["sources"]:
        raise HostError(
            f"installed NVIDIA {version} is not bundled; supported: {', '.join(spec['sources'])}"
        )
    return version


def _validate_state(state: dict, paths: DriverPaths) -> dict:
    if (
        not isinstance(state, dict)
        or state.get("schema") != SCHEMA
        or any(
            not isinstance(state.get(key), dict)
            for key in ("files", "originals", "kernels")
        )
    ):
        raise HostError("invalid NVParadise driver state")
    if (
        not isinstance(state.get("profile", "cmp170hx"), str)
        or state.get("profile", "cmp170hx") not in CMP_BY_KEY
    ):
        raise HostError("invalid installed CMP driver profile")
    if any(
        type(state.get(key, False)) is not bool
        for key in ("p2p", "ecc", "pcie_plx_gen2")
    ):
        raise HostError("invalid installed CMP driver setting")
    for path, digest in state["files"].items():
        if (
            not allowed(Path(path), paths)
            or not isinstance(digest, str)
            or not re.fullmatch(r"[a-f0-9]{64}", digest)
        ):
            raise HostError("invalid managed driver file")
    for kernel, record in state["kernels"].items():
        valid_kernel(kernel)
        if not isinstance(record, dict):
            raise HostError("invalid installed CMP kernel record")
        if "modules" in record and (
            not isinstance(record["modules"], dict)
            or any(
                name not in CMP_MODULE_NAMES
                or not isinstance(digest, str)
                or not re.fullmatch(r"[a-f0-9]{64}", digest)
                for name, digest in record["modules"].items()
            )
        ):
            raise HostError("invalid installed CMP module manifest")
    for path, record in state["originals"].items():
        if not allowed(Path(path), paths):
            raise HostError("invalid original driver path")
        if record is not None:
            _backup_path(record, paths)
    return state


def load_state(paths: DriverPaths = PATHS) -> dict:
    return _validate_state(
        read_json(
            paths.state,
            {
                "schema": SCHEMA,
                "files": {},
                "originals": {},
                "kernels": {},
                "p2p": False,
            },
        ),
        paths,
    )


def allowed(path: Path, paths: DriverPaths) -> bool:
    if not path.is_absolute() or ".." in path.parts:
        return False
    if path in {
        paths.depmod,
        paths.kernel_hook,
        paths.headers_hook,
        paths.manager,
        paths.p2p_config,
        paths.ecc_config,
        paths.pcie_config,
    }:
        return True
    try:
        parts = path.relative_to(paths.modules).parts
    except ValueError:
        return False
    return (
        len(parts) == 4
        and re.fullmatch(KERNEL_PATTERN, parts[0]) is not None
        and parts[1:3] == ("updates", "cmpunlocker")
        and parts[3] in MODULE_FILES
    )


def _backup_path(record: dict, paths: DriverPaths) -> Path:
    if (
        not isinstance(record, dict)
        or type(record.get("mode")) is not int
        or record["mode"] not in {0o600, 0o644, 0o755}
        or not isinstance(record.get("backup"), str)
        or not isinstance(record.get("sha256"), str)
        or not re.fullmatch(r"[a-f0-9]{64}", record["sha256"])
    ):
        raise HostError("invalid driver backup record")
    path = Path(record["backup"])
    if paths.backups not in path.parents or ".." in path.parts:
        raise HostError("invalid driver backup path")
    return path


def _read_backup(record: dict | None, paths: DriverPaths) -> tuple[bytes, int] | None:
    if record is None:
        return None
    path = _backup_path(record, paths)
    trusted(path)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != record.get("sha256"):
        raise HostError(f"driver backup checksum mismatch: {path}")
    return data, record["mode"]


@operations.staged("Updating boot images")
def _refresh(kernels: list[str], paths: DriverPaths = PATHS) -> None:
    for kernel in kernels:
        run(["depmod", "-a", valid_kernel(kernel)])
        run(["update-initramfs", "-u", "-k", kernel], timeout=900)
        expected, absent, modules = {}, [], {}
        for config in (paths.p2p_config, paths.ecc_config, paths.pcie_config):
            name = "etc/modprobe.d/" + config.name
            if config.exists():
                expected[name] = sha256_file(config)
            else:
                absent.append(name)
        for name in CMP_MODULE_NAMES:
            result = run(
                ["modinfo", "-k", kernel, "-n", name.removesuffix(".ko")], check=False
            )
            if result.returncode:
                modules[name] = None
                continue
            selected = Path(result.stdout.strip()).resolve()
            if (paths.modules / kernel).resolve() not in selected.parents:
                raise HostError(
                    f"selected driver module is outside kernel tree: {selected}"
                )
            trusted(selected)
            modules[name] = sha256_file(selected)
        initramfs.verify(kernel, expected, absent=tuple(absent), modules=modules)


def recover(paths: DriverPaths = PATHS) -> None:
    if not paths.journal.exists():
        return
    trusted(paths.journal)
    journal = read_json(paths.journal)
    if (
        not isinstance(journal, dict)
        or journal.get("schema") != "nvparadise.driver-transaction.v1"
    ):
        raise HostError("invalid pending driver transaction")
    _validate_state(journal.get("state"), paths)
    before, after = journal.get("before"), journal.get("after")
    if (
        not isinstance(before, dict)
        or not isinstance(after, dict)
        or set(before) != set(after)
    ):
        raise HostError("invalid pending driver transaction files")
    if not isinstance(journal.get("kernels"), list):
        raise HostError("invalid pending driver transaction kernels")
    if any(
        digest is not None
        and (not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest))
        for digest in after.values()
    ):
        raise HostError("invalid pending driver transaction checksum")
    kernels = [valid_kernel(kernel) for kernel in journal["kernels"]]
    restored = {}
    for name, record in before.items():
        path = Path(name)
        if not allowed(path, paths):
            raise HostError("unexpected driver recovery path")
        trusted(path)
        payload = _read_backup(record, paths)
        old_hash = hashlib.sha256(payload[0]).hexdigest() if payload else None
        current_hash = sha256_file(path) if path.exists() else None
        if current_hash not in {old_hash, after[name]}:
            raise HostError(f"driver file changed during recovery: {path}")
        restored[path] = payload
    for path, payload in restored.items():
        if payload is None:
            path.unlink(missing_ok=True)
        else:
            atomic_write(path, *payload)
    _refresh(kernels, paths)
    write_json(paths.state, journal["state"], mode=0o644)
    paths.journal.unlink()


def commit(
    changes: dict[Path, tuple[bytes, int] | None],
    new_state: dict,
    kernels: list[str],
    paths: DriverPaths = PATHS,
    verify=None,
    *,
    release_ownership: bool = False,
) -> None:
    old_state = load_state(paths)
    before, after = {}, {}
    backup_root = paths.backups / str(time.time_ns())
    mkdir(backup_root)
    for index, (path, payload) in enumerate(changes.items()):
        if not allowed(path, paths):
            raise HostError(f"unexpected driver mutation: {path}")
        trusted(path)
        current = sha256_file(path) if path.exists() else None
        expected = old_state["files"].get(str(path))
        if current is not None and expected is not None and current != expected:
            raise HostError(f"managed driver file was changed externally: {path}")
        # Never take over unrelated host configuration silently.
        if (
            current is not None
            and expected is None
            and path
            in {
                paths.depmod,
                paths.kernel_hook,
                paths.headers_hook,
                paths.manager,
                paths.p2p_config,
                paths.ecc_config,
                paths.pcie_config,
            }
        ):
            raise HostError(
                f"driver configuration already exists outside NVParadise: {path}"
            )
        record = None
        if path.exists():
            backup = backup_root / str(index)
            mode = stat.S_IMODE(path.stat().st_mode)
            if mode not in {0o600, 0o644, 0o755}:
                raise HostError(f"unexpected driver file permissions: {path}")
            atomic_write(backup, path.read_bytes(), 0o600)
            record = {"backup": str(backup), "sha256": current, "mode": mode}
        before[str(path)] = record
        after[str(path)] = hashlib.sha256(payload[0]).hexdigest() if payload else None
        if not release_ownership:
            new_state["originals"].setdefault(str(path), record)
    mkdir(paths.state.parent)
    write_json(
        paths.journal,
        {
            "schema": "nvparadise.driver-transaction.v1",
            "state": old_state,
            "before": before,
            "after": after,
            "kernels": kernels,
        },
    )
    try:
        for path, payload in changes.items():
            if payload is None:
                path.unlink(missing_ok=True)
                new_state["files"].pop(str(path), None)
            else:
                mkdir(path.parent)
                atomic_write(path, *payload)
                if not release_ownership:
                    new_state["files"][str(path)] = after[str(path)]
        _refresh(kernels, paths)
        if verify:
            verify()
        write_json(paths.state, new_state, mode=0o644)
        paths.journal.unlink()
    except BaseException as error:
        try:
            recover(paths)
        except Exception as recovery_error:
            raise HostError(
                f"Driver change failed: {error}. Recovery is pending: {recovery_error}. "
                "Run nvparadise driver rollback successfully before rebooting."
            ) from error
        _prune_backups(old_state, paths)
        raise
    _prune_backups(new_state, paths)


def _prune_backups(state: dict, paths: DriverPaths) -> None:
    """Keep only the first-install originals; transaction copies are disposable."""
    try:
        kept = {
            _backup_path(record, paths)
            for record in state.get("originals", {}).values()
            if record is not None
        }
        for root in paths.backups.iterdir():
            if root.is_symlink() or not root.is_dir():
                continue
            for backup in root.iterdir():
                if backup not in kept and backup.is_file() and not backup.is_symlink():
                    backup.unlink()
            if not any(root.iterdir()):
                root.rmdir()
    except (OSError, HostError):
        # Housekeeping only: never mask the transaction's own result.
        pass


def preflight(paths: DriverPaths = PATHS, *, building: bool = False) -> None:
    require_root()
    if building and read_json(Path("/var/lib/nvparadise/cmp100.json"), {}).get(
        "enabled"
    ):
        raise HostError(
            "disable the separate CMP100 boot workflow before installing an open CMP driver"
        )
    if os.uname().machine != "x86_64":
        raise HostError("the maintained CMP driver currently targets Linux x86_64")
    for path in (paths.state, paths.journal):
        trusted(path)
    commands = ["update-initramfs", "unmkinitramfs", "depmod", "modinfo", "modprobe"]
    if building:
        commands.extend(("patch", "make", "gcc", "g++", "ldconfig"))
    for name in commands:
        if shutil.which(name) is None:
            raise HostError(
                f"the maintained driver requires Debian/Ubuntu initramfs-tools and build tools; missing {name}"
            )
    if building:
        require_secure_boot_disabled()


def manager_source_names() -> tuple[str, ...]:
    """Source files shared by the installed managers and their build identity."""
    modules = (
        "__init__.py",
        "cmp_driver.py",
        "cmp_profiles.py",
        "gpu_profiles.py",
        "host.py",
        "files.py",
        "constants.py",
        "operations.py",
        "initramfs.py",
    )
    profiles = resources.files("nvparadise").joinpath("gpus")
    return modules + tuple(profile_source_names(profiles))


def _manager_archive() -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in manager_source_names():
            archive.writestr(
                "nvparadise/" + name,
                resources.files("nvparadise").joinpath(name).read_bytes(),
            )
        archive.writestr(
            "__main__.py",
            "from nvparadise.cmp_driver import kernel_update\nraise SystemExit(kernel_update())\n",
        )
    return output.getvalue()


def _verify_modules(
    source: Path, version: str, kernel: str, profile: str = "cmp170hx"
) -> dict[str, bytes]:
    payloads = {}
    for name in CMP_MODULE_NAMES:
        path = source / "kernel-open" / name
        if path.is_symlink() or not path.is_file():
            raise HostError(f"build did not produce a complete module set: {path}")
        if run(["modinfo", "-F", "version", str(path)]).stdout.strip() != version:
            raise HostError(f"built module version mismatch: {name}")
        vermagic = run(["modinfo", "-F", "vermagic", str(path)]).stdout.split()
        if not vermagic or vermagic[0] != kernel:
            raise HostError(f"built module kernel mismatch: {name}")
        payloads[name] = path.read_bytes()
    if not all(
        marker in payloads["nvidia.ko"] for marker in CMP_BY_KEY[profile].markers
    ):
        raise HostError(
            f"built nvidia.ko lacks the maintained {profile} implementation"
        )
    return payloads


def check_firmware(module: Path, firmware: Path = Path("/lib/firmware")) -> None:
    required = run(["modinfo", "-F", "firmware", str(module)]).stdout.splitlines()
    if not required:
        raise HostError("built driver has no declared firmware dependencies")
    missing = [
        name
        for name in required
        if not any(
            (firmware / (name + suffix)).is_file() for suffix in ("", ".zst", ".xz")
        )
    ]
    if missing:
        raise HostError(
            "install the NVIDIA firmware matching the driver before continuing: "
            + ", ".join(missing)
        )


def rebuild_hook(manager: Path, interpreter: Path | None = None) -> str:
    """Pin the known-working runtime, including HiveOS's isolated Python."""
    interpreter = (interpreter or Path(sys.executable)).resolve()
    trusted(interpreter)
    if not os.access(interpreter, os.X_OK):
        raise HostError(f"driver rebuild interpreter is not executable: {interpreter}")
    return (
        "#!/bin/sh\nset -eu\nexec "
        + shlex.quote(str(interpreter))
        + " "
        + shlex.quote(str(manager))
        + ' "${1:?kernel release required}"\n'
    )


@dataclass
class PreparedInstall:
    changes: dict
    state: dict
    previous_state: dict
    kernels: list[str]
    paths: DriverPaths
    profile: str
    version: str


def prepare_install(
    checkout: Path | None = None,
    kernels: list[str] | None = None,
    paths: DriverPaths = PATHS,
    *,
    profile: str = "cmp170hx",
) -> PreparedInstall:
    """Build every module before publishing any driver files or boot settings."""
    preflight(paths, building=True)
    recover(paths)
    select_profile(profile)
    state = load_state(paths)
    previous_state = copy.deepcopy(state)
    if state["files"] and state.get("profile", "cmp170hx") != profile:
        raise HostError(
            "roll back the installed CMP driver before changing driver profiles"
        )
    checkout = checkout or embedded_cmpunlocker_checkout()
    if checkout is None:
        raise HostError(
            "use the built NVParadise executable, which embeds the complete driver source"
        )
    trusted(checkout, True)
    hook = rebuild_hook(paths.manager)
    spec = profile_source(load_source(checkout), profile)
    version = installed_version(spec)
    kernels = sorted(set(valid_kernel(k) for k in (kernels or boot_kernels())))
    if state["kernels"]:
        boot = boot_kernels()
        if any(state["kernels"].get(k, {}).get("version") != version for k in boot):
            # Userspace is shared by every kernel. A post-install hook for one
            # kernel must not leave other boot entries on an older driver ABI.
            kernels = sorted(set(kernels) | {valid_kernel(k) for k in boot})
    for kernel in kernels:
        headers = paths.modules / kernel / "build"
        if not headers.is_dir():
            raise HostError(
                f"install matching kernel headers before continuing: {headers}"
            )
        trusted(headers.resolve(), True)
    changes = {}
    for kernel in kernels:
        mkdir(paths.cache)
        workspace = paths.cache / f"{kernel}-{time.time_ns()}"
        try:
            source = prepare_source(checkout, workspace, version, profile)
            environment = {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "LANG": "C.UTF-8"}
            with operations.stage(
                f"Building CMP driver {version} ({kernel})", animation="driver"
            ):
                run(
                    [
                        "make",
                        "-C",
                        str(source),
                        f"-j{min(os.cpu_count() or 1, 8)}",
                        "modules",
                        f"SYSSRC={paths.modules / kernel / 'build'}",
                        f"SYSOUT={paths.modules / kernel / 'build'}",
                        f"KERNEL_UNAME={kernel}",
                        "CC=gcc",
                        "CXX=g++",
                    ],
                    env=environment,
                    timeout=3600,
                )
                modules = _verify_modules(source, version, kernel, profile)
                check_firmware(source / "kernel-open/nvidia.ko")
        finally:
            # The verified module bytes are held in memory; the tree is disposable.
            shutil.rmtree(workspace, ignore_errors=True)
        metadata = {
            "schema": SCHEMA,
            "release": spec["release"],
            "version": version,
            "bundle_id": checkout.name,
            "profile": profile,
            "p2p": "available-default-off" if profile == "cmp170hx" else "unavailable",
            "ecc": "available-default-off" if profile == "cmp170hx" else "unavailable",
            "pcie_plx_gen2": "available-default-off"
            if profile == "cmp50hx"
            else "unavailable",
            "modules": {
                name: hashlib.sha256(data).hexdigest() for name, data in modules.items()
            },
        }
        directory = module_dir(kernel, paths)
        changes.update(
            {directory / name: (data, 0o644) for name, data in modules.items()}
        )
        for name, data in {
            "driver_version": version + "\n",
            "card_profile": ("10gb" if profile == "cmp170hx" else profile) + "\n",
            "nvparadise_source_id": checkout.name + "\n",
            "nvparadise_upstream.json": json.dumps(spec["upstream"]) + "\n",
            "nvparadise_driver.json": json.dumps(metadata, sort_keys=True) + "\n",
        }.items():
            changes[directory / name] = (data.encode(), 0o644)
        state["kernels"][kernel] = metadata
    depmod = "# Managed by NVParadise. Prefer our complete CMP driver set.\n" + "".join(
        f"override {name.removesuffix('.ko')} * updates/cmpunlocker\n"
        for name in CMP_MODULE_NAMES
    )
    changes.update(
        {
            paths.depmod: (depmod.encode(), 0o644),
            paths.kernel_hook: (hook.encode(), 0o755),
            paths.headers_hook: (hook.encode(), 0o755),
            paths.manager: (_manager_archive(), 0o644),
        }
    )
    state.update(
        {
            "checkout": str(checkout),
            "version": version,
            "bundle_id": checkout.name,
            "profile": profile,
            "installed_boot_id": boot_id(),
        }
    )
    return PreparedInstall(
        changes, state, previous_state, kernels, paths, profile, version
    )


@operations.staged("Installing CMP driver", animation="driver")
def publish_install(prepared: PreparedInstall) -> dict:
    paths, kernels = prepared.paths, prepared.kernels
    if load_state(paths) != prepared.previous_state or paths.journal.exists():
        raise HostError(
            "CMP driver state changed during preparation; plan the operation again"
        )

    def verify():
        with operations.stage("Checking driver selection", animation="driver"):
            for kernel in kernels:
                for name in CMP_MODULE_NAMES:
                    selected = Path(
                        run(
                            ["modinfo", "-k", kernel, "-n", name.removesuffix(".ko")]
                        ).stdout.strip()
                    ).resolve()
                    if selected != module_dir(kernel, paths) / name:
                        raise HostError(
                            f"module selection did not prefer NVParadise: {selected}"
                        )

    commit(prepared.changes, prepared.state, kernels, paths, verify=verify)
    return {
        "status": "driver-installed",
        "driver_version": prepared.version,
        "profile": prepared.profile,
        "kernels": kernels,
        "next": "Power off and on, then check driver status.",
    }


def install(
    checkout: Path | None = None,
    kernels: list[str] | None = None,
    paths: DriverPaths = PATHS,
    *,
    profile: str = "cmp170hx",
) -> dict:
    return publish_install(prepare_install(checkout, kernels, paths, profile=profile))


def needs_reboot(paths: DriverPaths = PATHS) -> bool:
    installed = module_dir(kernel_release(), paths) / "nvidia.ko"
    live = Path("/sys/module/nvidia/srcversion")
    if not installed.is_file() or not live.is_file():
        return True
    return (
        live.read_text().strip()
        != run(["modinfo", "-F", "srcversion", str(installed)]).stdout.strip()
    )


def status(paths: DriverPaths = PATHS) -> dict:
    state = load_state(paths)
    changed = [
        name
        for name, expected in state["files"].items()
        if not Path(name).is_file() or sha256_file(Path(name)) != expected
    ]
    return {
        "status": "driver-status",
        "driver_version": state.get("version", "Not installed"),
        "profile": state.get("profile", "cmp170hx") if state["kernels"] else None,
        "kernels": sorted(state["kernels"]),
        "bundle_id": state.get("bundle_id"),
        "changed_files": changed,
        "pending_recovery": paths.journal.exists(),
        "reboot_required": needs_reboot(paths) if state["kernels"] else False,
        "p2p": bool(state.get("p2p")),
        "ecc": bool(state.get("ecc")),
        "pcie_plx_gen2": bool(state.get("pcie_plx_gen2")),
        "next": "Run a benchmark to check performance.",
    }


def rollback(paths: DriverPaths = PATHS) -> dict:
    preflight(paths)
    recover(paths)
    state = load_state(paths)
    if not state["files"]:
        return {
            "status": "driver-rollback",
            "driver_version": "No maintained driver installation to restore",
        }
    config = Path("/etc/modprobe.d/zz-nvparadise.conf")
    if config.is_file() and "install nvidia " in config.read_text():
        raise HostError(
            "run nvparadise rollback to remove the SM tuning hook before rolling back the driver"
        )
    changes = {}
    for name, record in state["originals"].items():
        path = Path(name)
        if not allowed(path, paths):
            raise HostError("unexpected original driver backup path")
        changes[path] = _read_backup(record, paths)
    original = {
        "schema": SCHEMA,
        "files": {},
        "originals": {},
        "kernels": {},
        "p2p": False,
    }
    commit(changes, original, sorted(state["kernels"]), paths, release_ownership=True)
    return {
        "status": "driver-rollback",
        "driver_version": "Previous module files and configuration restored",
        "next": "Power off and on to use the restored driver. Permanent repair records are unchanged.",
    }


def kernel_update() -> int:
    from .host import operation_lock

    try:
        if len(sys.argv) != 2:
            raise HostError("kernel update requires one kernel release")
        kernel = valid_kernel(sys.argv[1])
        with operation_lock():
            preflight()
            recover()
            state = load_state()
            checkout = Path(state["checkout"])
            profile = state.get("profile", "cmp170hx")
            spec = profile_source(load_source(checkout), profile)
            version = installed_version(spec)
            current = state["kernels"].get(kernel, {})
            if (
                current.get("version") == version
                and current.get("bundle_id") == state.get("bundle_id")
                and current.get("profile", "cmp170hx") == profile
                and all(
                    state["kernels"].get(k, {}).get("version") == version
                    for k in boot_kernels()
                )
                and set(current.get("modules", {})) == set(CMP_MODULE_NAMES)
            ):
                if all(
                    (module_dir(kernel) / name).is_file()
                    and sha256_file(module_dir(kernel) / name) == digest
                    for name, digest in current["modules"].items()
                ):
                    return 0
            install(checkout, [kernel], profile=profile)
        return 0
    except (HostError, FileError, OSError, KeyError, ValueError) as error:
        print(
            operations.safe_text(
                f"Driver rebuild failed: {error}. Do not boot the new kernel until rebuilt."
            ),
            file=sys.stderr,
        )
        return 1
