from __future__ import annotations

import datetime as dt
import fcntl
import json
import mmap
import os
import re
import shlex
import signal
import stat
import struct
import subprocess
import threading
import time
from contextlib import contextmanager
from importlib import resources
from pathlib import Path, PurePosixPath
from typing import Iterable, Iterator, Mapping

from .constants import (
    PACKAGE_REFERENCE_GPC_DEFECTIVE,
    PACKAGE_REFERENCE_GPC_DISABLE,
    PACKAGE_REFERENCE_PACKED_PES_DISABLE,
    PACKAGE_REFERENCE_TPC_OPT,
    PACKAGE_REFERENCE_TPC_RECONFIG,
    REGISTRY_DWORDS,
    SUPPORTED_DEVICE,
    SUPPORTED_VENDOR,
    TARGETS,
)
from .files import (
    FileError,
    atomic_write,
    atomic_write_text,
    read_json,
    sha256_bytes,
    write_json,
)


class HostError(RuntimeError):
    pass


GPU_SERVICES = (
    "nvidia-persistenced.service",
    "nvidia-fabricmanager.service",
    "nvidia-powerd.service",
    "display-manager.service",
)

NVIDIA_PERSISTENCED_COMMANDS = {"nvidia-persiste", "nvidia-persistenced"}
NVIDIA_PERSISTENCED_PATHS = (
    Path("/usr/bin/nvidia-persistenced"),
    Path("/usr/sbin/nvidia-persistenced"),
)

GPU_MODULE_UNLOAD_ORDER = (
    "nvidia_drm",
    "nvidia_uvm",
    "nvidia_peermem",
    "nvidia_modeset",
    "nvidia",
    "nouveau",
)
GPU_MODULE_UNLOAD_TIMEOUT_SECONDS = 30.0
GPU_MODULE_UNLOAD_RETRY_SECONDS = 0.25

CMP_MODULE_NAMES = (
    "nvidia.ko",
    "nvidia-modeset.ko",
    "nvidia-uvm.ko",
    "nvidia-drm.ko",
    "nvidia-peermem.ko",
)
CMP_SOURCE_ID_NAME = "nvparadise_source_id"
CMP_UPSTREAM_METADATA_NAME = "nvparadise_upstream.json"
CMP_EMBEDDED_UPSTREAM_NAME = ".nvparadise-upstream.json"

CMP_BUILD_TOOL_PATHS = {
    "bash": Path("/bin/bash"),
    "make": Path("/usr/bin/make"),
    "gcc": Path("/usr/bin/gcc"),
    "g++": Path("/usr/bin/g++"),
}
CMP_BUILD_TOOL_PACKAGES = {
    "bash": "bash",
    "make": "make",
    "gcc": "gcc",
    "g++": "g++",
}

DRIVERLESS_MODPROBE_GUARD = Path("/run/modprobe.d/zzzz-nvparadise-driverless.conf")
DRIVERLESS_MODPROBE_GUARD_CONTENT = (
    "# Transient NVParadise driverless guard; /run is cleared at boot.\n"
    "install nvidia /bin/false\n"
    "install nvidia_drm /bin/false\n"
    "install nvidia_modeset /bin/false\n"
    "install nvidia_uvm /bin/false\n"
    "install nvidia_peermem /bin/false\n"
    "install nouveau /bin/false\n"
)
TOPOLOGY_MODPROBE_LOCK = Path("/run/lock/nvparadise-topology-apply.lock")
PCI_COMMAND_OFFSET = 0x04
PCI_COMMAND_IO = 0x0001
PCI_COMMAND_MEMORY = 0x0002
PCI_COMMAND_MASTER = 0x0004
I1500_GATE_REGISTER = 0x009A3C80
I1500_GATE_OPEN = 0xFFFFFFFF
I1500_GATE_CLOSED = 0xFFFFFFCF
BAR0_WINDOW_SIZE = 0x01000000


@contextmanager
def operation_lock(
    lock_path: Path = Path("/run/lock/nvparadise.lock"),
) -> Iterator[None]:
    """Serialize every state-changing NVParadise operation."""
    require_root()
    descriptor: int | None = None
    try:
        lock_path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(lock_path, flags, 0o600)
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o077:
            raise HostError(f"unsafe NVParadise operation lock metadata: {lock_path}")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise HostError(
                "another NVParadise operation is already running"
            ) from error
    except OSError as error:
        if descriptor is not None:
            os.close(descriptor)
        raise HostError(
            f"cannot use NVParadise operation lock {lock_path}: {error}"
        ) from error
    except HostError:
        if descriptor is not None:
            os.close(descriptor)
        raise
    try:
        yield
    finally:
        os.close(descriptor)


def validate_managed_paths(
    install_root: Path,
    config_path: Path,
    service_path: Path,
    state_path: Path,
    sysctl_path: Path | None = None,
) -> None:
    paths = (
        install_root,
        config_path,
        service_path,
        state_path,
        *(() if sysctl_path is None else (sysctl_path,)),
    )
    if any(not path.is_absolute() for path in paths):
        raise HostError("managed install/config/service/state paths must be absolute")
    broad_roots = {
        Path("/"),
        Path("/etc"),
        Path("/usr"),
        Path("/var"),
        Path("/home"),
        Path("/opt"),
    }
    if install_root in broad_roots or len(install_root.parts) < 3:
        raise HostError(f"install root is too broad: {install_root}")
    if config_path.parent.name != "modprobe.d" or config_path.suffix != ".conf":
        raise HostError(
            f"config path must be a .conf file under a modprobe.d directory: {config_path}"
        )
    if service_path.parent.name != "system" or service_path.suffix != ".service":
        raise HostError(
            f"service path must be a .service file under a system directory: {service_path}"
        )
    if state_path.suffix != ".json":
        raise HostError(f"state path must be a JSON file: {state_path}")
    if sysctl_path is not None and (
        sysctl_path.parent.name != "sysctl.d" or sysctl_path.suffix != ".conf"
    ):
        raise HostError(
            f"sysctl path must be a .conf file under a sysctl.d directory: {sysctl_path}"
        )


def run(
    command: list[str],
    *,
    timeout: int | None = 300,
    check: bool = True,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    try:
        process = subprocess.Popen(
            command,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except BaseException:
            # update-initramfs, DKMS and make spawn children. Stop the whole
            # command group before transaction recovery can rewrite its files.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            raise
        completed = subprocess.CompletedProcess(
            command, process.returncode, stdout, stderr
        )
    except subprocess.TimeoutExpired as error:
        raise HostError(f"Command timed out: {Path(command[0]).name}.") from error
    except OSError as error:
        raise HostError(
            f"Cannot run {Path(command[0]).name}: {error.strerror or 'system error'}."
        ) from error
    if check and completed.returncode:
        # Output can contain command arguments, credentials and private paths.
        # The active progress stage supplies context; keep only the exit status.
        raise HostError(
            f"{Path(command[0]).name} failed (exit {completed.returncode})."
        )
    return completed


def require_root() -> None:
    if os.geteuid() != 0:
        raise HostError("run this command as root (for example: sudo nvparadise ...)")


def require_secure_boot_disabled(
    efivars: Path = Path("/sys/firmware/efi/efivars"),
) -> None:
    """NVParadise does not sign kernel modules, so it never stages them under Secure Boot."""
    for variable in efivars.glob("SecureBoot-*"):
        if variable.read_bytes()[4:5] == b"\x01":
            raise HostError(
                "Secure Boot is enabled; NVParadise does not sign kernel modules. "
                "Turn Secure Boot off in the firmware settings first"
            )


def missing_cmp_build_tools(
    tool_paths: dict[str, Path] | None = None,
) -> tuple[str, ...]:
    """Return compiler tools absent from the fixed, privileged build PATH."""
    paths = tool_paths or CMP_BUILD_TOOL_PATHS
    return tuple(
        name
        for name, path in paths.items()
        if not path.is_file() or not os.access(path, os.X_OK)
    )


def ensure_cmp_build_tools(
    tool_paths: dict[str, Path] | None = None,
    apt_get: Path = Path("/usr/bin/apt-get"),
) -> tuple[str, ...]:
    """Install missing build tools on apt-based hosts before the long rebuild."""
    paths = tool_paths or CMP_BUILD_TOOL_PATHS
    missing = missing_cmp_build_tools(paths)
    if not missing:
        return ()
    if not apt_get.is_file() or not os.access(apt_get, os.X_OK):
        raise HostError(
            "cmpunlocker cannot be built because these tools are missing: "
            f"{', '.join(missing)}; install a C/C++ build toolchain and retry"
        )
    packages = sorted({CMP_BUILD_TOOL_PACKAGES[name] for name in missing})
    environment = os.environ.copy()
    environment["PATH"] = "/usr/sbin:/usr/bin:/sbin:/bin"
    environment["DEBIAN_FRONTEND"] = "noninteractive"
    try:
        run(
            [
                str(apt_get),
                "install",
                "-y",
                "--no-install-recommends",
                *packages,
            ],
            timeout=900,
            env=environment,
        )
    except HostError as error:
        raise HostError(
            "cannot install the missing cmpunlocker build tools "
            f"({', '.join(missing)}): {error}"
        ) from error
    still_missing = missing_cmp_build_tools(paths)
    if still_missing:
        raise HostError(
            "the build-tool installation completed but these commands are still "
            f"unavailable: {', '.join(still_missing)}"
        )
    return missing


def normalize_bdf(value: str) -> str:
    value = value.strip().lower()
    short = re.fullmatch(r"([0-9a-f]{2}):([0-9a-f]{2})\.([0-7])", value)
    if short:
        return f"0000:{short.group(1)}:{short.group(2)}.{short.group(3)}"
    if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", value):
        raise HostError(f"invalid PCI address: {value!r}")
    return value


def _read_id(path: Path) -> str:
    return path.read_text(encoding="ascii").strip().lower().removeprefix("0x")


def cmp_devices(
    sysfs_root: Path = Path("/sys/bus/pci/devices"),
) -> list[dict[str, str]]:
    devices = []
    if not sysfs_root.is_dir():
        return devices
    for path in sorted(sysfs_root.iterdir()):
        try:
            vendor = _read_id(path / "vendor")
            device = _read_id(path / "device")
        except (FileNotFoundError, PermissionError, OSError):
            continue
        if vendor == SUPPORTED_VENDOR and device in {"2082", "20c2"}:
            devices.append(
                {"pci": path.name.lower(), "vendor": vendor, "device": device}
            )
    return devices


def select_supported_devices(
    requested: Iterable[str] | None,
    sysfs_root: Path = Path("/sys/bus/pci/devices"),
) -> list[str]:
    devices = cmp_devices(sysfs_root)
    by_pci = {device["pci"]: device for device in devices}
    if requested:
        selected_pcis = [normalize_bdf(value) for value in requested]
        if len(selected_pcis) != len(set(selected_pcis)):
            raise HostError("the same GPU was selected more than once")
        missing = [bdf for bdf in selected_pcis if bdf not in by_pci]
        if missing:
            raise HostError(f"no CMP 170HX found at {', '.join(missing)}")
        selected = [by_pci[bdf] for bdf in selected_pcis]
    else:
        selected = [
            device for device in devices if device["device"] == SUPPORTED_DEVICE
        ]
        if not selected:
            raise HostError("no supported CMP 170HX 10 GB (10de:2082) was detected")

    unsupported = [
        device for device in selected if device["device"] != SUPPORTED_DEVICE
    ]
    if unsupported:
        detail = ", ".join(
            f"{device['pci']}=10de:{device['device']}" for device in unsupported
        )
        raise HostError(
            f"unsupported card selection ({detail}); profiles are proven only for 10de:2082"
        )
    return [device["pci"] for device in selected]


def loaded_gpu_modules(proc_modules: Path = Path("/proc/modules")) -> list[str]:
    try:
        lines = proc_modules.read_text(encoding="ascii", errors="replace").splitlines()
    except OSError:
        return []
    return [
        line.split()[0]
        for line in lines
        if line.startswith(("nvidia ", "nvidia_", "nouveau "))
    ]


def require_gpu_modules_unloaded(
    proc_modules: Path = Path("/proc/modules"),
) -> None:
    """Fail closed when module state cannot prove the GPU stack is absent."""
    try:
        lines = proc_modules.read_text(encoding="ascii", errors="replace").splitlines()
    except OSError as error:
        raise HostError(
            f"cannot verify loaded GPU modules from {proc_modules}: {error}"
        ) from error
    modules = [
        line.split()[0]
        for line in lines
        if line.startswith(("nvidia ", "nvidia_", "nouveau "))
    ]
    if modules:
        raise HostError(
            "DSOV provisioning requires a driverless GPU; unload "
            f"{', '.join(modules)} and rerun NVParadise"
        )


def _process_start_time(process_root: Path) -> str | None:
    try:
        document = (process_root / "stat").read_text(errors="replace")
    except OSError:
        return None
    closing = document.rfind(")")
    if closing < 0:
        return None
    fields_after_command = document[closing + 1 :].split()
    # Field 3 (state) starts this suffix; field 22 is process start time.
    return fields_after_command[19] if len(fields_after_command) > 19 else None


def _is_verified_nvidia_persistenced(
    process_root: Path,
    command: str,
) -> bool:
    """Identify the real persistence daemon even between GPU-device opens."""
    if command not in NVIDIA_PERSISTENCED_COMMANDS:
        return False
    try:
        executable = Path(os.readlink(process_root / "exe"))
    except OSError:
        return False
    return executable in NVIDIA_PERSISTENCED_PATHS


def gpu_client_processes(proc_root: Path = Path("/proc")) -> list[dict[str, object]]:
    """Return processes with an open NVIDIA device, protected against PID reuse."""
    clients: list[dict[str, object]] = []
    try:
        process_roots = list(proc_root.iterdir())
    except OSError as error:
        raise HostError(
            f"cannot inspect GPU client processes in {proc_root}: {error}"
        ) from error
    for process_root in process_roots:
        if not process_root.name.isdigit():
            continue
        pid = int(process_root.name)
        if pid in {0, 1, os.getpid()}:
            continue
        try:
            command = (process_root / "comm").read_text(errors="replace").strip()
        except OSError:
            command = "unknown"
        persistence_daemon = _is_verified_nvidia_persistenced(process_root, command)
        try:
            descriptors = list((process_root / "fd").iterdir())
        except OSError:
            if not persistence_daemon:
                continue
            descriptors = []
        devices: set[str] = set()
        for descriptor in descriptors:
            try:
                target = os.readlink(descriptor)
            except OSError:
                continue
            if target.startswith("/dev/nvidia"):
                devices.add(target)
        if not devices and not persistence_daemon:
            continue
        start_time = _process_start_time(process_root)
        if start_time is None:
            continue
        clients.append(
            {
                "pid": pid,
                "command": command,
                "devices": sorted(devices),
                "start_time": start_time,
            }
        )
    return sorted(clients, key=lambda item: int(item["pid"]))


def _same_process(client: dict[str, object], proc_root: Path = Path("/proc")) -> bool:
    pid = client.get("pid")
    start_time = client.get("start_time")
    return (
        isinstance(pid, int)
        and isinstance(start_time, str)
        and _process_start_time(proc_root / str(pid)) == start_time
    )


def _client_key(client: dict[str, object]) -> tuple[object, object]:
    return client.get("pid"), client.get("start_time")


GPU_WORKLOAD_SETTLE_SECONDS = 3.0


def _is_persistence_client(client: dict[str, object]) -> bool:
    # Linux truncates comm to 15 bytes (nvidia-persiste).
    return str(client.get("command", "")).startswith("nvidia-persiste")


def _gpu_workload_clients(
    clients: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Exclude nvidia-persistenced, which belongs to the driver stack."""
    return [client for client in clients if not _is_persistence_client(client)]


def _client_summary(clients: list[dict[str, object]]) -> str:
    return ", ".join(
        f"{client.get('pid')}:{client.get('command')}" for client in clients
    )


def _settled_gpu_workloads(
    clients: list[dict[str, object]],
    *,
    settle_seconds: float = GPU_WORKLOAD_SETTLE_SECONDS,
) -> list[dict[str, object]]:
    """Return workloads that outlive short GPU queries such as nvidia-smi."""
    workloads = _gpu_workload_clients(clients)
    deadline = time.monotonic() + settle_seconds
    while workloads and time.monotonic() < deadline:
        time.sleep(0.2)
        live = {
            _client_key(client)
            for client in _gpu_workload_clients(gpu_client_processes())
        }
        workloads = [client for client in workloads if _client_key(client) in live]
    return workloads


def require_no_gpu_workloads(action: str) -> None:
    """Refuse to continue while another process is using an NVIDIA GPU."""
    workloads = _settled_gpu_workloads(gpu_client_processes())
    if workloads:
        raise HostError(
            f"stop GPU workloads before {action}; NVParadise does not stop "
            f"them: {_client_summary(workloads)}"
        )


def _process_is_descendant(
    pid: int,
    ancestor_pid: int,
    proc_root: Path = Path("/proc"),
) -> bool:
    """Return whether pid belongs to ancestor_pid's live process tree."""
    current = pid
    visited: set[int] = set()
    while current > 1 and current not in visited:
        if current == ancestor_pid:
            return True
        visited.add(current)
        try:
            payload = (proc_root / str(current) / "stat").read_text()
        except (FileNotFoundError, OSError):
            return False
        closing = payload.rfind(")")
        if closing < 0:
            return False
        fields = payload[closing + 2 :].split()
        if len(fields) < 2:
            return False
        try:
            current = int(fields[1])
        except ValueError:
            return False
    return False


def watch_gpu_workload_exclusivity(
    owner_pid: int,
    stop_event: threading.Event,
    errors: list[Exception],
    *,
    poll_seconds: float = 0.2,
    grace_seconds: float = GPU_WORKLOAD_SETTLE_SECONDS,
) -> None:
    """Record an error if another GPU workload runs during exclusive testing."""
    first_seen: dict[tuple[object, object], float] = {}
    try:
        while not stop_event.is_set():
            outsiders = [
                client
                for client in _gpu_workload_clients(gpu_client_processes())
                if isinstance(client.get("pid"), int)
                and not _process_is_descendant(int(client["pid"]), owner_pid)
            ]
            now = time.monotonic()
            live = {_client_key(client) for client in outsiders}
            first_seen = {key: seen for key, seen in first_seen.items() if key in live}
            persistent = []
            for client in outsiders:
                seen = first_seen.setdefault(_client_key(client), now)
                if now - seen >= grace_seconds:
                    persistent.append(client)
            if persistent:
                raise HostError(
                    "another GPU workload started during exclusive testing: "
                    f"{_client_summary(persistent)}; stop it and retry"
                )
            stop_event.wait(poll_seconds)
    except Exception as error:
        errors.append(error)
        stop_event.set()


def _arm_driverless_modprobe_guard(
    guard_path: Path = DRIVERLESS_MODPROBE_GUARD,
) -> dict:
    """Block NVIDIA/nouveau module autoload for the current driverless window."""
    try:
        guard_path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        parent_info = guard_path.parent.stat()
    except OSError as error:
        raise HostError(
            f"cannot prepare transient modprobe directory: {error}"
        ) from error
    if (
        not stat.S_ISDIR(parent_info.st_mode)
        or parent_info.st_uid != 0
        or stat.S_IMODE(parent_info.st_mode) & 0o022
    ):
        raise HostError(f"unsafe transient modprobe directory: {guard_path.parent}")

    payload = DRIVERLESS_MODPROBE_GUARD_CONTENT.encode("ascii")
    created = False
    descriptor: int | None = None
    created_identity: tuple[int, int] | None = None
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC
        flags |= getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(guard_path, flags, 0o644)
        info = os.fstat(descriptor)
        created_identity = (info.st_dev, info.st_ino)
        view = memoryview(payload)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("write returned no progress")
            view = view[written:]
        os.fsync(descriptor)
        info = os.fstat(descriptor)
        created = True
    except FileExistsError:
        try:
            info = guard_path.lstat()
            existing = guard_path.read_bytes()
        except OSError as error:
            raise HostError(
                f"cannot validate transient modprobe guard: {error}"
            ) from error
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != 0
            or stat.S_IMODE(info.st_mode) & 0o022
            or existing != payload
        ):
            raise HostError(
                f"existing transient modprobe guard is unsafe: {guard_path}"
            )
    except (OSError, HostError) as error:
        if descriptor is not None:
            os.close(descriptor)
            descriptor = None
        if created_identity is not None:
            try:
                current = guard_path.lstat()
                if (current.st_dev, current.st_ino) == created_identity:
                    guard_path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                pass
        raise HostError(f"cannot arm transient modprobe guard: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return {
        "path": str(guard_path),
        "device": info.st_dev,
        "inode": info.st_ino,
        "sha256": sha256_bytes(payload),
        "created": created,
    }


def _remove_driverless_modprobe_guard(receipt: dict) -> str | None:
    guard = receipt.get("modprobe_guard")
    if not isinstance(guard, dict):
        return None
    path_value = guard.get("path")
    if not isinstance(path_value, str):
        return "transient modprobe guard receipt is incomplete"
    path = Path(path_value)
    try:
        info = path.lstat()
        payload = path.read_bytes()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != 0
            or info.st_dev != guard.get("device")
            or info.st_ino != guard.get("inode")
            or sha256_bytes(payload) != guard.get("sha256")
            or payload != DRIVERLESS_MODPROBE_GUARD_CONTENT.encode("ascii")
        ):
            return f"refusing to remove changed transient modprobe guard: {path}"
        path.unlink()
    except FileNotFoundError:
        return None
    except OSError as error:
        return f"cannot remove transient modprobe guard {path}: {error}"
    return None


def driverless_status(bdfs: Iterable[str]) -> dict:
    selected = _bdf_list(bdfs)
    bound: dict[str, str] = {}
    for bdf in selected:
        driver = Path("/sys/bus/pci/devices") / bdf / "driver"
        if driver.exists() or driver.is_symlink():
            try:
                bound[bdf] = driver.resolve().name
            except OSError:
                bound[bdf] = "unknown"
    modules = loaded_gpu_modules()
    if not modules:
        require_gpu_modules_unloaded()
    return {
        "driverless": not modules and not bound,
        "loaded_modules": modules,
        "bound_devices": bound,
        "gpu_clients": gpu_client_processes() if modules or bound else [],
    }


def _active_gpu_services() -> list[str]:
    active = []
    for service in GPU_SERVICES:
        status = run(
            ["systemctl", "is-active", "--quiet", service],
            timeout=30,
            check=False,
        )
        if status.returncode == 0:
            active.append(service)
    return active


def _persistence_daemon_running() -> bool:
    return any(
        client.get("command") in NVIDIA_PERSISTENCED_COMMANDS
        for client in gpu_client_processes()
    )


def _restart_standalone_nvidia_persistenced() -> str | None:
    """Restore the Hive-launched daemon after a failed driverless transition."""
    if _persistence_daemon_running():
        return None
    executable = next(
        (
            path
            for path in NVIDIA_PERSISTENCED_PATHS
            if path.is_file() and os.access(path, os.X_OK)
        ),
        None,
    )
    if executable is None:
        return "cannot restore standalone nvidia-persistenced: executable is missing"
    try:
        completed = run(
            [str(executable), "--persistence-mode"],
            timeout=30,
            check=False,
        )
    except HostError as error:
        return f"cannot restore standalone nvidia-persistenced: {error}"
    if completed.returncode:
        detail = (completed.stderr or completed.stdout).strip()
        return "cannot restore standalone nvidia-persistenced: " + (
            detail or f"exit code {completed.returncode}"
        )
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if _persistence_daemon_running():
            return None
        time.sleep(0.1)
    return "standalone nvidia-persistenced did not remain running after restoration"


def _restore_driver_stack(receipt: dict) -> list[str]:
    errors: list[str] = []
    initial_modules = receipt.get("initial_modules")
    modules = initial_modules if isinstance(initial_modules, list) else []
    current_modules = loaded_gpu_modules()
    base_modules = {"nvidia", "nouveau"}
    missing_base = [
        module
        for module in modules
        if module in base_modules and module not in current_modules
    ]
    if missing_base:
        if current_modules:
            errors.append(
                "refusing driver reload while the GPU module stack is only partly "
                f"unloaded: {', '.join(current_modules)}"
            )
            return errors
        selected = receipt.get("bdfs")
        if not isinstance(selected, list):
            bound = receipt.get("initial_bound_devices")
            selected = list(bound) if isinstance(bound, dict) else []
        try:
            for bdf in _bdf_list(selected):
                close_driverless_i1500_gate(bdf)
        except (HostError, TypeError, ValueError) as error:
            errors.append(
                "refusing driver reload because the IEEE-1500 gate could not be "
                f"secured: {error}"
            )
            return errors

    # Keep the autoload guard armed until every selected card has passed the
    # package's mandatory post-unload IEEE-1500 close operation.
    guard_error = _remove_driverless_modprobe_guard(receipt)
    if guard_error:
        errors.append(guard_error)
        return errors
    load_order = (
        "nouveau",
        "nvidia",
        "nvidia_modeset",
        "nvidia_uvm",
        "nvidia_drm",
        "nvidia_peermem",
    )
    for module in load_order:
        if module not in modules:
            continue
        if module in loaded_gpu_modules():
            continue
        attempts: list[str] = []
        try:
            completed = run(["/usr/sbin/modprobe", module], timeout=60, check=False)
        except HostError as error:
            completed = None
            attempts.append(str(error))
        if completed is not None and completed.returncode:
            attempts.append((completed.stderr or completed.stdout).strip())
        if module == "nvidia" and module not in loaded_gpu_modules():
            try:
                fallback = run(
                    ["/usr/sbin/modprobe", "--ignore-install", module],
                    timeout=60,
                    check=False,
                )
            except HostError as error:
                fallback = None
                attempts.append(str(error))
            if fallback is not None and fallback.returncode:
                attempts.append((fallback.stderr or fallback.stdout).strip())
        if module not in loaded_gpu_modules():
            detail = (
                "; ".join(item for item in attempts if item) or "module stayed absent"
            )
            errors.append(f"cannot reload {module}: {detail}")
    services = receipt.get("stopped_services")
    for service in services if isinstance(services, list) else []:
        try:
            completed = run(
                ["systemctl", "start", str(service)], timeout=60, check=False
            )
        except HostError as error:
            errors.append(f"cannot restart {service}: {error}")
            continue
        if completed.returncode:
            errors.append(
                f"cannot restart {service}: "
                f"{(completed.stderr or completed.stdout).strip()}"
            )
    if not errors and receipt.get("restart_standalone_persistenced") is True:
        persistence_error = _restart_standalone_nvidia_persistenced()
        if persistence_error:
            errors.append(persistence_error)
    return errors


def restore_driver_stack(receipt: dict) -> None:
    errors = _restore_driver_stack(receipt)
    if errors:
        raise HostError("driver-stack restoration was incomplete: " + "; ".join(errors))


def _module_refcount(module: str) -> str:
    try:
        value = (Path("/sys/module") / module / "refcnt").read_text().strip()
    except OSError:
        return "unavailable"
    return value or "unavailable"


def _unload_gpu_module_stack(
    receipt: dict[str, object],
    *,
    timeout_seconds: float = GPU_MODULE_UNLOAD_TIMEOUT_SECONDS,
) -> dict[str, object]:
    """Retry transient NVIDIA teardown; only a restarted persistence daemon is stopped."""
    if timeout_seconds < 0 or timeout_seconds > 120:
        raise HostError("GPU module unload timeout must be between 0 and 120 seconds")
    deadline = time.monotonic() + timeout_seconds
    attempts = 0
    last_errors: dict[str, str] = {}
    force_stopped = {
        _client_key(client)
        for client in receipt.get("force_stopped_clients", [])
        if isinstance(client, dict)
    }

    while True:
        attempts += 1
        # Short queries such as nvidia-smi release the device on their own; the
        # retry loop waits for them and reports any workload still present.
        late_clients = [
            client
            for client in gpu_client_processes()
            if _is_persistence_client(client)
        ]
        for client in late_clients:
            if not _same_process(client):
                continue
            try:
                os.kill(int(client["pid"]), signal.SIGKILL)
            except ProcessLookupError:
                continue
            key = _client_key(client)
            if key not in force_stopped:
                force_stopped.add(key)
                force_stopped_receipt = receipt.get("force_stopped_clients")
                if isinstance(force_stopped_receipt, list):
                    force_stopped_receipt.append(client)

        for module in GPU_MODULE_UNLOAD_ORDER:
            if module not in loaded_gpu_modules():
                last_errors.pop(module, None)
                continue
            errors: list[str] = []
            try:
                completed = run(
                    ["/usr/sbin/modprobe", "--remove", module],
                    timeout=60,
                    check=False,
                )
            except HostError as error:
                completed = None
                errors.append(f"modprobe: {error}")
            if completed is not None and completed.returncode:
                errors.append(
                    f"modprobe: {(completed.stderr or completed.stdout).strip()}"
                )
            if module in loaded_gpu_modules():
                rmmod = next(
                    (
                        str(path)
                        for path in (Path("/usr/sbin/rmmod"), Path("/sbin/rmmod"))
                        if path.exists()
                    ),
                    None,
                )
                if rmmod is None:
                    errors.append("rmmod is unavailable")
                else:
                    try:
                        fallback = run([rmmod, module], timeout=60, check=False)
                    except HostError as error:
                        fallback = None
                        errors.append(f"rmmod: {error}")
                    if fallback is not None and fallback.returncode:
                        errors.append(
                            f"rmmod: {(fallback.stderr or fallback.stdout).strip()}"
                        )
            if module in loaded_gpu_modules():
                last_errors[module] = "; ".join(item for item in errors if item) or (
                    "module remained loaded"
                )
            else:
                last_errors.pop(module, None)

        remaining = loaded_gpu_modules()
        if not remaining:
            return {
                "attempts": attempts,
                "timeout_seconds": timeout_seconds,
                "last_errors": last_errors,
            }
        now = time.monotonic()
        if now >= deadline:
            clients = gpu_client_processes()
            client_detail = (
                ", ".join(f"{client['pid']}:{client['command']}" for client in clients)
                or "none"
            )
            module_detail = ", ".join(
                f"{module}(refcnt={_module_refcount(module)})" for module in remaining
            )
            error_detail = "; ".join(
                f"{module}: {last_errors.get(module, 'module remained loaded')}"
                for module in remaining
            )
            raise HostError(
                "automatic driverless transition could not unload "
                f"{', '.join(remaining)} after {attempts} attempts; "
                f"module state: {module_detail}; remaining GPU clients: "
                f"{client_detail}; unload diagnostics: {error_detail}"
            )
        time.sleep(min(GPU_MODULE_UNLOAD_RETRY_SECONDS, deadline - now))


def transition_to_driverless(bdfs: Iterable[str]) -> dict:
    """Unload the driver once no GPU workload is running, after the CLI's consent gate."""
    selected = _bdf_list(bdfs)
    initial = driverless_status(selected)
    receipt: dict[str, object] = {
        "changed": not initial["driverless"],
        "bdfs": list(selected),
        "initial_modules": list(initial["loaded_modules"]),
        "initial_bound_devices": dict(initial["bound_devices"]),
        "stopped_services": [],
        "terminated_clients": [],
        "force_stopped_clients": [],
    }

    try:
        receipt["modprobe_guard"] = _arm_driverless_modprobe_guard()
        receipt["changed"] = True
        if initial["driverless"]:
            receipt["pci_command_quiesce"] = [
                {"pci": bdf, **quiesce_driverless_pci_command(bdf)} for bdf in selected
            ]
            receipt["driverless"] = True
            return receipt
        services = _active_gpu_services()
        # Starting an already-active service is harmless. Record the complete
        # initial set before stopping anything so even a partially failed stop
        # sequence has a complete restoration plan.
        receipt["stopped_services"] = list(services)
        initial_clients = initial.get("gpu_clients")
        receipt["restart_standalone_persistenced"] = (
            "nvidia-persistenced.service" not in services
            and isinstance(initial_clients, list)
            and any(
                client.get("command") in NVIDIA_PERSISTENCED_COMMANDS
                for client in initial_clients
                if isinstance(client, dict)
            )
        )
        for service in services:
            run(["systemctl", "stop", service], timeout=90)

        workloads = _settled_gpu_workloads(gpu_client_processes())
        if workloads:
            raise HostError(
                "stop GPU workloads before the driver is unloaded; NVParadise "
                f"does not stop them: {_client_summary(workloads)}"
            )

        # nvidia-persistenced belongs to the driver stack and is restored with it.
        def persistence_clients() -> list[dict[str, object]]:
            return [
                client
                for client in gpu_client_processes()
                if _is_persistence_client(client)
            ]

        terminated: set[tuple[object, object]] = set()
        deadline = time.monotonic() + 10
        remaining = persistence_clients()
        while remaining and time.monotonic() < deadline:
            for client in remaining:
                key = _client_key(client)
                if key in terminated or not _same_process(client):
                    continue
                try:
                    os.kill(int(client["pid"]), signal.SIGTERM)
                except ProcessLookupError:
                    continue
                terminated.add(key)
                receipt["terminated_clients"].append(client)
            time.sleep(0.2)
            remaining = persistence_clients()

        force_stopped: set[tuple[object, object]] = set()
        deadline = time.monotonic() + 3
        while remaining and time.monotonic() < deadline:
            for client in remaining:
                key = _client_key(client)
                if not _same_process(client):
                    continue
                try:
                    os.kill(int(client["pid"]), signal.SIGKILL)
                except ProcessLookupError:
                    continue
                if key not in force_stopped:
                    force_stopped.add(key)
                    receipt["force_stopped_clients"].append(client)
            time.sleep(0.1)
            remaining = persistence_clients()
        if remaining:
            raise HostError(
                "nvidia-persistenced did not exit or kept restarting: "
                + _client_summary(remaining)
            )

        module_unload = _unload_gpu_module_stack(
            receipt, timeout_seconds=GPU_MODULE_UNLOAD_TIMEOUT_SECONDS
        )
        require_gpu_modules_unloaded()
        receipt["pci_command_quiesce"] = [
            {"pci": bdf, **quiesce_driverless_pci_command(bdf)} for bdf in selected
        ]
        receipt["module_unload"] = module_unload
        receipt["driverless"] = True
        return receipt
    except BaseException as error:
        restore_errors = _restore_driver_stack(receipt)
        if not isinstance(error, Exception) and not restore_errors:
            raise
        detail = f"cannot enter driverless mode: {error}"
        if restore_errors:
            detail += "; restoration errors: " + "; ".join(restore_errors)
        raise HostError(detail) from error


def verify_driverless_10gb_device(
    bdf: str,
    sysfs_root: Path = Path("/sys/bus/pci/devices"),
) -> Path:
    """Return BAR0 only for an unbound CMP 170HX 10 GB PCI function."""
    bdf = normalize_bdf(bdf)
    device_root = sysfs_root / bdf
    try:
        vendor = _read_id(device_root / "vendor")
        device = _read_id(device_root / "device")
    except OSError as error:
        raise HostError(f"cannot verify PCI identity for {bdf}: {error}") from error
    if vendor != SUPPORTED_VENDOR or device != SUPPORTED_DEVICE:
        raise HostError(
            f"refusing direct BAR access on {bdf}: identity is {vendor}:{device}, "
            f"expected {SUPPORTED_VENDOR}:{SUPPORTED_DEVICE} (CMP 170HX 10 GB)"
        )
    driver = device_root / "driver"
    if driver.exists() or driver.is_symlink():
        try:
            driver_name = driver.resolve().name
        except OSError:
            driver_name = "unknown"
        raise HostError(
            f"refusing direct BAR access on {bdf}: PCI function is bound to "
            f"{driver_name}; unload/unbind the GPU driver first"
        )
    return device_root / "resource0"


def quiesce_driverless_pci_command(
    bdf: str,
    sysfs_root: Path = Path("/sys/bus/pci/devices"),
) -> dict[str, int | bool]:
    """Clear stale I/O and bus-master enables on a proven driverless CMP GPU."""
    bdf = normalize_bdf(bdf)
    require_gpu_modules_unloaded()
    resource_path = verify_driverless_10gb_device(bdf, sysfs_root)
    config_path = resource_path.parent / "config"
    descriptor: int | None = None
    try:
        flags = os.O_RDWR | os.O_SYNC | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(config_path, flags)
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != 0
            or stat.S_IMODE(info.st_mode) & 0o022
            or info.st_size < PCI_COMMAND_OFFSET + 2
        ):
            raise HostError(f"unsafe PCI configuration resource: {config_path}")
        verify_driverless_10gb_device(bdf, sysfs_root)
        payload = os.pread(descriptor, 2, PCI_COMMAND_OFFSET)
        if len(payload) != 2:
            raise HostError(f"short PCI Command read for {bdf}")
        before = struct.unpack("<H", payload)[0]
        if before == 0xFFFF:
            raise HostError(f"{bdf} PCI configuration is inaccessible")

        # This transition only removes device authority. Memory decoding is
        # preserved because the immediately following audited BAR lease needs
        # it; I/O space and DMA bus mastering are never enabled here.
        after = before & ~(PCI_COMMAND_IO | PCI_COMMAND_MASTER)
        if after != before:
            written = os.pwrite(
                descriptor, struct.pack("<H", after), PCI_COMMAND_OFFSET
            )
            if written != 2:
                raise HostError(f"short PCI Command quiesce write for {bdf}")
        observed_payload = os.pread(descriptor, 2, PCI_COMMAND_OFFSET)
        observed = (
            struct.unpack("<H", observed_payload)[0]
            if len(observed_payload) == 2
            else -1
        )
        if observed != after:
            raise HostError(
                f"{bdf} PCI Command quiesce readback differs: "
                f"0x{observed & 0xFFFF:04x}, expected 0x{after:04x}"
            )
        verify_driverless_10gb_device(bdf, sysfs_root)
        return {"before": before, "after": after, "changed": after != before}
    except OSError as error:
        raise HostError(f"cannot quiesce {bdf} PCI Command: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)


@contextmanager
def pci_memory_decode(
    bdf: str,
    sysfs_root: Path = Path("/sys/bus/pci/devices"),
) -> Iterator[dict[str, int]]:
    """Temporarily enable only PCI Memory Space decoding for direct BAR0 access."""
    bdf = normalize_bdf(bdf)
    require_gpu_modules_unloaded()
    resource_path = verify_driverless_10gb_device(bdf, sysfs_root)
    config_path = resource_path.parent / "config"
    descriptor: int | None = None
    original: int | None = None
    changed = False
    primary_error: BaseException | None = None
    restore_error: Exception | None = None
    try:
        flags = os.O_RDWR | os.O_SYNC | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(config_path, flags)
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != 0
            or stat.S_IMODE(info.st_mode) & 0o022
            or info.st_size < PCI_COMMAND_OFFSET + 2
        ):
            raise HostError(f"unsafe PCI configuration resource: {config_path}")
        verify_driverless_10gb_device(bdf, sysfs_root)
        payload = os.pread(descriptor, 2, PCI_COMMAND_OFFSET)
        if len(payload) != 2:
            raise HostError(f"short PCI Command read for {bdf}")
        original = struct.unpack("<H", payload)[0]
        if original == 0xFFFF:
            raise HostError(f"{bdf} PCI configuration is inaccessible")
        if original & (PCI_COMMAND_IO | PCI_COMMAND_MASTER):
            raise HostError(
                f"{bdf} has an unsafe driverless PCI Command value "
                f"0x{original:04x}; I/O or bus mastering is still enabled"
            )
        active = original | PCI_COMMAND_MEMORY
        if active != original:
            written = os.pwrite(
                descriptor, struct.pack("<H", active), PCI_COMMAND_OFFSET
            )
            if written != 2:
                raise HostError(f"short PCI Command write for {bdf}")
            changed = True
        observed_payload = os.pread(descriptor, 2, PCI_COMMAND_OFFSET)
        observed = (
            struct.unpack("<H", observed_payload)[0]
            if len(observed_payload) == 2
            else -1
        )
        if observed != active:
            raise HostError(
                f"{bdf} PCI Memory Space Enable readback differs: "
                f"0x{observed & 0xFFFF:04x}, expected 0x{active:04x}"
            )
        verify_driverless_10gb_device(bdf, sysfs_root)
        yield {"before": original, "active": active}
    except BaseException as error:
        primary_error = error
    finally:
        if descriptor is not None and changed and original is not None:
            try:
                verify_driverless_10gb_device(bdf, sysfs_root)
                written = os.pwrite(
                    descriptor, struct.pack("<H", original), PCI_COMMAND_OFFSET
                )
                if written != 2:
                    raise HostError(f"short PCI Command restoration for {bdf}")
                restored_payload = os.pread(descriptor, 2, PCI_COMMAND_OFFSET)
                restored = (
                    struct.unpack("<H", restored_payload)[0]
                    if len(restored_payload) == 2
                    else -1
                )
                if restored != original:
                    raise HostError(
                        f"{bdf} PCI Command restoration differs: "
                        f"0x{restored & 0xFFFF:04x}, expected 0x{original:04x}"
                    )
            except Exception as error:
                restore_error = error
        if descriptor is not None:
            os.close(descriptor)
    if restore_error is not None:
        if primary_error is not None:
            raise HostError(
                f"BAR0 operation failed ({primary_error}); PCI Command restoration "
                f"also failed: {restore_error}"
            ) from primary_error
        raise HostError(
            f"PCI Command restoration failed: {restore_error}"
        ) from restore_error
    if primary_error is not None:
        raise primary_error


def close_driverless_i1500_gate(
    bdf: str,
    sysfs_root: Path = Path("/sys/bus/pci/devices"),
) -> dict[str, object]:
    """Close the IEEE-1500 gate before reloading a GPU driver.

    The reference unlock package establishes that this PLM can self-open when
    NVIDIA modules unload and that loading a driver over the open gate can hang
    the host.  Only the exact open value is changed; every other accessible
    value is preserved.
    """
    bdf = normalize_bdf(bdf)
    require_gpu_modules_unloaded()
    command = quiesce_driverless_pci_command(bdf, sysfs_root)
    resource_path = verify_driverless_10gb_device(bdf, sysfs_root)
    descriptor: int | None = None
    try:
        with pci_memory_decode(bdf, sysfs_root):
            flags = os.O_RDWR | os.O_SYNC | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
            descriptor = os.open(resource_path, flags)
            info = os.fstat(descriptor)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != 0
                or stat.S_IMODE(info.st_mode) & 0o022
                or info.st_size < BAR0_WINDOW_SIZE
            ):
                raise HostError(f"unsafe BAR0 resource: {resource_path}")
            verify_driverless_10gb_device(bdf, sysfs_root)
            with mmap.mmap(
                descriptor,
                BAR0_WINDOW_SIZE,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            ) as bar:
                boot = struct.unpack_from("<I", bar, 0)[0]
                if boot == 0xFFFFFFFF or boot & 0xFFFF0000 == 0xBADF0000:
                    raise HostError(
                        f"{bdf} BAR0 is inaccessible while securing IEEE-1500 "
                        f"(boot=0x{boot:08x})"
                    )
                before = struct.unpack_from("<I", bar, I1500_GATE_REGISTER)[0]
                if before & 0xFFFF0000 == 0xBADF0000:
                    raise HostError(
                        f"{bdf} IEEE-1500 gate returned a PRI error: 0x{before:08x}"
                    )
                changed = before == I1500_GATE_OPEN
                if changed:
                    struct.pack_into("<I", bar, I1500_GATE_REGISTER, I1500_GATE_CLOSED)
                after = struct.unpack_from("<I", bar, I1500_GATE_REGISTER)[0]
                if changed and after != I1500_GATE_CLOSED:
                    raise HostError(
                        f"{bdf} IEEE-1500 gate close did not read back: "
                        f"0x{after:08x}, expected 0x{I1500_GATE_CLOSED:08x}"
                    )
                verify_driverless_10gb_device(bdf, sysfs_root)
                return {
                    "before": before,
                    "after": after,
                    "changed": changed,
                    "pci_command": command,
                }
    except (OSError, ValueError, struct.error) as error:
        raise HostError(f"cannot secure {bdf} IEEE-1500 gate: {error}") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)


def read_driverless_registers(
    bdf: str,
    sysfs_root: Path = Path("/sys/bus/pci/devices"),
) -> dict[str, int]:
    bdf = normalize_bdf(bdf)
    registers = {
        "boot": 0x00000000,
        "max_gpcs": 0x00022430,
        "max_tpcs": 0x00022434,
        "fusectrl": 0x00820000,
        "dsov": 0x00820084,
        "gpc_disable": 0x00820350,
        "gpc_defective": 0x008205C4,
        "gpc_status": 0x00820C1C,
        "gpc_ctrl": 0x0082081C,
        "packed_pes_disable": 0x00820690,
        "ring_gpcs": 0x00120078,
    }
    for gpc in range(8):
        registers.update(
            {
                f"tpc_opt_{gpc}": 0x00820760 + 4 * gpc,
                f"tpc_ctrl_{gpc}": 0x00820838 + 4 * gpc,
                f"tpc_override_{gpc}": 0x00820A40 + 4 * gpc,
                f"tpc_status_{gpc}": 0x00820C38 + 4 * gpc,
                f"pes_status_{gpc}": 0x00820DBC + 4 * gpc,
            }
        )
    reconfig_addresses = (
        0x00820788,
        0x0082078C,
        0x00820790,
        0x00820794,
        0x00820798,
        0x0082079C,
        0x00820B94,
        0x00820B90,
    )
    for gpc, address in enumerate(reconfig_addresses):
        registers[f"tpc_reconfig_{gpc}"] = address
    path = verify_driverless_10gb_device(bdf, sysfs_root)
    try:
        with pci_memory_decode(bdf, sysfs_root):
            descriptor = os.open(path, os.O_RDONLY | os.O_SYNC)
            try:
                # Recheck after opening BAR0 to narrow the driver-binding race.
                verify_driverless_10gb_device(bdf, sysfs_root)
                with mmap.mmap(
                    descriptor,
                    0x01000000,
                    flags=mmap.MAP_SHARED,
                    prot=mmap.PROT_READ,
                ) as bar:
                    values = {
                        name: struct.unpack_from("<I", bar, address)[0]
                        for name, address in registers.items()
                    }
            finally:
                os.close(descriptor)
    except (OSError, ValueError, struct.error) as error:
        raise HostError(
            f"cannot read {bdf} BAR0 for the safety preflight: {error}"
        ) from error
    bad = {
        name: value
        for name, value in values.items()
        if value & 0xFFFF0000 == 0xBADF0000
    }
    if bad:
        raise HostError(f"BAR0 safety preflight returned PRI errors: {bad}")
    if values["boot"] == 0xFFFFFFFF or values["dsov"] == 0xFFFFFFFF:
        raise HostError(
            f"{bdf} BAR0 remained inaccessible after enabling PCI memory decoding; "
            "use a cold driverless boot before DSOV provisioning"
        )
    return values


def _gpc_fingerprints(
    *,
    gpc_disable: int,
    packed_pes_disable: int,
    tpc_opt: tuple[int, ...],
    tpc_reconfig: tuple[int, ...],
) -> tuple[tuple[int, int, int, int], ...]:
    """Return the stable per-GPC source signature used by the package."""
    return tuple(
        (
            (gpc_disable >> gpc) & 1,
            (packed_pes_disable >> (3 * gpc)) & 0x7,
            tpc_opt[gpc],
            tpc_reconfig[gpc],
        )
        for gpc in range(8)
    )


def _derive_exact_gpc_permutation(
    *,
    gpc_defective: int,
    gpc_disable: int,
    packed_pes_disable: int,
    tpc_opt: tuple[int, ...],
    tpc_reconfig: tuple[int, ...],
) -> tuple[tuple[int, ...], int] | None:
    """Derive a canonical structural isomorphism of the package source.

    The cold GPC-defective register is a pre-driver shadow: eligible cards can
    expose either zero or one physical GPC bit there.  It therefore cannot be
    part of the structural fingerprint.  When the shadow contains one valid
    bit, use it to pin the package's defective GPC inside its otherwise
    identical equivalence class.  A zero shadow leaves that class symmetric,
    so matching is stable and order-preserving.  Multiple or structurally
    incompatible defect bits are rejected.
    """
    if (
        not 0 <= gpc_defective <= 0xFF
        or not 0 <= gpc_disable <= 0xFF
        or not 0 <= packed_pes_disable <= 0xFFFFFF
        or len(tpc_opt) != 8
        or len(tpc_reconfig) != 8
        or any(not 0 <= value <= 0xFF for value in (*tpc_opt, *tpc_reconfig))
    ):
        return None
    reference = _gpc_fingerprints(
        gpc_disable=PACKAGE_REFERENCE_GPC_DISABLE,
        packed_pes_disable=PACKAGE_REFERENCE_PACKED_PES_DISABLE,
        tpc_opt=PACKAGE_REFERENCE_TPC_OPT,
        tpc_reconfig=PACKAGE_REFERENCE_TPC_RECONFIG,
    )
    observed = _gpc_fingerprints(
        gpc_disable=gpc_disable,
        packed_pes_disable=packed_pes_disable,
        tpc_opt=tpc_opt,
        tpc_reconfig=tpc_reconfig,
    )
    if sorted(reference) != sorted(observed):
        return None

    reference_defective = tuple(
        gpc for gpc in range(8) if PACKAGE_REFERENCE_GPC_DEFECTIVE & (1 << gpc)
    )
    observed_defective = tuple(gpc for gpc in range(8) if gpc_defective & (1 << gpc))
    if len(reference_defective) != 1 or len(observed_defective) > 1:
        return None
    fixed: dict[int, int] = {}
    if observed_defective:
        source = reference_defective[0]
        destination = observed_defective[0]
        if reference[source] != observed[destination]:
            return None
        fixed[source] = destination

    unused = set(range(8))
    reserved = set(fixed.values())
    permutation: list[int] = []
    equivalent_permutations = 1
    for source, signature in enumerate(reference):
        if source in fixed:
            destination = fixed[source]
            if destination not in unused:
                return None
            permutation.append(destination)
            unused.remove(destination)
            reserved.remove(destination)
            continue
        candidates = sorted(
            destination
            for destination in unused
            if destination not in reserved
            if observed[destination] == signature
        )
        if not candidates:
            return None
        equivalent_permutations *= len(candidates)
        destination = candidates[0]
        permutation.append(destination)
        unused.remove(destination)
    return tuple(permutation), equivalent_permutations


def validate_reference_die(registers: dict[str, int]) -> dict:
    """Derive a complete, exact isomorphism of the audited package profile."""
    expected = {
        "boot": 0x170000A1,
        "max_gpcs": 8,
        "max_tpcs": 8,
        "fusectrl": 0xE0040000,
        "dsov": 0,
    }
    errors = [
        f"{name}=0x{registers.get(name, -1):x}, expected 0x{value:x}"
        for name, value in expected.items()
        if registers.get(name) != value
    ]
    tpc_opt = tuple(registers.get(f"tpc_opt_{gpc}", -1) for gpc in range(8))
    tpc_reconfig = tuple(registers.get(f"tpc_reconfig_{gpc}", -1) for gpc in range(8))
    profile = None
    if not errors:
        derived = _derive_exact_gpc_permutation(
            gpc_defective=registers.get("gpc_defective", -1),
            gpc_disable=registers.get("gpc_disable", -1),
            packed_pes_disable=registers.get("packed_pes_disable", -1),
            tpc_opt=tpc_opt,
            tpc_reconfig=tpc_reconfig,
        )
        if derived is not None:
            permutation, equivalent_permutations = derived
            identity = permutation == tuple(range(8))
            profile = {
                "name": (
                    "package-reference"
                    if identity
                    else "package-isomorphic-" + "".join(map(str, permutation))
                ),
                "gpc_permutation": list(permutation),
                "qualification": (
                    "package-reference"
                    if identity and registers.get("gpc_defective")
                    else (
                        "exact-isomorphic-candidate"
                        if registers.get("gpc_defective")
                        else "structural-isomorphic-candidate"
                    )
                ),
                "mapping_policy": (
                    "defect-shadow-then-stable-order"
                    if registers.get("gpc_defective")
                    else "stable-order-within-identical-signatures"
                ),
                "equivalent_permutations": equivalent_permutations,
                "gpc_defective_shadow": registers.get("gpc_defective"),
                "defective_mapping": (
                    "single-bit-shadow-tie-break"
                    if registers.get("gpc_defective")
                    else "zero-shadow-structural-equivalence"
                ),
            }
    if profile is None and not errors:
        errors.extend(
            (
                f"gpc_defective=0x{registers.get('gpc_defective', -1):x}",
                f"gpc_disable=0x{registers.get('gpc_disable', -1):x}",
                f"packed_pes_disable=0x{registers.get('packed_pes_disable', -1):x}",
                f"TPC source={tpc_opt!r}",
                f"TPC RECONFIG={tpc_reconfig!r}",
            )
        )
    if errors:
        detail = "; ".join(errors)
        if registers.get("dsov") != 0:
            detail += "; run the NVParadise DSOV provisioning phase first"
        raise HostError(
            "GPU does not match the audited NVParadise package source profile: "
            f"{detail}; no topology recipe was armed"
        )
    return profile


def kernel_release() -> str:
    return os.uname().release


def cmp_install_dir(release: str | None = None) -> Path:
    return Path("/lib/modules") / (release or kernel_release()) / "updates/cmpunlocker"


def _file_contains_all(path: Path, needles: Iterable[bytes]) -> bool:
    remaining = set(needles)
    overlap = max((len(needle) for needle in remaining), default=1) - 1
    tail = b""
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                block = tail + chunk
                remaining = {needle for needle in remaining if needle not in block}
                if not remaining:
                    return True
                tail = block[-overlap:] if overlap else b""
    except OSError:
        return False
    return not remaining


def validate_cmp_install(path: Path | None = None) -> dict:
    path = path or cmp_install_dir()
    if path.is_symlink() or not path.is_dir():
        raise HostError(f"cmpunlocker install directory is missing or unsafe: {path}")
    try:
        directory_info = path.stat()
    except OSError as error:
        raise HostError(
            f"cannot inspect cmpunlocker install directory {path}: {error}"
        ) from error
    if directory_info.st_uid != 0 or stat.S_IMODE(directory_info.st_mode) & 0o022:
        raise HostError(f"cmpunlocker install directory has unsafe metadata: {path}")
    modules = [path / name for name in CMP_MODULE_NAMES]
    missing = [
        str(module) for module in modules if module.is_symlink() or not module.is_file()
    ]
    if missing:
        raise HostError(
            f"cmpunlocker is incomplete for {kernel_release()}: {', '.join(missing)}"
        )
    if not (path / "driver_version").is_file():
        raise HostError(f"cmpunlocker metadata is missing: {path / 'driver_version'}")
    for managed in (
        *modules,
        path / "driver_version",
        path / "card_profile",
        path / CMP_SOURCE_ID_NAME,
        path / CMP_UPSTREAM_METADATA_NAME,
    ):
        if not managed.exists():
            continue
        try:
            info = managed.lstat()
        except OSError as error:
            raise HostError(
                f"cannot inspect installed cmpunlocker file {managed}: {error}"
            ) from error
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != 0
            or stat.S_IMODE(info.st_mode) & 0o022
        ):
            raise HostError(
                f"installed cmpunlocker file has unsafe metadata: {managed}"
            )
    if not _file_contains_all(path / "nvidia.ko", (b"SM-RECONFIG", b"recoveredTPC")):
        raise HostError(
            "installed cmpunlocker nvidia.ko lacks the mode-1 SM recovery markers; "
            "rebuild it from the supplied cmpunlocker checkout"
        )
    try:
        driver_version = (path / "driver_version").read_text().strip()
        profile_label = (
            (path / "card_profile").read_text().strip()
            if (path / "card_profile").is_file()
            else None
        )
    except OSError as error:
        raise HostError(
            f"cannot read cmpunlocker metadata from {path}: {error}"
        ) from error
    source_id = None
    source_id_path = path / CMP_SOURCE_ID_NAME
    if source_id_path.is_file():
        try:
            source_id = source_id_path.read_text(encoding="ascii").strip()
        except OSError as error:
            raise HostError(
                f"cannot read cmpunlocker source identity: {error}"
            ) from error
        if not re.fullmatch(r"[0-9a-f]{64}", source_id):
            raise HostError(f"invalid cmpunlocker source identity: {source_id!r}")
    upstream = None
    upstream_path = path / CMP_UPSTREAM_METADATA_NAME
    if upstream_path.is_file():
        try:
            upstream = json.loads(upstream_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise HostError(
                f"cannot read cmpunlocker upstream metadata: {error}"
            ) from error
        if (
            not isinstance(upstream, dict)
            or upstream.get("schema") != "nvparadise.cmpunlocker-upstream.v1"
            or not re.fullmatch(r"[0-9a-f]{40}", str(upstream.get("revision", "")))
        ):
            raise HostError("installed cmpunlocker upstream metadata is invalid")
    return {
        "path": str(path),
        "driver_version": driver_version,
        "profile_metadata_label": profile_label,
        "geometry_selection": "pci-device-id",
        "nvparadise_source_id": source_id,
        "upstream": upstream,
        "modules": [str(module) for module in modules],
    }


def embedded_cmpunlocker_info() -> dict | None:
    """Return the signed-release source identity without materializing the cache."""
    try:
        embedded = resources.files("nvparadise").joinpath("_cmpunlocker")
        if not embedded.is_dir():
            return None
        manifest = json.loads(embedded.joinpath("manifest.json").read_text("utf-8"))
    except (FileNotFoundError, ModuleNotFoundError):
        return None
    except (OSError, json.JSONDecodeError) as error:
        raise HostError(
            f"cannot read embedded cmpunlocker manifest: {error}"
        ) from error
    bundle_id = manifest.get("bundle_id") if isinstance(manifest, dict) else None
    upstream = manifest.get("upstream") if isinstance(manifest, dict) else None
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema") != "nvparadise.embedded-cmpunlocker.v1"
        or not isinstance(bundle_id, str)
        or not re.fullmatch(r"[0-9a-f]{64}", bundle_id)
        or not isinstance(upstream, dict)
        or upstream.get("schema") != "nvparadise.cmpunlocker-upstream.v1"
        or not re.fullmatch(r"[0-9a-f]{40}", str(upstream.get("revision", "")))
    ):
        raise HostError("embedded cmpunlocker manifest identity is invalid")
    return {"bundle_id": bundle_id, "upstream": upstream}


def _secure_cmp_build_root(path: Path) -> Path:
    """Create a root-controlled build cache without following directory links."""
    if not path.is_absolute():
        raise HostError(f"cmpunlocker build root must be absolute: {path}")
    missing = {parent for parent in path.parents if not parent.exists()}
    components = sorted(
        {*missing, path.parent.parent, path.parent, path}, key=lambda p: len(p.parts)
    )
    for component in components:
        try:
            component.mkdir(mode=0o755, exist_ok=True)
            info = component.lstat()
        except OSError as error:
            raise HostError(
                f"cannot prepare cmpunlocker build directory {component}: {error}"
            ) from error
        if (
            not stat.S_ISDIR(info.st_mode)
            or info.st_uid != 0
            or stat.S_IMODE(info.st_mode) & 0o022
        ):
            raise HostError(f"unsafe cmpunlocker build directory: {component}")
    return path


def embedded_cmpunlocker_checkout(
    cache_root: Path = Path("/var/cache/nvparadise/cmpunlocker-source"),
) -> Path | None:
    """Materialize the release-embedded source into a verified root-owned cache."""
    try:
        embedded = resources.files("nvparadise").joinpath("_cmpunlocker")
        if not embedded.is_dir():
            return None
        manifest = json.loads(embedded.joinpath("manifest.json").read_text("utf-8"))
    except (FileNotFoundError, ModuleNotFoundError):
        return None
    except (OSError, json.JSONDecodeError) as error:
        raise HostError(
            f"cannot read embedded cmpunlocker manifest: {error}"
        ) from error
    if not isinstance(manifest, dict) or manifest.get("schema") != (
        "nvparadise.embedded-cmpunlocker.v1"
    ):
        raise HostError("embedded cmpunlocker manifest has an unsupported schema")
    raw_files = manifest.get("files")
    bundle_id = manifest.get("bundle_id")
    if (
        not isinstance(raw_files, list)
        or not isinstance(bundle_id, str)
        or not re.fullmatch(r"[0-9a-f]{64}", bundle_id)
    ):
        raise HostError("embedded cmpunlocker manifest is incomplete")

    entries: list[tuple[PurePosixPath, str, int, bytes]] = []
    seen: set[str] = set()
    identity_lines: list[str] = []
    for entry in raw_files:
        if not isinstance(entry, dict):
            raise HostError("embedded cmpunlocker manifest contains a non-object entry")
        path_value = entry.get("path")
        digest = entry.get("sha256")
        mode = entry.get("mode")
        if (
            not isinstance(path_value, str)
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or mode not in {0o644, 0o755}
        ):
            raise HostError("embedded cmpunlocker manifest contains an invalid entry")
        relative = PurePosixPath(path_value)
        if relative.is_absolute() or ".." in relative.parts or path_value in seen:
            raise HostError(f"unsafe embedded cmpunlocker path: {path_value!r}")
        seen.add(path_value)
        resource = embedded
        for part in relative.parts:
            resource = resource.joinpath(part)
        try:
            payload = resource.read_bytes()
        except OSError as error:
            raise HostError(
                f"cannot read embedded cmpunlocker file {path_value}: {error}"
            ) from error
        if sha256_bytes(payload) != digest:
            raise HostError(f"embedded cmpunlocker hash mismatch: {path_value}")
        identity_lines.append(f"{path_value}\0{digest}\0{mode:o}\n")
        entries.append((relative, digest, mode, payload))
    if sha256_bytes("".join(identity_lines).encode()) != bundle_id:
        raise HostError("embedded cmpunlocker bundle identity mismatch")

    destination = cache_root / bundle_id
    existed = destination.exists()
    _secure_cmp_build_root(destination)
    expected = {relative.as_posix() for relative, _digest, _mode, _payload in entries}
    if existed:
        actual = {
            path.relative_to(destination).as_posix()
            for path in destination.rglob("*")
            if path.is_file() or path.is_symlink()
        }
        cache_matches = actual == expected
        if cache_matches:
            for relative, digest, mode, _payload in entries:
                target = destination.joinpath(*relative.parts)
                try:
                    info = target.lstat()
                    cache_matches = (
                        stat.S_ISREG(info.st_mode)
                        and info.st_uid == 0
                        and stat.S_IMODE(info.st_mode) == mode
                        and sha256_bytes(target.read_bytes()) == digest
                    )
                except OSError:
                    cache_matches = False
                if not cache_matches:
                    break
        if not cache_matches:
            # Preserve the unexpected tree for diagnosis, but never execute or
            # repair it in place. An atomic rename makes a clean, verified
            # materialization possible without deleting user-visible evidence.
            suffix = time.time_ns()
            quarantine = cache_root / f".stale-{bundle_id}-{suffix}"
            while quarantine.exists():
                suffix += 1
                quarantine = cache_root / f".stale-{bundle_id}-{suffix}"
            try:
                destination.replace(quarantine)
            except OSError as error:
                raise HostError(
                    f"cannot quarantine differing cmpunlocker cache {destination}: {error}"
                ) from error
            existed = False
            _secure_cmp_build_root(destination)
    for relative, digest, mode, payload in entries:
        target = destination.joinpath(*relative.parts)
        if not existed:
            target.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
            atomic_write(target, payload, mode)
        try:
            info = target.lstat()
        except OSError as error:
            raise HostError(
                f"cannot inspect embedded source {target}: {error}"
            ) from error
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != 0
            or stat.S_IMODE(info.st_mode) != mode
            or sha256_bytes(target.read_bytes()) != digest
        ):
            raise HostError(f"embedded cmpunlocker cache validation failed: {target}")
    return destination


def _refresh_initramfs(release: str) -> None:
    commands = (
        (Path("/usr/sbin/update-initramfs"), ["-u", "-k", release]),
        (Path("/usr/bin/dracut"), ["--force", "--kver", release]),
        (Path("/usr/bin/mkinitcpio"), ["-P"]),
    )
    for executable, arguments in commands:
        if executable.exists():
            run([str(executable), *arguments], timeout=900)
            return


def _repair_cmp_module_selection(build_root: Path, release: str) -> None:
    """Install one coherent marker-bearing module set from the protected build."""
    candidates: list[tuple[Path, dict[str, bytes], tuple[str, ...]]] = []
    try:
        nvidia_candidates = list(build_root.rglob("nvidia.ko"))
    except OSError as error:
        raise HostError(f"cannot inspect cmpunlocker build output: {error}") from error
    for nvidia in nvidia_candidates:
        module_paths = {name: nvidia.parent / name for name in CMP_MODULE_NAMES}
        if not all(
            path.is_file() and not path.is_symlink() for path in module_paths.values()
        ):
            continue
        if not _file_contains_all(nvidia, (b"SM-RECONFIG", b"recoveredTPC")):
            continue
        payloads: dict[str, bytes] = {}
        safe = True
        try:
            for name, path in module_paths.items():
                info = path.lstat()
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_uid != 0
                    or stat.S_IMODE(info.st_mode) & 0o022
                ):
                    safe = False
                    break
                payloads[name] = path.read_bytes()
        except OSError:
            safe = False
        if not safe:
            continue
        fingerprint = tuple(sha256_bytes(payloads[name]) for name in CMP_MODULE_NAMES)
        candidates.append((nvidia.parent, payloads, fingerprint))

    if not candidates:
        raise HostError(
            "the protected cmpunlocker build produced no complete module set with "
            "the required SM recovery markers"
        )
    fingerprints = {candidate[2] for candidate in candidates}
    if len(fingerprints) != 1:
        detail = ", ".join(str(candidate[0]) for candidate in candidates)
        raise HostError(
            "the protected cmpunlocker build produced conflicting recovery-capable "
            f"module sets: {detail}"
        )
    source, payloads, _fingerprint = sorted(candidates, key=lambda item: str(item[0]))[
        0
    ]
    destination = cmp_install_dir(release)
    try:
        destination_info = destination.lstat()
    except OSError as error:
        raise HostError(
            f"cannot inspect cmpunlocker install directory: {error}"
        ) from error
    if (
        not stat.S_ISDIR(destination_info.st_mode)
        or destination_info.st_uid != 0
        or stat.S_IMODE(destination_info.st_mode) & 0o022
    ):
        raise HostError(f"unsafe cmpunlocker install directory: {destination}")
    for name in CMP_MODULE_NAMES:
        atomic_write(destination / name, payloads[name], 0o644)
    run(["depmod", "-a", release], timeout=300)
    _refresh_initramfs(release)
    if not _file_contains_all(
        destination / "nvidia.ko", (b"SM-RECONFIG", b"recoveredTPC")
    ):
        raise HostError(
            f"marker-bearing module copy from {source} failed final verification"
        )


def _record_cmpunlocker_source(checkout: Path, release: str) -> None:
    """Record which validated NVParadise source bundle produced the modules."""
    source_id = checkout.name
    if not re.fullmatch(r"[0-9a-f]{64}", source_id):
        return
    upstream_path = checkout / CMP_EMBEDDED_UPSTREAM_NAME
    if not upstream_path.is_file():
        return
    try:
        upstream = json.loads(upstream_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise HostError(
            f"cannot read embedded cmpunlocker source metadata: {error}"
        ) from error
    if (
        not isinstance(upstream, dict)
        or upstream.get("schema") != "nvparadise.cmpunlocker-upstream.v1"
        or upstream.get("repository") != "https://github.com/amoghmunikote/cmpunlocker"
        or not re.fullmatch(r"v[0-9]+(?:\.[0-9]+)+", str(upstream.get("tag", "")))
        or not re.fullmatch(r"[0-9a-f]{40}", str(upstream.get("revision", "")))
    ):
        raise HostError("embedded cmpunlocker source metadata is invalid")
    destination = cmp_install_dir(release)
    atomic_write_text(destination / CMP_SOURCE_ID_NAME, source_id + "\n", 0o644)
    atomic_write_text(
        destination / CMP_UPSTREAM_METADATA_NAME,
        json.dumps(upstream, indent=2, sort_keys=True) + "\n",
        0o644,
    )


def install_cmpunlocker(
    checkout: Path,
    profile: str = "10gb",
    build_root: Path | None = None,
) -> None:
    try:
        checkout = checkout.resolve(strict=True)
    except OSError as error:
        raise HostError(
            f"cmpunlocker checkout is unavailable: {checkout}: {error}"
        ) from error
    if (checkout / "driver/manifest.json").is_file():
        from .cmp_driver import install

        install(checkout)
        return
    generated_root = checkout / "driver/.build"
    for path in (checkout, *checkout.rglob("*")):
        # This is disposable compiler/download output and is never used by
        # NVParadise. The installer receives a separate root-controlled cache.
        if path == generated_root or generated_root in path.parents:
            continue
        try:
            info = path.lstat()
        except OSError as error:
            raise HostError(
                f"cannot inspect cmpunlocker source {path}: {error}"
            ) from error
        if stat.S_ISLNK(info.st_mode):
            raise HostError(f"cmpunlocker source contains a symlink: {path}")
        if info.st_uid != 0 or stat.S_IMODE(info.st_mode) & 0o022:
            raise HostError(
                f"cmpunlocker source must be root-owned and not group/other writable: {path}"
            )
    installer = checkout / "install.sh"
    if installer.is_symlink() or not installer.is_file():
        raise HostError(f"cmpunlocker installer not found: {installer}")
    environment = os.environ.copy()
    environment["PATH"] = "/usr/sbin:/usr/bin:/sbin:/bin"
    release = kernel_release()
    if not re.fullmatch(r"[A-Za-z0-9._+\-]+", release):
        raise HostError(f"unsafe running kernel release string: {release!r}")
    source_cache_key = (
        checkout.name if re.fullmatch(r"[0-9a-f]{64}", checkout.name) else "external"
    )
    private_build_root = build_root or (
        Path("/var/cache/nvparadise/cmpunlocker-build") / release / source_cache_key
    )
    environment["CMPUNLOCKER_BUILD_DIR"] = str(
        _secure_cmp_build_root(private_build_root)
    )
    for name in ("BASH_ENV", "ENV", "CDPATH", "PYTHONPATH", "PYTHONHOME"):
        environment.pop(name, None)
    try:
        validate_cmp_install()
    except HostError as installed_error:
        if "lacks the mode-1 SM recovery markers" in str(installed_error):
            try:
                _repair_cmp_module_selection(private_build_root, release)
                validate_cmp_install()
                _record_cmpunlocker_source(checkout, release)
                return
            except HostError:
                # The cache is absent or unsuitable; rebuild it below.
                pass
    ensure_cmp_build_tools()
    run(
        ["/bin/bash", str(installer), f"--profile={profile}"],
        timeout=3600,
        env=environment,
    )
    try:
        validate_cmp_install()
    except HostError as error:
        if "lacks the mode-1 SM recovery markers" not in str(error):
            raise
        _repair_cmp_module_selection(private_build_root, release)
        validate_cmp_install()
    _record_cmpunlocker_source(checkout, release)


def _bdf_list(bdf: str | Iterable[str]) -> list[str]:
    values = [bdf] if isinstance(bdf, str) else list(bdf)
    normalized = [normalize_bdf(value) for value in values]
    if not normalized:
        raise HostError("at least one GPU must be selected")
    if len(normalized) != len(set(normalized)):
        raise HostError("the same GPU was selected more than once")
    return normalized


def _targets_by_pci(
    target: int | Mapping[str, int], bdf: str | Iterable[str]
) -> tuple[list[str], dict[str, int]]:
    bdfs = _bdf_list(bdf)
    if isinstance(target, bool):
        raise HostError(f"unsupported SM target: {target}")
    if isinstance(target, int):
        targets = {pci: target for pci in bdfs}
    elif isinstance(target, Mapping):
        normalized: dict[str, int] = {}
        for raw_pci, value in target.items():
            if not isinstance(raw_pci, str):
                raise HostError("per-GPU target map contains a non-string PCI address")
            pci = normalize_bdf(raw_pci)
            if pci in normalized:
                raise HostError(f"duplicate PCI address in per-GPU target map: {pci}")
            normalized[pci] = value
        if set(normalized) != set(bdfs):
            missing = sorted(set(bdfs) - set(normalized))
            unexpected = sorted(set(normalized) - set(bdfs))
            detail = []
            if missing:
                detail.append(f"missing {', '.join(missing)}")
            if unexpected:
                detail.append(f"unexpected {', '.join(unexpected)}")
            raise HostError(
                "per-GPU target map does not match selected GPUs: " + "; ".join(detail)
            )
        targets = {pci: normalized[pci] for pci in bdfs}
    else:
        raise HostError("SM target must be an integer or a per-GPU target map")
    for pci, value in targets.items():
        if isinstance(value, bool) or value not in TARGETS:
            raise HostError(f"unsupported SM target for {pci}: {value}")
    return bdfs, targets


def _mapping_variants_by_pci(
    mapping_variants: Mapping[str, int] | None,
    bdfs: list[str],
) -> dict[str, int]:
    if mapping_variants is None:
        return {pci: 0 for pci in bdfs}
    normalized: dict[str, int] = {}
    for raw_pci, value in mapping_variants.items():
        if not isinstance(raw_pci, str):
            raise HostError("mapping-variant map contains a non-string PCI address")
        pci = normalize_bdf(raw_pci)
        if pci in normalized:
            raise HostError(f"duplicate PCI address in mapping-variant map: {pci}")
        if type(value) is not int or not 0 <= value <= 40319:
            raise HostError(f"invalid mapping variant for {pci}: {value}")
        normalized[pci] = value
    if set(normalized) != set(bdfs):
        missing = sorted(set(bdfs) - set(normalized))
        unexpected = sorted(set(normalized) - set(bdfs))
        detail = []
        if missing:
            detail.append(f"missing {', '.join(missing)}")
        if unexpected:
            detail.append(f"unexpected {', '.join(unexpected)}")
        raise HostError(
            "mapping-variant map does not match selected GPUs: " + "; ".join(detail)
        )
    return {pci: normalized[pci] for pci in bdfs}


def render_modprobe_config(
    install_root: Path,
    target: int | Mapping[str, int],
    bdf: str | Iterable[str],
    mapping_variants: Mapping[str, int] | None = None,
) -> str:
    bdfs, targets = _targets_by_pci(target, bdf)
    variants = _mapping_variants_by_pci(mapping_variants, bdfs)
    apply_commands = []
    for pci in bdfs:
        applier = install_root / TARGETS[targets[pci]].applier
        variant_option = f" --mapping-variant {variants[pci]}" if variants[pci] else ""
        apply_commands.append(
            f"/usr/bin/python3 {shlex.quote(str(applier))} --pci {pci}{variant_option}"
        )
    payload = " && ".join(
        [*apply_commands, "/usr/sbin/modprobe --ignore-install nvidia"]
    )
    # Removing/rescanning a PCI device emits a modalias event.  On multi-GPU
    # hosts udev can consequently start a second `modprobe nvidia` while the
    # original install hook is still applying later cards.  Hold one lock for
    # the complete batch so that the nested request exits instead of loading
    # the module in the middle of the sequence.
    command = (
        "/usr/bin/flock --exclusive --nonblock "
        f"{shlex.quote(str(TOPOLOGY_MODPROBE_LOCK))} "
        f"/bin/sh -c {shlex.quote(payload)}"
    )
    return (
        "# Managed by NVParadise. Local edits will be replaced.\n"
        f'options nvidia NVreg_RegistryDwords="{REGISTRY_DWORDS}"\n'
        f"install nvidia {command}\n"
    )


def render_service(install_root: Path, target: int | Mapping[str, int]) -> str:
    values = [target] if isinstance(target, int) else list(target.values())
    if not values or any(
        isinstance(value, bool) or value not in TARGETS for value in values
    ):
        raise HostError("service contains an unsupported SM target")
    appliers = list(
        dict.fromkeys(install_root / TARGETS[value].applier for value in values)
    )
    conditions = "\n".join(f"ConditionPathExists={applier}" for applier in appliers)
    return f"""[Unit]
Description=NVParadise pre-driver CMP 170HX SM topology
After=local-fs.target systemd-sysctl.service
Before=nvidia-persistenced.service nvidia-fabricmanager.service display-manager.service
{conditions}

[Service]
Type=oneshot
ExecStart=/usr/sbin/modprobe nvidia
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
"""


def current_hugepages() -> int:
    current_path = Path("/proc/sys/vm/nr_hugepages")
    try:
        return int(current_path.read_text().strip())
    except (OSError, ValueError) as error:
        raise HostError(
            f"cannot read HugeTLB reservation at {current_path}: {error}"
        ) from error


def iommu_translated(pci: str, *, root: Path = Path("/sys/bus/pci/devices")) -> bool:
    """True when the kernel IOMMU translates this device's DMA.

    The signed topology transport DMAs host-physical addresses; a translated
    domain (``DMA``/``DMA-FQ``) breaks it. Pass-through (``iommu=pt``), a
    disabled IOMMU, or no group leaves DMA untranslated.
    """
    try:
        domain = (root / normalize_bdf(pci) / "iommu_group" / "type").read_text()
    except OSError:
        return False
    return domain.strip().startswith("DMA")


def configure_hugepages(path: Path, count: int = 16) -> int:
    if count < 4:
        raise HostError(
            "at least four HugeTLB pages are required by the signed-Booter transport"
        )
    atomic_write_text(
        path,
        "# Managed by NVParadise. Signed-Booter DMA scratch pages.\n"
        f"vm.nr_hugepages = {count}\n",
        0o644,
    )
    run(["sysctl", "-w", f"vm.nr_hugepages={count}"], timeout=60)
    current = current_hugepages()
    if current < count:
        raise HostError(
            f"kernel reserved only {current} HugeTLB pages; {count} are required. "
            "Free/defragment memory and retry before rebooting."
        )
    return current


def boot_id() -> str | None:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return None


def arm_target(
    *,
    install_root: Path,
    config_path: Path,
    service_path: Path,
    state_path: Path,
    target: int | Mapping[str, int],
    bdf: str | Iterable[str],
    mapping_variants: Mapping[str, int] | None = None,
    enable_service: bool = True,
) -> dict:
    require_root()
    bdfs, targets = _targets_by_pci(target, bdf)
    variants = _mapping_variants_by_pci(mapping_variants, bdfs)
    for value in dict.fromkeys(targets.values()):
        applier = install_root / TARGETS[value].applier
        if not applier.is_file():
            raise HostError(f"runtime is not installed: {applier}")
    state = read_json(state_path, {}) or {}
    if not isinstance(state, dict):
        raise HostError(f"NVParadise state is not a JSON object: {state_path}")
    atomic_write_text(
        config_path,
        render_modprobe_config(install_root, target, bdfs, variants),
        0o644,
    )
    atomic_write_text(service_path, render_service(install_root, target), 0o644)
    if enable_service:
        run(["systemctl", "daemon-reload"], timeout=60)
        run(["systemctl", "enable", service_path.name], timeout=60)
    raw_devices = state.get("devices")
    existing_devices = {
        entry.get("pci"): entry
        for entry in (raw_devices if isinstance(raw_devices, list) else [])
        if isinstance(entry, dict) and isinstance(entry.get("pci"), str)
    }
    device_states = []
    for pci in bdfs:
        entry = dict(existing_devices.get(pci, {}))
        entry.update(
            {
                "pci": pci,
                "target_sm": targets[pci],
                "mapping_variant": variants[pci],
                "cold_boot_required": True,
            }
        )
        device_states.append(entry)
    common_target = (
        next(iter(targets.values())) if len(set(targets.values())) == 1 else None
    )
    state.update(
        {
            "schema": "nvparadise.state.v2",
            "target_sm": common_target,
            "targets_by_pci": targets,
            "mapping_variants_by_pci": variants,
            "pci": bdfs[0],
            "pcis": bdfs,
            "devices": device_states,
            "armed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "armed_boot_id": boot_id(),
            "cold_boot_required": True,
            "install_root": str(install_root),
            "config_path": str(config_path),
            "service_path": str(service_path),
        }
    )
    write_json(state_path, state)
    return state


def effective_install_hook() -> str | None:
    completed = run(["modprobe", "--showconfig"], timeout=60, check=False)
    for line in completed.stdout.splitlines():
        if line.startswith("install nvidia "):
            return line
    return None


def verify_effective_hook(
    install_root: Path,
    target: int | Mapping[str, int],
    bdf: str | Iterable[str],
    mapping_variants: Mapping[str, int] | None = None,
) -> None:
    hook = effective_install_hook()
    expected = next(
        line
        for line in render_modprobe_config(
            install_root, target, bdf, mapping_variants
        ).splitlines()
        if line.startswith("install nvidia ")
    )
    if hook != expected:
        raise HostError(
            "NVParadise is not the exact effective 'install nvidia' rule; "
            "inspect modprobe --showconfig"
        )


def topology_boot_receipt(install_root: Path, bdf: str, target: int) -> dict | None:
    """Return the latest valid success receipt for this GPU and current boot."""
    if target not in TARGETS:
        return None
    current_boot = boot_id()
    if not current_boot:
        return None
    directory = install_root / f"logs/nvparadise/sm{target}"
    if directory.is_symlink() or not directory.is_dir():
        return None
    try:
        candidates = list(directory.glob("boot-*.json"))
    except OSError:
        return None
    matches: list[tuple[float, dict]] = []
    for candidate in candidates:
        try:
            info = candidate.stat()
            if (
                candidate.is_symlink()
                or not stat.S_ISREG(info.st_mode)
                or info.st_size > 128 * 1024
                or (os.geteuid() == 0 and info.st_uid != 0)
            ):
                continue
            document = read_json(candidate)
        except (OSError, FileError):
            continue
        if not isinstance(document, dict):
            continue
        classification = document.get("classification")
        try:
            receipt_pci = normalize_bdf(str(document.get("pci")))
        except HostError:
            continue
        if (
            document.get("schema") == f"nvparadise.sm{target}-boot.v1"
            and document.get("boot_id") == current_boot
            and receipt_pci == normalize_bdf(bdf)
            and document.get("passed") is True
            and isinstance(classification, dict)
            and classification.get("runtime_permitted") is True
        ):
            matches.append((info.st_mtime, document))
    return max(matches, key=lambda item: item[0])[1] if matches else None


def topology_boot_succeeded(install_root: Path, bdf: str, target: int) -> bool:
    """Prove that this boot's audited helper permitted the requested topology."""
    return topology_boot_receipt(install_root, bdf, target) is not None


def topology_boot_failure(install_root: Path, bdf: str, target: int) -> dict | None:
    """Return the latest audited helper failure for this target and boot."""
    if target not in TARGETS:
        return None
    # modprobe may retry after the first NVIDIA initialization fails.  The
    # install hook then invokes the helper again while the module is already
    # present and can write a later failure receipt.  A valid success receipt
    # from this same boot proves that the requested topology had already
    # landed; any subsequent CUDA/GSP failure belongs to candidate
    # qualification and must not be reclassified as a helper/transport error.
    if topology_boot_succeeded(install_root, bdf, target):
        return None
    current_boot = boot_id()
    if not current_boot:
        return None
    directory = install_root / f"logs/nvparadise/sm{target}"
    if directory.is_symlink() or not directory.is_dir():
        return None
    matches: list[tuple[float, dict]] = []
    try:
        candidates = list(directory.glob("failure-*.json"))
    except OSError:
        return None
    for candidate in candidates:
        try:
            info = candidate.stat()
            if (
                candidate.is_symlink()
                or not stat.S_ISREG(info.st_mode)
                or info.st_size > 128 * 1024
                or (os.geteuid() == 0 and info.st_uid != 0)
            ):
                continue
            document = read_json(candidate)
        except (OSError, FileError):
            continue
        if not isinstance(document, dict):
            continue
        try:
            receipt_pci = normalize_bdf(str(document.get("pci")))
        except HostError:
            continue
        if (
            document.get("schema") == f"nvparadise.sm{target}-boot-failure.v1"
            and document.get("boot_id") == current_boot
            and receipt_pci == normalize_bdf(bdf)
            and document.get("target_sm") == target
            and document.get("passed") is False
            and isinstance(document.get("error"), str)
        ):
            matches.append((info.st_mtime, document))
    return max(matches, key=lambda item: item[0])[1] if matches else None


def _topology_boot_diagnostic(install_root: Path, bdf: str) -> str:
    """Summarize the current boot outcome without trusting console/journal history."""
    current_boot = boot_id()
    log_root = install_root / "logs/nvparadise"
    failures: list[tuple[float, dict]] = []
    successes: list[tuple[float, dict]] = []
    try:
        target_directories = list(log_root.glob("sm*")) if log_root.is_dir() else []
    except OSError:
        target_directories = []
    for directory in target_directories:
        if directory.is_symlink() or not directory.is_dir():
            continue
        for pattern, destination in (
            ("failure-*.json", failures),
            ("boot-*.json", successes),
        ):
            try:
                candidates = list(directory.glob(pattern))
            except OSError:
                continue
            for candidate in candidates:
                try:
                    info = candidate.stat()
                    if (
                        candidate.is_symlink()
                        or not stat.S_ISREG(info.st_mode)
                        or info.st_size > 128 * 1024
                    ):
                        continue
                    document = read_json(candidate)
                except (OSError, FileError):
                    continue
                if not isinstance(document, dict):
                    continue
                if document.get("boot_id") != current_boot:
                    continue
                try:
                    receipt_pci = normalize_bdf(str(document.get("pci")))
                except HostError:
                    continue
                if receipt_pci != normalize_bdf(bdf):
                    continue
                destination.append((info.st_mtime, document))

    modules = loaded_gpu_modules()
    driver_path = Path(f"/sys/bus/pci/devices/{normalize_bdf(bdf)}/driver")
    try:
        bound_driver = driver_path.resolve(strict=True).name
    except (OSError, RuntimeError):
        bound_driver = None

    if successes:
        if "nvidia" not in modules or bound_driver != "nvidia":
            module_text = ", ".join(modules) or "none"
            return (
                "the topology helper completed in this boot, but the NVIDIA driver "
                f"did not attach (bound driver: {bound_driver or 'none'}; loaded GPU "
                f"modules: {module_text})"
            )
        return (
            "the topology helper completed and NVIDIA is attached, but CUDA did not "
            "enumerate the GPU; inspect the current-boot NVRM/Xid messages"
        )

    if failures:
        failure = max(failures, key=lambda item: item[0])[1]
        detail = failure.get("error")
        if isinstance(detail, str) and detail.strip():
            return (
                "the NVParadise boot helper failed before the NVIDIA driver loaded: "
                + detail.strip()
            )

    module_text = ", ".join(modules) or "none"
    return (
        "the NVParadise topology helper recorded no success for this boot, so the "
        "NVIDIA install hook did not complete "
        f"(bound driver: {bound_driver or 'none'}; loaded GPU modules: {module_text})"
    )


_CUDA_SM_COUNT_PROBE = r"""
import ctypes
import json
import sys

try:
    cuda = ctypes.CDLL("libcuda.so.1")
except OSError as error:
    print(json.dumps({"error": f"cannot load libcuda.so.1: {error}"}))
    raise SystemExit(1)

cuda.cuInit.argtypes = [ctypes.c_uint]
cuda.cuInit.restype = ctypes.c_int
cuda.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
cuda.cuDeviceGetCount.restype = ctypes.c_int
cuda.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
cuda.cuDeviceGet.restype = ctypes.c_int
cuda.cuDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
cuda.cuDeviceGetPCIBusId.restype = ctypes.c_int
cuda.cuDeviceGetAttribute.argtypes = [
    ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int
]
cuda.cuDeviceGetAttribute.restype = ctypes.c_int

def checked(status, operation):
    if status:
        print(json.dumps({"error": f"{operation} returned CUDA status {status}"}))
        raise SystemExit(1)

checked(cuda.cuInit(0), "cuInit")
count = ctypes.c_int()
checked(cuda.cuDeviceGetCount(ctypes.byref(count)), "cuDeviceGetCount")
devices = {}
for ordinal in range(count.value):
    device = ctypes.c_int()
    checked(cuda.cuDeviceGet(ctypes.byref(device), ordinal), "cuDeviceGet")
    pci = ctypes.create_string_buffer(32)
    checked(
        cuda.cuDeviceGetPCIBusId(pci, len(pci), device.value),
        "cuDeviceGetPCIBusId",
    )
    sms = ctypes.c_int()
    checked(
        cuda.cuDeviceGetAttribute(ctypes.byref(sms), 16, device.value),
        "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)",
    )
    devices[pci.value.decode("ascii").lower()] = sms.value
print(json.dumps({"devices": devices}, sort_keys=True))
"""


def live_cuda_sm_counts(bdfs: Iterable[str]) -> dict[str, int]:
    """Read live CUDA SM counts in a timeout-bounded helper process."""
    selected = _bdf_list(bdfs)
    completed = run(
        ["/usr/bin/python3", "-c", _CUDA_SM_COUNT_PROBE],
        timeout=45,
        check=False,
    )
    try:
        document = json.loads(completed.stdout)
    except (TypeError, ValueError) as error:
        detail = (completed.stderr or completed.stdout).strip()[-2000:]
        raise HostError(
            f"CUDA topology discovery did not emit JSON: {detail}"
        ) from error
    if completed.returncode or not isinstance(document, dict):
        detail = document.get("error") if isinstance(document, dict) else None
        raise HostError(
            "cannot detect the native CUDA topology: "
            + str(detail or (completed.stderr or completed.stdout).strip()[-2000:])
        )
    raw_devices = document.get("devices")
    if not isinstance(raw_devices, dict):
        raise HostError("CUDA topology discovery omitted its device map")
    discovered: dict[str, int] = {}
    for raw_pci, raw_count in raw_devices.items():
        if not isinstance(raw_pci, str):
            continue
        try:
            pci = normalize_bdf(raw_pci)
        except HostError:
            continue
        if isinstance(raw_count, int) and 2 <= raw_count <= 128 and raw_count % 2 == 0:
            discovered[pci] = raw_count
    missing = [pci for pci in selected if pci not in discovered]
    if missing:
        raise HostError(
            "CUDA did not enumerate the selected CMP GPU(s): " + ", ".join(missing)
        )
    return {pci: discovered[pci] for pci in selected}


def current_sm_report(install_root: Path, bdf: str, execute: bool = False) -> dict:
    probe = install_root / "tools/nvparadise_sm_probe.py"
    if not probe.is_file():
        probe = install_root / "tools/sm_probe.py"
    if not probe.is_file():
        raise HostError(f"SM probe is not installed: {probe}")
    command = ["/usr/bin/python3", str(probe), "--pci", normalize_bdf(bdf), "--json"]
    if execute:
        command.extend(["--execute", "--rounds", "8"])
    timeout_seconds = 180 if execute else 60
    try:
        completed = run(command, timeout=timeout_seconds, check=False)
    except HostError as error:
        diagnosis = _topology_boot_diagnostic(install_root, bdf)
        raise HostError(
            f"live SM probe did not finish within {timeout_seconds} seconds: "
            f"{error}; {diagnosis}"
        ) from error
    try:
        import json

        report = json.loads(completed.stdout)
    except (ValueError, TypeError) as error:
        detail = (completed.stderr or completed.stdout).strip()
        diagnosis = _topology_boot_diagnostic(install_root, bdf)
        separator = "; " if detail else ""
        raise HostError(
            f"cannot read current SM state: {detail}{separator}{diagnosis}"
        ) from error
    if not isinstance(report, dict):
        raise HostError("cannot read current SM state: probe JSON is not an object")
    if not isinstance(report.get("cuda"), dict):
        raise HostError("cannot read current SM state: probe omitted the CUDA object")
    if completed.returncode not in (0, 2):
        raise HostError(
            f"SM probe failed: {(completed.stderr or completed.stdout).strip()}"
        )
    return report


def save_backup(paths: Iterable[Path], backup_root: Path) -> dict[str, dict]:
    receipt: dict[str, dict] = {}
    backup_root.mkdir(parents=True, exist_ok=False)
    for path in paths:
        if path.is_symlink():
            raise HostError(f"refusing to back up symlink: {path}")
        entry = {"existed": path.exists(), "sha256": None, "backup": None}
        if path.exists():
            if not path.is_file():
                raise HostError(f"refusing to back up non-regular path: {path}")
            payload = path.read_bytes()
            destination = backup_root / path.name
            from .files import atomic_write

            atomic_write(destination, payload, path.stat().st_mode & 0o777)
            entry.update(sha256=sha256_bytes(payload), backup=str(destination))
        receipt[str(path)] = entry
    write_json(backup_root / "receipt.json", receipt)
    return receipt
