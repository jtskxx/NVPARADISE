"""Manage the pinned CMP 100-100 (GP100) 6-to-12 GiB memory unlock."""

from __future__ import annotations

import base64
import hashlib
import platform
import shutil
import struct
import urllib.error
import urllib.request
from pathlib import Path

from . import cmp_driver, tuning_runtime
from .files import atomic_write, read_json, sha256_file, write_json
from .gpu_profiles import nvidia_devices
from .host import HostError, normalize_bdf, require_no_gpu_workloads, require_root, run

VERSION = "2026.11.02"
SOURCE = "53c9b96c1762b806bb4b898d9830b3ea9a77a1f7"
ROOT = Path("/var/lib/nvparadise/tuning/cmp100-100-v2026.11.02")
REPOSITORY = "https://github.com/6Robert123/cmp100-100-unlock"
SOURCE_URL = f"https://raw.githubusercontent.com/6Robert123/cmp100-100-unlock/{SOURCE}"
UPSTREAM_RUNNER = "cmp100-12gb.upstream.sh"
RUNNER = "cmp100-12gb.sh"
HELPER_SOURCE = "gp100_cfg1_race_optfbio.c"
HELPER = "gp100_cfg1_race"
MANIFEST = "prepared.json"
MANIFEST_SCHEMA = "nvparadise.cmp100-100.prepared.v1"
# The upstream two-CMP hot-apply trial (2026-11-02) used these exact runner
# bytes; later commits only added VBIOS dumps and README text. The embedded
# helper ELF is built against Ubuntu 24.04 glibc, so preparation rebuilds it
# statically from the pinned published source and splices it into the runner:
# the controller stays byte-identical and the unlock runs on older hosts.
ASSETS = {
    UPSTREAM_RUNNER: {
        "url": f"{SOURCE_URL}/unlock/cmp100-12gb.sh",
        "sha256": "557e9a411056c41184fb04c68542a2b275b42c67680f4cb4636cded7c6f222a0",
        "mode": 0o644,
    },
    HELPER_SOURCE: {
        "url": f"{SOURCE_URL}/unlock/historical/{HELPER_SOURCE}",
        "sha256": "48367df95d14ab2c18921926acf7287f7daeed55294f6915a73fbc9988c339ca",
        "mode": 0o644,
    },
    "LICENSE": {
        "url": f"{SOURCE_URL}/LICENSE",
        "sha256": "4e73f1ab907016759566167e6e3e42a62cb1e6407d3c80cf9123ace7b0a8987c",
        "mode": 0o644,
    },
    "NOTICE.md": {
        "url": f"{SOURCE_URL}/NOTICE.md",
        "sha256": "3c01dd7b9ea350478842242f5a065dbb25ede81ff1a96f195bc900aa03108c73",
        "mode": 0o644,
    },
}
DEVICE = "15c2"
ACTIONS = ("check", "apply", "install-boot", "uninstall-boot")
_TIMEOUTS = {"check": 120, "apply": 600, "install-boot": 120, "uninstall-boot": 120}
_PASSED_STATES = {
    "check": "checked",
    "apply": "applied",
    "install-boot": "boot-entry-installed",
    "uninstall-boot": "boot-entry-removed",
}


def _host_supported() -> None:
    if platform.system() != "Linux" or platform.machine().lower() not in {
        "x86_64",
        "amd64",
    }:
        raise HostError("The pinned CMP 100-100 unlock requires x86-64 Linux")


def _static_elf(path: Path) -> bool:
    """True when the ELF has no dynamic segment to bind a host glibc."""

    def u16(offset: int) -> int:
        return struct.unpack_from("<H", header, offset)[0]

    def u32(offset: int) -> int:
        return struct.unpack_from("<I", header, offset)[0]

    def u64(offset: int) -> int:
        return struct.unpack_from("<Q", header, offset)[0]

    try:
        header = path.read_bytes()[:65536]
        if header[:4] != b"\x7fELF" or header[4] != 2:
            return False
        phoff, phentsize, phnum = u64(32), u16(54), u16(56)
        for index in range(phnum):
            entry = phoff + index * phentsize
            if u32(entry) == 2:  # PT_DYNAMIC
                return False
        return phnum > 0
    except (OSError, struct.error):
        return False


def _compat_runner(upstream: bytes, helper: bytes) -> bytes:
    """Splice the rebuilt helper into the upstream runner, controller intact."""
    lines = upstream.split(b"\n")
    begin = lines.index(b"__HELPER_B64_BEGIN__")
    end = lines.index(b"__HELPER_B64_END__")
    encoded = base64.encodebytes(helper).split(b"\n")
    if encoded and not encoded[-1]:
        encoded.pop()
    hash_lines = [
        index
        for index, line in enumerate(lines)
        if line.startswith(b"HELPER_SHA256='") and line.endswith(b"'")
    ]
    if len(hash_lines) != 1:
        raise HostError("upstream runner has an unexpected helper hash line")
    spliced = lines[: begin + 1] + encoded + lines[end:]
    digest = hashlib.sha256(helper).hexdigest()
    spliced[hash_lines[0]] = f"HELPER_SHA256='{digest}'".encode()
    return b"\n".join(spliced)


def _verified(root: Path) -> Path:
    for name, asset in ASSETS.items():
        path = root / name
        cmp_driver.trusted(path)
        try:
            if sha256_file(path) != asset["sha256"]:
                raise HostError(
                    f"CMP 100-100 {name} checksum changed; prepare the pinned tool again"
                )
        except OSError as error:
            raise HostError(
                "Prepare the pinned CMP 100-100 tool before running it"
            ) from error
    manifest = read_json(root / MANIFEST, None)
    runner = root / RUNNER
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema") != MANIFEST_SCHEMA
        or not isinstance(manifest.get("runner_sha256"), str)
        or not runner.is_file()
        or sha256_file(runner) != manifest["runner_sha256"]
    ):
        raise HostError(
            "The prepared CMP 100-100 runner changed; prepare the pinned tool again"
        )
    return tuning_runtime.trusted_executable(runner)


def prepare(*, root: Path = ROOT) -> dict:
    """Build the static helper and the compatibility runner from pinned inputs."""
    require_root()
    _host_supported()
    if shutil.which("gcc") is None:
        raise HostError(
            "Preparing the CMP 100-100 unlock needs GCC (install build-essential)"
        )
    root = Path(root)
    cmp_driver.trusted(root, directory=True)
    payloads = {}
    for name, asset in ASSETS.items():
        path = root / name
        cmp_driver.trusted(path)
        if path.is_file() and sha256_file(path) == asset["sha256"]:
            if path.stat().st_mode & 0o777 == asset["mode"]:
                continue
            payloads[name] = path.read_bytes()
            continue
        try:
            with urllib.request.urlopen(asset["url"], timeout=30) as response:
                payload = response.read(4 * 1024 * 1024 + 1)
        except (OSError, urllib.error.URLError) as error:
            raise HostError(f"Could not download pinned CMP 100-100 {name}") from error
        if hashlib.sha256(payload).hexdigest() != asset["sha256"]:
            raise HostError(f"Downloaded CMP 100-100 {name} failed its pinned checksum")
        payloads[name] = payload
    cmp_driver.mkdir(root)
    for name, payload in payloads.items():
        atomic_write(root / name, payload, mode=ASSETS[name]["mode"])
    for name, asset in ASSETS.items():
        if sha256_file(root / name) != asset["sha256"]:
            raise HostError(f"CMP 100-100 {name} checksum changed; prepare again")
    helper = root / HELPER
    run(
        [
            "gcc",
            "-O2",
            "-static",
            "-o",
            str(helper),
            str(root / HELPER_SOURCE),
        ],
        timeout=300,
    )
    if not helper.is_file() or not _static_elf(helper):
        raise HostError(
            "The rebuilt CMP 100-100 helper is not a static ELF; "
            "check GCC and the pinned source"
        )
    runner = _compat_runner((root / UPSTREAM_RUNNER).read_bytes(), helper.read_bytes())
    atomic_write(root / RUNNER, runner, mode=0o755)
    write_json(
        root / MANIFEST,
        {
            "schema": MANIFEST_SCHEMA,
            "version": VERSION,
            "source": SOURCE,
            "runner_sha256": sha256_file(root / RUNNER),
            "helper_sha256": sha256_file(helper),
        },
    )
    _verified(root)
    return {
        "status": "tuning-prepared",
        "tool": "cmp100-100",
        "version": VERSION,
        "source": SOURCE,
        "path": str(root / RUNNER),
        "helper": "rebuilt statically from the pinned upstream source",
        "passed": True,
    }


def _selected(pci: str | None, *, driver_required: bool) -> list[dict]:
    devices = nvidia_devices()
    cards = [card for card in devices if card.get("device") == DEVICE]
    if pci is None:
        if not cards:
            raise HostError("No CMP 100-100 (10de:15c2) is present on this rig")
        return cards
    pci = normalize_bdf(pci)
    card = next((card for card in devices if card["pci"] == pci), None)
    if (
        card is None
        or card.get("vendor") != "10de"
        or card.get("device") != DEVICE
        or (driver_required and card.get("driver") != "nvidia")
    ):
        raise HostError(
            f"{pci}: select a present CMP 100-100"
            + (" with the NVIDIA driver loaded" if driver_required else "")
        )
    return [card]


def execute(
    action: str,
    pci: str | None = None,
    *,
    root: Path = ROOT,
) -> dict:
    """Call under the application operation lock; ``pci`` selects one card.

    Without ``pci`` the upstream runner selects every detected CMP 100-100,
    which is its validated multi-card mode. ``check`` is read-only; ``apply``
    resets and rebinds the selected cards; the boot actions manage the
    upstream systemd entry.
    """
    if action not in ACTIONS:
        raise HostError(
            "Choose CMP 100-100 check, apply, install-boot or uninstall-boot"
        )
    require_root()
    _host_supported()
    cards = (
        _selected(pci, driver_required=action == "apply")
        if action in {"check", "apply"}
        else []
    )
    executable = _verified(Path(root))
    if action == "apply":
        require_no_gpu_workloads("initializing CMP 100-100 memory")
    command = ["bash", str(executable), f"--{action}"]
    if pci is not None and action in {"check", "apply"}:
        command.append(normalize_bdf(pci))
    result = tuning_runtime.run(command, timeout=_TIMEOUTS[action])
    interrupted = any(
        result[key] for key in ("timed_out", "interrupted", "forced_kill")
    )
    code = result["returncode"]
    if interrupted:
        state = "unknown"
    else:
        state = _PASSED_STATES[action] if code == 0 else "failed"
    recovery = {
        "unknown": (
            "The hardware state is unknown. Fully power off the host and restore "
            "power before using this GPU."
        ),
        "failed": (
            "The runner refused or failed before or during the initialization. "
            "Review its output; the upstream restores settings before exiting."
        ),
    }.get(state, "")
    return {
        "status": "tuning-result",
        "tool": "cmp100-100",
        "version": VERSION,
        "action": action,
        "pci": pci,
        "selected": [card["pci"] for card in cards],
        "passed": code == 0 and not interrupted,
        "returncode": code,
        "state": state,
        "output": "\n".join(
            part.strip()
            for part in (result["stdout"], result["stderr"])
            if part.strip()
        ),
        "recovery": recovery,
        "timed_out": result["timed_out"],
        "interrupted": result["interrupted"],
        "forced_kill": result["forced_kill"],
        "hardware_qualified": False,
        "evidence": (
            "Upstream two-CMP hot-apply trial 2026-11-02 (6144 to 12288 MiB); "
            "mixed hosts, cold boot and full-address stability remain unvalidated. "
            "The helper is rebuilt statically from the pinned source."
        ),
    }
