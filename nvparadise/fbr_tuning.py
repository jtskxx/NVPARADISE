"""Manage the pinned FBR Tesla V100 memory-clock agent."""

from __future__ import annotations

import hashlib
import platform
import urllib.error
import urllib.request
from pathlib import Path

from . import cmp_driver, tuning_runtime
from .files import atomic_write, sha256_file
from .gpu_profiles import nvidia_devices
from .host import HostError, normalize_bdf, require_no_gpu_workloads, require_root

VERSION = "0.1.2"
SOURCE = "e5c53573af906810c13ec61f9df11a8789ff076e"
ROOT = Path("/var/lib/nvparadise/tuning/fbr-v0.1.2")
REPOSITORY = "https://github.com/FBR-ROM/FBR-RAM-Downloader"
SOURCE_URL = f"https://raw.githubusercontent.com/FBR-ROM/FBR-RAM-Downloader/{SOURCE}"
ASSETS = {
    "v100-unlock": {
        "url": f"{REPOSITORY}/releases/download/v{VERSION}/v100-unlock-v{VERSION}-x86_64-linux-static",
        "sha256": "0d1dbf2c2fb9426581df9675d7ab7a946b8e36a1a674fa27265780f8fdabeabc",
        "mode": 0o755,
    },
    "LICENSE": {
        "url": f"{SOURCE_URL}/LICENSE",
        "sha256": "5ddef89fd292d81b9bafd47e6e22a1a72cd7f4447e665ad20a1c061dc23f17a9",
        "mode": 0o644,
    },
    "NOTICE": {
        "url": f"{SOURCE_URL}/NOTICE",
        "sha256": "910884dcd81128bfdc66cad462c652ae1c348759a18b0e8b8835a8d50a8245d4",
        "mode": 0o644,
    },
}
V100_IDS = frozenset(
    (
        "1db0",
        "1db1",
        "1db2",
        "1db3",
        "1db4",
        "1db5",
        "1db6",
        "1db7",
        "1db8",
        "1dbd",
        "1df0",
        "1df2",
        "1df5",
        "1df6",
    )
)


def _verified(root: Path) -> Path:
    for name, asset in ASSETS.items():
        path = root / name
        cmp_driver.trusted(path)
        try:
            if sha256_file(path) != asset["sha256"]:
                raise HostError(
                    f"FBR {name} checksum changed; prepare the pinned tool again"
                )
        except OSError as error:
            raise HostError("Prepare the pinned FBR tool before running it") from error
    return tuning_runtime.trusted_executable(root / "v100-unlock")


def prepare(*, root: Path = ROOT) -> dict:
    """Install verified release files into the versioned, root-owned cache."""
    require_root()
    if platform.system() != "Linux" or platform.machine().lower() not in {
        "x86_64",
        "amd64",
    }:
        raise HostError("The pinned FBR agent requires x86-64 Linux")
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
                payload = response.read(2 * 1024 * 1024 + 1)
        except (OSError, urllib.error.URLError) as error:
            raise HostError(f"Could not download pinned FBR {name}") from error
        if hashlib.sha256(payload).hexdigest() != asset["sha256"]:
            raise HostError(f"Downloaded FBR {name} failed its pinned checksum")
        payloads[name] = payload
    cmp_driver.mkdir(root)
    for name, payload in payloads.items():
        atomic_write(root / name, payload, mode=ASSETS[name]["mode"])
    _verified(root)
    return {
        "status": "tuning-prepared",
        "tool": "fbr",
        "version": VERSION,
        "source": SOURCE,
        "path": str(root / "v100-unlock"),
        "passed": True,
    }


def execute(
    action: str,
    pci: str,
    *,
    sprint: bool = False,
    dry_run: bool = False,
    root: Path = ROOT,
) -> dict:
    """Call under the application operation lock with an explicit Tesla V100."""
    if action not in {"status", "apply", "restore"}:
        raise HostError("Choose FBR status, apply or restore")
    if sprint and action != "apply":
        raise HostError("FBR sprint is available only with apply")
    if dry_run and action == "status":
        raise HostError(
            "FBR status is already an observation; choose apply or restore for dry-run"
        )
    pci = normalize_bdf(pci)
    require_root()
    card = next((card for card in nvidia_devices() if card["pci"] == pci), None)
    if (
        card is None
        or card.get("vendor") != "10de"
        or card.get("device") not in V100_IDS
        or card.get("driver") != "nvidia"
    ):
        raise HostError(f"{pci}: select a Tesla V100 with the NVIDIA driver loaded")
    executable = _verified(Path(root))
    if action != "status" and not dry_run:
        require_no_gpu_workloads("changing V100 memory clocks")
    command = [str(executable), action, "--card", pci]
    if sprint:
        command.append("--sprint")
    if dry_run:
        command.append("--dry-run")
    result = tuning_runtime.run(command, timeout=120)
    interrupted = any(
        result[key] for key in ("timed_out", "interrupted", "forced_kill")
    )
    code = result["returncode"]
    state = {
        0: "dry-run"
        if dry_run
        else {"status": "observed", "apply": "applied", "restore": "restored"}[action],
        2: "refused",
        3: "rolled-back",
        4: "unknown",
    }.get(code, "unknown")
    if result["forced_kill"] or interrupted and code != 3:
        state = "unknown"
    if (action == "status" or dry_run) and (code != 0 or interrupted):
        state = "refused" if code == 2 and not interrupted else "read-failed"
    recovery = {
        "unknown": "The hardware state is unknown. Fully power off the host and restore power before using this GPU.",
        "rolled-back": "The agent restored the starting clocks after a failure or cancellation.",
        "refused": "The agent refused the operation before changing clocks.",
        "read-failed": "The read-only inspection failed. Review the agent output before retrying.",
    }.get(state, "")
    return {
        "status": "tuning-result",
        "tool": "fbr",
        "version": VERSION,
        "action": action,
        "pci": pci,
        "device": card["device"],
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
    }
