"""Evidence-only qualification of GA100 devices; never changes unlock policy."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import time
from importlib import resources
from pathlib import Path

from . import cmp_driver
from .benchmark import new_faults
from .files import read_json, write_json
from .gpu_profiles import nvidia_devices
from .gpus.catalog import GA100_IDS
from .host import (
    HostError,
    _is_verified_nvidia_persistenced,
    boot_id,
    gpu_client_processes,
    normalize_bdf,
    require_root,
)
from .host import (
    run as run_command,
)

ROOT = Path("/var/lib/nvparadise/qualifications")
SCHEMA = "nvparadise.qualification.v1"
WORKER_SCHEMA = "nvparadise.qualification-worker.v1"
ASSETS = ("qualification_worker.py", "nvparadise_memory_mix.py", "p2p_probe.c")
MIB = 1024**2


def inspect(devices: list[dict] | None = None) -> dict:
    rows = []
    for device in nvidia_devices() if devices is None else devices:
        candidate = device.get("device") in GA100_IDS and device.get("vendor") == "10de"
        rows.append(
            {
                **device,
                "qualification_candidate": candidate,
                "qualification_scope": (
                    "GA100 diagnostic candidate; CUDA must confirm compute capability 8.0"
                    if candidate
                    else "Outside the GA100 qualification scope"
                ),
                "origin": "Not inferred from PCI identity; A100 identities can also represent externally provisioned cards",
            }
        )
    return {
        "status": "qualification-inventory",
        "devices": rows,
        "note": "Read-only inventory. Qualification is separate from unlock support and does not enable any identity.",
    }


def _pci(value: str) -> str:
    # NVIDIA tools often print an eight-digit PCI domain.
    if len(value) == 16 and value.startswith("0000"):
        value = value[4:]
    return normalize_bdf(value)


def _select(pci: str, devices: list[dict]) -> dict:
    matches = [item for item in devices if item.get("pci") == pci]
    if len(matches) != 1 or not matches[0].get("qualification_candidate"):
        raise HostError(f"{pci}: select an identified GA100 diagnostic candidate")
    if matches[0].get("driver") != "nvidia":
        raise HostError(f"{pci}: an already loaded NVIDIA driver is required")
    return matches[0]


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise HostError("Qualification time limit expired")
    return remaining


def _kernel_log(deadline: float) -> str:
    for command in (
        ["dmesg", "--color=never"],
        ["journalctl", "-k", "-b", "--no-pager", "-o", "short-monotonic"],
    ):
        try:
            result = run_command(
                command, check=False, timeout=min(15, _remaining(deadline))
            )
        except HostError:
            continue
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout
    raise HostError(
        "Readable kernel logs within the time limit are required to check qualification faults"
    )


def _identity(pci: str, deadline: float) -> dict:
    fields = (
        "pci.bus_id",
        "uuid",
        "driver_version",
        "vbios_version",
        "name",
        "memory.total",
        "index",
    )
    command = [
        "nvidia-smi",
        "-i",
        pci,
        "--query-gpu=" + ",".join(fields),
        "--format=csv,noheader,nounits",
    ]
    result = run_command(command, check=False, timeout=min(30, _remaining(deadline)))
    rows = list(csv.reader(result.stdout.strip().splitlines(), skipinitialspace=True))
    if result.returncode or len(rows) != 1 or len(rows[0]) != len(fields):
        raise HostError(f"Cannot read exact NVIDIA identity for {pci}")
    info = dict(zip(fields, (value.strip() for value in rows[0])))
    if _pci(info["pci.bus_id"]) != pci or not info["uuid"].startswith("GPU-"):
        raise HostError("NVIDIA identity did not match the selected PCI device")
    if any(not info[key] or "N/A" in info[key] for key in fields):
        raise HostError("NVIDIA identity has unavailable fields")
    return info


def _snapshot(command: list[str], deadline: float) -> dict:
    try:
        result = run_command(
            command, check=False, timeout=min(15, _remaining(deadline))
        )
        return {
            "status": "observed" if result.returncode == 0 else "unavailable",
            "command": command,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode,
        }
    except HostError as error:
        return {"status": "unavailable", "command": command, "reason": str(error)}


def _integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_worker(
    result: dict, check: str, pci: str, identity: dict, worker_hash: str, repeats: int
) -> None:
    """Reject truncated, mismatched or self-contradictory success reports."""
    if (
        check not in {"memory", "torch"}
        or not _integer(repeats)
        or not 2 <= repeats <= 16
    ):
        raise ValueError("invalid qualification check or repeat count")
    if not isinstance(result, dict) or result.get("schema") != WORKER_SCHEMA:
        raise ValueError("invalid qualification worker schema")
    if result.get("check") != check or result.get("worker_sha256") != worker_hash:
        raise ValueError("worker identity/check mismatch")
    if result.get("status") not in {"passed", "failed", "not_tested", "incomplete"}:
        raise ValueError("invalid worker status")
    if result.get("passed") is not (result["status"] == "passed"):
        raise ValueError("worker status and passed flag disagree")
    if not result["passed"]:
        return
    device = result.get("device", {})
    if (
        not isinstance(device, dict)
        or not isinstance(identity, dict)
        or not isinstance(device.get("uuid"), str)
        or not isinstance(identity.get("uuid"), str)
        or device.get("pci") != pci
        or device["uuid"].lower() != identity["uuid"].lower()
        or device.get("context") != "primary"
        or device.get("compute_capability") != [8, 0]
        or not _integer(device.get("reported_sms"))
        or not 1 <= device["reported_sms"] <= 128
        or not _integer(device.get("driver_api_version"))
        or device["driver_api_version"] <= 0
    ):
        raise ValueError("worker GPU/primary-context identity mismatch")
    if check == "memory":
        coverage = result.get("coverage", {})
        keys = (
            "allocated_bytes",
            "target_bytes",
            "free_before_bytes",
            "cuda_total_bytes",
            "reserve_bytes",
        )
        if not isinstance(coverage, dict) or any(
            not _integer(coverage.get(key)) or coverage[key] <= 0 for key in keys
        ):
            raise ValueError("missing memory coverage counts")
        allocated, target, free, total, reserve = (coverage[key] for key in keys)
        if (
            coverage.get("sufficient") is not True
            or allocated < 1024 * MIB
            or free > total
            or allocated < total * 0.9
            or not 0 <= target - allocated < 2 * MIB
            or reserve != max(256 * MIB, total // 20)
            or target != max(0, (free - reserve) // (2 * MIB) * (2 * MIB))
        ):
            raise ValueError("insufficient or inconsistent near-full memory coverage")
        passes = result.get("passes", [])
        if (
            not isinstance(passes, list)
            or len(passes) != repeats
            or result.get("verifier_self_test") is not True
        ):
            raise ValueError("missing memory passes or verifier self-test")
        for index, row in enumerate(passes):
            if (
                not isinstance(row, dict)
                or row.get("verified_bytes") != allocated
                or row.get("mismatched_words") != 0
                or row.get("host_sample_errors") != 0
                or row.get("salt")
                != ("a5a5a5a5a5a5a5a5" if index % 2 == 0 else "5a5a5a5a5a5a5a5a")
            ):
                raise ValueError("incomplete or failed unique-address/complement pass")
    else:
        checks = result.get("checks", [])
        expected = {
            (dtype, repeat)
            for dtype in ("float32", "float16", "bfloat16")
            for repeat in range(repeats)
        }
        if (
            not isinstance(checks, list)
            or len(checks) != len(expected)
            or any(
                not isinstance(row, dict)
                or row.get("passed") is not True
                or row.get("elements") != 65536
                or not isinstance(row.get("dtype"), str)
                or not _integer(row.get("repeat"))
                for row in checks
            )
            or {(row.get("dtype"), row.get("repeat")) for row in checks} != expected
            or result.get("primary_context_confirmed") is not True
            or not result.get("torch_version")
        ):
            raise ValueError(
                "missing real PyTorch correctness/primary-context evidence"
            )


def _worker(
    check: str,
    pci: str,
    identity: dict,
    directory: Path,
    hashes: dict,
    repeats: int,
    deadline: float,
    interpreter: str,
) -> dict:
    command = [
        interpreter,
        "-E",
        "-s",
        str(directory / ASSETS[0]),
        "--execute",
        "--pci",
        pci,
        "--check",
        check,
        "--repeats",
        str(repeats),
    ]
    environment = dict(os.environ)
    environment["CUDA_VISIBLE_DEVICES"] = identity["uuid"]
    try:
        completed = run_command(
            command, check=False, timeout=_remaining(deadline), env=environment
        )
        result = json.loads(completed.stdout)
        validate_worker(result, check, pci, identity, hashes[ASSETS[0]], repeats)
        result["returncode"] = completed.returncode
        result["stderr"] = completed.stderr
        if completed.returncode != 0 and result["passed"]:
            result.update(
                status="failed",
                passed=False,
                reason="Worker exited unsuccessfully despite reporting success",
            )
        return result
    except (HostError, ValueError, TypeError, KeyError) as error:
        return {"status": "failed", "passed": False, "reason": str(error)}


def _topology_link(snapshot: dict, source_index: str, target_index: str) -> dict:
    lines = snapshot.get("stdout", "").splitlines()
    header = next(
        (line.split() for line in lines if line.split() and line.split()[0] == "GPU0"),
        [],
    )
    target = "GPU" + target_index
    source = "GPU" + source_index
    if target in header:
        for line in lines:
            row = line.split()
            column = header.index(target) + 1
            if row and row[0] == source and len(row) > column:
                link = row[column]
                if link.startswith("NV") and link[2:].isdigit():
                    return {"observed_topology": "NVLink", "topology_link": link}
                if link in {"PIX", "PXB", "PHB", "NODE", "SYS"}:
                    return {"observed_topology": "PCIe", "topology_link": link}
    return {"observed_topology": "unavailable", "topology_link": None}


def _driver_identity() -> dict:
    observation = {}
    for name, path in {
        "kernel_driver_version": "/proc/driver/nvidia/version",
        "module_version": "/sys/module/nvidia/version",
        "module_srcversion": "/sys/module/nvidia/srcversion",
        "module_taint": "/sys/module/nvidia/taint",
        "nvparadise_p2p_parameter": "/sys/module/nvidia/parameters/NVreg_NVParadiseP2P",
    }.items():
        try:
            observation[name] = Path(path).read_text().strip()
        except OSError:
            observation[name] = None
    return observation


def validate_peer(
    result: dict, pci: str, peer: str, *, require_writes: bool = False
) -> None:
    """Require both real transfer directions and successful native cleanup."""
    if (
        not isinstance(result, dict)
        or result.get("passed") is not True
        or result.get("status") != "passed"
    ):
        raise ValueError("peer report does not contain a passing result")
    if not isinstance(peer, str) or normalize_bdf(peer) != peer or peer == pci:
        raise ValueError("invalid selected peer identity")
    binary_hash = result.get("binary_sha256", "")
    if (
        not isinstance(binary_hash, str)
        or len(binary_hash) != 64
        or set(binary_hash) - set("0123456789abcdef")
    ):
        raise ValueError("missing peer worker binary identity")
    directions = result.get("directions")
    if not isinstance(directions, list) or len(directions) != 2:
        raise ValueError("peer report requires both transfer directions")
    for row, (source, target) in zip(directions, ((pci, peer), (peer, pci))):
        if (
            not isinstance(row, dict)
            or row.get("source") != source
            or row.get("target") != target
            or row.get("passed") is not True
            or row.get("stage") != "complete"
            or row.get("cuda_error") != 0
            or row.get("returncode") != 0
            or row.get("bytes") != 16 * MIB
            or type(row.get("copy_gbps")) not in {int, float}
            or not math.isfinite(row["copy_gbps"])
            or row["copy_gbps"] <= 0
        ):
            raise ValueError("invalid or unsuccessful peer transfer evidence")
        if require_writes or result.get("protocol") == 2:
            if (
                row.get("protocol") != 2
                or row.get("sm_reads_verified") is not True
                or row.get("sm_writes_verified") is not True
            ):
                raise ValueError("missing direct SM peer read/write evidence")
    if (
        result.get("transport") != "unproven"
        or result.get("nvlink_exercised") != "not_proven"
    ):
        raise ValueError("generic peer transfers cannot prove the NVLink/PCIe route")


def _peer(
    pci: str,
    peer: str,
    directory: Path,
    deadline: float,
    identities: dict | None = None,
) -> dict:
    compiler = shutil.which("cc")
    result = {
        "status": "not_tested",
        "passed": False,
        "directions": [],
        "protocol": 2,
        "transport": "unproven",
        "nvlink_exercised": "not_proven",
        "transport_note": "CUDA peer reads, writes and copies validate data integrity. Topology and active links alone do not prove whether transfers used NVLink or PCIe.",
    }
    result["topology"] = _snapshot(["nvidia-smi", "topo", "-m"], deadline)
    if identities:
        result.update(
            _topology_link(
                result["topology"], identities[pci]["index"], identities[peer]["index"]
            )
        )
    else:
        result.update(observed_topology="unavailable", topology_link=None)
    result["nvlink"] = {
        card: _snapshot(["nvidia-smi", "nvlink", "-s", "-i", card], deadline)
        for card in (pci, peer)
    }
    if not compiler:
        result["reason"] = "C compiler unavailable; peer worker was not built"
        return result
    binary = directory / "qualification-peer"
    try:
        built = run_command(
            [
                compiler,
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                str(directory / "p2p_probe.c"),
                "-ldl",
                "-o",
                str(binary),
            ],
            check=False,
            timeout=_remaining(deadline),
        )
        if built.returncode:
            result["reason"] = "Peer worker compilation failed"
            result["compiler_stderr"] = built.stderr
            return result
        result["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
        for source, target in ((pci, peer), (peer, pci)):
            environment = dict(os.environ)
            if identities:
                environment["CUDA_VISIBLE_DEVICES"] = ",".join(
                    identities[card]["uuid"] for card in (pci, peer)
                )
            completed = run_command(
                [str(binary), source, target],
                check=False,
                timeout=_remaining(deadline),
                env=environment,
            )
            row = json.loads(completed.stdout)
            if not isinstance(row, dict):
                raise ValueError("peer worker did not return an object")
            row.update(
                source=source,
                target=target,
                returncode=completed.returncode,
                stderr=completed.stderr,
            )
            row["passed"] = (
                row.get("passed") is True
                and completed.returncode == 0
                and row.get("stage") == "complete"
                and row.get("cuda_error") == 0
                and row.get("bytes") == 16 * MIB
                and row.get("protocol") == 2
                and row.get("sm_reads_verified") is True
                and row.get("sm_writes_verified") is True
                and isinstance(row.get("copy_gbps"), (int, float))
                and math.isfinite(row["copy_gbps"])
                and row["copy_gbps"] > 0
            )
            result["directions"].append(row)
            if not row["passed"]:
                # A failed direct access may leave a faulted context/device.
                # Preserve the failure and do not launch work in reverse.
                break
        result["passed"] = len(result["directions"]) == 2 and all(
            row["passed"] for row in result["directions"]
        )
        result["status"] = "passed" if result["passed"] else "failed"
        if result["passed"]:
            validate_peer(result, pci, peer)
    except (HostError, ValueError, OSError) as error:
        result.update(status="failed", passed=False, reason=str(error))
    return result


def _finish(report: dict) -> None:
    checks = report["checks"]
    report["passed"] = all(
        checks.get(name, {}).get("passed") is True
        and checks[name].get("status") == "passed"
        for name in report["requested_checks"]
    ) and all(row.get("status") == "passed" for row in checks.values())
    report["status"] = (
        "passed"
        if report["passed"]
        else "failed"
        if any(row.get("status") == "failed" for row in checks.values())
        else "incomplete"
    )


def run(
    pci: str,
    *,
    peer: str | None = None,
    torch: bool = False,
    torch_python: str | None = None,
    repeats: int = 2,
    timeout: int = 900,
    root: Path = ROOT,
) -> dict:
    """Run only when explicitly requested; callers must hold host.operation_lock."""
    require_root()
    pci, peer = normalize_bdf(pci), normalize_bdf(peer) if peer else None
    if peer == pci:
        raise HostError("Peer qualification requires two different PCI devices")
    if (
        not _integer(repeats)
        or not 2 <= repeats <= 16
        or not _integer(timeout)
        or not 30 <= timeout <= 7200
    ):
        raise HostError("repeats must be 2..16 and timeout must be 30..7200 seconds")
    if torch_python and not torch:
        raise HostError("--torch-python requires --torch")
    interpreter = torch_python or sys.executable
    if not Path(interpreter).is_absolute() or not os.access(interpreter, os.X_OK):
        raise HostError("PyTorch interpreter must be an absolute executable path")
    inventory = inspect()["devices"]
    devices = {card: _select(card, inventory) for card in (pci, peer) if card}
    clients = [
        client
        for client in gpu_client_processes()
        if not _is_verified_nvidia_persistenced(
            Path("/proc") / str(client["pid"]), str(client.get("command", ""))
        )
    ]
    if clients:
        raise HostError(
            "Stop active GPU clients before qualification: "
            + ", ".join(str(client["pid"]) for client in clients)
        )
    directory = Path(root) / pci
    cmp_driver.mkdir(directory)
    deadline = time.monotonic() + timeout
    report = {
        "schema": SCHEMA,
        "pci": pci,
        "peer": peer,
        "devices": devices,
        "time": dt.datetime.now(dt.timezone.utc).isoformat(),
        "boot_id": boot_id(),
        "kernel": platform.release(),
        "passed": False,
        "status": "incomplete",
        "interpreters": {
            "memory": sys.executable,
            "torch": interpreter if torch else None,
        },
        "requested_checks": ["memory", "kernel_faults", "identity"]
        + (["torch"] if torch else [])
        + (["peer"] if peer else []),
        "checks": {},
        "repeats": repeats,
        "timeout_seconds": timeout,
        "limitations": [
            "Bounded correctness checks do not establish long-term stability, ECC correction, original product identity, or physical VRAM capacity.",
            "No driver flags, fuses, registers, clocks, firmware or boot settings are changed.",
        ],
    }
    report["result_file"] = str(directory / f"{time.time_ns()}.json")
    interrupted = False
    try:
        report["identities_before"] = {
            card: _identity(card, deadline) for card in devices
        }
        report["driver_before"] = _driver_identity()
        before = _kernel_log(deadline)
        assets = {
            name: resources.files("nvparadise").joinpath("assets", name).read_bytes()
            for name in ASSETS
        }
        hashes = {
            name: hashlib.sha256(payload).hexdigest()
            for name, payload in assets.items()
        }
        report["source_sha256"] = hashes
        with tempfile.TemporaryDirectory(prefix="worker-", dir=directory) as name:
            workdir = Path(name)
            for asset, payload in assets.items():
                (workdir / asset).write_bytes(payload)
            identity = report["identities_before"][pci]
            report["checks"]["memory"] = _worker(
                "memory",
                pci,
                identity,
                workdir,
                hashes,
                repeats,
                deadline,
                sys.executable,
            )
            if report["checks"]["memory"]["passed"]:
                if torch:
                    report["checks"]["torch"] = _worker(
                        "torch",
                        pci,
                        identity,
                        workdir,
                        hashes,
                        repeats,
                        deadline,
                        interpreter,
                    )
                if peer:
                    report["checks"]["peer"] = _peer(
                        pci, peer, workdir, deadline, report["identities_before"]
                    )
            else:
                for optional in ("torch", "peer"):
                    if optional in report["requested_checks"]:
                        report["checks"][optional] = {
                            "status": "not_tested",
                            "passed": False,
                            "reason": "Memory/primary-context check did not pass",
                        }
        after = _kernel_log(deadline)
        faults = new_faults(before, after)
        # A rotated/truncated log prevents a trustworthy before/after comparison.
        continuity = bool(
            before.splitlines() and before.splitlines()[-1] in after.splitlines()
        )
        report["checks"]["kernel_faults"] = {
            "status": "passed" if not faults and continuity else "failed",
            "passed": not faults and continuity,
            "new_faults": faults,
            "log_continuity": continuity,
        }
        report["identities_after"] = {
            card: _identity(card, deadline) for card in devices
        }
        report["driver_after"] = _driver_identity()
        unchanged = (
            report["identities_after"] == report["identities_before"]
            and report["driver_after"] == report["driver_before"]
            and bool(report["boot_id"])
            and boot_id() == report["boot_id"]
        )
        current = {item["pci"]: item for item in inspect()["devices"]}
        unchanged = unchanged and all(
            current.get(card) == info for card, info in devices.items()
        )
        report["checks"]["identity"] = {
            "status": "passed" if unchanged else "failed",
            "passed": unchanged,
        }
    except (HostError, OSError, ValueError) as error:
        report["checks"]["execution"] = {
            "status": "failed",
            "passed": False,
            "reason": str(error),
        }
    except (KeyboardInterrupt, SystemExit):
        report["checks"]["execution"] = {
            "status": "failed",
            "passed": False,
            "reason": "Interrupted; no qualification success",
        }
        interrupted = True
    finally:
        for check in report["requested_checks"]:
            report["checks"].setdefault(
                check,
                {
                    "status": "not_tested",
                    "passed": False,
                    "reason": "Run ended before this check",
                },
            )
        _finish(report)
        report["elapsed_seconds"] = timeout - max(0, deadline - time.monotonic())
        for path in (Path(report["result_file"]), directory / "latest.json"):
            cmp_driver.trusted(path)
            write_json(path, report, mode=0o644)
    if interrupted:
        raise KeyboardInterrupt
    return report


def load(path: Path) -> dict:
    document = read_json(path)
    if (
        not isinstance(document, dict)
        or document.get("schema") != SCHEMA
        or not isinstance(document.get("checks"), dict)
        or any(not isinstance(row, dict) for row in document["checks"].values())
        or not isinstance(document.get("requested_checks"), list)
        or any(not isinstance(name, str) for name in document["requested_checks"])
        or not {"memory", "kernel_faults", "identity"}.issubset(
            document["requested_checks"]
        )
    ):
        raise HostError("Missing or invalid saved qualification result")
    previous = document.get("passed"), document.get("status")
    _finish(document)
    if previous != (document["passed"], document["status"]):
        raise HostError("Saved qualification outcome contradicts its checks")
    if document["passed"]:
        try:
            for check in ("memory", "torch"):
                if check in document["requested_checks"]:
                    validate_worker(
                        document["checks"][check],
                        check,
                        document["pci"],
                        document["identities_before"][document["pci"]],
                        document["source_sha256"][ASSETS[0]],
                        document["repeats"],
                    )
            if "peer" in document["requested_checks"]:
                validate_peer(
                    document["checks"]["peer"], document["pci"], document["peer"]
                )
        except (ValueError, KeyError, TypeError) as error:
            raise HostError(
                f"Saved qualification lacks valid worker evidence: {error}"
            ) from error
    return document


def show(pci: str, root: Path = ROOT) -> dict:
    pci = normalize_bdf(pci)
    document = load(Path(root) / pci / "latest.json")
    if document.get("pci") != pci:
        raise HostError("Saved qualification belongs to a different PCI device")
    return document
