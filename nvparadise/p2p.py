"""Explicit CMP P2P opt-in and per-direction CUDA integrity qualification."""

from __future__ import annotations

import datetime as dt
import json
import math
from importlib import resources
from pathlib import Path

from . import cmp_driver as driver
from . import operations
from .files import atomic_write, read_json, write_json
from .host import (
    HostError,
    _is_verified_nvidia_persistenced,
    boot_id,
    cmp_devices,
    gpu_client_processes,
    require_secure_boot_disabled,
    run,
)

RESULT = Path("/var/lib/nvparadise/p2p-verification.json")


def eligible() -> list[str]:
    return sorted(item["pci"] for item in cmp_devices() if item["device"] == "2082")


def _options() -> list[str]:
    return [
        line.strip()
        for line in run(["modprobe", "--showconfig"]).stdout.splitlines()
        if driver.PARAMETER in line or "NVParadiseP2P=" in line
    ]


@operations.staged("Updating P2P setting", animation="p2p")
def set_enabled(enabled: bool, paths: driver.DriverPaths = driver.PATHS) -> dict:
    driver.preflight(paths)
    driver.recover(paths)
    state = driver.load_state(paths)
    if enabled:
        if state.get("profile", "cmp170hx") != "cmp170hx":
            raise HostError(
                "P2P is available only in the maintained CMP 170HX driver profile"
            )
        cards = eligible()
        if len(cards) < 2:
            raise HostError(
                "CMP P2P requires at least two supported CMP 170HX 10 GB GPUs"
            )
        if not state["kernels"]:
            raise HostError(
                "install the maintained driver first: nvparadise driver install"
            )
        report = driver.status(paths)
        if report["changed_files"]:
            raise HostError(
                "repair the modified driver installation before enabling P2P"
            )
        missing = set(driver.boot_kernels()) - set(state["kernels"])
        if missing:
            raise HostError(
                "install the maintained driver for all boot kernels first: "
                + ", ".join(sorted(missing))
            )
        require_secure_boot_disabled()
    elif not state.get("p2p") and not paths.p2p_config.exists():
        return {"status": "p2p-disabled", "setting": "CMP P2P is already disabled"}
    own_line = f"options nvidia {driver.PARAMETER}=1"
    matching_options = _options()
    if len(matching_options) > 1 or (
        matching_options and str(paths.p2p_config) not in state["files"]
    ):
        raise HostError("P2P options already exist outside this managed setting")
    if any(line != own_line for line in matching_options):
        raise HostError(
            "another P2P module option exists; reconcile it before using NVParadise controls"
        )
    state["p2p"] = enabled
    state["p2p_boot_id"] = boot_id()
    payload = (
        "# Managed by NVParadise; affects supported CMP 170HX 10 GB cards only.\n"
        + own_line
        + "\n"
    ).encode()

    def verify():
        if _options() != ([own_line] if enabled else []):
            raise HostError("P2P module configuration readback failed")

    driver.commit(
        {paths.p2p_config: (payload, 0o644) if enabled else None},
        state,
        sorted(state["kernels"]),
        paths,
        verify=verify,
    )
    return {
        "status": "p2p-enabled" if enabled else "p2p-disabled",
        "setting": "Enabled for next cold boot"
        if enabled
        else "Disabled for next cold boot",
        "reboot_required": True,
        "next": (
            "Power off and on, then run nvparadise p2p verify."
            if enabled
            else "Power off and on to disable P2P."
        ),
    }


def live_enabled() -> bool:
    return driver.module_option_live(driver.PARAMETER, "NVParadiseP2P")


def status(
    paths: driver.DriverPaths = driver.PATHS, result_path: Path = RESULT
) -> dict:
    state = driver.load_state(paths)
    cards = eligible()
    report = driver.status(paths)
    previous = read_json(result_path, {})
    observed = "Not verified for this boot and driver"
    if (
        isinstance(previous, dict)
        and previous.get("boot_id") == boot_id()
        and previous.get("bundle_id") == state.get("bundle_id")
        and previous.get("cards") == cards
        and previous.get("passed") is True
        and live_enabled()
        and not report["reboot_required"]
        and not report["changed_files"]
        and not report["pending_recovery"]
    ):
        observed = "Last CUDA transfer verification passed this boot: " + previous.get(
            "time", "unknown time"
        )
    if state.get("p2p_boot_id") == boot_id() and state.get("p2p") != live_enabled():
        observed = "Awaiting cold boot to apply the changed setting"
    return {
        "status": "p2p-status",
        "setting": "Enabled for boot" if state.get("p2p") else "Disabled for boot",
        "observed": observed,
        "live_enabled": live_enabled(),
        "cards": cards,
        "pending_recovery": report["pending_recovery"],
        "reboot_required": report["reboot_required"]
        or bool(state.get("p2p")) != live_enabled(),
        "changed_files": report["changed_files"],
        "next": "Run nvparadise p2p verify to test transfers.",
    }


def verify(
    paths: driver.DriverPaths = driver.PATHS, result_path: Path = RESULT
) -> dict:
    driver.preflight(paths)
    report = driver.status(paths)
    state = driver.load_state(paths)
    if state.get("profile", "cmp170hx") != "cmp170hx":
        raise HostError("P2P verification requires the CMP 170HX driver profile")
    if (
        report["pending_recovery"]
        or report["changed_files"]
        or report["reboot_required"]
    ):
        raise HostError(
            "the maintained driver must be intact, recovered, and running before P2P verification"
        )
    if not state.get("p2p") or not live_enabled():
        raise HostError("enable CMP P2P and cold boot before verification")
    cards = eligible()
    if len(cards) < 2:
        raise HostError(
            "P2P verification requires at least two supported CMP 170HX 10 GB GPUs"
        )
    workloads = [
        item
        for item in gpu_client_processes()
        if not _is_verified_nvidia_persistenced(
            Path("/proc") / str(item["pid"]), str(item.get("command", ""))
        )
    ]
    if workloads:
        raise HostError("stop GPU workloads before P2P verification")
    source = resources.files("nvparadise").joinpath("assets/p2p_probe.c").read_bytes()
    cache = paths.cache / "p2p-probe"
    driver.mkdir(cache)
    source_path, executable = cache / "probe.c", cache / "probe"
    driver.trusted(source_path)
    driver.trusted(executable)
    atomic_write(source_path, source)
    # Rebuild each invocation: never trust a stale cached executable.
    run(
        [
            "gcc",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(source_path),
            "-ldl",
            "-o",
            str(executable),
        ]
    )
    results = []
    for source_pci in cards:
        for target_pci in cards:
            if source_pci == target_pci:
                continue
            try:
                with operations.stage(
                    f"Testing {source_pci} → {target_pci}", animation="p2p"
                ):
                    completed = run(
                        [str(executable), source_pci, target_pci],
                        timeout=120,
                        check=False,
                    )
                    item = json.loads(completed.stdout)
                    if not isinstance(item, dict):
                        raise ValueError("probe did not return an object")
                    item["returncode"] = completed.returncode
                    item["passed"] = (
                        completed.returncode == 0
                        and item.get("passed") is True
                        and item.get("protocol") == 2
                        and item.get("stage") == "complete"
                        and type(item.get("cuda_error")) is int
                        and item["cuda_error"] == 0
                        and item.get("bytes") == 16 * 1024 * 1024
                        and type(item.get("copy_gbps")) in {int, float}
                        and math.isfinite(item["copy_gbps"])
                        and item["copy_gbps"] > 0
                        and item.get("sm_reads_verified") is True
                        and item.get("sm_writes_verified") is True
                    )
            except (HostError, ValueError, OverflowError) as error:
                item = {"passed": False, "stage": str(error)}
            item.update({"source": source_pci, "target": target_pci})
            results.append(item)
            # A timed-out or faulty path may leave a sick GPU; stop immediately.
            if not item["passed"]:
                break
        if results and not results[-1]["passed"]:
            break
    passed = len(results) == len(cards) * (len(cards) - 1) and all(
        item["passed"] for item in results
    )
    document = {
        "status": "p2p-verification",
        "schema": "nvparadise.p2p-verification.v1",
        "passed": passed,
        "cards": cards,
        "pairs": results,
        "boot_id": boot_id(),
        "bundle_id": state.get("bundle_id"),
        "time": dt.datetime.now(dt.timezone.utc).isoformat(),
        "next": (
            "All GPU transfer directions passed."
            if passed
            else "Transfer test failed. Disable P2P and power off and on."
        ),
    }
    driver.trusted(result_path)
    write_json(result_path, document, mode=0o644)
    return document
