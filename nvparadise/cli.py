from __future__ import annotations

import argparse
import copy
import datetime as dt
import os
import re
import shlex
import signal
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Mapping, TextIO

from . import (
    __version__,
    benchmark,
    cmp100,
    cmp100_100,
    cmp_driver,
    common_control,
    ecc,
    efi,
    fbr_tuning,
    host_transfer,
    linkcheck,
    operations,
    overview,
    p2p,
    qualification,
    rig_unlock,
    tensor,
    unlocks,
    workflow,
)
from .branding import print_banner
from .branding import print_result as _print
from .bundle import BundleError, install_embedded_runtime, validate_runtime
from .cmp_profiles import CMP_BY_KEY, select_profile
from .console import screen
from .console.menu import interactive_argv
from .console.parser import build_parser as build_command_parser
from .console.parser import is_readonly_action
from .constants import (
    AUTO_TUNE_FALLBACK_TARGETS,
    AUTO_TUNE_MAX,
    AUTO_TUNE_START,
    AUTO_TUNE_TARGETS,
    DEFAULT_SYSCTL_PATH,
    REBOOT_REQUIRED,
    TARGETS,
)
from .dsov import access_dsov_rir, validate_stock_dsov_boundary
from .files import FileError, atomic_write, read_json, sha256_file, write_json
from .host import (
    HostError,
    arm_target,
    boot_id,
    cmp_devices,
    cmp_install_dir,
    configure_hugepages,
    current_hugepages,
    current_sm_report,
    driverless_status,
    effective_install_hook,
    embedded_cmpunlocker_checkout,
    embedded_cmpunlocker_info,
    install_cmpunlocker,
    iommu_translated,
    live_cuda_sm_counts,
    loaded_gpu_modules,
    missing_cmp_build_tools,
    normalize_bdf,
    operation_lock,
    read_driverless_registers,
    require_no_gpu_workloads,
    require_root,
    restore_driver_stack,
    run,
    save_backup,
    select_supported_devices,
    topology_boot_failure,
    topology_boot_receipt,
    topology_boot_succeeded,
    transition_to_driverless,
    validate_cmp_install,
    validate_managed_paths,
    validate_reference_die,
    verify_effective_hook,
    watch_gpu_workload_exclusivity,
)
from .recovery import native_baseline_hold
from .stress import StressError, discover_jetski_workload, run_stress
from .topology import (
    TopologyError,
    animate_topology,
    topology_model,
    tuning_topology_model,
)


def _candidate_roots() -> tuple[Path, ...]:
    executable = Path(sys.argv[0]).resolve().parent
    module_root = Path(__file__).resolve().parent
    candidates = (
        executable,
        executable.parent,
        executable.parent.parent,
        module_root.parent,
        module_root.parent.parent,
        Path("/usr/local/share/nvparadise"),
        Path("/usr/share/nvparadise"),
    )
    return tuple(dict.fromkeys(candidates))


def _default_cmp_checkout() -> Path:
    candidates = tuple(root / "cmpunlocker" for root in _candidate_roots())
    return next(
        (path for path in candidates if (path / "install.sh").is_file()), candidates[0]
    )


@contextmanager
def _progress(
    message: str,
    *,
    stream: TextIO | None = None,
    interval_seconds: float = 0.12,
    animation: str | None = None,
    transient: bool = False,
) -> Iterator[None]:
    """Use the same console-only progress in CLI and menu actions."""
    with (
        operations.session(),
        operations.stage(
            message,
            animation=animation,
            stream=stream,
            interval_seconds=interval_seconds,
            transient=transient,
        ),
    ):
        yield


def _state_document(path: Path) -> dict:
    state = read_json(path, {})
    if state is None:
        return {}
    if not isinstance(state, dict):
        raise HostError(f"NVParadise state is not a JSON object: {path}")
    return state


def _state_pcis(state: dict) -> list[str]:
    devices = state.get("devices")
    if isinstance(devices, list):
        pcis = [
            entry.get("pci")
            for entry in devices
            if isinstance(entry, dict) and isinstance(entry.get("pci"), str)
        ]
        if pcis:
            return pcis
    pcis = state.get("pcis")
    if isinstance(pcis, list) and all(isinstance(pci, str) for pci in pcis):
        return pcis
    pci = state.get("pci")
    return [pci] if isinstance(pci, str) else []


def _state_devices(state: dict) -> list[dict]:
    devices = state.get("devices")
    if not isinstance(devices, list):
        return []
    return [entry for entry in devices if isinstance(entry, dict)]


def _configured_pcis(state: dict) -> list[str]:
    return select_supported_devices(_state_pcis(state) or None)


def _device_target(state: dict, pci: str, explicit: int | None = None) -> int | None:
    if explicit is not None:
        return explicit
    for entry in _state_devices(state):
        if entry.get("pci") == pci:
            target = entry.get("target_sm")
            if isinstance(target, int):
                return target
    target = state.get("target_sm")
    return target if isinstance(target, int) else None


def _device_targets(state: dict, bdfs: list[str]) -> dict[str, int]:
    """Return a complete per-device target map, including legacy uniform state."""
    targets: dict[str, int] = {}
    raw_targets = state.get("targets_by_pci")
    if isinstance(raw_targets, dict):
        for bdf in bdfs:
            value = raw_targets.get(bdf)
            if (
                isinstance(value, int)
                and not isinstance(value, bool)
                and value in TARGETS
            ):
                targets[bdf] = value
    for bdf in bdfs:
        value = _device_target(state, bdf)
        if value in TARGETS:
            targets.setdefault(bdf, value)
    return targets if set(targets) == set(bdfs) else {}


def _require_configured_pcis(state: dict, bdfs: list[str]) -> None:
    configured = set(_state_pcis(state))
    missing = [bdf for bdf in bdfs if bdf not in configured]
    if missing:
        raise HostError(
            "GPU was not validated by setup: "
            f"{', '.join(missing)}; run nvparadise start for the complete selection first"
        )


def _confirm_interactive(phrase: str | None, explanation: str) -> bool:
    print("\n" + operations.safe_text(explanation), file=sys.stderr)
    try:
        prompt = f"Type {phrase} to continue: " if phrase else "Continue? [y/N] "
        answer = input(prompt)
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.", file=sys.stderr)
        return False
    accepted = (
        answer.strip() == phrase
        if phrase is not None
        else answer.strip().lower() in {"y", "yes"}
    )
    if not accepted:
        print("Cancelled.", file=sys.stderr)
        return False
    return True


def command_overview(args: argparse.Namespace) -> int:
    document = overview.inspect(args.pci)
    document["detailed"] = getattr(args, "details", False)
    _print(document)
    return 2 if document.get("errors") else 0


def command_common(args: argparse.Namespace) -> int:
    preview = common_control.plan(args.command, args.pci)
    if not _confirm_interactive(None, common_control.describe(preview)):
        return 0
    with operation_lock(), _progress("Preparing GPU configuration"):
        document = common_control.apply(preview)
    _print(document)
    return (
        REBOOT_REQUIRED
        if document.get("reboot_required", bool(document.get("next")))
        else 0
    )


def command_workflow(args: argparse.Namespace) -> int:
    action = args.workflow_action
    if action == "status":
        document = workflow.status(args.pci)
    elif action == "start":
        require_root()
        with operation_lock():
            document = workflow.start(args.pci, new=args.new)
    else:
        preview = workflow.status(args.pci)
        if preview.get("blockers") or preview.get("next_action") in {
            "blocked",
            "complete",
        }:
            _print(preview)
            return 2 if preview.get("blockers") else 0
        step = preview.get("next_action")
        if step not in {"baseline", "apply", "after", "verify_boot", "reconcile"}:
            raise HostError(
                "The saved workflow has an unknown next action; inspect its status before continuing"
            )
        if (
            not isinstance(preview.get("confirmation_token"), str)
            or not preview["confirmation_token"]
        ):
            raise HostError(
                "The workflow preview is incomplete; inspect its status before continuing"
            )
        explanations = {
            "baseline": "Run the baseline benchmark on this GPU? Stop GPU workloads first.",
            "apply": "Apply the saved unlock configuration? Boot images will be rebuilt; a full power cycle is required.",
            "after": "Run the after benchmark and compare it with this workflow's baseline? Stop GPU workloads first.",
        }
        if step in explanations:
            _print(preview)
            explanation = explanations[step]
            if step == "apply" and preview.get("kind") == "cmp":
                explanation += " The maintained NVIDIA driver is shared by all GPUs and boot kernels on this host."
            if not args.yes and not _confirm_interactive(None, explanation):
                return 0
        require_root()
        with operation_lock():
            label = {
                "baseline": "Recording baseline",
                "apply": "Preparing unlock",
                "after": "Measuring current configuration",
                "verify_boot": "Checking boot progress",
            }.get(step, "Checking saved workflow")
            with _progress(
                label, animation="tensor" if preview.get("kind") == "tensor" else None
            ):
                document = workflow.resume(
                    args.pci, expected_token=preview.get("confirmation_token")
                )
    document["detailed"] = getattr(args, "details", False)
    _print(document)
    if document.get("blockers") or document.get("errors"):
        return 2
    return REBOOT_REQUIRED if document.get("reboot_required") else 0


def command_tensor(args: argparse.Namespace) -> int:
    if args.tensor_action == "status":
        document = tensor.status(args.pci, args.gpu)
        _print(document)
        return 2 if document["pending_recovery"] else 0
    missing = []
    if args.tensor_action == "enable" and not args.gpu:
        missing.append("--gpu")
    if not args.pci:
        missing.append("--pci")
    if missing:
        example = (
            "sudo nvparadise tensor enable --gpu rtx3070 --pci 0000:01:00.0"
            if args.tensor_action == "enable"
            else "sudo nvparadise tensor disable --pci 0000:01:00.0"
        )
        raise HostError(
            f"tensor {args.tensor_action} requires {' and '.join(missing)}.\nExample: {example}"
        )
    pci = normalize_bdf(args.pci)
    if args.tensor_action == "enable":
        device = tensor.select_device(args.gpu, pci)
        explanation = (
            f"Enable Tensor Core unlock for {device['name']} at {pci}?\n"
            "This changes boot settings. A full power cycle is required."
        )
    else:
        if args.gpu:
            card = tensor.load_state()["cards"].get(pci)
            if card and card["profile"] != args.gpu:
                raise HostError(
                    "the selected GPU profile does not match the configured card"
                )
        explanation = (
            f"Disable NVParadise Tensor Core unlock for {pci}? "
            "Boot images will be rebuilt. A full power cycle clears the live unlock."
        )
    if not _confirm_interactive(None, explanation):
        return 0
    with operation_lock():
        with _progress("Preparing Tensor unlock", animation="tensor"):
            document = (
                tensor.enable(args.gpu, pci)
                if args.tensor_action == "enable"
                else tensor.disable(pci)
            )
    _print(document)
    if document.get("changed") is False:
        return 0
    return REBOOT_REQUIRED if document.get("next") else 0


def command_efi(args: argparse.Namespace) -> int:
    if args.efi_action == "status":
        document = efi.catalog()
    elif args.efi_action == "prepare":
        options = {
            "experimental": args.experimental,
            "platform_profile": args.platform_profile,
        }
        if args.dry_run:
            document = efi.plan(args.destination, args.pci, **options)
        else:
            with _progress("Verifying and preparing EFI boot files"):
                document = efi.prepare(
                    args.destination, args.pci, package=args.package, **options
                )
    elif args.efi_action == "verify":
        document = efi.verify(args.destination)
    else:
        document = efi.remove(args.destination)
    _print(document)
    return 2 if document.get("blockers") else 0


def command_qualify(args: argparse.Namespace) -> int:
    if args.qualification_action == "inspect":
        document = qualification.inspect()
    elif args.qualification_action == "show":
        document = qualification.show(args.pci, root=args.results_dir)
    else:
        with (
            operation_lock(),
            _progress("Running GPU memory and requested correctness checks"),
        ):
            document = qualification.run(
                args.pci,
                peer=args.peer,
                torch=args.torch,
                torch_python=args.torch_python,
                repeats=args.repeats,
                timeout=args.timeout,
                root=args.results_dir,
            )
    _print(document)
    return (
        0
        if args.qualification_action == "inspect" or document.get("passed") is True
        else 2
    )


def command_libraries(args: argparse.Namespace) -> int:
    from . import userspace

    if args.library_action == "list":
        document = userspace.catalog()
    elif args.library_action == "prepare":
        with _progress("Preparing a verified local NVIDIA library"):
            document = userspace.prepare(
                args.feature,
                args.source,
                args.destination,
                driver_version=args.driver_version,
            )
    else:
        document = getattr(userspace, args.library_action)(args.destination)
    _print(document)
    return 2 if document.get("blockers") or document.get("verified") is False else 0


def command_links(args: argparse.Namespace) -> int:
    if args.link_action == "inspect":
        document = linkcheck.inspect()
    elif args.link_action == "show":
        document = linkcheck.show(args.pci, root=args.results_dir)
    elif args.link_action == "bandwidth":
        with operation_lock(), _progress("Measuring host transfer bandwidth"):
            document = host_transfer.measure(args.pci)
    else:
        with (
            operation_lock(),
            _progress("Checking direct peer reads, writes and copies"),
        ):
            document = linkcheck.run(
                args.pci, args.peer, timeout=args.timeout, root=args.results_dir
            )
    _print(document)
    return 0 if args.link_action == "inspect" or document.get("passed") is True else 2


def command_tuning(args: argparse.Namespace) -> int:
    action = args.tuning_action
    if args.tuning_tool == "cmp100-100":
        return _command_tuning_cmp100_100(args)
    if args.tuning_tool == "v100":
        adapter = fbr_tuning
        options = {
            "sprint": getattr(args, "sprint", False),
            "dry_run": getattr(args, "dry_run", False),
        }
    else:
        from . import tune170

        adapter = tune170
        options = {
            key: getattr(args, key)
            for key in (
                "offset",
                "clock",
                "power",
                "ndiv",
                "timings",
                "sweeps",
                "timeout",
            )
            if hasattr(args, key)
        }
    if action not in {
        "prepare",
        "status",
        "preflight",
        "mclk-status",
        "snapshot-stock",
    } and not getattr(args, "dry_run", False):
        if not args.yes and not _confirm_interactive(
            None,
            f"Run {args.tuning_tool} {action} on GPU {args.pci}? "
            "Clock and memory settings can affect data correctness. Hardware qualification is pending.",
        ):
            return 0
    with operation_lock(), _progress(f"Running {args.tuning_tool} {action}"):
        if action == "prepare":
            document = adapter.prepare()
        elif args.tuning_tool == "v100":
            document = adapter.execute(action, args.pci, **options)
        else:
            document = adapter.execute(action, gpu=args.pci, **options)
    _print(document)
    if document.get("passed") is True:
        return 0
    if document.get("interrupted"):
        return 130
    returncode = document.get("returncode")
    return returncode if returncode in (2, 3, 4) else 1


def _command_tuning_cmp100_100(args: argparse.Namespace) -> int:
    action = args.tuning_action
    if action in {"apply", "install-boot", "uninstall-boot"} and not args.yes:
        scope = f"GPU {args.pci}" if args.pci else "every detected CMP 100-100"
        explanation = (
            f"Initialize the CMP 100-100 memory on {scope}? Selected cards are "
            "reset and rebound, so stop GPU workloads first. The PCIe link stays "
            "Gen1 x1. Hardware qualification is pending."
            if action == "apply"
            else "Install the managed boot entry that runs the CMP 100-100 unlock at boot?"
            if action == "install-boot"
            else "Remove the managed CMP 100-100 boot entry?"
        )
        if not _confirm_interactive(None, explanation):
            return 0
    with operation_lock(), _progress(f"Running cmp100-100 {action}"):
        document = (
            cmp100_100.prepare()
            if action == "prepare"
            else cmp100_100.execute(action, getattr(args, "pci", None))
        )
    _print(document)
    if document.get("passed") is True:
        return 0
    if document.get("interrupted"):
        return 130
    return 1


def command_pcie(args: argparse.Namespace) -> int:
    from . import pcie

    if args.pcie_action == "status":
        document = pcie.status()
    else:
        if not args.yes and not _confirm_interactive(
            None,
            f"{args.pcie_action.capitalize()} experimental CMP50 PLX Gen2 retraining? "
            "Boot images will be rebuilt and a full power cycle is required.",
        ):
            return 0
        with operation_lock(), _progress("Updating CMP50 PLX Gen2 setting"):
            document = pcie.set_enabled(args.pcie_action == "enable")
    _print(document)
    return REBOOT_REQUIRED if document.get("reboot_required") else 0


def command_benchmark(args: argparse.Namespace) -> int:
    if args.benchmark_action == "compare":
        document = benchmark.saved_comparison(
            args.pci, mode=args.mode, profile=args.gpu
        )
    else:
        with operation_lock():
            with _progress("Running Tensor benchmark", animation="tensor"):
                document = benchmark.measure(
                    args.benchmark_action, args.pci, args.gpu, mode=args.mode
                )
    _print(document)
    return (
        0
        if document.get("passed", True)
        and document.get("comparison", {}).get("comparable", True)
        else 2
    )


def command_driver(args: argparse.Namespace) -> int:
    if args.gpu and args.driver_action != "install":
        raise HostError(
            "--gpu selects an install profile; status and rollback apply to the system-wide driver"
        )
    if args.driver_action == "status":
        document = cmp_driver.status()
        _print(document)
        return 2 if document["pending_recovery"] or document["changed_files"] else 0
    profile = select_profile(args.gpu) if args.driver_action == "install" else None
    explanation = (
        f"Build the maintained {CMP_BY_KEY[profile].name} driver from bundled source for installed boot kernels? "
        "This stages modules and rebuilds boot images. A full power cycle is required."
        if args.driver_action == "install"
        else "Restore the driver files and configuration saved before NVParadise took over? A full power cycle is required."
    )
    if not _confirm_interactive(None, explanation):
        return 0
    with operation_lock():
        with _progress("Preparing CMP driver", animation="driver"):
            document = (
                cmp_driver.install(profile=profile)
                if args.driver_action == "install"
                else cmp_driver.rollback()
            )
    _print(document)
    return REBOOT_REQUIRED if document.get("next") else 0


def command_supported(args: argparse.Namespace) -> int:
    _print(unlocks.catalog(include_all=args.all))
    return 0


START_WARNING = (
    "WARNING: Stop all GPU workloads first; NVParadise refuses to run "
    "while another process uses the GPU. It will unload the GPU "
    "driver and—only on an eligible CMP 170HX 10 GB with closed DSOV—"
    "program permanent one-way repair records. Power loss during programming "
    "may leave a partial state. It will then continue automatic SM tuning "
    "with 10-minute reliability tests and required full power cycles. This "
    "is the only confirmation for the complete automatic process."
)
UNLOCK_AND_TUNE_PROMPT = (
    "Stage the listed unlocks now and finish with SM tuning after the power cycle?\n"
    "Step 1, now: build and stage the maintained driver and boot settings. A full "
    "power cycle is required.\n"
    "Step 2, after the power cycle: run this same command again.\n"
)
# The CMP 170HX SM-tuning confirmation given with the unlock plan stays valid
# for the power cycle that separates the two steps, for a limited time.
TUNING_CONSENT_PATH = Path("/var/lib/nvparadise/unlock-all.json")
TUNING_CONSENT_DAYS = 14
_TUNING_SCOPE = "cmp170hx-sm-tuning"


def _cmp170_devices(preview: dict) -> list[dict]:
    return sorted(
        (
            {
                "pci": row["pci"],
                "device": row["device"],
                "subsystem": row.get("subsystem", "unknown"),
            }
            for row in preview["devices"]
            if row["action"] == "cmp" and row["device"] == "2082"
        ),
        key=lambda item: item["pci"],
    )


def _record_tuning_consent(preview: dict) -> None:
    write_json(
        TUNING_CONSENT_PATH,
        {
            "schema": 1,
            "scope": _TUNING_SCOPE,
            "consented_utc": dt.datetime.now(dt.timezone.utc).isoformat(
                timespec="seconds"
            ),
            "devices": _cmp170_devices(preview),
        },
    )


def _clear_tuning_consent() -> None:
    try:
        TUNING_CONSENT_PATH.unlink()
    except FileNotFoundError:
        pass


def _tuning_consent_valid(preview: dict) -> bool:
    """True only for a recent confirmation covering exactly these 170HX cards."""
    try:
        record = read_json(TUNING_CONSENT_PATH, None)
        given = dt.datetime.fromisoformat(record["consented_utc"])
    except (FileError, OSError, ValueError, KeyError, TypeError):
        return False
    if (
        not isinstance(record, dict)
        or record.get("schema") != 1
        or record.get("scope") != _TUNING_SCOPE
        or given.tzinfo is None
    ):
        return False
    age = dt.datetime.now(dt.timezone.utc) - given
    return dt.timedelta(0) <= age <= dt.timedelta(
        days=TUNING_CONSENT_DAYS
    ) and record.get("devices") == _cmp170_devices(preview)


def _route_unlock(parser: argparse.ArgumentParser, args: argparse.Namespace):
    """Choose the next step of ``unlock --all`` for a rig with a CMP 170HX.

    Returns None to stage the unlocks, an exit code once a step has been
    reported, or "tune"/"consented" to continue with SM tuning. A dry run
    previews the due step instead of continuing into it.
    """
    preview = (
        rig_unlock.plan(enable_ecc=True)
        if getattr(args, "ecc", False)
        else rig_unlock.plan()
    )
    if preview["cmp_profile"] != "cmp170hx" or preview["blockers"]:
        return None
    try:
        state = _state_document(parser.parse_args(["start"]).state_path)
    except (FileError, OSError):
        # A non-root preview cannot read the root-owned tuning state; route as
        # if no campaign existed. ``start`` re-reads and validates it.
        state = {}
    armed = state.get("auto_tune")
    phase = rig_unlock.tuning_phase(
        cmp_driver.status(),
        armed,
        preview,
        booted_since_armed=rig_unlock.campaign_booted(state, boot_id()),
    )
    if phase == rig_unlock.STAGE:
        return None
    if phase == rig_unlock.TUNE:
        consented = _tuning_consent_valid(preview)
        if not getattr(args, "dry_run", False):
            return "consented" if consented else "tune"
        for row in preview["devices"]:
            if row["action"] == "cmp":
                row["reason"] = "Maintained driver is staged"
        preview["status"] = "rig-unlock-dry-run"
        preview["sm_tuning"] = (
            "Would continue with SM tuning on the confirmation recorded with the "
            "unlock plan"
            if consented
            else "Would continue with SM tuning; start asks for its own confirmation"
        )
        preview["notes"] = ["Dry run: nothing was changed or measured."]
        _print(preview)
        return 0
    complete = phase == rig_unlock.COMPLETE
    for row in preview["devices"]:
        if row["action"] == "cmp":
            row["reason"] = (
                "Unlocked and SM tuned" if complete else "Maintained driver is staged"
            )
    preview["status"] = "rig-unlock-status"
    if complete:
        if not getattr(args, "dry_run", False):
            _clear_tuning_consent()
        preview["sm_tuning"] = "Complete"
        preview["notes"] = ["Run a benchmark to check performance."]
        _print(preview)
        return 0
    preview["sm_tuning"] = (
        "Waiting for the power cycle that applies the armed SM topology"
        if isinstance(armed, dict)
        else "Waiting for the power cycle that loads the maintained driver"
    )
    preview["notes"] = [
        "Fully power off and wait until the GPU has lost power, then restore "
        "power; a warm reboot is not enough.",
        "Then run this same command again: SM tuning continues automatically.",
    ]
    _print(preview)
    return REBOOT_REQUIRED


def command_unlock(args: argparse.Namespace) -> int:
    preview = (
        rig_unlock.plan(enable_ecc=True)
        if getattr(args, "ecc", False)
        else rig_unlock.plan()
    )
    _print(preview)
    if preview["blockers"]:
        return 2
    if args.dry_run or not (
        preview["tensor_targets"]
        or preview["cmp_profile"]
        or preview.get("cmp100_targets")
    ):
        return 0
    tuning = bool(preview.get("sm_tuning"))
    if not args.yes and not _confirm_interactive(
        None,
        UNLOCK_AND_TUNE_PROMPT + START_WARNING
        if tuning
        else "Apply the listed unlocks? A full power cycle is required.",
    ):
        return 0
    with operation_lock():
        with _progress("Preparing GPU unlocks"):
            document = rig_unlock.apply(preview)
    _print(document)
    if document["failed"]:
        return 2
    if tuning:
        _record_tuning_consent(preview)
    return REBOOT_REQUIRED if document["reboot_required"] else 0


def command_cmp100(args: argparse.Namespace) -> int:
    action = args.cmp100_action
    if action == "status":
        report = cmp100.status()
        _print(report)
        return 2 if report["pending_recovery"] or report["changed_files"] else 0
    message = {
        "enable": f"Stage CMP 100-210 Tensor and PCIe mode {args.pcie} for the next cold boot? Requires NVIDIA 550.163.01 and matching firmware. This model still needs hardware validation.",
        "disable": "Remove the CMP100 boot service and restore its original firmware files? A cold boot clears the live unlock.",
        "recover": "Restore known CMP100 firmware and clear the interrupted-run marker after a cold boot? No live GPU reset or unlock is attempted.",
    }[action]
    if not args.yes and not _confirm_interactive(None, message):
        return 0
    with operation_lock(), _progress("Preparing CMP 100-210", animation="tensor"):
        report = (
            cmp100.enable(args.pcie)
            if action == "enable"
            else cmp100.disable()
            if action == "disable"
            else cmp100.recover_hardware()
        )
    _print(report)
    if action == "recover" or report.get("changed") is False:
        return 0
    return REBOOT_REQUIRED


def command_ecc(args: argparse.Namespace) -> int:
    action = args.ecc_action
    if action == "status":
        with _progress(
            "Checking current and pending modes", animation="ecc", transient=True
        ):
            report = ecc.status()
        _print(report)
        return 2 if report["pending_recovery"] or report["changed_files"] else 0
    if action == "enable" and not ecc.eligible():
        raise HostError("ECC requires a maintained CMP 170HX 10 GB (2082) GPU")
    if not args.yes and not _confirm_interactive(
        None,
        f"{action.capitalize()} ECC for supported CMP170 cards? "
        + ("Installs the CMP driver if needed. " if action == "enable" else "")
        + "A full power cycle is required. Correction has not been tested.",
    ):
        return 0
    with operation_lock(), _progress("Preparing ECC", animation="ecc"):
        if action == "enable" and not ecc.available():
            cmp_driver.install(profile="cmp170hx")
        report = ecc.set_enabled(action == "enable")
    _print(report)
    return REBOOT_REQUIRED if report.get("next") else 0


def command_p2p(args: argparse.Namespace) -> int:
    action = args.p2p_action
    if action == "status":
        document = p2p.status()
        _print(document)
        return 2 if document["pending_recovery"] or document["changed_files"] else 0
    if action == "enable" and len(p2p.eligible()) < 2:
        raise HostError("P2P needs at least two supported CMP 170HX 10 GB cards")
    explanations = {
        "enable": "Enable P2P for supported CMP170 cards? Installs the CMP driver if needed. Power off and on, then verify transfers.",
        "disable": "Disable CMP P2P at the next cold boot? Memory and SM unlock settings are retained.",
        "verify": "Test GPU-to-GPU data integrity in both directions for every eligible pair? "
        "Stop GPU workloads first. A failed path will stop the verification.",
    }
    if not _confirm_interactive(None, explanations[action]):
        return 0
    with operation_lock():
        with _progress(
            "Preparing P2P" if action != "verify" else "Testing GPU transfers",
            animation="p2p",
        ):
            if action == "enable":
                report = cmp_driver.status()
                embedded = embedded_cmpunlocker_info()
                if (
                    not report["kernels"]
                    or report["changed_files"]
                    or report["pending_recovery"]
                    or (embedded and report["bundle_id"] != embedded["bundle_id"])
                    or set(cmp_driver.boot_kernels()) - set(report["kernels"])
                ):
                    cmp_driver.install()
                document = p2p.set_enabled(True)
            elif action == "disable":
                document = p2p.set_enabled(False)
            else:
                document = p2p.verify()
    _print(document)
    if action == "verify":
        return 0 if document["passed"] else 2
    return REBOOT_REQUIRED if document.get("next") else 0


def _risk_gate(args: argparse.Namespace, target: int) -> None:
    if not args.safety_confirmed:
        raise HostError(
            "the required die-specific safety confirmation was not completed; "
            "candidate profiles are limited to the documented 10de:2082 reference boundary"
        )


def _install_or_validate_cmp(args: argparse.Namespace) -> dict:
    checkout = embedded_cmpunlocker_checkout() or args.cmpunlocker_checkout
    maintained = (checkout / "driver/manifest.json").is_file()
    if maintained:
        report = cmp_driver.status()
        if report.get("profile") not in {None, "cmp170hx"}:
            raise HostError("CMP 170HX SM tuning requires the CMP 170HX driver profile")
        if report["pending_recovery"]:
            raise HostError(
                "driver recovery is pending; complete nvparadise driver rollback before topology tuning"
            )
        if report["changed_files"]:
            raise HostError(
                "managed driver files changed externally; resolve the driver status errors before topology tuning"
            )
    expected_source_id = (
        checkout.name
        if len(checkout.name) == 64
        and all(character in "0123456789abcdef" for character in checkout.name)
        else None
    )
    try:
        installed = validate_cmp_install()
    except HostError as error:
        print(
            f"cmpunlocker needs a running-kernel rebuild: {error}",
            file=sys.stderr,
        )
    else:
        if (
            expected_source_id is None
            or installed.get("nvparadise_source_id") == expected_source_id
        ):
            if maintained and cmp_driver.needs_reboot():
                raise cmp_driver.DriverRebootRequired(
                    "The maintained driver is staged but is not running. Fully power off and boot before continuing."
                )
            return installed
        current = installed.get("upstream")
        current_revision = (
            current.get("revision", "unknown")[:12]
            if isinstance(current, dict)
            else "untracked"
        )
        print(
            "A newer validated cmpunlocker bundle is embedded in NVParadise "
            f"(installed source: {current_revision}); rebuilding it for this kernel...",
            file=sys.stderr,
        )
    if expected_source_id is None:
        print(
            "Using the explicitly supplied cmpunlocker checkout because this source "
            "build has no embedded bundle.",
            file=sys.stderr,
        )
    else:
        print(
            "Repairing from the NVParadise cache or rebuilding if needed; a rebuild can take several minutes...",
            file=sys.stderr,
        )
    missing_tools = missing_cmp_build_tools()
    if missing_tools:
        if maintained:
            raise HostError(
                "install the missing CMP build prerequisites before continuing: "
                + ", ".join(missing_tools)
            )
        print(
            "Installing missing cmpunlocker build prerequisite"
            f"{'s' if len(missing_tools) != 1 else ''}: {', '.join(missing_tools)}...",
            file=sys.stderr,
        )
    install_cmpunlocker(checkout, "10gb")
    installed = validate_cmp_install()
    if maintained and cmp_driver.needs_reboot():
        raise cmp_driver.DriverRebootRequired(
            "The maintained driver was installed. Fully power off and boot before continuing tuning."
        )
    print("cmpunlocker modules are ready for the running kernel.", file=sys.stderr)
    return installed


def _save_dsov_provisioning_state(
    args: argparse.Namespace,
    receipts: list[dict],
    *,
    armed_boot_id: str | None,
) -> None:
    state = _state_document(args.state_path)
    state.update(
        {
            "schema": "nvparadise.state.v2",
            "dsov_provisioning": {
                "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "persistent": True,
                "irreversible": True,
                "armed_boot_id": armed_boot_id,
                "devices": receipts,
                "cold_boot_required": True,
            },
            "cold_boot_required": True,
        }
    )
    state.pop("forced_target_sm", None)
    state.pop("forced_utc", None)
    state.pop("last_stable_sm", None)
    for device in _state_devices(state):
        device["target_sm"] = None
        device["cold_boot_required"] = True
        device.pop("last_stable_sm", None)
        device.pop("last_stress_result", None)
    write_json(args.state_path, state)


def _managed_specs(args: argparse.Namespace) -> tuple[tuple[Path, str], ...]:
    return (
        (args.config_path, "Managed by NVParadise"),
        (args.service_path, "NVParadise pre-driver"),
        (DEFAULT_SYSCTL_PATH, "Managed by NVParadise"),
    )


def _validated_backups(
    args: argparse.Namespace, state: dict
) -> tuple[Path, dict[str, dict]]:
    backup_root_value = state.get("backup_root")
    backups = state.get("backups")
    if not isinstance(backup_root_value, str) or not isinstance(backups, dict):
        raise HostError("rollback metadata is missing or incomplete")
    backup_root = Path(backup_root_value)
    allowed_root = args.state_path.parent / "backups"
    try:
        allowed_resolved = allowed_root.resolve()
        backup_resolved = backup_root.resolve(strict=True)
        backup_resolved.relative_to(allowed_resolved)
    except (OSError, ValueError) as error:
        raise HostError(
            f"backup root is outside {allowed_root}: {backup_root}"
        ) from error
    if (
        backup_root != backup_resolved
        or backup_root.is_symlink()
        or not backup_root.is_dir()
    ):
        raise HostError(f"backup root is missing or unsafe: {backup_root}")

    expected = {str(path) for path, _marker in _managed_specs(args)}
    if set(backups) != expected:
        raise HostError("rollback metadata does not match the managed path allowlist")
    for original, entry in backups.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("existed"), bool):
            raise HostError(f"invalid backup record for {original}")
        if not entry["existed"]:
            if entry.get("backup") is not None or entry.get("sha256") is not None:
                raise HostError(f"unexpected backup data for absent path: {original}")
            continue
        backup_value = entry.get("backup")
        expected_hash = entry.get("sha256")
        if not isinstance(backup_value, str) or not isinstance(expected_hash, str):
            raise HostError(f"incomplete backup record for {original}")
        backup = Path(backup_value)
        if backup.parent != backup_root or backup.name != Path(original).name:
            raise HostError(
                f"backup path is outside the recorded backup root: {backup}"
            )
        if backup.is_symlink() or not backup.is_file():
            raise HostError(f"backup is missing or unsafe: {backup}")
        try:
            if backup.resolve(strict=True).parent != backup_resolved:
                raise HostError(f"backup path resolves outside its root: {backup}")
            if sha256_file(backup) != expected_hash:
                raise HostError(f"backup hash mismatch: {backup}")
        except OSError as error:
            raise HostError(f"cannot validate backup {backup}: {error}") from error
    return backup_root, backups


def _setup_backups(
    args: argparse.Namespace, previous_state: dict
) -> tuple[Path, dict[str, dict]]:
    if "backups" in previous_state or "backup_root" in previous_state:
        return _validated_backups(args, previous_state)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup_root = args.state_path.parent / "backups" / stamp
    backups = save_backup((path for path, _marker in _managed_specs(args)), backup_root)
    return backup_root, backups


def _driverless_preflight(
    bdfs: list[str],
) -> tuple[dict[str, dict[str, int]], list[dict]]:
    """Perform every read-only die/RIR check before any permanent write."""
    registers_by_pci: dict[str, dict[str, int]] = {}
    dsov_pending: list[dict] = []
    for bdf in bdfs:
        registers = read_driverless_registers(bdf)
        if registers.get("dsov") == 0:
            validate_reference_die(registers)
        elif registers.get("dsov") == 1:
            validate_stock_dsov_boundary(registers)
            dsov_pending.append({"pci": bdf})
        else:
            raise HostError(
                f"{bdf} returned a non-binary DSOV value: "
                f"0x{registers.get('dsov', -1):x}"
            )
        registers_by_pci[bdf] = registers
    for item in dsov_pending:
        item["audit"] = access_dsov_rir(item["pci"], execute=False)
    return registers_by_pci, dsov_pending


def _initial_auto_target(native_sm: int) -> int:
    """Choose the highest audited candidate for a descending campaign."""
    if (
        isinstance(native_sm, bool)
        or not isinstance(native_sm, int)
        or native_sm <= 0
        or native_sm % 2
        or native_sm > AUTO_TUNE_MAX
    ):
        raise HostError(
            f"native {native_sm}-SM topology is outside the automatic tuning domain"
        )
    return AUTO_TUNE_START


def _automatic_candidates_from(first_target: int) -> list[int]:
    """Return the descending suffix of the explicitly audited auto ladder."""
    try:
        index = AUTO_TUNE_TARGETS.index(first_target)
    except ValueError as error:
        raise HostError(
            f"{first_target} SM is not an independently qualified automatic recipe"
        ) from error
    return list(AUTO_TUNE_TARGETS[index:])


def _campaign_candidates_are_audited(candidates: object) -> bool:
    if not isinstance(candidates, list) or not candidates:
        return False
    values = tuple(candidates)
    return any(
        values == AUTO_TUNE_TARGETS[index:] for index in range(len(AUTO_TUNE_TARGETS))
    ) or values in tuple((target,) for target in AUTO_TUNE_FALLBACK_TARGETS)


def _new_auto_campaign(
    args: argparse.Namespace,
    bdfs: list[str],
    native_sm_counts: dict[str, int],
    first_target: int,
) -> dict:
    """Create campaign state before its first cold boot is armed."""
    candidates = _automatic_candidates_from(first_target)
    campaign = {
        "schema": "nvparadise.tune.v11" if len(bdfs) > 1 else "nvparadise.tune.v8",
        "mode": "auto",
        "phase": "descending",
        "candidates": candidates,
        "index": 0,
        "last_stable_sm": None,
        "native_sm_counts": dict(native_sm_counts),
        "candidate_policy": "audited-package-recipes",
        "qualification": "cuda-vram-pearlhash-when-installed",
        "profile": args.profile,
        "duration_seconds": args.duration_seconds,
        "pcis": list(bdfs),
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "results": [],
        "complete": False,
    }
    if len(bdfs) > 1:
        campaign["phase"] = "per-gpu-descending"
        campaign["device_tuning"] = {
            bdf: {
                "candidate_sm": first_target,
                "index": 0,
                "known_failed_sms": [],
                "last_stable_sm": None,
                "native_sm": native_sm_counts.get(bdf),
                "status": "pending",
                "inconclusive_runs": 0,
                "mapping_variant": 0,
                "topology_trials": {},
            }
            for bdf in bdfs
        }
    return campaign


def _resume_auto_campaign_for_setup(
    args: argparse.Namespace,
    previous: object,
    bdfs: list[str],
    native_sm_counts: dict[str, int],
    first_target: int,
) -> dict:
    """Rebuild a valid active campaign when repairing an interrupted setup."""
    campaign = _new_auto_campaign(args, bdfs, native_sm_counts, first_target)
    if not isinstance(previous, dict):
        return campaign

    results = previous.get("results")
    if isinstance(results, list):
        campaign["results"] = list(results)
    previous_devices = previous.get("device_tuning")
    if isinstance(previous_devices, dict) and set(previous_devices) == set(bdfs):
        if all(isinstance(previous_devices.get(bdf), dict) for bdf in bdfs):
            campaign["device_tuning"] = {
                bdf: dict(previous_devices[bdf]) for bdf in bdfs
            }
            campaign["schema"] = (
                "nvparadise.tune.v11"
                if previous.get("schema")
                in {"nvparadise.tune.v10", "nvparadise.tune.v11"}
                else "nvparadise.tune.v9"
            )
            for entry in campaign["device_tuning"].values():
                entry.setdefault("mapping_variant", 0)
                entry.setdefault("topology_trials", {})
    known_failed = previous.get("known_failed_sms")
    if isinstance(known_failed, list):
        campaign["known_failed_sms"] = [
            value
            for value in known_failed
            if isinstance(value, int) and value in TARGETS
        ]
    started_utc = previous.get("started_utc")
    if isinstance(started_utc, str):
        campaign["started_utc"] = started_utc

    reason = getattr(args, "interrupted_campaign_recovery_reason", None)
    if reason == "retry-incomplete-cold-cycle" and campaign["results"]:
        last = campaign["results"][-1]
        if (
            isinstance(last, dict)
            and last.get("target_sm") == first_target
            and last.get("stage") == "topology-boot"
        ):
            campaign["results"].pop()
        campaign["phase"] = "retry-current-cold-cycle"
    else:
        campaign["phase"] = "descending-recovery"
    return campaign


def _restore_driverless_after_abort(receipt: dict | None, error: Exception) -> None:
    if not receipt or not receipt.get("changed"):
        return
    try:
        restore_driver_stack(receipt)
    except HostError as restore_error:
        raise HostError(
            f"{error}; restoring the prior GPU driver state also failed: {restore_error}"
        ) from error


def _prepare_setup_transaction(
    args: argparse.Namespace,
) -> tuple[int, Path, dict[str, dict], dict]:
    previous_state = _state_document(args.state_path)
    hugepages_before = previous_state.get("hugepages_before")
    if not isinstance(hugepages_before, int) or hugepages_before < 0:
        hugepages_before = current_hugepages()
    backup_root, backups = _setup_backups(args, previous_state)
    transaction = dict(previous_state)
    transaction.update(
        {
            "schema": "nvparadise.state.v2",
            "backup_root": str(backup_root),
            "backups": backups,
            "hugepages_before": hugepages_before,
            "setup_transaction": {
                "status": "prepared",
                "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            },
        }
    )
    write_json(args.state_path, transaction)
    return hugepages_before, backup_root, backups, transaction


def _start_command(args: argparse.Namespace) -> str:
    """Command to name in "run this next": ``unlock --all`` when it drove ``start``."""
    return (
        "sudo nvparadise unlock --all"
        if getattr(args, "via_unlock", False)
        else "sudo nvparadise start"
    )


def _require_untranslated_dma(bdfs: list[str]) -> None:
    """Refuse to arm while the kernel IOMMU translates the transport's DMA.

    The signed topology transport DMAs host-physical addresses, so a
    translated domain makes every boot-time apply fail with "scratch
    remained" no matter how cold the power cycle is.
    """
    translated = sorted(bdf for bdf in bdfs if iommu_translated(bdf))
    if translated:
        raise HostError(
            "the kernel IOMMU translates DMA for "
            + ", ".join(translated)
            + "; the signed topology transport needs host-physical addresses. "
            "Boot with iommu=pt (or intel_iommu=off) before SM tuning."
        )


def command_setup(args: argparse.Namespace) -> int:
    require_root()
    validate_managed_paths(
        args.install_root,
        args.config_path,
        args.service_path,
        args.state_path,
        DEFAULT_SYSCTL_PATH,
    )
    _risk_gate(args, args.target)
    bdfs = select_supported_devices(None)
    _require_untranslated_dma(bdfs)
    print(
        "Validating the bundled cmpunlocker source and running-kernel modules...",
        file=sys.stderr,
    )
    cmp = _install_or_validate_cmp(args)
    interrupted_recovery = bool(getattr(args, "interrupted_campaign_recovery", False))
    recorded_native = getattr(args, "interrupted_native_sm_counts", {})
    native_sm_counts: dict[str, int] = (
        dict(recorded_native) if isinstance(recorded_native, dict) else {}
    )
    native_detection_error: HostError | None = None
    if args.command == "start" and not interrupted_recovery:
        try:
            with _progress("Detecting each GPU's native CUDA topology"):
                native_sm_counts = live_cuda_sm_counts(bdfs)
        except HostError as error:
            # A closed DSOV card may not enumerate yet. Continue only far
            # enough to audit/repair DSOV; a clear card must have a proven
            # live baseline before any topology is armed.
            native_detection_error = error
    transition: dict | None = None
    driver_state = driverless_status(bdfs)
    if not driver_state["driverless"]:
        with _progress("Entering and verifying driverless mode"):
            transition = transition_to_driverless(bdfs)
    else:
        print("Checking driverless mode...", file=sys.stderr)
        transition = transition_to_driverless(bdfs)

    try:
        registers_by_pci, dsov_pending = _driverless_preflight(bdfs)
    except Exception as error:
        _restore_driverless_after_abort(transition, error)
        raise
    topology_profiles = {
        bdf: validate_reference_die(registers)
        for bdf, registers in registers_by_pci.items()
        if registers.get("dsov") == 0
    }
    if dsov_pending:
        details = ", ".join(
            f"{item['pci']} ({item['audit']['state_before']})" for item in dsov_pending
        )
        if all(item["audit"]["state_before"] == "both-armed" for item in dsov_pending):
            current_boot_id = boot_id()
            prior_state = _state_document(args.state_path)
            prior_boot_id = (
                prior_state.get("dsov_provisioning", {}).get("armed_boot_id")
                if isinstance(prior_state.get("dsov_provisioning"), dict)
                else None
            )
            if prior_boot_id and current_boot_id and prior_boot_id != current_boot_id:
                error = HostError(
                    "the exact DSOV repair records are armed, but DSOV is still closed "
                    "after a subsequent boot. No record was rewritten. Fully remove GPU "
                    "power before trying again; if DSOV remains 1, this card is outside "
                    "the proven automatic path"
                )
                _restore_driverless_after_abort(transition, error)
                raise error
            receipts = [
                {
                    "pci": item["pci"],
                    "state_before": "both-armed",
                    "programmed": [],
                    "rows_after": item["audit"]["rows_after"],
                }
                for item in dsov_pending
            ]
            _save_dsov_provisioning_state(
                args,
                receipts,
                armed_boot_id=prior_boot_id or current_boot_id,
            )
            _print(
                {
                    "status": "dsov-repair-records-already-armed",
                    "gpu_count": len(receipts),
                    "devices": receipts,
                    "next": (
                        "Fully power off the host, remove GPU power, then boot and run: "
                        + _start_command(args)
                    ),
                    "after_boot": "Run: " + _start_command(args),
                    "exit_code": REBOOT_REQUIRED,
                }
            )
            return REBOOT_REQUIRED
        print(
            "DSOV is closed on "
            f"{details}; programming the validated primary and redundant repair "
            "records under the confirmation already provided.",
            file=sys.stderr,
        )
        prewrite_state = driverless_status(bdfs)
        if not prewrite_state["driverless"]:
            error = HostError(
                "the NVIDIA stack reloaded after the DSOV audit; no repair record "
                "was programmed. Loaded modules: "
                + ", ".join(prewrite_state["loaded_modules"])
            )
            _restore_driverless_after_abort(transition, error)
            raise error
        receipts = []
        receipt_root = args.state_path.parent / "dsov"
        try:
            for item in dsov_pending:
                bdf = item["pci"]
                receipt_path = (
                    receipt_root / f"{bdf.replace(':', '-').replace('.', '-')}.json"
                )
                receipt = access_dsov_rir(
                    bdf,
                    execute=True,
                    receipt_path=receipt_path,
                )
                receipts.append(
                    {
                        "pci": bdf,
                        "state_before": receipt["state_before"],
                        "programmed": receipt["programmed"],
                        "rows_after": receipt["rows_after"],
                        "receipt": str(receipt_path),
                    }
                )
        except Exception as error:
            try:
                failure_state = driverless_status(bdfs)
            except Exception:
                failure_state = {"driverless": False}
            disposition = (
                "The GPU remains protected in driverless mode"
                if failure_state.get("driverless")
                else "The NVIDIA stack is loaded, so no further BAR access was attempted"
            )
            raise HostError(
                f"DSOV programming did not complete. {disposition}; inspect the DSOV "
                "receipts and fully remove GPU power "
                f"before retrying: {error}"
            ) from error
        _save_dsov_provisioning_state(
            args,
            receipts,
            armed_boot_id=boot_id(),
        )
        _print(
            {
                "status": "dsov-repair-records-armed",
                "gpu_count": len(receipts),
                "devices": receipts,
                "next": (
                    "Fully power off the host, remove GPU power, then boot and run: "
                    + _start_command(args)
                ),
                "after_boot": "Run: " + _start_command(args),
                "exit_code": REBOOT_REQUIRED,
            }
        )
        return REBOOT_REQUIRED
    if args.command == "start" and not interrupted_recovery:
        if native_detection_error is not None:
            _restore_driverless_after_abort(transition, native_detection_error)
            raise HostError(
                "cannot start adaptive tuning without a live native CUDA baseline: "
                f"{native_detection_error}"
            ) from native_detection_error
        baselines = set(native_sm_counts.values())
        if len(baselines) != 1:
            error = HostError(
                "automatic multi-GPU tuning currently requires equal native SM "
                "counts; detected "
                + ", ".join(
                    f"{pci}={count} SM" for pci, count in native_sm_counts.items()
                )
            )
            _restore_driverless_after_abort(transition, error)
            raise error
        baseline = next(iter(baselines))
        try:
            first_target = _initial_auto_target(baseline)
        except HostError as error:
            _restore_driverless_after_abort(transition, error)
            raise error
        args.target = first_target
        _risk_gate(args, args.target)
        print(
            f"Native topology is {baseline} SM; automatic tuning will start at "
            f"{first_target} SM using only audited package recipes. If no "
            "candidate qualifies, NVParadise restores the native topology.",
            file=sys.stderr,
        )
    elif args.command == "start":
        if args.target not in TARGETS or args.target > AUTO_TUNE_MAX:
            error = HostError(
                f"interrupted campaign recovery target is invalid: {args.target} SM"
            )
            _restore_driverless_after_abort(transition, error)
            raise error
        reason = getattr(args, "interrupted_campaign_recovery_reason", "recovery")
        action = (
            "retrying the same candidate because the prior cold cycle never "
            "reached topology transport"
            if reason == "retry-incomplete-cold-cycle"
            else "trying the package-backed recovery recipe after workload failure"
        )
        print(
            f"Interrupted campaign recovery: arming {args.target} SM ({action}).",
            file=sys.stderr,
            flush=True,
        )
    try:
        hugepages_before, backup_root, backups, transaction = (
            _prepare_setup_transaction(args)
        )
    except Exception as error:
        _restore_driverless_after_abort(transition, error)
        raise

    managed_mutation_started = False
    try:
        manifest = install_embedded_runtime(args.install_root)
        validate_runtime(args.install_root)
        managed_mutation_started = True
        hugepages = configure_hugepages(DEFAULT_SYSCTL_PATH)
        _animate_tuning_target(
            args.target,
            bdfs,
            topology_profiles=topology_profiles,
        )
        state = arm_target(
            install_root=args.install_root,
            config_path=args.config_path,
            service_path=args.service_path,
            state_path=args.state_path,
            target=args.target,
            bdf=bdfs,
        )
        verify_effective_hook(args.install_root, args.target, bdfs)
    except Exception as error:
        rollback_error: Exception | None = None
        driver_restore_error: Exception | None = None
        if managed_mutation_started:
            try:
                _restore_managed_configuration(args, transaction)
            except Exception as failure:
                rollback_error = failure
        if transition and transition.get("changed"):
            try:
                restore_driver_stack(transition)
            except Exception as failure:
                driver_restore_error = failure
        failed_state = _state_document(args.state_path) or transaction
        failed_state["setup_transaction"] = {
            "status": "failed",
            "failed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "error": str(error),
            "managed_configuration_restored": (
                managed_mutation_started and rollback_error is None
            ),
            "rollback_error": str(rollback_error) if rollback_error else None,
            "driver_restore_error": (
                str(driver_restore_error) if driver_restore_error else None
            ),
        }
        write_json(args.state_path, failed_state)
        if rollback_error is not None or driver_restore_error is not None:
            raise HostError(
                f"setup failed ({error}); automatic recovery was incomplete: "
                f"configuration={rollback_error}; driver={driver_restore_error}"
            ) from error
        raise
    for key in (
        "tune",
        "auto_tune",
        "experimental_tune",
        "last_stable_sm",
        "last_stress_result",
        "last_stress_results",
    ):
        state.pop(key, None)
    for device in _state_devices(state):
        device.pop("last_stable_sm", None)
        device.pop("last_stress_result", None)
    state.update(
        {
            "backup_root": str(backup_root),
            "backups": backups,
            "cmpunlocker": cmp,
            "runtime_manifest": str(args.install_root / "runtime-manifest.json"),
            "reference_preflight": {
                bdf: {name: f"0x{value:08x}" for name, value in registers.items()}
                for bdf, registers in registers_by_pci.items()
            },
            "topology_profiles": topology_profiles,
            "native_sm_counts": native_sm_counts,
            "hugepages": hugepages,
            "hugepages_before": hugepages_before,
            "mode": "forced" if args.command == "force" else "auto",
            "setup_transaction": {
                "status": "complete",
                "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            },
        }
    )
    if forced := args.command == "force":
        state["forced_target_sm"] = args.target
        state["forced_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    else:
        state.pop("forced_target_sm", None)
        state.pop("forced_utc", None)
        previous_campaign = transaction.get("auto_tune")
        state["auto_tune"] = (
            _resume_auto_campaign_for_setup(
                args,
                previous_campaign,
                bdfs,
                native_sm_counts,
                args.target,
            )
            if interrupted_recovery
            else _new_auto_campaign(
                args,
                bdfs,
                native_sm_counts,
                args.target,
            )
        )
    write_json(args.state_path, state)
    _print(
        {
            "status": (
                "forced-target-armed"
                if forced
                else (
                    "auto-tune-recovery-armed"
                    if interrupted_recovery
                    else "auto-tune-first-candidate-armed"
                )
            ),
            "target_sm": args.target,
            "gpu_count": len(bdfs),
            "pcis": bdfs,
            "cmpunlocker": cmp,
            "runtime_assets": len(manifest["assets"]),
            "effective_install_hook": effective_install_hook(),
            "next": "Fully power off the host, then boot. A warm reboot is not sufficient.",
            "after_boot": (
                "Run: sudo nvparadise status"
                if forced
                else f"Run: {_start_command(args)}"
            ),
            "exit_code": REBOOT_REQUIRED,
        },
    )
    return REBOOT_REQUIRED


def _state_or_error(path: Path) -> dict:
    state = read_json(path)
    if not isinstance(state, dict):
        raise HostError(f"NVParadise is not configured; state file is missing: {path}")
    return state


def _runtime_ready(state: dict) -> bool:
    state_root = state.get("install_root") if isinstance(state, dict) else None
    runtime_root = Path(state_root) if isinstance(state_root, str) else None
    if runtime_root is None:
        return False
    try:
        validate_runtime(runtime_root)
    except BundleError:
        return False
    return True


def _configured_runtime(state: dict) -> bool:
    pcis = _state_pcis(state) if isinstance(state, dict) else []
    return (
        isinstance(state, dict)
        and bool(pcis)
        and bool(_device_targets(state, pcis))
        and _runtime_ready(state)
    )


def _incomplete_cold_cycle_failure(result: dict) -> bool:
    if result.get("stage") != "topology-boot":
        return False
    messages: list[str] = []
    errors = result.get("errors")
    if isinstance(errors, dict):
        messages.extend(str(error) for error in errors.values())
    elif isinstance(errors, list):
        messages.extend(str(error) for error in errors)
    gpus = result.get("gpus")
    if isinstance(gpus, list):
        messages.extend(
            str(gpu.get("error"))
            for gpu in gpus
            if isinstance(gpu, dict) and gpu.get("error") is not None
        )
    return any(
        "signed topology transport is unavailable in this power cycle" in message
        for message in messages
    )


def _interrupted_campaign_recovery(state: dict) -> tuple[int, str] | None:
    """Recover state written by the old first-failure rollback path."""
    if state.get("target_sm") is not None or not state.get("rolled_back_utc"):
        return None
    campaign = state.get("auto_tune")
    if not isinstance(campaign, dict):
        return None
    failed = campaign.get("failed_sm")
    if (
        campaign.get("schema")
        not in (
            "nvparadise.tune.v6",
            "nvparadise.tune.v7",
            "nvparadise.tune.v8",
        )
        or campaign.get("complete") is not True
        or campaign.get("selected_sm") is not None
        or failed not in TARGETS
    ):
        return None

    results = campaign.get("results")
    last_result = results[-1] if isinstance(results, list) and results else {}
    if isinstance(last_result, dict) and _incomplete_cold_cycle_failure(last_result):
        return failed, "retry-incomplete-cold-cycle"

    known_failed = campaign.get("known_failed_sms")
    failed_set = (
        {value for value in known_failed if isinstance(value, int)}
        if isinstance(known_failed, list)
        else set()
    )
    failed_set.add(failed)
    for fallback in AUTO_TUNE_FALLBACK_TARGETS:
        if fallback < failed and fallback not in failed_set:
            return fallback, "package-fallback-after-candidate-failure"
    return None


def _cmpunlocker_ready() -> bool:
    try:
        installed = validate_cmp_install()
        embedded = embedded_cmpunlocker_info()
    except HostError:
        return False
    return (
        embedded is None
        or installed.get("nvparadise_source_id") == embedded["bundle_id"]
    )


def _repair_campaign_after_topology_boot_failure(
    state: dict, current_target: int
) -> tuple[int, dict | None]:
    """Retry a candidate that an old helper rejected before driver/CUDA."""
    campaign = state.get("auto_tune")
    if not isinstance(campaign, dict):
        return current_target, None
    results = campaign.get("results")
    if not isinstance(results, list) or not results:
        return current_target, campaign
    last = results[-1]
    failed_target = last.get("target_sm") if isinstance(last, dict) else None
    if (
        not isinstance(last, dict)
        or last.get("stage") != "topology-boot"
        or failed_target not in TARGETS
        or failed_target > AUTO_TUNE_MAX
    ):
        return current_target, campaign

    if failed_target in AUTO_TUNE_TARGETS:
        retry_candidates = _automatic_candidates_from(failed_target)
    elif failed_target in AUTO_TUNE_FALLBACK_TARGETS:
        retry_candidates = [failed_target]
    else:
        return current_target, campaign

    repaired = dict(campaign)
    repaired.update(
        phase="descending",
        candidates=retry_candidates,
        index=0,
        results=list(results[:-1]),
        complete=False,
    )
    known_failed = repaired.get("known_failed_sms")
    if isinstance(known_failed, list):
        repaired["known_failed_sms"] = [
            value for value in known_failed if value != failed_target
        ]
    for key in (
        "failed_sm",
        "selected_sm",
        "finished_utc",
        "transport_retry_count",
    ):
        repaired.pop(key, None)
    return failed_target, repaired


def _current_boot_topology_receipts(
    install_root: Path, bdfs: list[str], target: int
) -> tuple[dict[str, dict], dict[str, bool]]:
    """Collect every current-boot helper outcome before any CUDA probe."""
    failures: dict[str, dict] = {}
    successes: dict[str, bool] = {}
    for bdf in bdfs:
        receipt = topology_boot_failure(install_root, bdf, target)
        if receipt is not None:
            failures[bdf] = receipt
            successes[bdf] = False
        else:
            successes[bdf] = topology_boot_succeeded(install_root, bdf, target)
    return failures, successes


def _topology_boot_failure_records(
    bdfs: list[str],
    target: int,
    failure_receipts: dict[str, dict],
    boot_succeeded_by_pci: dict[str, bool],
) -> tuple[dict, dict]:
    """Attribute a fail-fast multi-GPU hook failure to its actual BDF."""
    first_failed = next(bdf for bdf in bdfs if bdf in failure_receipts)
    first_failed_index = bdfs.index(first_failed)
    errors: dict[str, str] = {}
    for index, bdf in enumerate(bdfs):
        receipt = failure_receipts.get(bdf)
        if receipt is not None:
            errors[bdf] = str(receipt["error"])
        elif index > first_failed_index and not boot_succeeded_by_pci[bdf]:
            errors[bdf] = (
                "not attempted because the fail-fast NVIDIA install hook "
                f"stopped after {first_failed} failed"
            )

    result = {
        "schema": "nvparadise.live-topology-failure.v1",
        "passed": False,
        "stage": "topology-boot",
        "target_sm": target,
        "failed_pci": first_failed,
        "errors": errors,
    }
    campaign_entry = {
        "target_sm": target,
        "passed": False,
        "stage": "topology-boot",
        "failed_pci": first_failed,
        "gpus": [
            {
                "pci": bdf,
                "passed": boot_succeeded_by_pci[bdf],
                "error": errors.get(bdf),
            }
            for bdf in bdfs
        ],
        "boot_id": boot_id(),
    }
    return result, campaign_entry


def command_start(args: argparse.Namespace) -> int:
    """Install when needed; otherwise continue the automatic campaign."""
    state = _state_document(args.state_path)
    existing_campaign = state.get("auto_tune")
    existing_bdfs = _state_pcis(state)
    resumed_variants = (
        _resume_fault_directed_variants(args, state, existing_campaign, existing_bdfs)
        if isinstance(existing_campaign, dict) and len(existing_bdfs) > 1
        else {}
    )
    if resumed_variants:
        state["auto_tune"] = existing_campaign
        write_json(args.state_path, state)
        print(
            "Resuming with an untried audited topology mapping for: "
            + ", ".join(
                f"{pci} (variant {detail['mapping_variant']})"
                for pci, detail in sorted(resumed_variants.items())
            ),
            file=sys.stderr,
            flush=True,
        )
    hold = _tuning_diagnostic_hold(state)
    if hold is not None:
        _print(hold)
        return 2
    legacy_target = state.get("target_sm")
    if (
        isinstance(legacy_target, int)
        and legacy_target not in TARGETS
        and bool(_state_pcis(state))
        and state.get("backups")
    ):
        restored = _restore_managed_configuration(args, state)
        restored.update(
            status="unverified-generated-topology-removed",
            removed_target_sm=legacy_target,
        )
        _print(restored)
        return REBOOT_REQUIRED
    interrupted_recovery = _interrupted_campaign_recovery(state)
    if interrupted_recovery is not None:
        target, reason = interrupted_recovery
        args.target = target
        args.interrupted_campaign_recovery = True
        args.interrupted_campaign_recovery_reason = reason
        campaign = state.get("auto_tune")
        args.interrupted_native_sm_counts = (
            campaign.get("native_sm_counts", {}) if isinstance(campaign, dict) else {}
        )
        print(
            f"Recovering the interrupted automatic campaign at {target} SM; "
            "a live native CUDA re-detection is not required for this repair.",
            file=sys.stderr,
            flush=True,
        )
        return command_setup(args)
    cmp_ready = _cmpunlocker_ready()
    if _configured_runtime(state) and cmp_ready:
        # Selecting Start explicitly transitions a previously forced target
        # into an automatic campaign without requiring a reinstall.
        if state.get("mode") == "forced":
            state["mode"] = "auto"
            state.pop("forced_target_sm", None)
            state.pop("forced_utc", None)
            state.pop("auto_tune", None)
            write_json(args.state_path, state)
        return command_tune(args)

    # A new NVParadise binary can carry a newer signed runtime while a valid
    # tuning campaign is already armed. Refresh only the app-owned runtime and
    # re-render the same target hook; do not discard campaign history merely
    # because asset hashes changed.
    state_root = state.get("install_root")
    configured_pcis = _state_pcis(state)
    refresh_targets = _device_targets(state, configured_pcis)
    target_values = set(refresh_targets.values())
    target: int | dict[str, int] = (
        next(iter(target_values)) if len(target_values) == 1 else refresh_targets
    )
    can_refresh = (
        isinstance(state_root, str)
        and Path(state_root) == args.install_root
        and bool(refresh_targets)
    )
    if can_refresh:
        require_root()
        validate_managed_paths(
            args.install_root,
            args.config_path,
            args.service_path,
            args.state_path,
            DEFAULT_SYSCTL_PATH,
        )
        bdfs = _configured_pcis(state)
        _require_configured_pcis(state, bdfs)
        if isinstance(target, int):
            failure_receipts, boot_successes = _current_boot_topology_receipts(
                args.install_root, bdfs, target
            )
        else:
            failure_receipts = {
                bdf: receipt
                for bdf in bdfs
                if (
                    receipt := topology_boot_failure(
                        args.install_root, bdf, target[bdf]
                    )
                )
                is not None
            }
            boot_successes = {
                bdf: topology_boot_succeeded(args.install_root, bdf, target[bdf])
                for bdf in bdfs
            }
        if failure_receipts:
            if not isinstance(target, int):
                detail = "; ".join(
                    f"{bdf}: {receipt.get('error')}"
                    for bdf, receipt in failure_receipts.items()
                )
                raise HostError(
                    "per-GPU topology helper failed before the runtime refresh; "
                    f"no candidate was downgraded: {detail}"
                )
            campaign = state.get("auto_tune")
            if not isinstance(campaign, dict):
                native_counts = state.get("native_sm_counts")
                campaign = _new_auto_campaign(
                    args,
                    bdfs,
                    native_counts if isinstance(native_counts, dict) else {},
                    target,
                )
            failure_result, campaign_entry = _topology_boot_failure_records(
                bdfs, target, failure_receipts, boot_successes
            )
            results = campaign.get("results")
            if not isinstance(results, list):
                results = []
                campaign["results"] = results
            results.append(campaign_entry)
            return _advance_after_candidate_failure(
                args, state, campaign, bdfs, target, failure_result
            )
        cmp = None
        if not cmp_ready:
            print(
                "Repairing cmpunlocker modules for the running kernel...",
                file=sys.stderr,
                flush=True,
            )
            cmp = _install_or_validate_cmp(args)
        if isinstance(target, int):
            refresh_target, repaired_campaign = (
                _repair_campaign_after_topology_boot_failure(state, target)
            )
        else:
            refresh_target = target
            existing_campaign = state.get("auto_tune")
            repaired_campaign = (
                existing_campaign if isinstance(existing_campaign, dict) else None
            )
        refresh_mapping_variants = (
            _per_gpu_mapping_variants(repaired_campaign, bdfs)
            if isinstance(refresh_target, dict)
            and isinstance(repaired_campaign, dict)
            and isinstance(repaired_campaign.get("device_tuning"), dict)
            else None
        )
        manifest = install_embedded_runtime(args.install_root)
        validate_runtime(args.install_root)
        refreshed = arm_target(
            install_root=args.install_root,
            config_path=args.config_path,
            service_path=args.service_path,
            state_path=args.state_path,
            target=refresh_target,
            bdf=bdfs,
            mapping_variants=refresh_mapping_variants,
        )
        verify_effective_hook(
            args.install_root,
            refresh_target,
            bdfs,
            refresh_mapping_variants,
        )
        if repaired_campaign is not None:
            refreshed["auto_tune"] = repaired_campaign
        refreshed.update(
            runtime_manifest=str(args.install_root / "runtime-manifest.json"),
            runtime_refreshed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        )
        if cmp is not None:
            refreshed["cmpunlocker"] = cmp
        write_json(args.state_path, refreshed)
        _print(
            {
                "status": (
                    "runtime-and-cmpunlocker-refreshed-rearmed"
                    if cmp is not None
                    else "runtime-refreshed-rearmed"
                ),
                "target_sm": refresh_target
                if isinstance(refresh_target, int)
                else None,
                "targets_by_pci": (
                    refresh_target if isinstance(refresh_target, dict) else None
                ),
                "mapping_variants_by_pci": refresh_mapping_variants,
                "pcis": bdfs,
                "runtime_assets": len(manifest["assets"]),
                "next": (
                    "Fully power off and boot to retry the same candidate with the "
                    "updated NVParadise runtime."
                ),
                "after_boot": "Run: " + _start_command(args),
            }
        )
        return REBOOT_REQUIRED

    return command_setup(args)


def command_force(args: argparse.Namespace) -> int:
    """Arm one explicitly selected package-backed topology profile."""
    hold = native_baseline_hold(_state_document(args.state_path), boot_id())
    if hold is not None:
        _print(hold)
        return 2
    if args.target not in TARGETS:
        raise HostError(f"unsupported forced SM count: {args.target}")
    _risk_gate(args, args.target)
    state = _state_document(args.state_path)
    if not (_configured_runtime(state) and _cmpunlocker_ready()):
        return command_setup(args)

    require_root()
    validate_managed_paths(
        args.install_root,
        args.config_path,
        args.service_path,
        args.state_path,
        DEFAULT_SYSCTL_PATH,
    )
    bdfs = _configured_pcis(state)
    _require_configured_pcis(state, bdfs)
    _require_untranslated_dma(bdfs)
    raw_profiles = state.get("topology_profiles", {})
    profiles = raw_profiles if isinstance(raw_profiles, dict) else {}
    _animate_tuning_target(args.target, bdfs, topology_profiles=profiles)
    armed = arm_target(
        install_root=args.install_root,
        config_path=args.config_path,
        service_path=args.service_path,
        state_path=args.state_path,
        target=args.target,
        bdf=bdfs,
    )
    for key in (
        "tune",
        "auto_tune",
        "experimental_tune",
        "last_stable_sm",
        "last_stress_result",
        "last_stress_results",
    ):
        armed.pop(key, None)
    for device in _state_devices(armed):
        device.pop("last_stable_sm", None)
        device.pop("last_stress_result", None)
    armed.update(
        mode="forced",
        forced_target_sm=args.target,
        forced_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
    )
    write_json(args.state_path, armed)
    _print(
        {
            "status": "forced-target-armed",
            "target_sm": args.target,
            "gpu_count": len(bdfs),
            "pcis": bdfs,
            "next": "Fully power off, boot, then run: sudo nvparadise status",
        }
    )
    return REBOOT_REQUIRED


def _runtime_install_root(configured: Path, state: dict) -> Path:
    """Find a hash-validated installed runtime without trusting the CWD."""
    candidates: list[Path] = []
    state_root = state.get("install_root")
    if isinstance(state_root, str):
        candidates.append(Path(state_root))
    candidates.append(configured)
    try:
        hook = effective_install_hook()
    except HostError:
        hook = None
    if hook:
        try:
            hook_parts = shlex.split(hook)
        except ValueError:
            hook_parts = []
        for part in hook_parts:
            path = Path(part)
            is_applier = path.name.startswith("apply_sm") or (
                path.name.startswith("nvparadise_sm") and path.name.endswith("_boot.py")
            )
            if is_applier and path.parent.name == "tools":
                candidates.append(path.parent.parent)
    for candidate in dict.fromkeys(candidates):
        try:
            validate_runtime(candidate)
        except BundleError:
            continue
        else:
            return candidate
    return configured


def _status_document(args: argparse.Namespace) -> dict:
    state = _state_document(args.state_path)
    install_root = _runtime_install_root(args.install_root, state)
    document = {
        "version": __version__,
        "state": state,
        "detected_cmp_devices": cmp_devices(),
        "loaded_gpu_modules": loaded_gpu_modules(),
        "cmpunlocker_install_dir": str(cmp_install_dir()),
        "effective_install_hook": None,
        "gpus": [],
        "errors": [],
    }
    try:
        document["effective_install_hook"] = effective_install_hook()
    except HostError as error:
        document["errors"].append(str(error))
    try:
        document["hugepages"] = current_hugepages()
    except HostError as error:
        document["errors"].append(str(error))
    try:
        document["cmpunlocker"] = validate_cmp_install()
    except HostError as error:
        document["errors"].append(str(error))
    try:
        bdfs = select_supported_devices(None)
    except HostError as error:
        document["errors"].append(str(error))
        bdfs = []
    for bdf in bdfs:
        try:
            with _progress(f"Checking live topology on {bdf}"):
                report = current_sm_report(install_root, bdf)
            cuda = report.get("cuda")
            cuda = cuda if isinstance(cuda, dict) else {}
            document["gpus"].append(
                {
                    "pci": report.get("pci"),
                    "hardware_sms": report.get("hardware_sms"),
                    "cuda_reported_sms": cuda.get("reported_sms"),
                    "passed": report.get("passed"),
                }
            )
            if report.get("passed") is not True:
                document["errors"].append(f"{bdf}: live SM probe did not pass")
        except HostError as error:
            document["errors"].append(f"{bdf}: {error}")
    document["gpu_count"] = len(document["gpus"])
    document["current"] = document["gpus"][0] if len(document["gpus"]) == 1 else None
    return document


def command_status(args: argparse.Namespace) -> int:
    document = _status_document(args)
    _print(document)
    return 1 if document["errors"] else 0


def _animate_tuning_target(
    target: int | Mapping[str, int],
    bdfs: list[str],
    reports: dict[str, dict] | None = None,
    topology_profiles: dict[str, dict] | None = None,
    mapping_variants: Mapping[str, int] | None = None,
    variant_catalogs: Mapping[str, list[dict]] | None = None,
) -> None:
    for index, bdf in enumerate(bdfs):
        device_target = target[bdf] if isinstance(target, Mapping) else target
        if index:
            print(file=sys.stderr)
        try:
            profile = (topology_profiles or {}).get(bdf, {})
            variant = (
                mapping_variants.get(bdf, 0)
                if isinstance(mapping_variants, Mapping)
                else 0
            )
            catalog = (
                variant_catalogs.get(bdf, [])
                if isinstance(variant_catalogs, Mapping)
                else []
            )
            variant_profile = next(
                (
                    item
                    for item in catalog
                    if isinstance(item, dict) and item.get("mapping_variant") == variant
                ),
                None,
            )
            if variant and variant_profile is None:
                print(
                    f"Audited package target for {bdf}: {device_target} SM, "
                    f"mapping variant {variant}. Exact placement will be verified "
                    "and animated after the cold boot.",
                    file=sys.stderr,
                )
                continue
            permutation = (
                variant_profile.get("gpc_permutation")
                if isinstance(variant_profile, dict)
                else profile.get("gpc_permutation")
                if isinstance(profile, dict)
                else None
            )
            defective_shadow = (
                profile.get("gpc_defective_shadow")
                if isinstance(profile, dict)
                else None
            )
            model = tuning_topology_model(
                device_target, bdf, permutation, defective_shadow
            )
        except TopologyError:
            print(
                f"Audited package target for {bdf}: {device_target} SM.",
                file=sys.stderr,
            )
            continue
        animate_topology(model, stream=sys.stderr, delay_seconds=0.018)


def _arm_tuning_target(
    args: argparse.Namespace,
    bdfs: list[str],
    target: int | Mapping[str, int],
    reports: dict[str, dict] | None = None,
    campaign: dict | None = None,
) -> dict:
    state = _state_document(args.state_path)
    raw_profiles = state.get("topology_profiles", {})
    profiles = raw_profiles if isinstance(raw_profiles, dict) else {}
    active_campaign = campaign
    if active_campaign is None:
        candidate = state.get("auto_tune")
        active_campaign = candidate if isinstance(candidate, dict) else None
    mapping_variants = (
        _per_gpu_mapping_variants(active_campaign, bdfs)
        if isinstance(target, Mapping)
        and isinstance(active_campaign, dict)
        and isinstance(active_campaign.get("device_tuning"), dict)
        else None
    )
    variant_catalogs: dict[str, list[dict]] = {}
    if mapping_variants is not None:
        install_root = _runtime_install_root(args.install_root, state)
        for bdf in bdfs:
            device_target = target[bdf] if isinstance(target, Mapping) else target
            receipt = topology_boot_receipt(install_root, bdf, device_target)
            catalog, _equivalents = _mapping_variant_catalog(receipt)
            if catalog:
                variant_catalogs[bdf] = catalog
    _animate_tuning_target(
        target,
        bdfs,
        reports,
        profiles,
        mapping_variants,
        variant_catalogs,
    )
    return arm_target(
        install_root=args.install_root,
        config_path=args.config_path,
        service_path=args.service_path,
        state_path=args.state_path,
        target=target,
        bdf=bdfs,
        mapping_variants=mapping_variants,
    )


def _run_stress_from_args(
    args: argparse.Namespace,
    state: dict,
    bdf: str,
    target: int | None = None,
) -> dict:
    target = target or _device_target(state, bdf, getattr(args, "target", None))
    if target not in TARGETS:
        raise HostError(
            f"no supported target is configured for {bdf}; run nvparadise start"
        )
    workload = discover_jetski_workload()
    return run_stress(
        install_root=_runtime_install_root(args.install_root, state),
        results_root=args.results_root,
        bdf=bdf,
        target=target,
        profile_name=args.profile,
        workload=workload,
        duration_seconds=args.duration_seconds,
    )


def _run_stress_parallel(
    args: argparse.Namespace,
    state: dict,
    bdfs: list[str],
    target: int | Mapping[str, int] | None = None,
) -> list[dict]:
    """Qualify every configured GPU concurrently and preserve PCI ordering."""
    if not bdfs:
        return []
    with ThreadPoolExecutor(
        max_workers=len(bdfs),
        thread_name_prefix="nvparadise-stress",
    ) as executor:
        return list(
            executor.map(
                lambda bdf: _run_stress_from_args(
                    args,
                    state,
                    bdf,
                    target[bdf] if isinstance(target, Mapping) else target,
                ),
                bdfs,
            )
        )


@contextmanager
def _exclusive_gpu_qualification() -> Iterator[None]:
    """Require NVParadise to be the only GPU workload during reliability testing."""
    require_no_gpu_workloads("reliability testing")
    stop_event = threading.Event()
    monitor_errors: list[Exception] = []
    monitor = threading.Thread(
        target=watch_gpu_workload_exclusivity,
        args=(os.getpid(), stop_event, monitor_errors),
        name="nvparadise-workload-watch",
        daemon=True,
    )
    monitor.start()
    body_succeeded = False
    try:
        yield
        body_succeeded = True
    finally:
        stop_event.set()
        monitor.join(timeout=5)
        if body_succeeded and monitor_errors:
            raise HostError(
                f"exclusive GPU testing was interrupted: {monitor_errors[0]}"
            )


def _advance_after_candidate_failure(
    args: argparse.Namespace,
    state: dict,
    campaign: dict,
    bdfs: list[str],
    target: int,
    failure_result: dict,
) -> int:
    campaign_key = "auto_tune"
    selected = campaign.get("last_stable_sm")

    incomplete_power_cycle = _incomplete_cold_cycle_failure(failure_result)
    if incomplete_power_cycle:
        retry_count = campaign.get("transport_retry_count")
        if not isinstance(retry_count, int) or retry_count < 0:
            retry_count = 0
        campaign.update(
            phase="retry-current-cold-cycle",
            complete=False,
            transport_retry_count=retry_count + 1,
        )
        campaign.pop("selected_sm", None)
        campaign.pop("finished_utc", None)
        armed = _arm_tuning_target(args, bdfs, target)
        armed[campaign_key] = campaign
        write_json(args.state_path, armed)
        _print(
            {
                "status": "candidate-cold-cycle-retry-armed",
                "target_sm": target,
                "stress": failure_result,
                "next": (
                    "The topology transport was unavailable before the candidate "
                    "could run. Fully remove host and GPU power, then boot and retry "
                    "the same candidate. This is not an SM stability failure."
                ),
                "after_boot": "Run: " + _start_command(args),
            },
        )
        return REBOOT_REQUIRED

    # A boot-helper receipt means the candidate never reached the NVIDIA
    # driver, CUDA, or the reliability workload.  It is therefore not
    # evidence that the SM count is unstable.  Descending here can compound a
    # recipe mismatch on every power cycle.
    # Remove the managed hook and return to the cold native configuration;
    # only an observed CUDA/workload failure is allowed to mark a candidate
    # bad and arm a lower count.
    if failure_result.get("stage") == "topology-boot":
        campaign.update(
            phase="topology-apply-failed",
            complete=False,
            failed_sm=target,
        )
        campaign.pop("selected_sm", None)
        campaign.pop("finished_utc", None)
        state[campaign_key] = campaign
        restored = _restore_managed_configuration(args, state)
        _print(
            {
                "status": "topology-apply-failed-native-restored",
                "attempted_sm": target,
                "candidate_marked_unstable": False,
                "failure": failure_result,
                "next": restored["next"],
            },
        )
        return REBOOT_REQUIRED

    known_failed = campaign.get("known_failed_sms")
    if not isinstance(known_failed, list):
        known_failed = []
    campaign["known_failed_sms"] = sorted(
        {
            *(
                value
                for value in known_failed
                if isinstance(value, int) and value in TARGETS
            ),
            target,
        },
        reverse=True,
    )
    candidates = campaign.get("candidates")
    index = campaign.get("index")
    lower_target = None
    if (
        isinstance(candidates, list)
        and isinstance(index, int)
        and 0 <= index < len(candidates)
        and candidates[index] == target
        and index + 1 < len(candidates)
    ):
        lower_target = candidates[index + 1]
    if lower_target in TARGETS and lower_target < target:
        campaign.update(
            phase="descending",
            index=index + 1,
            failed_sm=target,
            complete=False,
        )
        campaign.pop("selected_sm", None)
        campaign.pop("finished_utc", None)
        armed = _arm_tuning_target(args, bdfs, lower_target)
        armed[campaign_key] = campaign
        armed.pop("last_stable_sm", None)
        write_json(args.state_path, armed)
        _print(
            {
                "status": "candidate-failed-lower-armed",
                "failed_sm": target,
                "next_candidate_sm": lower_target,
                "stress": failure_result,
                "next": (
                    "Fully power off and boot. NVParadise will verify the next "
                    "lower audited package candidate."
                ),
                "after_boot": "Run: " + _start_command(args),
            },
        )
        return REBOOT_REQUIRED

    campaign.update(
        complete=True,
        selected_sm=selected,
        failed_sm=target,
        finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
    )
    state[campaign_key] = campaign
    write_json(args.state_path, state)
    if selected not in TARGETS:
        native_counts = campaign.get("native_sm_counts")
        if not isinstance(native_counts, dict) or not native_counts:
            native_counts = state.get("native_sm_counts")
        native_baseline = (
            isinstance(native_counts, dict)
            and bool(native_counts)
            and all(value == target for value in native_counts.values())
        )
        _restore_managed_configuration(args, state)
        _print(
            {
                "status": (
                    "native-baseline-failed-original-configuration-restored"
                    if native_baseline
                    else "first-candidate-failed-native-topology-restored"
                ),
                "failed_sm": target,
                "stress": failure_result,
                "next": (
                    "Fully power off and boot. NVParadise removed its topology hook, "
                    "so the card will return to its native SM count."
                ),
            },
        )
        return REBOOT_REQUIRED

    armed = _arm_tuning_target(args, bdfs, selected)
    armed[campaign_key] = campaign
    armed["last_stable_sm"] = selected
    write_json(args.state_path, armed)
    _print(
        {
            "status": "candidate-failed-last-stable-armed",
            "failed_sm": target,
            "last_stable_sm": selected,
            "selected_sm": selected,
            "stress": failure_result,
            "next": (
                "Fully power off and boot. The immediately preceding qualified "
                "topology is selected."
            ),
            "after_boot": "Run: " + _start_command(args),
        },
    )
    return REBOOT_REQUIRED


_INITIAL_QUALIFICATION_CHECKS = (
    "sm_execution",
    "scalar_fp32",
    "tensor_core",
    "int8_matrix",
    "memory_hash_mix",
    "vram_sweep",
)
_POST_QUALIFICATION_CHECKS = (
    "post_qualification_sm_execution",
    "post_qualification_scalar_fp32",
    "post_qualification_tensor_core",
    "post_qualification_int8_matrix",
    "post_qualification_memory_hash_mix",
)


def _legacy_forced_cleanup_false_negative(
    report: object,
    *,
    bdf: str,
    target: int,
) -> bool:
    """Recognize v5 results that failed only because JETSKI needed SIGKILL."""
    if not isinstance(report, dict):
        return False
    if report.get("pci") != bdf or report.get("target_sm") != target:
        return False
    if report.get("passed") is True:
        return True
    checks = report.get("checks")
    if not isinstance(checks, dict):
        return False
    if any(
        not isinstance(checks.get(name), dict) or checks[name].get("passed") is not True
        for name in _INITIAL_QUALIFICATION_CHECKS
    ):
        return False
    kernel = checks.get("kernel")
    if (
        not isinstance(kernel, dict)
        or kernel.get("passed") is not True
        or kernel.get("new_failures") not in (None, [])
    ):
        return False
    workload = checks.get("representative_workload")
    if not isinstance(workload, dict):
        return False
    minimum_samples = workload.get("minimum_positive_samples")
    positive_samples = workload.get("positive_hashrate_samples")
    if (
        workload.get("configured") is not True
        or workload.get("passed") is not False
        or workload.get("timed_out") is not True
        or workload.get("graceful_timeout_stop") is not False
        or workload.get("return_code") != -signal.SIGKILL
        or workload.get("early_failure") is not None
        or workload.get("progress_fresh_at_stop") is not True
        or workload.get("new_kernel_failures") not in (None, [])
        or not isinstance(minimum_samples, int)
        or not isinstance(positive_samples, int)
        or positive_samples < minimum_samples
    ):
        return False
    return all(
        isinstance(checks.get(name), dict)
        and checks[name].get("passed") is False
        and checks[name].get("exit_status") == 1
        and checks[name].get("stderr") == ""
        for name in _POST_QUALIFICATION_CHECKS
    )


def _cleanup_false_negative_retry_target(
    args: argparse.Namespace,
    campaign: dict,
    bdfs: list[str],
) -> int | None:
    """Return the prior candidate when every recorded failure was cleanup-only."""
    candidates = campaign.get("candidates")
    index = campaign.get("index")
    results = campaign.get("results")
    if (
        not isinstance(candidates, list)
        or not isinstance(index, int)
        or index <= 0
        or index >= len(candidates)
        or not isinstance(results, list)
        or not results
    ):
        return None
    target = candidates[index - 1]
    last = results[-1]
    gpu_results = last.get("gpus") if isinstance(last, dict) else None
    if (
        target not in TARGETS
        or not isinstance(last, dict)
        or last.get("target_sm") != target
        or last.get("passed") is not False
        or not isinstance(gpu_results, list)
        or len(gpu_results) != len(bdfs)
    ):
        return None
    by_pci = {
        entry.get("pci"): entry
        for entry in gpu_results
        if isinstance(entry, dict) and isinstance(entry.get("pci"), str)
    }
    if set(by_pci) != set(bdfs):
        return None
    results_root = Path(args.results_root).resolve()
    saw_cleanup_only = False
    for bdf in bdfs:
        entry = by_pci[bdf]
        result_path = entry.get("result_path")
        if not isinstance(result_path, str):
            return None
        path = Path(result_path)
        try:
            if path.parent.resolve() != results_root:
                return None
            report = read_json(path)
        except (FileError, OSError):
            return None
        if isinstance(report, dict) and report.get("passed") is True:
            continue
        if not _legacy_forced_cleanup_false_negative(report, bdf=bdf, target=target):
            return None
        saw_cleanup_only = True
    return target if saw_cleanup_only else None


_XID_PCI_PATTERN = re.compile(
    r"PCI:(?P<domain>[0-9a-fA-F]{4}):(?P<bus>[0-9a-fA-F]{2}):"
    r"(?P<device>[0-9a-fA-F]{2})(?:\.(?P<function>[0-7]))?"
)
_XID_GPC_PATTERN = re.compile(r"\bGPC(?P<gpc>[0-7])\b")
_DIRECT_CUDA_FAILURE_MARKERS = (
    "CUDA_ERROR_ILLEGAL_ADDRESS",
    "CUDA_ERROR_MISALIGNED_ADDRESS",
    "CUDA_ERROR_ILLEGAL_INSTRUCTION",
    "CUDA_ERROR_LAUNCH_FAILED",
    "CUDA_ERROR_LAUNCH_TIMEOUT",
    "CUDA_ERROR_ASSERT",
    "CUDA_ERROR_ECC_UNCORRECTABLE",
    "CUDA_ERROR_HARDWARE_STACK_ERROR",
)


def _kernel_failure_pcis(reports: list[dict]) -> set[str]:
    """Extract the physical devices named by global NVRM/Xid monitoring."""
    pcis: set[str] = set()
    for report in reports:
        checks = report.get("checks")
        kernel = checks.get("kernel") if isinstance(checks, dict) else None
        failures = kernel.get("new_failures") if isinstance(kernel, dict) else None
        if not isinstance(failures, list):
            continue
        for failure in failures:
            if not isinstance(failure, str):
                continue
            for match in _XID_PCI_PATTERN.finditer(failure):
                function = match.group("function") or "0"
                pcis.add(
                    f"{match.group('domain').lower()}:{match.group('bus').lower()}:"
                    f"{match.group('device').lower()}.{function}"
                )
    return pcis


def _report_fault_gpcs(report: dict) -> list[int]:
    """Extract physical GPC hints from this report's NVRM diagnostics."""
    checks = report.get("checks")
    kernel = checks.get("kernel") if isinstance(checks, dict) else None
    failures = kernel.get("new_failures") if isinstance(kernel, dict) else None
    if not isinstance(failures, list):
        return []
    return sorted(
        {
            int(match.group("gpc"))
            for failure in failures
            if isinstance(failure, str)
            for match in _XID_GPC_PATTERN.finditer(failure)
        }
    )


def _mapping_variant_catalog(receipt: object) -> tuple[list[dict], int]:
    if not isinstance(receipt, dict):
        return [], 0
    card_target = receipt.get("card_target")
    if not isinstance(card_target, dict):
        return [], 0
    raw_catalog = card_target.get("variant_catalog")
    catalog: list[dict] = []
    if isinstance(raw_catalog, list):
        for item in raw_catalog:
            if not isinstance(item, dict):
                continue
            index = item.get("mapping_variant")
            disabled = item.get("disabled_tpcs_by_gpc")
            if (
                type(index) is int
                and index >= 0
                and isinstance(disabled, list)
                and len(disabled) == 8
                and all(type(value) is int and 0 <= value <= 8 for value in disabled)
            ):
                catalog.append(dict(item))
    equivalents = card_target.get("equivalent_permutations")
    return catalog, equivalents if type(equivalents) is int else 0


def _next_mapping_variant(
    entry: dict,
    target: int,
    report: dict,
    receipt: object,
    *,
    allow_legacy_fallback: bool = False,
) -> dict | None:
    """Record one failed mapping and choose an untried audited alternative."""
    current = entry.get("mapping_variant", 0)
    if type(current) is not int or current < 0:
        current = 0
    raw_trials = entry.get("topology_trials")
    trials = raw_trials if isinstance(raw_trials, dict) else {}
    entry["topology_trials"] = trials
    key = str(target)
    raw_trial = trials.get(key)
    trial = raw_trial if isinstance(raw_trial, dict) else {}
    tried = {
        value
        for value in trial.get("tried_variants", [])
        if type(value) is int and value >= 0
    }
    tried.add(current)
    fault_gpcs = {
        value
        for value in trial.get("fault_gpcs", [])
        if type(value) is int and 0 <= value < 8
    }
    fault_gpcs.update(_report_fault_gpcs(report))
    trial.update(
        tried_variants=sorted(tried),
        fault_gpcs=sorted(fault_gpcs),
    )
    trials[key] = trial

    catalog, equivalent_permutations = _mapping_variant_catalog(receipt)
    available = [item for item in catalog if item["mapping_variant"] not in tried]
    if available:

        def score(item: dict) -> tuple[int, int]:
            disabled = item["disabled_tpcs_by_gpc"]
            overlap = sum(disabled[gpc] for gpc in fault_gpcs)
            return (-overlap, item["mapping_variant"])

        selected = min(available, key=score)
        return {
            "mapping_variant": selected["mapping_variant"],
            "fault_gpcs": sorted(fault_gpcs),
            "disabled_tpcs_by_gpc": selected["disabled_tpcs_by_gpc"],
            "profile": selected.get("profile"),
            "catalog_proven": True,
        }

    # Older v0.0.1 receipts counted structural permutations but did not retain
    # the distinct target catalog.  Variant one is the only safe migration
    # probe: the new helper still derives it from the audited stream and fails
    # closed before staging if those permutations collapse to one target.
    if allow_legacy_fallback and current == 0 and equivalent_permutations > 1:
        return {
            "mapping_variant": 1,
            "fault_gpcs": sorted(fault_gpcs),
            "disabled_tpcs_by_gpc": None,
            "profile": None,
            "catalog_proven": False,
        }
    return None


def _nested_strings(value: object) -> list[str]:
    strings: list[str] = []
    if isinstance(value, str):
        strings.append(value)
    elif isinstance(value, dict):
        for nested in value.values():
            strings.extend(_nested_strings(nested))
    elif isinstance(value, list):
        for nested in value:
            strings.extend(_nested_strings(nested))
    return strings


def _direct_report_failure(
    report: dict,
    *,
    shared_driver_failure: bool = False,
) -> bool:
    """Recognize failures proven inside this report's own CUDA context.

    Once any GPU has emitted an Xid, later CUDA and workload failures on other
    devices can be collateral damage from the shared NVIDIA driver.  In that
    case only deterministic arithmetic corruption remains directly
    attributable here; the Xid owner is handled separately by the caller.
    """
    checks = report.get("checks")
    if not isinstance(checks, dict):
        return False
    direct_names = (
        *_INITIAL_QUALIFICATION_CHECKS,
        *_POST_QUALIFICATION_CHECKS,
        "cuda_soak",
        "representative_workload",
    )
    for name in direct_names:
        check = checks.get(name)
        if not isinstance(check, dict) or check.get("passed") is not False:
            continue
        arithmetic_errors = check.get("arithmetic_errors")
        if isinstance(arithmetic_errors, int) and arithmetic_errors > 0:
            return True
        # A malformed SM-ID record can be collateral damage during a
        # parallel run, so the first occurrence remains inconclusive.  Once
        # the same GPU is tested alone, however, deterministic written-but-
        # invalid or unwritten SM records are direct evidence from that
        # device's own CUDA context and must advance only that GPU downward.
        if (
            not shared_driver_failure
            and report.get("qualification_mode") == "isolated"
            and name
            in {
                "sm_execution",
                "post_qualification_sm_execution",
            }
        ):
            validation_errors = check.get("validation_errors")
            invalid_records = check.get("invalid_sm_records")
            unwritten_records = check.get("unwritten_records")
            if (
                isinstance(validation_errors, int)
                and validation_errors > 0
                and any(
                    isinstance(value, int) and value > 0
                    for value in (invalid_records, unwritten_records)
                )
            ):
                return True
        if shared_driver_failure:
            continue
        text = "\n".join(_nested_strings(check))
        if any(marker in text for marker in _DIRECT_CUDA_FAILURE_MARKERS):
            return True
        if (
            name == "representative_workload"
            and check.get("configured") is True
            and not isinstance(check.get("skipped"), str)
        ):
            return True
        if (
            name == "cuda_soak"
            and check.get("configured") is True
            and not isinstance(check.get("skipped"), str)
            and isinstance(check.get("error"), str)
            and check.get("error")
        ):
            return True
    return False


def _classify_parallel_reports(reports: list[dict]) -> dict[str, str]:
    """Classify each GPU without spreading one device's Xid to the whole rig."""
    attributed_failures = _kernel_failure_pcis(reports)
    outcomes: dict[str, str] = {}
    for report in reports:
        bdf = report.get("pci")
        if not isinstance(bdf, str):
            continue
        try:
            bdf = normalize_bdf(bdf)
        except HostError:
            continue
        if (
            bdf in attributed_failures
            or report.get("device_failure") is True
            or _direct_report_failure(
                report,
                shared_driver_failure=bool(attributed_failures),
            )
        ):
            outcomes[bdf] = "failed"
        elif report.get("passed") is True:
            outcomes[bdf] = "passed"
        else:
            # A different GPU can poison CUDA's shared driver state. Blank
            # follow-up exits, skipped workloads, or global Xids are therefore
            # not proof that this particular die is unstable.
            outcomes[bdf] = "inconclusive"
    return outcomes


def _tuning_diagnostic_hold(state: dict, campaign: dict | None = None) -> dict | None:
    """Stop count-only descent when it has not established a stable baseline.

    This is a pure preflight: in particular it must run before driver repair,
    runtime refresh, CUDA probing or rearming an existing campaign. Retain the
    armed targets, including an untested target staged by an older release.
    """
    baseline = native_baseline_hold(state, boot_id())
    if baseline is not None:
        return baseline
    campaign = campaign if campaign is not None else state.get("auto_tune")
    if not isinstance(campaign, dict):
        return None
    tuning = campaign.get("device_tuning")
    if not isinstance(tuning, dict):
        return None
    affected = {}
    for pci, entry in tuning.items():
        if not isinstance(entry, dict) or entry.get("status") == "stable":
            continue
        failed = entry.get("known_failed_sms", [])
        failed = (
            sorted(
                {value for value in failed if type(value) is int and value in TARGETS},
                reverse=True,
            )
            if isinstance(failed, list)
            else []
        )
        baseline = entry.get("last_stable_sm")
        trials = entry.get("topology_trials")
        fault_directed = any(
            isinstance(trial, dict)
            and isinstance(trial.get("tried_variants"), list)
            and bool(trial["tried_variants"])
            for trial in (trials.values() if isinstance(trials, dict) else ())
        )
        if (
            len(failed) >= 2
            and not (type(baseline) is int and baseline in TARGETS)
            and not fault_directed
        ):
            affected[pci] = failed
    if not affected:
        return None
    return {
        "status": "auto-tune-diagnostics-required",
        "targets_by_pci": _device_targets(state, _state_pcis(state)),
        "repeated_failures": affected,
        "next": (
            "Automatic lowering is stopped: multiple targets failed without a "
            "qualified stable baseline. Armed targets and boot configuration "
            "are unchanged; retained targets are not certified stable. Diagnose "
            "the affected GPUs individually against a known-good baseline before "
            "continuing. Do not power-cycle merely to try another lower count."
        ),
    }


def _resume_fault_directed_variants(
    args: argparse.Namespace,
    state: dict,
    campaign: dict,
    bdfs: list[str],
) -> dict[str, dict]:
    """Migrate a stopped count-only campaign using its last proven evidence."""
    tuning = campaign.get("device_tuning")
    if not isinstance(tuning, dict):
        return {}
    resumed: dict[str, dict] = {}
    results_root = Path(args.results_root).resolve()
    install_root = _runtime_install_root(args.install_root, state)
    for bdf in bdfs:
        entry = tuning.get(bdf)
        if not isinstance(entry, dict) or entry.get("status") == "stable":
            continue
        target = entry.get("candidate_sm")
        failed = entry.get("known_failed_sms")
        if (
            target not in TARGETS
            or not isinstance(failed, list)
            or target not in failed
        ):
            continue
        trials = entry.get("topology_trials")
        if isinstance(trials, dict) and isinstance(trials.get(str(target)), dict):
            continue
        result_path = entry.get("last_stress_result")
        if not isinstance(result_path, str):
            continue
        path = Path(result_path)
        try:
            if path.parent.resolve() != results_root:
                continue
            report = read_json(path)
        except (FileError, OSError):
            continue
        if not isinstance(report, dict) or report.get("pci") != bdf:
            continue
        receipt = topology_boot_receipt(install_root, bdf, target)
        selection = _next_mapping_variant(
            entry,
            target,
            report,
            receipt,
            allow_legacy_fallback=True,
        )
        if selection is None:
            continue
        entry["known_failed_sms"] = [value for value in failed if value != target]
        entry.update(
            status="pending",
            mapping_variant=selection["mapping_variant"],
            inconclusive_runs=max(1, int(entry.get("inconclusive_runs", 0))),
            topology_variant_reason={
                "failed_sm": target,
                **selection,
            },
        )
        resumed[bdf] = dict(entry["topology_variant_reason"])
    if resumed:
        campaign.update(
            schema="nvparadise.tune.v11",
            phase="fault-directed-topology",
            complete=False,
        )
    return resumed


def _run_pending_qualification(
    args: argparse.Namespace,
    state: dict,
    campaign: dict,
    pending: list[str],
    targets: Mapping[str, int],
) -> list[dict]:
    """Retry inconclusive GPUs individually; stop on a failed isolated test."""
    tuning = campaign["device_tuning"]
    isolated = any(tuning[bdf].get("inconclusive_runs", 0) > 0 for bdf in pending)
    if not isolated:
        return _run_stress_parallel(args, state, pending, targets)
    ordered = sorted(
        pending,
        key=lambda bdf: (bool(tuning[bdf].get("known_failed_sms")), pending.index(bdf)),
    )
    reports = []
    for bdf in ordered:
        print(
            f"Isolated reliability test: {bdf} at {targets[bdf]} SM.",
            file=sys.stderr,
            flush=True,
        )
        report = _run_stress_from_args(args, state, bdf, targets[bdf])
        report["qualification_mode"] = "isolated"
        reports.append(report)
        if report.get("passed") is not True or _kernel_failure_pcis([report]):
            print(
                "Isolated test failed; remaining GPUs were not tested. "
                "No pass is inferred for untested GPUs.",
                file=sys.stderr,
                flush=True,
            )
            break
    return reports


def _campaign_result_reports(args: argparse.Namespace, entry: dict) -> list[dict]:
    gpu_entries = entry.get("gpus")
    if not isinstance(gpu_entries, list):
        return []
    root = Path(args.results_root).resolve()
    reports: list[dict] = []
    for gpu in gpu_entries:
        result_path = gpu.get("result_path") if isinstance(gpu, dict) else None
        if not isinstance(result_path, str):
            continue
        path = Path(result_path)
        try:
            if path.parent.resolve() != root:
                continue
            report = read_json(path)
        except (FileError, OSError):
            continue
        if isinstance(report, dict):
            reports.append(report)
    return reports


def _new_device_tuning_entry(
    target: int,
    candidates: list[int],
    native_sm: object,
) -> dict:
    try:
        index = candidates.index(target)
    except ValueError:
        index = 0
        target = candidates[0]
    return {
        "candidate_sm": target,
        "index": index,
        "known_failed_sms": [],
        "last_stable_sm": None,
        "native_sm": native_sm if isinstance(native_sm, int) else None,
        "status": "pending",
        "inconclusive_runs": 0,
        "mapping_variant": 0,
        "topology_trials": {},
    }


def _upgrade_multi_gpu_campaign(
    args: argparse.Namespace,
    state: dict,
    campaign: object,
    bdfs: list[str],
) -> dict | None:
    """Upgrade old multi-GPU campaigns by replaying their measured evidence."""
    if len(bdfs) < 2 or not isinstance(campaign, dict):
        return None
    candidates = campaign.get("candidates")
    if not _campaign_candidates_are_audited(candidates):
        return None
    device_tuning = campaign.get("device_tuning")
    if (
        campaign.get("schema") in {"nvparadise.tune.v10", "nvparadise.tune.v11"}
        and isinstance(device_tuning, dict)
        and set(device_tuning) == set(bdfs)
        and all(isinstance(device_tuning.get(bdf), dict) for bdf in bdfs)
    ):
        needs_upgrade = campaign.get("schema") != "nvparadise.tune.v11" or any(
            "mapping_variant" not in device_tuning[bdf]
            or "topology_trials" not in device_tuning[bdf]
            for bdf in bdfs
        )
        if not needs_upgrade:
            return campaign
        upgraded = dict(campaign)
        upgraded["device_tuning"] = {bdf: dict(device_tuning[bdf]) for bdf in bdfs}
        for entry in upgraded["device_tuning"].values():
            entry.setdefault("mapping_variant", 0)
            entry.setdefault("topology_trials", {})
        upgraded["schema"] = "nvparadise.tune.v11"
        return upgraded

    first_target = candidates[0]
    native_counts = campaign.get("native_sm_counts")
    if not isinstance(native_counts, dict):
        native_counts = state.get("native_sm_counts")
    if not isinstance(native_counts, dict):
        native_counts = {}
    upgraded = dict(campaign)
    tuning = {
        bdf: _new_device_tuning_entry(first_target, candidates, native_counts.get(bdf))
        for bdf in bdfs
    }
    history = campaign.get("results")
    if isinstance(history, list):
        for result in history:
            if not isinstance(result, dict):
                continue
            if result.get("stage") == "topology-boot":
                continue
            reports = _campaign_result_reports(args, result)
            outcomes = _classify_parallel_reports(reports)
            by_pci = {
                item.get("pci"): item
                for item in result.get("gpus", [])
                if isinstance(item, dict) and isinstance(item.get("pci"), str)
            }
            recorded_targets = result.get("targets_by_pci")
            if not isinstance(recorded_targets, dict):
                recorded_targets = {}
            uniform_target = result.get("target_sm")
            for bdf in bdfs:
                if bdf not in outcomes and bdf not in by_pci:
                    continue
                target = recorded_targets.get(bdf, uniform_target)
                if target not in candidates:
                    continue
                outcome = outcomes.get(bdf)
                if outcome is None:
                    old = by_pci.get(bdf)
                    outcome = (
                        "passed"
                        if old and old.get("passed") is True
                        else "inconclusive"
                    )
                entry = tuning[bdf]
                entry["index"] = candidates.index(target)
                entry["candidate_sm"] = target
                if outcome == "passed":
                    entry.update(
                        status="stable",
                        last_stable_sm=target,
                        selected_sm=target,
                    )
                elif outcome == "failed":
                    failed = set(entry.get("known_failed_sms", []))
                    failed.add(target)
                    entry["known_failed_sms"] = sorted(failed, reverse=True)
                    next_index = entry["index"] + 1
                    if next_index < len(candidates):
                        entry.update(
                            status="pending",
                            index=next_index,
                            candidate_sm=candidates[next_index],
                        )
                    else:
                        entry["status"] = "exhausted"
                else:
                    entry["status"] = "pending"
                    entry["inconclusive_runs"] = (
                        int(entry.get("inconclusive_runs", 0)) + 1
                    )
    upgraded.update(
        schema="nvparadise.tune.v11",
        phase="per-gpu-descending",
        device_tuning=tuning,
        complete=all(entry.get("status") == "stable" for entry in tuning.values()),
    )
    return upgraded


def _per_gpu_target_map(campaign: dict, bdfs: list[str]) -> dict[str, int]:
    tuning = campaign.get("device_tuning")
    if not isinstance(tuning, dict):
        raise HostError("per-GPU campaign state is missing")
    targets: dict[str, int] = {}
    for bdf in bdfs:
        entry = tuning.get(bdf)
        if not isinstance(entry, dict):
            raise HostError(f"per-GPU campaign state is missing for {bdf}")
        value = (
            entry.get("selected_sm")
            if entry.get("status") == "stable"
            else entry.get("candidate_sm")
        )
        if value not in TARGETS:
            raise HostError(f"per-GPU campaign has no valid target for {bdf}")
        targets[bdf] = value
    return targets


def _per_gpu_mapping_variants(campaign: dict, bdfs: list[str]) -> dict[str, int]:
    tuning = campaign.get("device_tuning")
    if not isinstance(tuning, dict):
        raise HostError("per-GPU campaign state is missing")
    variants: dict[str, int] = {}
    for bdf in bdfs:
        entry = tuning.get(bdf)
        value = entry.get("mapping_variant", 0) if isinstance(entry, dict) else None
        if type(value) is not int or value < 0:
            raise HostError(
                f"per-GPU campaign has an invalid mapping variant for {bdf}"
            )
        variants[bdf] = value
    return variants


def _state_mapping_variants(state: dict, bdfs: list[str]) -> dict[str, int]:
    raw = state.get("mapping_variants_by_pci")
    raw = raw if isinstance(raw, dict) else {}
    variants: dict[str, int] = {}
    for bdf in bdfs:
        value = raw.get(bdf, 0)
        variants[bdf] = value if type(value) is int and value >= 0 else 0
    return variants


def _update_state_device_tuning(
    state: dict,
    campaign: dict,
    bdfs: list[str],
    *,
    cold_boot_required: bool,
) -> None:
    existing = {
        entry.get("pci"): dict(entry)
        for entry in _state_devices(state)
        if isinstance(entry.get("pci"), str)
    }
    tuning = campaign["device_tuning"]
    devices = []
    for bdf in bdfs:
        progress = tuning[bdf]
        target = (
            progress.get("selected_sm")
            if progress.get("status") == "stable"
            else progress.get("candidate_sm")
        )
        device = existing.get(bdf, {"pci": bdf})
        device.update(
            target_sm=target,
            mapping_variant=progress.get("mapping_variant", 0),
            tuning_status=progress.get("status"),
            known_failed_sms=list(progress.get("known_failed_sms", [])),
            cold_boot_required=cold_boot_required,
        )
        stable = progress.get("last_stable_sm")
        if stable in TARGETS:
            device["last_stable_sm"] = stable
        result_path = progress.get("last_stress_result")
        if isinstance(result_path, str):
            device["last_stress_result"] = result_path
        devices.append(device)
    targets = _per_gpu_target_map(campaign, bdfs)
    state["devices"] = devices
    state["pcis"] = list(bdfs)
    state["targets_by_pci"] = targets
    state["target_sm"] = (
        next(iter(targets.values())) if len(set(targets.values())) == 1 else None
    )
    state["cold_boot_required"] = cold_boot_required


def _advance_per_gpu_reports(
    args: argparse.Namespace,
    state: dict,
    campaign: dict,
    bdfs: list[str],
    reports: list[dict],
) -> int:
    outcomes = _classify_parallel_reports(reports)
    tuning = campaign["device_tuning"]
    candidates = campaign["candidates"]
    by_pci = {report.get("pci"): report for report in reports}
    tested_variants = {bdf: tuning[bdf].get("mapping_variant", 0) for bdf in bdfs}
    lowered: dict[str, dict[str, int]] = {}
    remapped: dict[str, dict] = {}
    install_root = _runtime_install_root(args.install_root, state)
    for bdf in bdfs:
        entry = tuning[bdf]
        if entry.get("status") == "stable":
            continue
        target = entry.get("candidate_sm")
        outcome = outcomes.get(bdf, "inconclusive")
        report = by_pci.get(bdf)
        if report is None:
            continue
        if outcome == "passed":
            entry.update(
                status="stable",
                last_stable_sm=target,
                selected_sm=target,
                selected_mapping_variant=entry.get("mapping_variant", 0),
                last_stress_result=(
                    report.get("result_path") if isinstance(report, dict) else None
                ),
            )
            continue
        if outcome == "inconclusive":
            entry["inconclusive_runs"] = int(entry.get("inconclusive_runs", 0)) + 1
            entry["status"] = "pending"
            continue
        entry["last_stress_result"] = report.get("result_path")
        receipt = topology_boot_receipt(install_root, bdf, target)
        selection = (
            _next_mapping_variant(entry, target, report, receipt)
            if isinstance(report.get("result_path"), str)
            else None
        )
        if selection is not None:
            failed = {
                value
                for value in entry.get("known_failed_sms", [])
                if isinstance(value, int) and value in TARGETS and value != target
            }
            entry.update(
                status="pending",
                mapping_variant=selection["mapping_variant"],
                known_failed_sms=sorted(failed, reverse=True),
                inconclusive_runs=max(1, int(entry.get("inconclusive_runs", 0))),
                topology_variant_reason={
                    "failed_sm": target,
                    **selection,
                },
            )
            remapped[bdf] = dict(entry["topology_variant_reason"])
            continue
        failed = {
            value
            for value in entry.get("known_failed_sms", [])
            if isinstance(value, int) and value in TARGETS
        }
        failed.add(target)
        entry["known_failed_sms"] = sorted(failed, reverse=True)
        index = entry.get("index")
        next_index = index + 1 if isinstance(index, int) else len(candidates)
        if next_index >= len(candidates):
            entry["status"] = "exhausted"
            continue
        next_target = candidates[next_index]
        lowered[bdf] = {"failed_sm": target, "next_candidate_sm": next_target}

    campaign["results"].append(
        {
            "targets_by_pci": {
                bdf: by_pci[bdf].get("target_sm")
                for bdf in by_pci
                if isinstance(by_pci[bdf], dict)
            },
            "passed": all(outcome == "passed" for outcome in outcomes.values()),
            "outcomes": outcomes,
            "gpus": [
                {
                    "pci": report.get("pci"),
                    "target_sm": report.get("target_sm"),
                    "mapping_variant": tested_variants.get(report.get("pci"), 0),
                    "passed": report.get("passed") is True,
                    "classification": outcomes.get(report.get("pci"), "inconclusive"),
                    "result_path": report.get("result_path"),
                }
                for report in reports
            ],
            "boot_id": boot_id(),
        }
    )
    hold = _tuning_diagnostic_hold(state, campaign)
    if hold is not None:
        campaign.update(phase="diagnostics-required", complete=False)
        state["auto_tune"] = campaign
        write_json(args.state_path, state)
        _print(hold)
        return 2

    # Commit proposed reductions only after the campaign-wide diagnostic gate.
    for bdf, reduction in lowered.items():
        next_target = reduction["next_candidate_sm"]
        tuning[bdf].update(
            status="pending",
            index=candidates.index(next_target),
            candidate_sm=next_target,
            mapping_variant=0,
        )
    exhausted = [bdf for bdf in bdfs if tuning[bdf].get("status") == "exhausted"]
    if exhausted:
        campaign.update(
            phase="per-gpu-no-stable-candidate",
            complete=True,
            finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        )
        state["auto_tune"] = campaign
        write_json(args.state_path, state)
        restored = _restore_managed_configuration(args, state)
        _print(
            {
                "status": "no-stable-candidate-hook-removed",
                "gpus": exhausted,
                "next": restored["next"],
            }
        )
        return REBOOT_REQUIRED

    complete = all(tuning[bdf].get("status") == "stable" for bdf in bdfs)
    if complete:
        selected = {bdf: tuning[bdf]["selected_sm"] for bdf in bdfs}
        campaign.update(
            phase="complete",
            complete=True,
            selected_sms=selected,
            finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        )
        state["auto_tune"] = campaign
        _update_state_device_tuning(state, campaign, bdfs, cold_boot_required=False)
        state["last_stress_results"] = {
            bdf: tuning[bdf].get("last_stress_result") for bdf in bdfs
        }
        write_json(args.state_path, state)
        _print(
            {
                "status": "auto-tune-complete",
                "selected_sms": selected,
                "gpus": [{"pci": bdf, "selected_sm": selected[bdf]} for bdf in bdfs],
            }
        )
        return 0

    targets = _per_gpu_target_map(campaign, bdfs)
    if not lowered and not remapped:
        campaign.update(phase="isolated-retest-required", complete=False)
        state["auto_tune"] = campaign
        write_json(args.state_path, state)
        _print(
            {
                "status": "per-gpu-isolated-retest-required",
                "targets_by_pci": targets,
                "outcomes": outcomes,
                "next": "Targets are unchanged. The next qualification runs GPUs "
                "one at a time and stops on failure. Confirm the driver is "
                "healthy before retrying; no topology power cycle was armed.",
            }
        )
        return 2
    campaign.update(
        phase=("fault-directed-topology" if remapped else "per-gpu-descending"),
        complete=False,
    )
    armed = _arm_tuning_target(args, bdfs, targets, campaign=campaign)
    armed["auto_tune"] = campaign
    _update_state_device_tuning(armed, campaign, bdfs, cold_boot_required=True)
    write_json(args.state_path, armed)
    _print(
        {
            "status": (
                "per-gpu-topology-variants-armed"
                if remapped
                else "per-gpu-candidates-armed"
            ),
            "targets_by_pci": targets,
            "mapping_variants_by_pci": _per_gpu_mapping_variants(campaign, bdfs),
            "lowered": lowered,
            "remapped": remapped,
            "outcomes": outcomes,
            "next": (
                "Fully power off and boot. Failed GPUs will use an untried audited "
                "topology mapping at the same SM count when available; only GPUs "
                "that exhausted those mappings use their next lower candidate."
            ),
            "after_boot": "Run: " + _start_command(args),
        }
    )
    return REBOOT_REQUIRED


def _command_tune_per_gpu(
    args: argparse.Namespace,
    state: dict,
    campaign: dict,
    bdfs: list[str],
) -> int:
    hold = _tuning_diagnostic_hold(state, campaign)
    if hold is not None:
        _print(hold)
        return 2
    targets = _per_gpu_target_map(campaign, bdfs)
    mapping_variants = _per_gpu_mapping_variants(campaign, bdfs)
    _risk_gate(args, max(targets.values()))
    armed_targets = _device_targets(state, bdfs)
    armed_variants = _state_mapping_variants(state, bdfs)
    if armed_targets != targets or armed_variants != mapping_variants:
        armed = _arm_tuning_target(args, bdfs, targets, campaign=campaign)
        armed["auto_tune"] = campaign
        _update_state_device_tuning(armed, campaign, bdfs, cold_boot_required=True)
        write_json(args.state_path, armed)
        _print(
            {
                "status": "per-gpu-candidates-armed",
                "targets_by_pci": targets,
                "mapping_variants_by_pci": mapping_variants,
                "next": "Fully power off and boot to apply the per-GPU candidates.",
                "after_boot": "Run: " + _start_command(args),
            }
        )
        return REBOOT_REQUIRED

    install_root = _runtime_install_root(args.install_root, state)
    failures = {
        bdf: topology_boot_failure(install_root, bdf, targets[bdf]) for bdf in bdfs
    }
    failures = {
        bdf: receipt for bdf, receipt in failures.items() if receipt is not None
    }
    current_reports: dict[str, dict] = {}
    current_counts: dict[str, object] = {}
    live_failures: dict[str, str] = {}
    driver_autoload_race = bool(failures) and all(
        isinstance(receipt.get("error"), str)
        and receipt["error"].startswith("driver is loaded before SM")
        for receipt in failures.values()
    )
    if driver_autoload_race:
        # A PCI rescan can race udev's modalias handling on large rigs.  The
        # helper receipt is not a topology failure when every CUDA device is
        # live at its requested target.  Reinstall the serialized hook and
        # qualify this already-correct boot instead of forcing another cycle.
        for bdf in bdfs:
            try:
                with _progress(f"Verifying recovered topology on {bdf}"):
                    report = current_sm_report(install_root, bdf)
                current_reports[bdf] = report
                current_counts[bdf] = report.get("cuda", {}).get("reported_sms")
            except HostError as error:
                live_failures[bdf] = str(error)
                break
        recovered = (
            not live_failures
            and len(current_reports) == len(bdfs)
            and all(current_counts.get(bdf) == targets[bdf] for bdf in bdfs)
        )
        if recovered:
            print(
                "The pre-driver hook was interrupted by a concurrent NVIDIA "
                "autoload, but every live GPU has the requested topology. "
                "Rearming the serialized hook and continuing qualification.",
                file=sys.stderr,
                flush=True,
            )
            campaign.update(phase="per-gpu-descending", complete=False)
            armed = _arm_tuning_target(
                args, bdfs, targets, current_reports, campaign=campaign
            )
            armed["auto_tune"] = campaign
            _update_state_device_tuning(armed, campaign, bdfs, cold_boot_required=False)
            state.clear()
            state.update(armed)
            write_json(args.state_path, state)
            failures = {}
            live_failures = {}
    if failures:
        boot_successes = {
            bdf: (
                False
                if bdf in failures
                else topology_boot_succeeded(install_root, bdf, targets[bdf])
            )
            for bdf in bdfs
        }
        errors = {bdf: str(receipt.get("error")) for bdf, receipt in failures.items()}
        result = {
            "stage": "topology-boot",
            "errors": errors,
            "targets_by_pci": targets,
        }
        if _incomplete_cold_cycle_failure(result):
            armed = _arm_tuning_target(args, bdfs, targets, campaign=campaign)
            armed["auto_tune"] = campaign
            _update_state_device_tuning(armed, campaign, bdfs, cold_boot_required=True)
            write_json(args.state_path, armed)
            _print(
                {
                    "status": "candidate-cold-cycle-retry-armed",
                    "targets_by_pci": targets,
                    "errors": errors,
                    "next": "Fully remove host and GPU power, then boot and retry.",
                }
            )
            return REBOOT_REQUIRED
        first_failed = next(bdf for bdf in bdfs if bdf in failures)
        failure_result, campaign_entry = _topology_boot_failure_records(
            bdfs,
            targets[first_failed],
            failures,
            boot_successes,
        )
        campaign_entry["targets_by_pci"] = targets
        campaign["results"].append(campaign_entry)
        campaign.update(
            phase="topology-apply-failed",
            complete=False,
        )
        state["auto_tune"] = campaign
        restored = _restore_managed_configuration(args, state)
        _print(
            {
                "status": "topology-apply-failed-native-restored",
                "attempted_targets": targets,
                "candidate_marked_unstable": False,
                "failure": failure_result,
                "next": restored["next"],
            }
        )
        return REBOOT_REQUIRED

    receipt_variant_mismatches = {}
    for bdf in bdfs:
        receipt = topology_boot_receipt(install_root, bdf, targets[bdf])
        card_target = receipt.get("card_target") if isinstance(receipt, dict) else None
        observed_variant = (
            card_target.get("mapping_variant", 0)
            if isinstance(card_target, dict)
            else 0
        )
        if observed_variant != mapping_variants[bdf]:
            receipt_variant_mismatches[bdf] = observed_variant
    if receipt_variant_mismatches:
        armed = _arm_tuning_target(args, bdfs, targets, campaign=campaign)
        armed["auto_tune"] = campaign
        _update_state_device_tuning(armed, campaign, bdfs, cold_boot_required=True)
        write_json(args.state_path, armed)
        _print(
            {
                "status": "topology-variant-cold-cycle-required",
                "targets_by_pci": targets,
                "mapping_variants_by_pci": mapping_variants,
                "observed_mapping_variants": receipt_variant_mismatches,
                "next": "Fully power off and boot to apply the selected per-GPU "
                "topology variants.",
                "after_boot": "Run: " + _start_command(args),
            }
        )
        return REBOOT_REQUIRED

    for bdf in bdfs:
        if bdf in current_reports:
            continue
        try:
            with _progress(f"Checking live topology on {bdf}"):
                report = current_sm_report(install_root, bdf)
            current_reports[bdf] = report
            current_counts[bdf] = report.get("cuda", {}).get("reported_sms")
        except HostError as error:
            if topology_boot_succeeded(install_root, bdf, targets[bdf]):
                live_failures[bdf] = str(error)
            else:
                raise HostError(
                    f"cannot prove that {targets[bdf]} SM was applied on {bdf}: {error}"
                ) from error
    if live_failures:
        synthetic = []
        for bdf in bdfs:
            target = targets[bdf]
            if bdf in live_failures:
                synthetic.append(
                    {
                        "pci": bdf,
                        "target_sm": target,
                        "passed": False,
                        "device_failure": True,
                        "checks": {
                            "sm_execution": {
                                "passed": False,
                                "stderr": live_failures[bdf],
                            }
                        },
                    }
                )
            else:
                synthetic.append(
                    {"pci": bdf, "target_sm": target, "passed": False, "checks": {}}
                )
        return _advance_per_gpu_reports(args, state, campaign, bdfs, synthetic)

    mismatched = {
        bdf: current_counts[bdf]
        for bdf in bdfs
        if current_counts.get(bdf) != targets[bdf]
    }
    if mismatched:
        armed = _arm_tuning_target(
            args, bdfs, targets, current_reports, campaign=campaign
        )
        armed["auto_tune"] = campaign
        _update_state_device_tuning(armed, campaign, bdfs, cold_boot_required=True)
        write_json(args.state_path, armed)
        _print(
            {
                "status": "per-gpu-candidates-armed",
                "targets_by_pci": targets,
                "observed_sms": current_counts,
                "next": "Fully power off and boot to apply the per-GPU candidates.",
                "after_boot": "Run: " + _start_command(args),
            }
        )
        return REBOOT_REQUIRED

    for index, bdf in enumerate(bdfs):
        report = current_reports[bdf]
        if isinstance(report.get("gpcs"), list):
            model = topology_model(report)
            if not model["counts_match"] or model["hardware_sms"] != targets[bdf]:
                raise TopologyError(
                    f"{bdf} topology does not match its {targets[bdf]}-SM candidate"
                )
            if index:
                print(file=sys.stderr)
            animate_topology(model, stream=sys.stderr, delay_seconds=0.018)

    pending = [
        bdf for bdf in bdfs if campaign["device_tuning"][bdf].get("status") != "stable"
    ]
    if not pending:
        campaign.update(
            complete=True,
            phase="complete",
            selected_sms=targets,
            finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        )
        state["auto_tune"] = campaign
        _update_state_device_tuning(state, campaign, bdfs, cold_boot_required=False)
        write_json(args.state_path, state)
        _print(
            {
                "status": "auto-tune-complete",
                "selected_sms": targets,
            }
        )
        return 0

    pending_targets = {bdf: targets[bdf] for bdf in pending}
    summary = ", ".join(f"{bdf}={pending_targets[bdf]} SM" for bdf in pending)
    print(f"Testing per-GPU candidates: {summary}.", file=sys.stderr, flush=True)
    duration_minutes = max(1, round(args.duration_seconds / 60))
    isolated = any(
        campaign["device_tuning"][bdf].get("inconclusive_runs", 0) > 0
        for bdf in pending
    )
    with _exclusive_gpu_qualification():
        with _progress(
            f"Reliability testing {len(pending)} GPU"
            f"{'s' if len(pending) != 1 else ''} "
            f"{'individually' if isolated else 'in parallel'} "
            f"(up to {duration_minutes} min per GPU)"
        ):
            reports = _run_pending_qualification(
                args, state, campaign, pending, pending_targets
            )
    return _advance_per_gpu_reports(args, state, campaign, bdfs, reports)


def command_tune(args: argparse.Namespace) -> int:
    require_root()
    validate_managed_paths(
        args.install_root,
        args.config_path,
        args.service_path,
        args.state_path,
        DEFAULT_SYSCTL_PATH,
    )
    state = _state_or_error(args.state_path)
    hold = native_baseline_hold(state, boot_id())
    if hold is not None:
        _print(hold)
        return 2
    bdfs = _configured_pcis(state)
    _require_configured_pcis(state, bdfs)
    campaign_key = "auto_tune"
    campaign = state.get(campaign_key)
    per_gpu_campaign = _upgrade_multi_gpu_campaign(args, state, campaign, bdfs)
    if per_gpu_campaign is not None:
        if per_gpu_campaign is not campaign:
            state[campaign_key] = per_gpu_campaign
            write_json(args.state_path, state)
        resumed = _resume_fault_directed_variants(args, state, per_gpu_campaign, bdfs)
        if resumed:
            state[campaign_key] = per_gpu_campaign
            write_json(args.state_path, state)
        return _command_tune_per_gpu(args, state, per_gpu_campaign, bdfs)
    index = campaign.get("index") if isinstance(campaign, dict) else None
    candidates = campaign.get("candidates") if isinstance(campaign, dict) else None
    campaign_matches = (
        isinstance(campaign, dict)
        and campaign.get("schema") == "nvparadise.tune.v8"
        and campaign.get("mode") == "auto"
        and campaign.get("profile") == args.profile
        and campaign.get("duration_seconds") == args.duration_seconds
        and campaign.get("pcis") == bdfs
        and campaign.get("candidate_policy") == "audited-package-recipes"
        and campaign.get("qualification") == "cuda-vram-pearlhash-when-installed"
        and _campaign_candidates_are_audited(candidates)
        and isinstance(index, int)
        and 0 <= index < len(candidates)
        and isinstance(campaign.get("results"), list)
    )
    if not campaign_matches:
        armed_target = state.get("target_sm")
        if armed_target not in TARGETS or armed_target > AUTO_TUNE_MAX:
            raise HostError(
                "the currently armed topology cannot begin automatic tuning; "
                "restore the native topology and run nvparadise start"
            )
        native_counts = state.get("native_sm_counts")
        campaign = _new_auto_campaign(
            args,
            bdfs,
            native_counts if isinstance(native_counts, dict) else {},
            armed_target,
        )
        # Persist the campaign before the first probe. If the process or SSH
        # session is interrupted, the next invocation can still classify and
        # recover a boot-helper failure without probing a driverless GPU.
        state[campaign_key] = campaign
        write_json(args.state_path, state)

    cleanup_retry = _cleanup_false_negative_retry_target(args, campaign, bdfs)
    if cleanup_retry is not None:
        campaign["index"] -= 1
        campaign["results"].pop()
        campaign.update(
            phase="retry-cleanup-false-negative",
            complete=False,
        )
        campaign.pop("failed_sm", None)
        campaign.pop("selected_sm", None)
        campaign.pop("finished_utc", None)
        known_failed = campaign.get("known_failed_sms")
        if isinstance(known_failed, list):
            campaign["known_failed_sms"] = [
                value for value in known_failed if value != cleanup_retry
            ]
        print(
            f"The prior {cleanup_retry}-SM result was a miner cleanup false "
            "negative; rearming and requalifying the same live topology.",
            file=sys.stderr,
            flush=True,
        )
        state = _arm_tuning_target(args, bdfs, cleanup_retry)
        state[campaign_key] = campaign
        write_json(args.state_path, state)

    target = campaign["candidates"][campaign["index"]]
    _risk_gate(args, target)
    current_counts = {}
    current_reports = {}
    probe_failures: dict[str, str] = {}
    boot_failures: dict[str, str] = {}
    install_root = _runtime_install_root(args.install_root, state)

    # Inspect boot receipts as a set before invoking CUDA. The modprobe hook is
    # intentionally fail-fast, so a failure on one GPU means later GPUs have
    # no receipt at all. Looking at devices one at a time used to hide the real
    # failing BDF behind CUDA_ERROR_NO_DEVICE from the first unattempted GPU.
    boot_succeeded_by_pci: dict[str, bool] = {}
    if not campaign.get("complete"):
        failure_receipts, boot_succeeded_by_pci = _current_boot_topology_receipts(
            install_root, bdfs, target
        )
        if failure_receipts:
            failure_result, campaign_entry = _topology_boot_failure_records(
                bdfs, target, failure_receipts, boot_succeeded_by_pci
            )
            campaign["results"].append(campaign_entry)
            return _advance_after_candidate_failure(
                args, state, campaign, bdfs, target, failure_result
            )

    for bdf in bdfs:
        try:
            with _progress(f"Checking live topology on {bdf}"):
                current = current_sm_report(install_root, bdf)
            current_reports[bdf] = current
            current_counts[bdf] = current.get("cuda", {}).get("reported_sms")
        except HostError as error:
            boot_succeeded = boot_succeeded_by_pci.get(bdf)
            if boot_succeeded is None:
                boot_succeeded = topology_boot_succeeded(install_root, bdf, target)
            if campaign.get("complete"):
                raise HostError(
                    f"cannot verify live topology for {bdf}: {error}"
                ) from error
            if boot_succeeded:
                probe_failures[bdf] = str(error)
            else:
                boot_failures[bdf] = (
                    "the topology helper produced no successful current-boot "
                    f"receipt before CUDA probing failed: {error}"
                )
    if boot_failures or probe_failures:
        failure_stage = "topology-boot" if boot_failures else "cuda-live-topology"
        failure_errors = {**boot_failures, **probe_failures}
        failure_result = {
            "schema": "nvparadise.live-topology-failure.v1",
            "passed": False,
            "stage": failure_stage,
            "target_sm": target,
            "errors": failure_errors,
        }
        campaign["results"].append(
            {
                "target_sm": target,
                "passed": False,
                "stage": failure_stage,
                "gpus": [
                    {
                        "pci": bdf,
                        "passed": bdf not in failure_errors,
                        "error": failure_errors.get(bdf),
                    }
                    for bdf in bdfs
                ],
                "boot_id": boot_id(),
            }
        )
        return _advance_after_candidate_failure(
            args, state, campaign, bdfs, target, failure_result
        )
    if campaign.get("complete"):
        selected = campaign.get("selected_sm")
        if selected not in TARGETS:
            _print(
                {
                    "status": "no-stable-candidate",
                    "tested_sms": [
                        entry["target_sm"] for entry in campaign.get("results", [])
                    ],
                    "selected_sm": None,
                }
            )
            return 2
        if any(count != selected for count in current_counts.values()):
            armed = _arm_tuning_target(args, bdfs, selected)
            armed[campaign_key] = campaign
            write_json(args.state_path, armed)
            _print(
                {
                    "status": "selected-topology-rearmed",
                    "selected_sm": selected,
                    "next": "Fully power off and boot to apply the selected stable topology.",
                    "after_boot": "Run: " + _start_command(args),
                }
            )
            return REBOOT_REQUIRED
        state.update(
            target_sm=selected,
            last_stable_sm=selected,
            cold_boot_required=False,
        )
        for device in _state_devices(state):
            device.update(
                target_sm=selected,
                last_stable_sm=selected,
                cold_boot_required=False,
            )
        write_json(args.state_path, state)
        _print(
            {
                "status": "auto-tune-complete",
                "selected_sm": selected,
                "tested_sms": [entry["target_sm"] for entry in campaign["results"]],
            }
        )
        return 0
    if any(count != target for count in current_counts.values()):
        armed = _arm_tuning_target(args, bdfs, target, current_reports)
        armed[campaign_key] = campaign
        write_json(args.state_path, armed)
        _print(
            {
                "status": "candidate-armed",
                "candidate_sm": target,
                "observed_sms": current_counts,
                "next": f"Fully power off, boot, then rerun nvparadise {args.command}.",
                "after_boot": "Run: " + _start_command(args),
            },
        )
        return REBOOT_REQUIRED

    for index, bdf in enumerate(bdfs):
        report = current_reports.get(bdf)
        if isinstance(report, dict) and isinstance(report.get("gpcs"), list):
            model = topology_model(report)
            if not model["counts_match"] or model["hardware_sms"] != target:
                raise TopologyError(
                    f"{bdf} topology does not match the {target}-SM tuning candidate"
                )
            if index:
                print(file=sys.stderr)
            animate_topology(
                model,
                stream=sys.stderr,
                delay_seconds=0.018,
            )

    last_stable = campaign.get("last_stable_sm")
    print(
        f"Testing {target}-SM candidate; last qualified topology: "
        + (f"{last_stable} SM." if last_stable in TARGETS else "none yet."),
        file=sys.stderr,
        flush=True,
    )
    print(
        "Testing GPU compute, memory and stability. The workload test runs when available.",
        file=sys.stderr,
        flush=True,
    )

    duration_minutes = max(1, round(args.duration_seconds / 60))
    qualification_scope = (
        f"{len(bdfs)} GPUs in parallel" if len(bdfs) > 1 else f"GPU {bdfs[0]}"
    )
    with _exclusive_gpu_qualification():
        with _progress(
            f"Reliability testing {qualification_scope} at {target} SM "
            f"(up to {duration_minutes} min)"
        ):
            reports = _run_stress_parallel(args, state, bdfs, target)
    passed = all(report["passed"] for report in reports)
    campaign["results"].append(
        {
            "target_sm": target,
            "passed": passed,
            "gpus": [
                {
                    "pci": report["pci"],
                    "passed": report["passed"],
                    "result_path": report["result_path"],
                }
                for report in reports
            ],
            "boot_id": boot_id(),
        }
    )
    stress_result = (
        reports[0]
        if len(reports) == 1
        else {
            "schema": "nvparadise.multi-stress-result.v1",
            "gpu_count": len(reports),
            "passed": passed,
            "gpus": reports,
        }
    )
    if passed:
        campaign["last_stable_sm"] = target
        state.update(
            target_sm=target,
            last_stable_sm=target,
            last_stress_results={
                report["pci"]: report["result_path"] for report in reports
            },
            cold_boot_required=False,
        )
        state["devices"] = [
            {
                "pci": report["pci"],
                "target_sm": target,
                "last_stable_sm": target,
                "last_stress_result": report["result_path"],
                "cold_boot_required": False,
            }
            for report in reports
        ]
        campaign.update(
            complete=True,
            selected_sm=target,
            finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        )
        state[campaign_key] = campaign
        write_json(args.state_path, state)
        _print(
            {
                "status": "auto-tune-complete",
                "selected_sm": target,
                "stress": stress_result,
            },
        )
        return 0

    return _advance_after_candidate_failure(
        args, state, campaign, bdfs, target, stress_result
    )


def _restore_managed_configuration(
    args: argparse.Namespace,
    state: dict | None = None,
    *,
    clear_campaign: bool = False,
) -> dict:
    require_root()
    validate_managed_paths(
        args.install_root,
        args.config_path,
        args.service_path,
        args.state_path,
        DEFAULT_SYSCTL_PATH,
    )
    state = state or _state_or_error(args.state_path)
    _backup_root, backups = _validated_backups(args, state)
    restore_plan: list[tuple[str, Path, bytes | None, int | None]] = []
    for path, marker in _managed_specs(args):
        entry = backups[str(path)]
        backup_matches_current = False
        if path.is_symlink():
            raise HostError(f"refusing to restore over symlink: {path}")
        if path.exists():
            if not path.is_file():
                raise HostError(
                    f"refusing to restore over non-regular managed path: {path}"
                )
            if entry["existed"] and sha256_file(path) == entry["sha256"]:
                backup_matches_current = True
            text = path.read_text(errors="replace")
            if not backup_matches_current and marker not in text:
                raise HostError(
                    f"refusing to replace file without NVParadise marker: {path}"
                )
        if backup_matches_current:
            restore_plan.append(("keep", path, None, None))
        elif entry["existed"]:
            backup_path = Path(entry["backup"])
            restore_plan.append(
                (
                    "restore",
                    path,
                    backup_path.read_bytes(),
                    backup_path.stat().st_mode & 0o777,
                )
            )
        elif path.exists():
            restore_plan.append(("remove", path, None, None))
        else:
            restore_plan.append(("keep", path, None, None))

    # All paths, markers, backup hashes, and payloads are validated before the
    # first externally visible rollback mutation.
    run(["systemctl", "disable", args.service_path.name], timeout=60)
    for action, path, payload, mode in restore_plan:
        if action == "remove":
            path.unlink()
        elif action == "restore":
            assert payload is not None and mode is not None
            atomic_write(path, payload, mode)
    run(["systemctl", "daemon-reload"], timeout=60)
    run(["sysctl", "--system"], timeout=120)
    hugepages_before = state.get("hugepages_before")
    if isinstance(hugepages_before, int) and hugepages_before >= 0:
        run(
            ["sysctl", "-w", f"vm.nr_hugepages={hugepages_before}"],
            timeout=60,
        )
    rolled_back_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    state.update(
        {
            "rolled_back_utc": rolled_back_utc,
            "cold_boot_required": True,
            "target_sm": None,
        }
    )
    for device in _state_devices(state):
        device["target_sm"] = None
        device["cold_boot_required"] = True
    if "native_baseline" in state:
        state["native_baseline_rollback"] = state.pop("native_baseline")
    if clear_campaign:
        # A user-requested rollback ends the active campaign.  Keep an audit
        # copy, but remove every active target so Start creates a fresh run
        # rather than being blocked by (or resuming) pre-rollback failures.
        active_keys = (
            "auto_tune",
            "targets_by_pci",
            "tune",
            "experimental_tune",
            "last_stable_sm",
            "last_stress_result",
            "last_stress_results",
            "last_stress_boot_id",
            "armed_boot_id",
            "armed_utc",
        )
        archived = {key: state.pop(key) for key in active_keys if key in state}
        if archived:
            history = state.get("auto_tune_rollback_history")
            history = list(history) if isinstance(history, list) else []
            history.append(
                {
                    "archived_utc": rolled_back_utc,
                    "reason": "user-requested-boot-configuration-rollback",
                    "active_state": archived,
                }
            )
            state["auto_tune_rollback_history"] = history[-8:]
        state["mode"] = "rolled-back"
    write_json(args.state_path, state)
    return {
        "status": "sm-topology-hook-removed",
        "cmpunlocker_removed": False,
        "next": (
            "Fully power off, then boot to return to the pre-NVParadise boot configuration. "
            "Any install hook that existed before NVParadise will become effective again."
        ),
    }


def command_rollback(args: argparse.Namespace) -> int:
    _print(_restore_managed_configuration(args, clear_campaign=True))
    return REBOOT_REQUIRED


def build_parser() -> argparse.ArgumentParser:
    """Bind current command handlers to the shared parser definitions."""
    return build_command_parser(
        {
            "overview": command_overview,
            "common": command_common,
            "workflow": command_workflow,
            "start": command_start,
            "status": command_status,
            "force": command_force,
            "rollback": command_rollback,
            "tensor": command_tensor,
            "benchmark": command_benchmark,
            "driver": command_driver,
            "supported": command_supported,
            "unlock": command_unlock,
            "p2p": command_p2p,
            "cmp100": command_cmp100,
            "ecc": command_ecc,
            "efi": command_efi,
            "qualify": command_qualify,
            "libraries": command_libraries,
            "links": command_links,
            "tuning": command_tuning,
            "pcie": command_pcie,
        },
        cmp_checkout=_default_cmp_checkout(),
        qualification_results_root=qualification.ROOT,
        link_results_root=linkcheck.ROOT,
    )


def _prompt_forced_target() -> int | None:
    allowed = tuple(sorted(TARGETS))
    print(
        "\nEnter one audited package SM count: "
        + ", ".join(str(target) for target in allowed)
        + ".",
        file=sys.stderr,
    )
    while True:
        try:
            value = input("SM count › ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nCancelled.", file=sys.stderr)
            return None
        if not value:
            print("Cancelled.", file=sys.stderr)
            return None
        try:
            target = int(value, 10)
        except ValueError:
            target = -1
        if target in TARGETS:
            return target
        print(
            "Choose one of: " + ", ".join(str(target) for target in allowed) + ".",
            file=sys.stderr,
        )


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv:
        if not screen.available():
            print_banner()
        selected = interactive_argv(lambda args: _execute_argv(args, interactive=True))
        if selected is None:
            return 0
        raw_argv = selected
    return _execute_argv(raw_argv)


def _execute_argv(raw_argv: list[str], *, interactive: bool = False) -> int:
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if args.command == "advanced":
        args.command = args.advanced_command
        raw_argv = raw_argv[1:]
    preconfirmed = False
    try:
        if args.command == "unlock":
            # One command for the whole CMP 170HX unlock: staging, the power cycle,
            # then SM tuning. Each run does the next step that is due; a dry run
            # previews that step without continuing into it.
            step = _route_unlock(parser, args)
            if isinstance(step, int):
                return step
            if step is not None:
                raw_argv = ["start"]
                args = parser.parse_args(raw_argv)
                args.via_unlock = True
                preconfirmed = step == "consented"
                if preconfirmed:
                    print(
                        "Continuing with SM tuning, confirmed together with the unlock plan.",
                        file=sys.stderr,
                    )
        if args.command in {"start", "force"}:
            baseline = native_baseline_hold(_state_document(args.state_path), boot_id())
            if baseline is not None:
                _print(baseline)
                return 2
        if args.command == "start":
            preflight_state = _state_document(args.state_path)
            hold = _tuning_diagnostic_hold(preflight_state)
            if hold is not None:
                preview = copy.deepcopy(preflight_state)
                preview_campaign = preview.get("auto_tune")
                preview_bdfs = _state_pcis(preview)
                resumable = (
                    _resume_fault_directed_variants(
                        args, preview, preview_campaign, preview_bdfs
                    )
                    if isinstance(preview_campaign, dict) and len(preview_bdfs) > 1
                    else {}
                )
                if not resumable:
                    _print(hold)
                    return 2
        if args.command == "force":
            target = _prompt_forced_target()
            if target is None:
                return 0
            args.target = target
        confirmation = None
        if args.command == "start":
            confirmation = (None, START_WARNING)
        elif args.command == "force":
            confirmation = (
                "FORCE",
                "WARNING: Stop all GPU workloads first. If initial setup is required, "
                "NVParadise unloads the driver and permanently repairs DSOV on an "
                "eligible CMP 170HX 10 GB. It then arms the audited package "
                f"{args.target}-SM topology directly without automatic reliability "
                "qualification. A full power cycle is required."
                + (
                    " The 126-SM profile has a known real-workload failure."
                    if args.target == 126
                    else ""
                ),
            )
        elif args.command == "rollback":
            confirmation = (
                "ROLLBACK",
                "This removes the NVParadise pre-driver hook; a full power cycle is required.",
            )
        if (
            confirmation
            and not preconfirmed
            and not _confirm_interactive(*confirmation)
        ):
            return 0
        if confirmation:
            args.safety_confirmed = True
        if args.command in {"start", "force", "rollback"}:
            with operation_lock(), operations.session():
                return int(args.func(args))
        if is_readonly_action(raw_argv):
            return int(args.func(args))
        with operations.session():
            return int(args.func(args))
    except cmp_driver.DriverRebootRequired as error:
        _print({"status": "driver-installed", "next": str(error)})
        return REBOOT_REQUIRED
    except (BundleError, FileError, HostError, StressError, TopologyError) as error:
        print("nvparadise: " + operations.safe_text(error), file=sys.stderr)
        return 1
    except OSError as error:
        print("nvparadise: " + operations.safe_text(error), file=sys.stderr)
        return 1
    except Exception as error:
        # Unexpected exceptions may include private values and source paths.
        # Preserve failure, without dumping a traceback into the console.
        print(
            f"nvparadise: Unexpected {type(error).__name__}. Check status before retrying.",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        if interactive:
            raise
        print("\nCancelled.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
