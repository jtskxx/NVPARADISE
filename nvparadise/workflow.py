"""Saved, explicitly advanced per-GPU before/after experiments.

This coordinator never powers off the host or runs SM/fuse tuning. The CLI
holds the operation lock and confirms each workload/configuration step.
"""

from __future__ import annotations

import copy
import csv
import datetime as dt
import hashlib
import json
import re
import uuid
from importlib import resources
from pathlib import Path

from . import benchmark, cmp100, cmp_driver, tensor
from .benchmark_report import validate_report
from .cmp_profiles import CMP_BY_ID, select_profile
from .files import FileError, read_backend_source, read_json, sha256_file, write_json
from .gpu_profiles import PROFILES_BY_KEY, nvidia_devices
from .gpus import profile_source_names
from .host import HostError, boot_id, normalize_bdf, require_root, run

ROOT = Path("/var/lib/nvparadise/workflows")
SCHEMA = "nvparadise.guided-workflow.v1"
STAGES = {
    "baseline": "Record baseline",
    "apply": "Enable selected feature",
    "applying": "Reconcile interrupted enable",
    "cold_boot": "Power-cycle and verify",
    "after": "Record after result",
    "complete": "Comparison complete",
}


class IdentityChanged(HostError):
    pass


def _fresh_instructions(state: dict) -> str:
    restore = (
        f"sudo nvparadise tensor disable --pci {state['pci']}"
        if state["kind"] == "tensor"
        else "sudo nvparadise driver rollback"
    )
    return (
        f"For a fresh experiment, restore a clean baseline with {restore}, fully power off, then run "
        f"sudo nvparadise workflow start --new --pci {state['pci']}. Previous evidence is preserved."
    )


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _path(pci: str, root: Path) -> Path:
    if not root.is_absolute() or ".." in root.parts:
        raise HostError("workflow storage must be an absolute managed path")
    path = root / (normalize_bdf(pci) + ".json")
    tensor._trusted(path)
    return path


def _read(pci: str, root: Path) -> dict:
    state = read_json(_path(pci, root))
    if state is None:
        raise HostError(
            f"No guided workflow exists for {pci}; run workflow start --pci {pci}"
        )
    if (
        not isinstance(state, dict)
        or state.get("schema") != SCHEMA
        or state.get("pci") != pci
        or not isinstance(state.get("stage"), str)
        or state["stage"] not in STAGES
        or not isinstance(state.get("kind"), str)
        or state["kind"] not in {"tensor", "cmp"}
        or not isinstance(state.get("session_id"), str)
        or re.fullmatch(r"[0-9a-f]{32}", state["session_id"]) is None
        or not isinstance(state.get("identity"), dict)
        or not all(
            isinstance(state.get(key), str) and state[key]
            for key in (
                "profile",
                "gpu",
                "device",
                "source_pin",
                "worker_sha256",
                "created",
            )
        )
        or not isinstance(state.get("configuration"), dict)
        or not isinstance(state.get("inventory"), list)
    ):
        raise HostError("Invalid saved guided workflow; preserve it for review")
    if (
        state["identity"].get("pci") != pci
        or state["identity"].get("device") != state["device"]
        or not all(
            isinstance(state["identity"].get(key), str) and state["identity"][key]
            for key in ("pci", "device", "subsystem", "uuid", "vbios")
        )
    ):
        raise HostError("Invalid saved workflow GPU identity")
    if state["kind"] == "tensor":
        profile = PROFILES_BY_KEY.get(state["profile"])
        if profile is None or state["device"] not in profile.device_ids:
            raise HostError("Saved workflow has no matching Tensor profile")
    elif (
        state["device"] not in CMP_BY_ID
        or CMP_BY_ID[state["device"]].key != state["profile"]
    ):
        raise HostError("Saved workflow has no matching CMP profile")
    for key in ("baseline_sha256", "after_sha256"):
        if key in state and (
            not isinstance(state[key], str)
            or re.fullmatch(r"[0-9a-f]{64}", state[key]) is None
        ):
            raise HostError("Invalid saved workflow evidence checksum")
    if state["stage"] != "baseline" and "baseline_sha256" not in state:
        raise HostError("Saved workflow is missing its baseline checksum")
    if state["stage"] in {
        "applying",
        "cold_boot",
        "after",
        "complete",
    } and not isinstance(state.get("apply_boot_id"), str):
        raise HostError("Saved workflow is missing its enable boot identity")
    if state["stage"] == "complete" and "after_sha256" not in state:
        raise HostError("Completed workflow is missing its after evidence")
    return state


def _save(state: dict, root: Path) -> None:
    path = _path(state["pci"], root)
    tensor._mkdir(root)
    write_json(path, state, mode=0o644)


def _evidence_root(state: dict, root: Path) -> Path:
    return root / state["pci"] / state["session_id"] / "benchmarks"


def _mode(state: dict) -> str:
    return "unlock" if state["kind"] == "tensor" else "configuration"


def _report_path(state: dict, root: Path, phase: str) -> Path:
    path = benchmark.comparison_directory(
        state["pci"], _evidence_root(state, root), _mode(state)
    ) / (phase + ".json")
    tensor._trusted(path)
    return path


def _worker_hash() -> str:
    return hashlib.sha256(
        resources.files("nvparadise").joinpath("assets/tensor_bench.py").read_bytes()
    ).hexdigest()


def _source_pin(kind: str, profile: str) -> str:
    package = resources.files("nvparadise")
    names = ["benchmark.py", "benchmark_report.py"]
    archive_name = None
    if kind == "tensor":
        backend = PROFILES_BY_KEY[profile].backend
        adapter = tensor.BACKEND_ADAPTERS.get(backend)
        names.extend(["tensor.py", "tensor_source.py", "gpu_profiles.py"])
        archive_name = adapter.SOURCE_NAME if adapter else tensor.SOURCE_NAME
        if adapter:
            names.append(adapter.__name__.rsplit(".", 1)[-1] + ".py")
        if backend in {"ad103", "ada_laptop"}:
            # The dedicated 4080 SUPER adapter delegates its source transform
            # to Ada while retaining its own installed module namespace.
            names.append("tensor_ada.py")
        if backend == "ada_laptop":
            names.extend(["tensor_ada_laptop.py", "tensor_mobile.py"])
    else:
        names.extend(["cmp_driver.py", "cmp_profiles.py", "_cmpunlocker/manifest.json"])
    try:
        # The discovery facades import their identities and admission rules from
        # this package. Include those sources so a moved or edited GPU definition
        # cannot be mistaken for the backend used to record the baseline.
        names.extend(profile_source_names(package.joinpath("gpus")))
        hashes = {
            name: hashlib.sha256(package.joinpath(name).read_bytes()).hexdigest()
            for name in names
        }
        if archive_name:
            hashes["assets/" + archive_name] = hashlib.sha256(
                read_backend_source(package, archive_name)
            ).hexdigest()
        return _digest(hashes)
    except (FileNotFoundError, OSError) as error:
        raise HostError(
            "The guided workflow requires the complete NVParadise package and its backend assets"
        ) from error


def _inventory(devices: list[dict]) -> list[dict]:
    return sorted(
        (
            {key: device.get(key, "unknown") for key in ("pci", "device", "subsystem")}
            for device in devices
        ),
        key=lambda row: row["pci"],
    )


def _identity(device: dict) -> dict:
    result = run(
        [
            "nvidia-smi",
            "-i",
            device["pci"],
            "--query-gpu=pci.bus_id,uuid,vbios_version",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        timeout=15,
    )
    rows = list(csv.reader(result.stdout.strip().splitlines(), skipinitialspace=True))
    if result.returncode or len(rows) != 1 or len(rows[0]) != 3:
        raise HostError(
            "Cannot read exact GPU identity; load the NVIDIA driver before starting or resuming"
        )
    address, identity, vbios = (value.strip() for value in rows[0])
    match = re.fullmatch(
        r"([0-9a-fA-F]{4,8}):([0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7])", address
    )
    if (
        not match
        or int(match[1], 16) > 0xFFFF
        or f"{int(match[1], 16):04x}:{match[2].lower()}" != device["pci"]
        or not identity.startswith("GPU-")
        or not vbios
        or "N/A" in vbios
    ):
        raise HostError("NVIDIA identity does not match the selected GPU")
    return {
        "pci": device["pci"],
        "device": device["device"],
        "subsystem": device.get("subsystem", "unknown"),
        "uuid": identity.lower(),
        "vbios": vbios.lower(),
    }


def _configuration(state: dict) -> dict:
    if state["kind"] == "tensor":
        configured = tensor.load_state()
        backend = PROFILES_BY_KEY[state["profile"]].backend
        return {
            "card": configured["cards"].get(state["pci"]),
            "files": configured["files"],
            "backend": configured.get("backends", {}).get(backend),
        }
    return cmp_driver.load_state()


def _pending() -> list[str]:
    issues = []
    for label, path, command in (
        ("Tensor", tensor.PATHS.journal, "tensor disable"),
        ("CMP driver", cmp_driver.PATHS.journal, "driver rollback"),
        ("CMP100", cmp100.PATHS.journal, "cmp100 recover"),
    ):
        if path.exists() or path.is_symlink():
            issues.append(
                f"{label} recovery is pending; inspect status and complete {command} first"
            )
    if (cmp100.PATHS.runtime / "in-progress").exists():
        issues.append(
            "CMP100 firmware recovery is pending; complete cmp100 recover first"
        )
    if cmp100.load_state()["enabled"]:
        issues.append(
            "Disable the separate CMP100 boot workflow before this experiment"
        )
    return issues


def _backend_status(state: dict) -> dict:
    if state["kind"] == "tensor":
        configured = tensor.load_state()
        for name, expected in configured["files"].items():
            path = Path(name)
            tensor._trusted(path)
            if not path.is_file() or sha256_file(path) != expected:
                raise HostError(
                    "Tensor boot configuration is missing or changed; inspect tensor status and repair it before powering off"
                )
        report = tensor.status(state["pci"], state["profile"])
        if report["pending_recovery"] or len(report["gpus"]) != 1:
            raise HostError("Tensor boot status is unavailable or recovery is pending")
        return report["gpus"][0]
    report = cmp_driver.status()
    if report["pending_recovery"] or report["changed_files"]:
        raise HostError("CMP driver recovery is pending or managed files have changed")
    return report


def _stock_driver_matches() -> bool:
    """A restored on-disk driver must also be the module currently loaded."""
    selected = run(["modinfo", "-n", "nvidia"], check=False, timeout=15)
    path = Path(selected.stdout.strip())
    if selected.returncode or not path.is_absolute() or "cmpunlocker" in path.parts:
        return False
    current = run(["modinfo", "-F", "srcversion", str(path)], check=False, timeout=15)
    try:
        loaded = Path("/sys/module/nvidia/srcversion").read_text().strip()
    except OSError:
        return False
    return current.returncode == 0 and bool(loaded) and loaded == current.stdout.strip()


def _clean_baseline(state: dict, backend: dict, configuration: dict) -> None:
    if state["kind"] == "tensor":
        if (
            backend.get("setting") != "Disabled"
            or backend.get("observed") != "No successful unlock receipt this boot"
        ):
            raise HostError(
                "Baseline needs a disabled Tensor unlock and a full power cycle; use tensor disable first"
            )
    elif configuration.get("kernels") or not _stock_driver_matches():
        raise HostError(
            "Baseline needs the previous driver restored and running; inspect driver status, use driver rollback if installed, and fully power off before starting"
        )


def _boot_verified(state: dict, backend: dict) -> None:
    if state["kind"] == "tensor":
        if (
            backend.get("setting") != "Enabled for boot"
            or backend.get("observed") != "Boot unlock confirmed"
        ):
            raise HostError(
                "The Tensor unlock is not confirmed for this boot; check tensor status after a full power cycle"
            )
    elif (
        backend.get("profile") != state["profile"]
        or not backend.get("kernels")
        or backend.get("reboot_required")
    ):
        raise HostError(
            "The matching maintained CMP driver is not active; check driver status after a full power cycle"
        )


def _baseline(state: dict, root: Path) -> dict:
    path = _report_path(state, root, "before")
    if not path.is_file() or sha256_file(path) != state["baseline_sha256"]:
        raise HostError(
            "The workflow baseline is missing or changed. " + _fresh_instructions(state)
        )
    before = read_json(path)
    try:
        validate_report(before)
        if (
            before["phase"] != "before"
            or before["pci"] != state["pci"]
            or before["pci_device"] != state["device"]
            or before.get("comparison_mode", "unlock") != _mode(state)
            or before["device"]["uuid"].lower() != state["identity"]["uuid"]
            or before["source_sha256"] != state["worker_sha256"]
        ):
            raise ValueError("baseline identity, worker or mode differs")
    except (ValueError, KeyError, TypeError) as error:
        raise HostError(
            f"The saved workflow baseline is invalid: {error}. "
            + _fresh_instructions(state)
        ) from error
    return before


def _probe(state: dict) -> dict:
    devices = nvidia_devices()
    device = next((item for item in devices if item["pci"] == state["pci"]), None)
    if device is None:
        raise HostError(
            "The selected GPU is absent; reconnect it to resume. The saved workflow and results are retained"
        )
    if device.get("driver") != "nvidia":
        raise HostError(
            "The selected GPU needs its NVIDIA driver loaded before this step"
        )
    identity = _identity(device)
    if identity != state["identity"]:
        raise IdentityChanged(
            "The GPU identity or VBIOS changed; reconnect the original card. "
            + _fresh_instructions(state)
        )
    inventory = _inventory(devices)
    if state["kind"] == "cmp":
        select_profile(state["profile"], devices)
        if inventory != state["inventory"]:
            raise HostError(
                "The NVIDIA inventory changed; the shared CMP driver plan needs a new review"
            )
    if (
        _source_pin(state["kind"], state["profile"]) != state["source_pin"]
        or _worker_hash() != state["worker_sha256"]
    ):
        raise HostError(
            "The backend or benchmark changed. " + _fresh_instructions(state)
        )
    issues = _pending()
    if issues:
        raise HostError("; ".join(issues))
    return {
        "configuration": _configuration(state),
        "backend": _backend_status(state),
        "boot_id": boot_id(),
        "identity": identity,
        "inventory": inventory,
    }


def _published(state: dict, configuration: dict) -> bool:
    if state["kind"] == "tensor":
        card = configuration.get("card") or {}
        profile = PROFILES_BY_KEY[state["profile"]]
        adapter = tensor.BACKEND_ADAPTERS.get(profile.backend)
        revision = adapter.REVISION if adapter else tensor.UPSTREAM_REVISION
        return (
            card.get("device") == state["device"]
            and card.get("profile") == state["profile"]
            and card.get("armed_boot_id") == state.get("apply_boot_id")
            and configuration.get("backend") == revision
            and bool(configuration.get("files"))
        )
    original = configuration.get("originals", {})
    previous = state["configuration"].get("originals", {})
    return (
        {key: value for key, value in configuration.items() if key != "originals"}
        == state.get("intended_configuration")
        and bool(configuration.get("kernels"))
        and configuration.get("installed_boot_id") == state.get("apply_boot_id")
        and set(original) == set(state.get("intended_original_keys", []))
        and all(original.get(key) == value for key, value in previous.items())
    )


def _comparison(state: dict, root: Path) -> dict:
    _baseline(state, root)
    path = _report_path(state, root, "after")
    if not path.is_file() or sha256_file(path) != state.get("after_sha256"):
        raise HostError("The saved after result is missing or changed")
    report = benchmark.saved_comparison(
        state["pci"], root=_evidence_root(state, root), mode=_mode(state)
    )
    return report["comparison"]


def _view(state: dict, root: Path) -> dict:
    stage = state["stage"]
    result = {
        "status": "guided-workflow",
        "pci": state["pci"],
        "gpu": state["gpu"],
        "device": state["device"],
        "profile": state["profile"],
        "kind": state["kind"],
        "session_id": state["session_id"],
        "stage": stage,
        "stage_label": STAGES[stage],
        "next_action": stage,
        "benchmark_mode": _mode(state),
        "blockers": [],
        "reboot_required": False,
        "baseline_verified": None,
        "baseline_error": None,
        "identity_match": None,
        "next": f"sudo nvparadise workflow resume --pci {state['pci']}",
        "evidence_note": (
            "Tensor boot confirmation and measured throughput remain separate claims."
            if state["kind"] == "tensor"
            else "Configuration comparison only: a matched running CMP driver does not certify a hardware unlock. "
            "Enabling this driver affects every NVIDIA GPU on the host."
        ),
    }
    if state.get("error"):
        result["error"] = state["error"]
    live = None
    try:
        if stage != "baseline":
            try:
                _baseline(state, root)
                result["baseline_verified"] = True
            except (HostError, FileError, OSError, ValueError) as error:
                result.update(baseline_verified=False, baseline_error=str(error))
                raise
        if stage == "complete":
            result["comparison"] = _comparison(state, root)
            result["next"] = f"nvparadise workflow status --pci {state['pci']}"
        else:
            live = _probe(state)
            result["identity_match"] = True
            if stage == "applying":
                if live["configuration"] != state["configuration"] and not _published(
                    state, live["configuration"]
                ):
                    raise HostError(
                        "Interrupted enable has an unrecognized configuration; inspect backend status and recovery before retrying"
                    )
                result["next_action"] = "reconcile"
            else:
                if live["configuration"] != state["configuration"]:
                    raise HostError(
                        "The selected configuration changed outside this workflow. "
                        + _fresh_instructions(state)
                    )
                if stage in {"baseline", "apply"}:
                    _clean_baseline(state, live["backend"], live["configuration"])
                if stage == "cold_boot":
                    result["next_action"] = "verify_boot"
                    result["reboot_required"] = (
                        live["boot_id"] == state["apply_boot_id"]
                    )
                    if result["reboot_required"]:
                        result["next"] = (
                            "Fully power off and restore GPU power, then run "
                            + result["next"]
                        )
                    else:
                        _boot_verified(state, live["backend"])
                elif stage == "after":
                    if live["boot_id"] == state["apply_boot_id"]:
                        raise HostError(
                            "A new verified boot is required before the after benchmark"
                        )
                    _boot_verified(state, live["backend"])
    except (HostError, FileError, OSError, ValueError) as error:
        result["blockers"].append(str(error))
        result["next_action"] = "blocked"
        result["next"] = "Fix the issue above, then check workflow status again."
        if isinstance(error, IdentityChanged):
            result["identity_match"] = False
    result["confirmation_token"] = _digest(
        {"state": state, "live": live, "action": result["next_action"]}
    )
    return result


def status(pci: str | None = None, *, root: Path = ROOT) -> dict:
    """Read saved progress, current readiness and immutable comparison evidence."""
    if pci is not None:
        pci = normalize_bdf(pci)
        return _view(_read(pci, root), root)
    tensor._trusted(root, directory=True)
    reports, errors = [], []
    for path in sorted(root.glob("*.json")):
        try:
            pci = normalize_bdf(path.stem)
            reports.append(_view(_read(pci, root), root))
        except (HostError, FileError, OSError, ValueError) as error:
            errors.append(str(error))
    return {"status": "guided-workflows", "workflows": reports, "errors": errors}


def start(pci: str, *, root: Path = ROOT, new: bool = False) -> dict:
    """Save a selection without applying settings or running GPU workloads."""
    require_root()
    pci = normalize_bdf(pci)
    path = _path(pci, root)
    old = _read(pci, root) if path.exists() else None
    if old and (not new or old["stage"] == "applying"):
        raise HostError(
            "A saved workflow already exists; resume it. Use --new to archive it explicitly after reconciling any interrupted enable"
        )
    devices = nvidia_devices()
    device = next((item for item in devices if item["pci"] == pci), None)
    if device is None:
        raise HostError("The selected NVIDIA GPU was not found")
    profile = PROFILES_BY_KEY.get(device.get("profile"))
    if profile:
        kind, key = "tensor", profile.key
    elif device["device"] in CMP_BY_ID:
        kind, key = "cmp", select_profile(devices=devices)
        if any(
            item["device"] not in CMP_BY_ID
            and (
                item.get("profile") not in PROFILES_BY_KEY
                or PROFILES_BY_KEY[item["profile"]].manual_only
            )
            for item in devices
        ):
            raise HostError(
                "The CMP driver affects the whole host; companion NVIDIA GPUs have unreviewed compatibility"
            )
    else:
        raise HostError(
            "No automated before/after unlock workflow for this GPU. CMP100 needs an external SM70 workload; EFI remains a separate media workflow"
        )
    if device.get("driver") != "nvidia":
        raise HostError("Load the NVIDIA driver before recording a baseline")
    state = {
        "schema": SCHEMA,
        "session_id": uuid.uuid4().hex,
        "pci": pci,
        "device": device["device"],
        "gpu": device["name"],
        "profile": key,
        "kind": kind,
        "stage": "baseline",
        "created": dt.datetime.now(dt.timezone.utc).isoformat(),
        "identity": _identity(device),
        "inventory": _inventory(devices),
        "source_pin": _source_pin(kind, key),
        "worker_sha256": _worker_hash(),
    }
    state["configuration"] = _configuration(state)
    preview = _view(state, root)
    if preview["blockers"]:
        raise HostError(
            "Cannot start guided workflow: " + "; ".join(preview["blockers"])
        )
    if old:
        archive = root / pci / old["session_id"] / "workflow.json"
        tensor._trusted(archive)
        tensor._mkdir(archive.parent)
        if archive.exists():
            if read_json(archive) != old:
                raise HostError(
                    "Archived workflow differs; preserve both records before starting again"
                )
        else:
            write_json(archive, old, mode=0o644)
    _save(state, root)
    return preview


def _record_measurement(state: dict, root: Path, phase: str) -> dict:
    report = benchmark.measure(
        phase,
        state["pci"],
        profile=state["profile"] if state["kind"] == "tensor" else None,
        root=_evidence_root(state, root),
        mode=_mode(state),
    )
    if report.get("passed") is not True:
        raise HostError(
            report.get("error")
            or "The benchmark failed; this stage and all previous evidence are retained"
        )
    try:
        validate_report(report)
        if report["device"]["uuid"].lower() != state["identity"]["uuid"]:
            raise ValueError("measured UUID differs from the selected GPU")
        if report["source_sha256"] != state["worker_sha256"]:
            raise ValueError("measured benchmark source differs")
        saved = read_json(_report_path(state, root, phase))
        if saved != report:
            raise ValueError("saved benchmark alias does not match this measurement")
    except (ValueError, KeyError, TypeError) as error:
        raise HostError(f"Invalid workflow benchmark: {error}") from error
    # Recheck physical identity and configuration after a workload, before
    # advancing the saved experiment or authorizing a later change.
    live = _probe(state)
    if live["configuration"] != state["configuration"]:
        raise HostError(
            "Configuration changed during the benchmark; workflow evidence was not advanced"
        )
    if phase == "before":
        _clean_baseline(state, live["backend"], live["configuration"])
    else:
        _boot_verified(state, live["backend"])
    return report


def _verify_before_publication(state: dict) -> None:
    live = _probe(state)
    if live["configuration"] != state["configuration"]:
        raise HostError("Configuration changed while preparing the backend")


def resume(pci: str, *, root: Path = ROOT, expected_token: str | None = None) -> dict:
    """Advance one confirmed stage; never repeat an uncertain enable operation."""
    require_root()
    pci = normalize_bdf(pci)
    state = _read(pci, root)
    preview = _view(state, root)
    if expected_token is not None and expected_token != preview["confirmation_token"]:
        raise HostError(
            "Workflow or GPU conditions changed after the preview; review the next step again"
        )
    if (
        preview["blockers"]
        or preview["reboot_required"]
        or state["stage"] == "complete"
    ):
        return preview
    state.pop("error", None)
    try:
        if state["stage"] == "baseline":
            _record_measurement(state, root, "before")
            state.update(
                stage="apply",
                baseline_sha256=sha256_file(_report_path(state, root, "before")),
            )
        elif state["stage"] == "apply":
            state.update(stage="applying", apply_boot_id=boot_id())
            _save(
                state, root
            )  # Durable intent before any backend preparation/publication.
            if state["kind"] == "tensor":
                tensor.enable(
                    state["profile"],
                    pci,
                    verify_target=lambda: _verify_before_publication(state),
                )
            else:
                prepared = cmp_driver.prepare_install(profile=state["profile"])
                live = _probe(state)
                if live["configuration"] != state["configuration"]:
                    raise HostError("Configuration changed while building the driver")
                # commit() adds managed hashes and generated backup records to
                # prepared.state. Predict exact published bytes without
                # guessing its unique backup paths.
                expected = copy.deepcopy(prepared.state)
                original_keys = set(expected.pop("originals"))
                for path, payload in prepared.changes.items():
                    original_keys.add(str(path))
                    if payload is None:
                        expected["files"].pop(str(path), None)
                    else:
                        expected["files"][str(path)] = hashlib.sha256(
                            payload[0]
                        ).hexdigest()
                state["intended_configuration"] = expected
                state["intended_original_keys"] = sorted(original_keys)
                _save(state, root)
                cmp_driver.publish_install(prepared)
            configuration = _configuration(state)
            if not _published(state, configuration):
                raise HostError(
                    "Enable returned without a matching saved backend configuration; inspect status"
                )
            state.update(stage="cold_boot", configuration=configuration)
        elif state["stage"] == "applying":
            configuration = _configuration(state)
            if _published(state, configuration):
                state.update(stage="cold_boot", configuration=configuration)
            elif configuration == state["configuration"]:
                state["stage"] = (
                    "apply"  # A separate resume/confirmation is required to retry.
                )
            else:
                raise HostError(
                    "Interrupted enable could not be reconciled; inspect backend recovery"
                )
        elif state["stage"] == "cold_boot":
            state["stage"] = "after"
        elif state["stage"] == "after":
            report = _record_measurement(state, root, "after")
            before = _baseline(state, root)
            comparison = benchmark.compare(before, report)
            if not comparison["comparable"]:
                raise HostError(
                    "Results cannot be compared: " + "; ".join(comparison["reasons"])
                )
            state.update(
                stage="complete",
                after_sha256=sha256_file(_report_path(state, root, "after")),
            )
        _save(state, root)
    except BaseException as error:
        state["error"] = (
            str(error) or "Interrupted; review saved progress before continuing"
        )
        _save(state, root)
        raise
    return _view(state, root)
