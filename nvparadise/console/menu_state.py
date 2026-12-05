"""Read-only menu readiness hints; backend validation remains authoritative."""

from .. import benchmark, cmp100, cmp_driver, ecc, p2p, tensor
from ..cmp_profiles import select_profile
from ..files import FileError
from ..host import HostError


def configuration_actions(devices: list[dict]) -> tuple[dict, dict]:
    supported = [
        d
        for d in devices
        if d.get("driver") == "nvidia" and d.get("device") not in cmp100.IDS
    ]
    choices = {a: supported for a in ("run", "before")}
    reasons = {}
    if not supported:
        reasons.update(
            {
                a: "Needs a supported GPU with the NVIDIA driver loaded."
                for a in ("run", "before", "after")
            }
        )
    ready = []
    for device in supported:
        issue = benchmark.baseline_issue(
            device["pci"], device["device"], mode="configuration"
        )
        if issue:
            reasons["after"] = issue
        else:
            ready.append(device)
    choices["after"] = ready
    if ready:
        reasons.pop("after", None)
    return choices, reasons


def tensor_actions(
    profile: str, actions: tuple[str, ...], devices: list[dict]
) -> tuple[dict, dict]:
    devices = {d["pci"]: d for d in devices if d["profile"] == profile}
    choices, reasons = {}, {}
    state = None
    rows = {}
    status_error = None
    if any(action in actions for action in ("before", "after")) and any(
        d.get("driver") == "nvidia" for d in devices.values()
    ):
        try:
            report = tensor.status(profile=profile)
            if report["pending_recovery"]:
                status_error = "Resolve the pending Tensor recovery first."
            rows = {row["pci"]: row for row in report["gpus"]}
        except (HostError, FileError, OSError) as error:
            status_error = f"Cannot verify boot status: {error}"
    if "disable" in actions:
        try:
            state = tensor.load_state()
        except (HostError, FileError, OSError) as error:
            reasons["disable"] = f"Cannot read the configured cards: {error}"
    for action in actions:
        if action in {"status", "compare"}:
            continue
        selected = list(devices.values())
        reason = "No matching GPU detected."
        if action == "disable":
            selected = [
                {"pci": pci, **card}
                for pci, card in (state or {}).get("cards", {}).items()
                if card["profile"] == profile
            ]
            reason = reasons.get(action, "Not enabled for this model.")
        elif action in {"before", "after", "run"}:
            selected = [d for d in selected if d.get("driver") == "nvidia"]
            reason = "Needs this GPU with the NVIDIA driver loaded."
            ready = []
            for device in selected:
                row = rows.get(device["pci"], {})
                issue = status_error
                if action in {"before", "after"}:
                    issue = status_error
                    if (
                        not issue
                        and action == "before"
                        and (
                            row.get("setting") != "Disabled"
                            or row.get("observed")
                            != "No successful unlock receipt this boot"
                        )
                    ):
                        issue = "Disable the unlock and power-cycle first."
                    if (
                        not issue
                        and action == "after"
                        and (
                            row.get("setting") != "Enabled for boot"
                            or row.get("observed") != "Boot unlock confirmed"
                        )
                    ):
                        issue = "Enable the unlock and power-cycle first."
                    if not issue and action == "after":
                        issue = benchmark.baseline_issue(
                            device["pci"], device["device"]
                        )
                if issue:
                    reason = issue
                else:
                    ready.append(device)
            selected = ready
        choices[action] = {d["pci"]: d for d in selected}
        if not selected:
            reasons[action] = reason
    return choices, reasons


def maintenance(kind: str, profile: str | None = None) -> dict[str, str]:
    """Explain basic missing prerequisites without running installation preflight."""
    try:
        if kind == "driver":
            select_profile(profile)
        elif kind == "cmp100":
            cmp100.select()
        elif kind == "ecc":
            if not ecc.eligible():
                return {"enable": "Requires a CMP 170HX 10 GB."}
        elif kind == "p2p":
            if len(p2p.eligible()) < 2:
                return {
                    action: "Requires at least two CMP 170HX 10 GB cards."
                    for action in ("enable", "verify")
                }
            if not p2p.live_enabled():
                return {"verify": "Enable P2P and power-cycle first."}
            report = cmp_driver.status()
            if (
                report["pending_recovery"]
                or report["changed_files"]
                or report["reboot_required"]
            ):
                return {"verify": "Needs the maintained driver running."}
    except (HostError, FileError, OSError) as error:
        action = "install" if kind == "driver" else "enable"
        reason = str(error)[:1].upper() + str(error)[1:]
        result = {action: reason}
        if kind == "p2p":
            result["verify"] = reason
        return result
    return {}
