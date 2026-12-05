"""Select existing unlock backends and bind confirmation to their actual scope."""

from __future__ import annotations

import copy
import hashlib
import json
import re

from . import cmp100, cmp_driver, tensor
from .cmp_profiles import CMP_BY_ID, select_profile
from .gpu_profiles import PROFILES_BY_ID, PROFILES_BY_KEY, nvidia_devices
from .host import HostError, normalize_bdf


def _paths(tensor_paths, driver_paths, cmp100_paths):
    return (
        tensor.PATHS if tensor_paths is None else tensor_paths,
        cmp_driver.PATHS if driver_paths is None else driver_paths,
        cmp100.PATHS if cmp100_paths is None else cmp100_paths,
    )


def _name(device):
    profile = PROFILES_BY_ID.get(device) or CMP_BY_ID.get(device)
    return (
        profile.name
        if profile
        else "CMP 100-210"
        if device in cmp100.IDS
        else f"NVIDIA GPU (10de:{device})"
    )


def _inventory(devices):
    if not isinstance(devices, list):
        raise HostError("Cannot read the NVIDIA GPU inventory; run nvparadise overview")
    result = {}
    for device in devices:
        if (
            not isinstance(device, dict)
            or not isinstance(device.get("pci"), str)
            or not isinstance(device.get("device"), str)
            or not re.fullmatch(r"[0-9a-f]{4}", device["device"])
            or device.get("vendor", "10de") != "10de"
        ):
            raise HostError("Incomplete NVIDIA GPU identity; run nvparadise overview")
        if not re.fullmatch(
            r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", device["pci"]
        ):
            raise HostError("Incomplete NVIDIA GPU identity; run nvparadise overview")
        pci = device["pci"]
        subsystem = device.get("subsystem", "unknown")
        if (
            pci in result
            or not isinstance(subsystem, str)
            or subsystem != "unknown"
            and not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{4}", subsystem)
        ):
            raise HostError("Ambiguous NVIDIA GPU identity; run nvparadise overview")
        result[pci] = {
            "pci": pci,
            "device": device["device"],
            "subsystem": subsystem,
            "name": _name(device["device"]),
            "present": True,
        }
    return dict(sorted(result.items()))


def _pending(tp, dp, cp):
    for path, command in (
        (tp.journal, "tensor status"),
        (dp.journal, "driver status"),
        (cp.journal, "cmp100 status"),
        (cp.runtime / "in-progress", "cmp100 recover"),
    ):
        if path.exists() or path.is_symlink():
            raise HostError(
                "Recovery is pending; start with nvparadise advanced " + command
            )


def _matching(saved, current, *, cmp100_card=False):
    keys = ("device", "subsystem") if cmp100_card else ("device",)
    if current and any(current.get(key) != saved.get(key) for key in keys):
        raise HostError(
            "The GPU at this PCI address differs from the saved target; inspect advanced status first"
        )


def plan(
    action: str,
    pci: str,
    *,
    devices=None,
    tensor_paths=None,
    driver_paths=None,
    cmp100_paths=None,
) -> dict:
    """Read a complete selection and scope. No prerequisites are installed here."""
    if not isinstance(action, str) or action not in {"enable", "disable"}:
        raise HostError("Choose enable or disable")
    try:
        if not isinstance(pci, str):
            raise ValueError
        pci = normalize_bdf(pci)
    except (HostError, ValueError):
        raise HostError("Select a valid PCI address; run nvparadise overview") from None
    tp, dp, cp = _paths(tensor_paths, driver_paths, cmp100_paths)
    inventory = _inventory(nvidia_devices() if devices is None else devices)
    states = {
        "tensor": tensor.load_state(tp),
        "cmp": cmp_driver.load_state(dp),
        "cmp100": cmp100.load_state(cp),
    }
    _pending(tp, dp, cp)
    ts, ds, cs = states["tensor"], states["cmp"], states["cmp100"]
    if not cs["enabled"] and (cs["cards"] or cs["files"] or cs["kernels"]):
        raise HostError(
            "Incomplete CMP100 configuration; inspect nvparadise advanced cmp100 status"
        )
    if cs["enabled"] and (ts["cards"] or ds["files"]):
        raise HostError(
            "Conflicting managed backends; inspect advanced status before changing configuration"
        )

    device = inventory.get(pci)
    tensor_card = ts["cards"].get(pci)
    volta_card = next((card for card in cs["cards"] if card["pci"] == pci), None)
    if tensor_card and volta_card:
        raise HostError(
            "More than one saved backend targets this GPU; inspect advanced status first"
        )
    if tensor_card:
        _matching(tensor_card, device)
    if volta_card:
        _matching(volta_card, device, cmp100_card=True)

    profile = None
    pcie = None
    affected = []
    if action == "enable":
        if device is None:
            raise HostError(
                "No NVIDIA GPU is present at the selected PCI address; run nvparadise overview"
            )
        automatic = PROFILES_BY_ID.get(device["device"])
        cmp = CMP_BY_ID.get(device["device"])
        if automatic:
            if cs["enabled"]:
                raise HostError(
                    "Disable the separate CMP100 boot workflow before enabling Tensor unlocks"
                )
            backend, profile = "tensor", automatic.key
            cards = copy.deepcopy(ts["cards"])
            cards[pci] = {"profile": profile, "device": device["device"]}
            tensor.card_backends(cards)
            affected = [device]
        elif cmp:
            if cs["enabled"]:
                raise HostError(
                    "Disable the separate CMP100 boot workflow before installing the CMP driver"
                )
            backend = "cmp"
            profile = select_profile(cmp.key, devices=list(inventory.values()))
            if any(
                card["device"] not in CMP_BY_ID and card["device"] not in PROFILES_BY_ID
                for card in inventory.values()
            ):
                raise HostError(
                    "The shared CMP driver is unreviewed for companion GPUs on this host"
                )
            if ds["files"] and ds.get("profile", "cmp170hx") != profile:
                raise HostError(
                    "Restore the installed CMP driver before changing its profile"
                )
            affected = list(inventory.values())
        elif device["device"] in cmp100.IDS:
            backend, profile = "cmp100", "cmp100"
            for saved in cs["cards"]:
                peer = inventory.get(saved["pci"])
                if peer is None:
                    raise HostError(
                        "A saved CMP100 target is absent; inspect nvparadise advanced cmp100 status "
                        "before reviewing an explicit nvparadise advanced cmp100 enable"
                    )
                if any(peer[key] != saved[key] for key in ("device", "subsystem")):
                    raise HostError(
                        "A saved CMP100 target changed identity; inspect nvparadise advanced cmp100 status "
                        "before reviewing an explicit nvparadise advanced cmp100 enable"
                    )
            cmp100.select(list(inventory.values()))
            if ts["cards"] or ds["files"]:
                raise HostError(
                    "Remove the Tensor/shared CMP driver configuration before enabling CMP100"
                )
            pcie = cs["pcie"] if cs["enabled"] else 2
            affected = list(inventory.values())
        elif any(
            p.manual_only and device["device"] in p.device_ids
            for p in PROFILES_BY_KEY.values()
        ):
            raise HostError(
                "This laptop requires an explicit qualified profile; use nvparadise advanced tensor enable --help"
            )
        else:
            raise HostError(
                "No reviewed automatic unlock is available for this GPU; run nvparadise overview"
            )
    elif tensor_card:
        backend, profile = "tensor", tensor_card["profile"]
        affected = [
            device
            or {
                "pci": pci,
                "device": tensor_card["device"],
                "subsystem": "unknown",
                "name": PROFILES_BY_KEY[profile].name,
                "present": False,
            }
        ]
    elif volta_card:
        backend, profile, pcie = "cmp100", "cmp100", cs["pcie"]
        scope = {
            card["pci"]: {**card, "name": _name(card["device"]), "present": False}
            for card in cs["cards"]
        }
        scope.update(inventory)
        affected = [scope[address] for address in sorted(scope)]
    elif device and device["device"] in CMP_BY_ID and ds["files"]:
        backend = "cmp"
        profile = ds.get("profile", "cmp170hx")
        # Restoring a shared driver may be needed after other cards changed. The
        # selected card must still match the installed profile and its board guard.
        select_profile(profile, devices=[device])
        affected = list(inventory.values())
    else:
        raise HostError(
            "No managed unlock can be identified for this PCI address; run nvparadise overview"
        )

    selected = next(card for card in affected if card["pci"] == pci)
    result = {
        "action": action,
        "pci": pci,
        "backend": backend,
        "profile": profile,
        "gpu": selected["name"],
        "scope": "gpu" if backend == "tensor" else "host",
        "affected": affected,
        "pcie": pcie,
    }
    payload = {
        "selection": result,
        "inventory": list(inventory.values()),
        "configuration": states,
    }
    result["fingerprint"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()
    return result


def describe(selection: dict) -> str:
    """Explain the operation's actual scope before the caller asks for consent."""
    verb = "Enable" if selection["action"] == "enable" else "Disable"
    lines = [f"{verb} for {selection['gpu']} at {selection['pci']}?"]
    backend = selection["backend"]
    if backend == "tensor":
        lines.append(
            "This changes only the selected GPU's managed Tensor setting and rebuilds boot images."
        )
    elif backend == "cmp":
        operation = (
            "Install/rebuild"
            if selection["action"] == "enable"
            else "Restore the previous"
        )
        lines.append(
            f"{operation} shared NVIDIA driver for the whole host and all managed boot kernels."
        )
        lines.append(
            "This affects every NVIDIA GPU listed below, not just the selected card."
        )
        if selection["action"] == "disable":
            lines.append(
                "Managed driver options are restored too. The SM tuning hook must be removed first if installed."
            )
            lines.append("Permanent repair records are unchanged.")
    else:
        if selection["action"] == "enable":
            mode = {0: "Tensor only", 2: "PCIe Gen2", 3: "experimental PCIe Gen3"}[
                selection["pcie"]
            ]
            lines.append(
                f"Stage the shared CMP100 boot service for all CMP100 GPUs ({mode})."
            )
        else:
            lines.append(
                "Remove the whole CMP100 boot setup and restore its original firmware files."
            )
        lines.append("The shared boot configuration affects the entire NVIDIA rig.")
    lines.append("Affected GPUs:")
    lines.extend(
        f"  {card['pci']}  {card['name']}"
        + (" (currently absent)" if not card["present"] else "")
        for card in selection["affected"]
    )
    lines.append("A full power cycle is required after configuration changes.")
    return "\n".join(lines)


def apply(
    expected: dict, *, tensor_paths=None, driver_paths=None, cmp100_paths=None
) -> dict:
    """Caller holds operation_lock. Revalidate before changes and after builds."""
    if not isinstance(expected, dict) or not isinstance(
        expected.get("fingerprint"), str
    ):
        raise HostError("Invalid unlock preview; run the command again")
    tp, dp, cp = _paths(tensor_paths, driver_paths, cmp100_paths)

    def revalidate():
        current = plan(
            expected.get("action"),
            expected.get("pci"),
            tensor_paths=tp,
            driver_paths=dp,
            cmp100_paths=cp,
        )
        if current != expected:
            raise HostError(
                "GPU inventory or configuration changed after confirmation; run the command again"
            )
        return current

    current = revalidate()
    if current["backend"] == "tensor":
        if current["action"] == "enable":
            document = tensor.enable(
                current["profile"], current["pci"], tp, verify_target=revalidate
            )
        else:
            document = tensor.disable(current["pci"], tp, verify_target=revalidate)
    elif current["backend"] == "cmp":
        if current["action"] == "enable":
            prepared = cmp_driver.prepare_install(paths=dp, profile=current["profile"])
            revalidate()
            document = cmp_driver.publish_install(prepared)
        else:
            document = cmp_driver.rollback(dp)
    elif current["action"] == "enable":
        prepared = cmp100.prepare(current["pcie"], cp)
        revalidate()
        document = cmp100.publish(prepared)
    else:
        document = cmp100.disable(cp)
    reboot = bool(document.get("next"))
    if document.get("status") == "tensor-enabled" and document.get("changed") is False:
        reboot = False
    return {**document, "reboot_required": reboot}
