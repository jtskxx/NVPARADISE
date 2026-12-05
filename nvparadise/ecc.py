"""Experimental CMP170 ECC opt-in; report observed data without synthesizing it."""

from __future__ import annotations

from . import cmp_driver as driver
from . import operations
from .host import HostError, boot_id, cmp_devices, require_secure_boot_disabled, run

PARAMETER = "NVreg_NVParadiseECC"


def eligible() -> list[str]:
    return sorted(card["pci"] for card in cmp_devices() if card["device"] == "2082")


def available(paths=driver.PATHS) -> bool:
    state = driver.load_state(paths)
    return (
        state.get("profile", "cmp170hx") == "cmp170hx"
        and bool(state["kernels"])
        and all(
            item.get("ecc") == "available-default-off"
            for item in state["kernels"].values()
        )
    )


def _options() -> list[str]:
    return [
        line.strip()
        for line in run(["modprobe", "--showconfig"]).stdout.splitlines()
        if "NVParadiseECC" in line
    ]


@operations.staged("Updating ECC setting", animation="ecc")
def set_enabled(enabled: bool, paths=driver.PATHS) -> dict:
    driver.preflight(paths)
    driver.recover(paths)
    state = driver.load_state(paths)
    if enabled:
        require_secure_boot_disabled()
        if not eligible():
            raise HostError(
                "ECC currently supports the maintained CMP 170HX 10 GB (2082) profile only"
            )
        if not available(paths):
            raise HostError(
                "install/rebuild the maintained CMP170 driver with ECC support first"
            )
        if driver.status(paths)["changed_files"]:
            raise HostError(
                "repair the modified driver installation before enabling ECC"
            )
        if set(driver.boot_kernels()) - set(state["kernels"]):
            raise HostError(
                "install the ECC-capable driver for every boot kernel first"
            )
    elif not state.get("ecc") and not paths.ecc_config.exists():
        return {"status": "ecc-disabled", "setting": "Already disabled"}
    line = f"options nvidia {PARAMETER}=1"
    matching = _options()
    if (
        len(matching) > 1
        or any(s != line for s in matching)
        or matching
        and str(paths.ecc_config) not in state["files"]
    ):
        raise HostError(
            "ECC options exist outside this managed setting; reconcile them first"
        )
    state.update(ecc=enabled, ecc_boot_id=boot_id())
    payload = (
        "# NVParadise experimental ECC; supported CMP170 2082 devices only.\n"
        + line
        + "\n"
    ).encode()

    def verify():
        if _options() != ([line] if enabled else []):
            raise HostError("ECC module configuration readback failed")

    driver.commit(
        {paths.ecc_config: (payload, 0o644) if enabled else None},
        state,
        sorted(state["kernels"]),
        paths,
        verify=verify,
    )
    return {
        "status": "ecc-enabled" if enabled else "ecc-disabled",
        "setting": "Enabled for next cold boot"
        if enabled
        else "Disabled for next cold boot",
        "cards": eligible(),
        "correction_validated": False,
        "reboot_required": True,
        "next": "Power off and on, then check ECC status.",
    }


def live_requested() -> bool:
    return driver.module_option_live(PARAMETER, "NVParadiseECC")


def status(paths=driver.PATHS) -> dict:
    state = driver.load_state(paths)
    report = driver.status(paths)
    live = live_requested()
    rows = []
    for pci in eligible():
        try:
            result = run(
                ["nvidia-smi", "-i", pci, "-q", "-d", "ECC"], check=False, timeout=20
            )
            rows.append(
                {
                    "pci": pci,
                    "query_ok": result.returncode == 0,
                    "driver_report": result.stdout.strip() or result.stderr.strip(),
                }
            )
        except HostError as error:
            rows.append({"pci": pci, "query_ok": False, "error": str(error)})
    return {
        "status": "ecc-status",
        "setting": "Enabled for boot" if state.get("ecc") else "Disabled for boot",
        "live_requested": live,
        "available": available(paths),
        "cards": rows,
        "reboot_required": report["reboot_required"]
        or bool(state.get("ecc")) != live
        or state.get("ecc_boot_id") == boot_id(),
        "pending_recovery": report["pending_recovery"],
        "changed_files": report["changed_files"],
        "correction_validated": False,
        "next": "",
    }
