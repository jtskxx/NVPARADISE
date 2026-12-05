from __future__ import annotations

import sys
import time
from typing import TextIO

from .branding import supports_color
from .constants import TARGET_TPC_MASKS

GREEN = "\x1b[38;2;118;185;0m"
PURPLE = "\x1b[38;2;216;166;255m"
DIM = "\x1b[38;2;82;74;96m"
RESET = "\x1b[0m"


class TopologyError(RuntimeError):
    pass


def topology_model(report: dict) -> dict:
    if not isinstance(report, dict):
        raise TopologyError("SM probe did not return a topology object")
    raw_gpcs = report.get("gpcs")
    if not isinstance(raw_gpcs, list) or not raw_gpcs:
        raise TopologyError("SM probe did not return per-GPC topology data")

    if len(raw_gpcs) != 8:
        raise TopologyError(f"expected 8 GPC records, received {len(raw_gpcs)}")
    if not all(isinstance(item, dict) for item in raw_gpcs):
        raise TopologyError("SM probe returned a non-object GPC record")
    for raw in raw_gpcs:
        index = raw.get("gpc")
        if type(index) is not int or not 0 <= index < 8:
            raise TopologyError(f"invalid GPC index in probe report: {index!r}")

    gpcs = []
    seen_gpcs: set[int] = set()
    derived_sms = 0
    for raw in sorted(raw_gpcs, key=lambda item: item.get("gpc", -1)):
        index = raw.get("gpc")
        if index in seen_gpcs:
            raise TopologyError(f"duplicate GPC index in probe report: {index}")
        seen_gpcs.add(index)
        active = raw.get("active") is True
        mask_values = (raw.get("opt", 0), raw.get("ctrl", 0), raw.get("status", 0))
        if not all(
            type(value) is int and 0 <= value <= 0xFFFFFFFF for value in mask_values
        ):
            raise TopologyError(f"GPC{index} returned an invalid 32-bit TPC mask")
        mask = mask_values[0] | mask_values[1] | mask_values[2]
        tpcs = []
        for tpc in range(8):
            enabled = active and not bool(mask & (1 << tpc))
            tpcs.append({"tpc": tpc, "enabled": enabled, "sms": 2 if enabled else 0})
            derived_sms += 2 if enabled else 0
        reported_gpc_sms = raw.get("sms")
        derived_gpc_sms = sum(tpc["sms"] for tpc in tpcs)
        if reported_gpc_sms != derived_gpc_sms:
            raise TopologyError(
                f"GPC{index} mask implies {derived_gpc_sms} SMs but probe reported "
                f"{reported_gpc_sms}"
            )
        gpcs.append(
            {
                "gpc": index,
                "active": active,
                "defective": raw.get("defective") is True,
                "disabled_tpc_mask": mask & 0xFF,
                "sms": derived_gpc_sms,
                "tpcs": tpcs,
            }
        )

    hardware_sms = report.get("hardware_sms")
    if hardware_sms != derived_sms:
        raise TopologyError(
            f"GPC topology implies {derived_sms} SMs but probe reported {hardware_sms}"
        )
    cuda = report.get("cuda")
    if not isinstance(cuda, dict):
        raise TopologyError("SM probe did not return CUDA topology data")
    cuda_sms = cuda.get("reported_sms")
    return {
        "schema": "nvparadise.topology.v1",
        "display_mode": report.get("display_mode", "detected"),
        "pci": report.get("pci"),
        "device_name": cuda.get("device_name"),
        "hardware_sms": hardware_sms,
        "cuda_reported_sms": cuda_sms,
        "counts_match": hardware_sms == cuda_sms,
        "active_gpcs": sum(gpc["active"] for gpc in gpcs),
        "gpcs": gpcs,
    }


def tuning_topology_model(
    target_sm: int,
    pci: str,
    gpc_permutation: tuple[int, ...] | list[int] | None = None,
    gpc_defective_shadow: int | None = None,
) -> dict:
    """Build a visualization from the exact masks in an audited target plan."""
    masks = TARGET_TPC_MASKS.get(target_sm)
    if masks is None:
        raise TopologyError(f"no visualization mask is registered for {target_sm} SMs")
    permutation = tuple(gpc_permutation or range(8))
    if sorted(permutation) != list(range(8)):
        raise TopologyError("invalid GPC permutation in the topology profile")
    mapped_masks = [0] * 8
    for source, destination in enumerate(permutation):
        mapped_masks[destination] = masks[source]
    defective_gpcs = (
        {permutation[7]}
        if gpc_defective_shadow is None
        else {gpc for gpc in range(8) if gpc_defective_shadow & (1 << gpc)}
    )
    gpcs = []
    for index, mask in enumerate(mapped_masks):
        active = mask != 0xFF
        gpcs.append(
            {
                "gpc": index,
                "active": active,
                "defective": index in defective_gpcs,
                "opt": mask,
                "ctrl": 0,
                "status": mask,
                "sms": 2 * (8 - mask.bit_count()) if active else 0,
            }
        )
    report = {
        "display_mode": "tuning",
        "pci": pci,
        "hardware_sms": target_sm,
        "gpcs": gpcs,
        "cuda": {
            "reported_sms": target_sm,
            "device_name": "CMP 170HX audited package candidate",
        },
    }
    return topology_model(report)


def _paint(symbol: str, color: str, enabled: bool) -> str:
    return f"{color}{symbol}{RESET}" if enabled else symbol


def render_topology(
    model: dict, *, color: bool = False, reveal_sms: int | None = None
) -> str:
    total = model["hardware_sms"]
    reveal = total if reveal_sms is None else max(0, min(reveal_sms, total))
    seen = 0
    tuning = model.get("display_mode") == "tuning"
    lines = [
        f"GPU {model['pci']}  {model.get('device_name') or 'CMP 170HX'}",
        (
            "AUDITED PACKAGE TARGET — SM ACTIVATION PREVIEW"
            if tuning
            else "DETECTED TOPOLOGY — VISUALIZATION ONLY"
        ),
        "      TPC0 TPC1 TPC2 TPC3 TPC4 TPC5 TPC6 TPC7",
    ]
    for gpc in model["gpcs"]:
        cells = []
        for tpc in gpc["tpcs"]:
            symbols = []
            for _sm in range(2):
                if not tpc["enabled"]:
                    symbols.append(_paint("·", DIM, color))
                elif seen < reveal:
                    symbols.append(_paint("●", GREEN, color))
                    seen += 1
                else:
                    symbols.append(_paint("○", PURPLE, color))
            cells.append("".join(symbols))
        flags = []
        if gpc["defective"]:
            flags.append("fuse-marked")
        if not gpc["active"]:
            flags.append("offline")
        suffix = f"  {'/'.join(flags)}" if flags else ""
        lines.append(
            f"GPC{gpc['gpc']}  {' '.join(f'[{cell}]' for cell in cells)}  "
            f"{gpc['sms']:2d} SM  mask=0x{gpc['disabled_tpc_mask']:02x}{suffix}"
        )
    summary = (
        f"PACKAGE TARGET {total} SM  |  GPC {model['active_gpcs']}/8  |  "
        "applies after cold boot"
        if tuning
        else f"ACTIVE {total} SM  |  CUDA {model['cuda_reported_sms']} SM  |  "
        f"GPC {model['active_gpcs']}/8"
    )
    lines.extend([summary, "● active   · disabled   ○ animation pending"])
    return "\n".join(lines)


def animate_topology(
    model: dict,
    *,
    stream: TextIO = sys.stdout,
    delay_seconds: float = 0.025,
) -> None:
    color = supports_color(stream)
    if not getattr(stream, "isatty", lambda: False)() or delay_seconds <= 0:
        print(render_topology(model, color=color), file=stream)
        return

    total = model["hardware_sms"]
    frame_lines = len(render_topology(model, color=color).splitlines())
    for revealed in range(0, total + 1, 2):
        print(render_topology(model, color=color, reveal_sms=revealed), file=stream)
        if revealed < total:
            print(f"\x1b[{frame_lines}A", end="", file=stream, flush=True)
            time.sleep(delay_seconds)
