"""Interactive navigation and command selection for the GPU and tools menus."""

from __future__ import annotations

import shlex
import sys
import textwrap
from typing import Callable

from .. import (
    benchmark,
    cmp100,
    efi,
    operations,
    overview,
    tensor,
    workflow,
)
from ..branding import print_result, render_action_menu, supports_color
from ..cmp_profiles import CMP_BY_KEY
from ..files import FileError
from ..gpu_profiles import PROFILES_BY_KEY, tensor_devices
from ..gpus.models import TENSOR_KEYS_BY_SERIES
from ..host import HostError
from . import menu_state, screen
from .panels import PINK, RESET
from .parser import is_readonly_action


def _menu_choice(
    options: tuple[tuple[str, str], ...],
    *,
    title: str = "NVPARADISE",
    prompt: str = "Action",
    exit_label: str = "Back",
    disabled: dict[str, str] | None = None,
) -> str | None:
    color = supports_color(sys.stderr)
    menu = render_action_menu(
        options,
        color=color,
        title=title,
        exit_label=exit_label,
        disabled=disabled,
    )
    header = screen.banner() if title == "NVPARADISE" else ""
    print(header + "\n" + menu + "\n", file=sys.stderr)
    choices = {key for key, _ in options}
    while True:
        choice = input(f"{prompt} › ").strip().lower()
        if choice == "0" or choice in choices and choice not in (disabled or {}):
            screen.clear()
            return None if choice == "0" else choice
        if choice in choices:
            message = operations.safe_text(disabled[choice])
            notice = "Unavailable: " + message
        else:
            message = notice = "Choose one of the listed options."
        if not screen.live():
            print(message, file=sys.stderr)
            continue
        # Redraw the same menu in place with the reason under it.
        screen.clear()
        marker = f"{PINK}!{RESET}" if color else "!"
        wrapped = textwrap.wrap(notice, width=72) or [""]
        lines = [f"  {marker}  {wrapped[0]}", *(f"     {line}" for line in wrapped[1:])]
        print(header + "\n" + menu + "\n\n" + "\n".join(lines) + "\n", file=sys.stderr)


_GPU_SERIES = (
    (
        "GeForce RTX 20 Series",
        tuple(sorted(TENSOR_KEYS_BY_SERIES["rtx20"], reverse=True)),
    ),
    (
        "GeForce RTX 30 Series",
        tuple(sorted(TENSOR_KEYS_BY_SERIES["rtx30"], reverse=True)),
    ),
    (
        "GeForce RTX 40 Series",
        tuple(sorted(TENSOR_KEYS_BY_SERIES["rtx40"], reverse=True)),
    ),
    ("CMP Series", ("cmp170hx", "cmp100", "cmp90hx", "cmp50hx", "cmp40hx")),
)


def _menu_card_name(key: str) -> str:
    if key in PROFILES_BY_KEY:
        return PROFILES_BY_KEY[key].name.removeprefix("GeForce ")
    if key in CMP_BY_KEY:
        return CMP_BY_KEY[key].name
    return {"cmp100": "CMP 100-210"}[key]


def _card_details(key: str) -> None:
    """Keep qualification and exact hardware restrictions available on demand."""
    if key in PROFILES_BY_KEY:
        profile = PROFILES_BY_KEY[key]
        lines = [
            profile.name,
            "PCI IDs: " + ", ".join("10de:" + value for value in profile.device_ids),
            "Qualification: " + profile.evidence,
            "A full power cycle is required. Measure performance before and after on this card.",
        ]
    elif key == "cmp100":
        lines = [
            "CMP 100-210",
            f"Requires proprietary NVIDIA {cmp100.DRIVER} and kernel {cmp100.KERNEL}.",
            "A dedicated CMP100 rig and reviewed VBIOS/firmware are required.",
            "Hardware qualification is pending. Use an external Volta benchmark.",
        ]
    else:
        profile = CMP_BY_KEY[key]
        lines = [
            profile.name,
            "PCI ID: 10de:" + profile.device,
            "NVIDIA driver: " + ", ".join(profile.versions),
            "Qualification: " + profile.evidence,
            "One CMP driver family per host. Driver status and rollback apply to the entire host.",
        ]
        if profile.subsystems:
            lines.append("Board subsystem IDs: " + ", ".join(profile.subsystems))
        if key == "cmp170hx":
            lines.append(
                "SM tuning requires the audited die fingerprint. P2P needs a supported pair; "
                "actual ECC error correction remains unqualified."
            )
    print(
        "\n" + "\n".join(textwrap.fill(line, width=76) for line in lines) + "\n",
        file=sys.stderr,
    )


def _show_readonly(argv: list[str], execute: Callable[[list[str]], int] | None) -> bool:
    if execute is None or not is_readonly_action(argv):
        return False
    execute(argv)
    input("\nPress Return to go back › ")
    screen.clear()
    return True


def interactive_argv(
    execute: Callable[[list[str]], int] | None = None,
) -> list[str] | None:
    try:
        with screen.session() as live:
            selected = _home_argv(execute)
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.", file=sys.stderr)
        return None
    if live and selected is not None:
        # The menu screen is gone; show which command now runs in the terminal.
        print("› nvparadise " + shlex.join(selected), file=sys.stderr)
    return selected


def _home_argv(execute) -> list[str] | None:
    options = (
        *((str(index), name) for index, (name, _) in enumerate(_GPU_SERIES, 1)),
        ("5", "Unlock all GPUs"),
        ("6", "GPU overview"),
        ("7", "Tools"),
    )
    while True:
        choice = _menu_choice(options, prompt="Select", exit_label="Exit")
        if choice is None:
            return None
        if choice == "5":
            # Previews every compatible unlock on the rig before asking to apply.
            return ["unlock", "--all"]
        if choice == "6":
            command = ["overview"]
            if _show_readonly(command, execute):
                continue
            return command
        if choice == "7":
            selected = _tools_argv(execute)
        else:
            title, keys = _GPU_SERIES[int(choice) - 1]
            selected = _series_argv(title, keys, execute)
        if selected is not None:
            return selected


def _tools_argv(execute=None) -> list[str] | None:
    def choose_tool(title, entries):
        options = tuple((str(i), label) for i, (label, _) in enumerate(entries, 1))
        while True:
            choice = _menu_choice(options, title=title)
            if choice is None:
                return None
            command = entries[int(choice) - 1][1]()
            if command is not None:
                return command

    rig_setup = (
        ("EFI boot media", lambda: _efi_argv(execute)),
        ("Vulkan and video libraries", lambda: _libraries_argv(execute)),
    )
    diagnostics = (
        ("GA100 qualification", lambda: _qualification_argv(execute)),
        ("PCIe / BAR1 / peer checks", lambda: _links_argv(execute)),
    )
    return choose_tool(
        "Tools",
        (
            ("Guided before/after", lambda: _workflow_argv(execute)),
            ("Benchmarks", lambda: _benchmark_argv(execute=execute)),
            ("Rig setup", lambda: choose_tool("Rig setup", rig_setup)),
            ("Diagnostics", lambda: choose_tool("Diagnostics", diagnostics)),
            ("Clock and memory tuning", lambda: _tuning_argv()),
        ),
    )


def _tuning_argv() -> list[str] | None:
    while True:
        tool_choice = _menu_choice(
            (
                ("1", "Tesla V100 HBM clocks (FBR)"),
                ("2", "CMP 170HX clocks and memory (170tune)"),
                ("3", "CMP 100-100 memory unlock (12 GiB)"),
            ),
            title="Clock and memory tuning",
        )
        if tool_choice is None:
            return None
        tool = {"1": "v100", "2": "cmp170", "3": "cmp100-100"}[tool_choice]
        actions = (
            (
                ("prepare", "Prepare pinned tool"),
                ("status", "Read memory clocks"),
                ("apply", "Apply daily memory clock"),
                ("restore", "Restore stock memory clock"),
            )
            if tool == "v100"
            else (
                ("prepare", "Prepare pinned tools"),
                ("preflight", "Check prerequisites"),
                ("status", "Read tuning status"),
                ("apply", "Apply SM clock and power settings"),
                ("reset", "Reset SM clock and power settings"),
                ("snapshot-stock", "Record stock memory settings"),
                ("mclk-status", "Read HBM clocks"),
                ("hbm-gate", "Test an HBM clock"),
                ("hbm-stock", "Restore stock HBM settings"),
            )
            if tool == "cmp170"
            else (
                ("prepare", "Prepare pinned tool"),
                ("check", "Read-only check"),
                ("apply", "Initialize memory to 12 GiB"),
                ("install-boot", "Install the boot entry"),
                ("uninstall-boot", "Remove the boot entry"),
            )
        )
        choice = _menu_choice(
            tuple((str(i), label) for i, (_, label) in enumerate(actions, 1)),
            title={
                "v100": "V100 HBM clocks",
                "cmp170": "CMP 170HX clock and memory tuning",
                "cmp100-100": "CMP 100-100 memory unlock",
            }[tool],
        )
        if choice is None:
            continue
        action = actions[int(choice) - 1][0]
        command = ["tuning", tool, action]
        if action == "prepare":
            return command
        if tool == "cmp100-100":
            if action in {"install-boot", "uninstall-boot"}:
                return command
            pci = input("Target PCI address (empty: every CMP 100-100) › ").strip()
            return [*command, *(["--pci", pci] if pci else [])]
        pci = input("Target PCI address › ").strip()
        if not pci:
            continue
        command.extend(["--pci", pci])
        if tool == "cmp170" and action == "apply":
            for flag, prompt in (
                ("offset", "SM offset (MHz)"),
                ("clock", "SM clock ceiling (MHz)"),
                ("power", "Power limit (W)"),
            ):
                command.extend([f"--{flag}", input(prompt + " › ").strip()])
        if action == "hbm-gate":
            command.extend(["--ndiv", input("HBM NDIV to test › ").strip()])
        return command


def _workflow_argv(execute=None) -> list[str] | None:
    """Keep saved progress reachable independently of current GPU detection."""
    while True:
        action = _menu_choice(
            (
                ("1", "Start a before/after experiment"),
                ("2", "Resume saved workflow"),
                ("3", "View saved progress and results"),
                ("4", "Start over; keep previous evidence"),
            ),
            title="Guided before/after",
        )
        if action is None:
            return None
        if action == "3":
            command = ["workflow", "status"]
            if _show_readonly(command, execute):
                continue
            return command
        try:
            saved = workflow.status()
        except (HostError, FileError, OSError) as error:
            print(
                "Cannot read saved workflows: " + operations.safe_text(error),
                file=sys.stderr,
            )
            continue
        entries = saved.get("workflows", [])
        if action in {"2", "4"}:
            choices = [
                row
                for row in entries
                if action == "4" or row.get("stage") != "complete"
            ]
            if not choices:
                print_result(saved)
                print(
                    "No matching saved workflow is available. Start an experiment first.",
                    file=sys.stderr,
                )
                continue
        else:
            try:
                report = overview.inspect()
            except (HostError, FileError, OSError) as error:
                print(
                    "Cannot inspect GPUs: " + operations.safe_text(error),
                    file=sys.stderr,
                )
                continue
            existing = {row["pci"]: row for row in entries}
            choices = [
                row
                for row in report["devices"]
                if row.get("present")
                and row.get("workflow_supported")
                and (
                    row["pci"] not in existing
                    or existing[row["pci"]].get("stage") == "complete"
                )
            ]
            if not choices:
                print_result(report)
                print(
                    "No new guided experiment is ready. Resume saved progress or resolve the listed prerequisites.",
                    file=sys.stderr,
                )
                continue
        if len(choices) == 1:
            selected = choices[0]
        else:
            choice = _menu_choice(
                tuple(
                    (
                        str(index),
                        f"{row.get('gpu') or row.get('name', 'GPU')} · {row['pci']}"
                        + (
                            " · " + row["stage_label"] if row.get("stage_label") else ""
                        ),
                    )
                    for index, row in enumerate(choices, 1)
                ),
                title="Select GPU",
                prompt="GPU",
            )
            if choice is None:
                continue
            selected = choices[int(choice) - 1]
        command = [
            "workflow",
            "resume" if action == "2" else "start",
            "--pci",
            selected["pci"],
        ]
        if action == "4" or (action == "1" and selected["pci"] in existing):
            command.append("--new")
        return command


def _series_argv(title: str, keys: tuple[str, ...], execute=None) -> list[str] | None:
    if len(keys) <= 5 or not all(key.startswith("rtx") for key in keys):
        return _card_list_argv(title, keys, execute)

    # RTX names start with the product line (e.g. "RTX 4070"), then the variant.
    models: dict[str, list[str]] = {}
    for key in keys:
        model = " ".join(_menu_card_name(key).split()[:2])
        models.setdefault(model, []).append(key)
    groups = tuple(models.items())
    options = tuple((str(i), model) for i, (model, _) in enumerate(groups, 1))
    while True:
        choice = _menu_choice(options, title=title, prompt="Model")
        if choice is None:
            return None
        model, variants = groups[int(choice) - 1]
        if len(variants) == 1:
            selected = _tensor_profile_argv(variants[0], execute)
        else:
            selected = _card_list_argv(
                f"{model} variants", tuple(sorted(variants)), execute
            )
        if selected is not None:
            return selected


def _card_list_argv(
    title: str, keys: tuple[str, ...], execute=None
) -> list[str] | None:
    options = tuple(
        (str(index), _menu_card_name(key)) for index, key in enumerate(keys, 1)
    )
    while True:
        choice = _menu_choice(options, title=title, prompt="Card")
        if choice is None:
            return None
        key = keys[int(choice) - 1]
        selected = (
            _tensor_profile_argv(key, execute)
            if key in PROFILES_BY_KEY
            else _cmp_profile_argv(key, execute)
        )
        if selected is not None:
            return selected


def _sm_tuning_argv(execute=None) -> list[str] | None:
    actions = (
        ("start", "Automatic tuning"),
        ("status", "Status"),
        ("force", "Set SM count"),
        ("rollback", "Restore boot configuration"),
    )
    while True:
        choice = _menu_choice(
            tuple((str(i), label) for i, (_, label) in enumerate(actions, 1)),
            title="CMP 170HX 10 GB · SM tuning",
        )
        if choice is None:
            return None
        command = [actions[int(choice) - 1][0]]
        if not _show_readonly(command, execute):
            return command


def _cmp_advanced_argv(key: str, execute=None) -> list[str] | None:
    if key == "cmp170hx":
        actions = (
            ("sm", "SM tuning"),
            ("p2p", "Peer-to-peer (P2P)"),
            ("ecc", "Error correction (ECC)"),
            ("qualify", "GPU qualification"),
            ("driver", "Driver only, status and restore"),
        )
    else:
        actions = (
            ("links", "PCIe and peer checks"),
            ("pcie", "Gen2 through PLX switches")
            if key == "cmp50hx"
            else ("libraries", "Vulkan libraries"),
        )
    while True:
        choice = _menu_choice(
            tuple((str(i), label) for i, (_, label) in enumerate(actions, 1)),
            title=f"{_menu_card_name(key)} · Advanced controls",
        )
        if choice is None:
            return None
        action = actions[int(choice) - 1][0]
        if action in {"p2p", "ecc"}:
            selected = _maintenance_argv(action, execute=execute)
        elif action == "driver":
            selected = _maintenance_argv("driver", key, execute)
        else:
            selected = {
                "sm": _sm_tuning_argv,
                "qualify": _qualification_argv,
                "links": _links_argv,
                "pcie": _pcie_argv,
                "libraries": _libraries_argv,
            }[action](execute)
        if selected is not None:
            return selected


def _cmp_profile_argv(key: str, execute=None) -> list[str] | None:
    # On the 170HX one choice stages the driver, then continues with SM tuning
    # once the rig has been power-cycled; driver-only controls are under Advanced.
    unlock_everything = key == "cmp170hx"
    options = [("1", "Unlock everything" if unlock_everything else "GPU unlock")]
    if key != "cmp100":
        options.append(("2", "Benchmarks"))
        options.append(
            ("3", "PCIe and peer checks" if key == "cmp90hx" else "Advanced controls")
        )
    options.append(("i", "Details"))
    while True:
        disabled = {}
        if unlock_everything:
            reason = menu_state.maintenance("driver", key).get("install")
            if reason:
                disabled["1"] = reason
        choice = _menu_choice(
            tuple(options), title=_menu_card_name(key), disabled=disabled
        )
        if choice is None:
            return None
        if choice == "i":
            _card_details(key)
            continue
        if choice == "1":
            selected = (
                ["unlock", "--all"]
                if unlock_everything
                else _maintenance_argv("cmp100", execute=execute)
                if key == "cmp100"
                else _maintenance_argv("driver", key, execute)
            )
        elif choice == "2":
            selected = _benchmark_argv(key, execute=execute)
        elif key == "cmp90hx":
            selected = _links_argv(execute)
        else:
            selected = _cmp_advanced_argv(key, execute)
        if selected is not None:
            return selected


def _tensor_profile_argv(profile_key: str, execute=None) -> list[str] | None:
    while True:
        feature = _menu_choice(
            (("1", "Tensor Core unlock"), ("2", "Benchmarks"), ("i", "Details")),
            title=_menu_card_name(profile_key),
        )
        if feature is None:
            return None
        if feature == "i":
            _card_details(profile_key)
            continue
        actions = (
            (("enable", "Enable"), ("status", "Status"), ("disable", "Disable"))
            if feature == "1"
            else (
                ("before", "Before unlock"),
                ("after", "After unlock"),
                ("compare", "Compare saved results"),
                ("run", "Current performance"),
            )
        )
        title = "Tensor Core unlock" if feature == "1" else "Benchmarks"
        while True:
            try:
                candidates, reasons = menu_state.tensor_actions(
                    profile_key, tuple(a for a, _ in actions), tensor_devices()
                )
            except (HostError, FileError, OSError) as error:
                candidates = {}
                reasons = {
                    a: str(error) for a, _ in actions if a not in {"status", "compare"}
                }
            pairs = []
            if feature == "2":
                pairs, issue = _saved_pairs(
                    mode="unlock", device_ids=PROFILES_BY_KEY[profile_key].device_ids
                )
                if issue:
                    reasons["compare"] = issue
            choice = _menu_choice(
                tuple((str(i), label) for i, (_, label) in enumerate(actions, 1)),
                title=f"{_menu_card_name(profile_key)} · {title}",
                disabled={
                    str(i): reasons[a]
                    for i, (a, _) in enumerate(actions, 1)
                    if a in reasons
                },
            )
            if choice is None:
                break
            action = actions[int(choice) - 1][0]
            selected = (
                _saved_comparison_argv(pairs, profile_key)
                if action == "compare"
                else _tensor_action_argv(profile_key, action, candidates.get(action))
            )
            if selected is not None:
                if _show_readonly(selected, execute):
                    continue
                return selected


def _tensor_action_argv(
    profile_key: str, action: str, candidates: dict | None = None
) -> list[str] | None:
    profile = PROFILES_BY_KEY[profile_key]
    argv = [
        "benchmark" if action in {"before", "after", "compare", "run"} else "tensor",
        action,
        "--gpu",
        profile_key,
    ]
    if action == "status":
        return argv
    try:
        devices = (
            candidates
            if candidates is not None
            else {
                item["pci"]: item
                for item in tensor_devices()
                if item["profile"] == profile_key
            }
        )
        if action == "disable" and candidates is None:
            for pci, card in tensor.load_state()["cards"].items():
                if card["profile"] == profile_key:
                    devices.setdefault(pci, {"pci": pci, "device": card["device"]})
        if not devices:
            print(
                f"No eligible {profile.name} {'detected' if action == 'enable' else 'detected or configured'}.",
                file=sys.stderr,
            )
            return None
        addresses = sorted(devices)
        if len(addresses) == 1:
            return [*argv, "--pci", addresses[0]]
        choice = _menu_choice(
            tuple((str(i), pci) for i, pci in enumerate(addresses, 1)),
            title=f"{_menu_card_name(profile_key)} · Select GPU",
            prompt="GPU",
        )
        return (
            [*argv, "--pci", addresses[int(choice) - 1]] if choice is not None else None
        )
    except (HostError, FileError, OSError) as error:
        print("nvparadise: " + operations.safe_text(error), file=sys.stderr)
        return None


def _saved_comparison_argv(
    pairs: list[dict], profile: str | None = None
) -> list[str] | None:
    if not pairs:
        return None
    if len(pairs) == 1:
        pair = pairs[0]
    else:
        options = tuple(
            (str(i), f"{p['gpu']} · {p['pci']} · {p['mode']}")
            for i, p in enumerate(pairs, 1)
        )
        selected = _menu_choice(options, title="Saved benchmark pairs", prompt="Result")
        if selected is None:
            return None
        pair = pairs[int(selected) - 1]
    command = ["benchmark", "compare", "--pci", pair["pci"], "--mode", pair["mode"]]
    return [*command, "--gpu", profile] if profile else command


def _saved_pairs(**filters) -> tuple[list[dict], str | None]:
    try:
        pairs = benchmark.saved_pairs(**filters)
    except (HostError, FileError, OSError) as error:
        return [], f"Cannot read saved results: {error}"
    return (
        pairs,
        None if pairs else "No saved before/after results yet.",
    )


def _benchmark_argv(profile: str | None = None, *, execute=None) -> list[str] | None:
    """Measurement access is independent of the consumer unlock allowlist."""
    actions = (
        ("run", "Current performance"),
        ("before", "Before configuration change"),
        ("after", "After configuration change"),
        ("compare", "Compare saved results"),
    )
    while True:
        filters = (
            {"mode": "configuration", "device_ids": (CMP_BY_KEY[profile].device,)}
            if profile
            else {}
        )
        pairs, issue = _saved_pairs(**filters)
        try:
            devices = benchmark.nvidia_devices()
            if profile is not None:
                devices = [
                    d for d in devices if d["device"] == CMP_BY_KEY[profile].device
                ]
            choices, reasons = menu_state.configuration_actions(devices)
        except (HostError, FileError, OSError) as error:
            choices, reasons = {}, {a: str(error) for a in ("run", "before", "after")}
        if issue:
            reasons["compare"] = issue
        choice = _menu_choice(
            tuple((str(i), label) for i, (_, label) in enumerate(actions, 1)),
            title=f"{_menu_card_name(profile)} · Benchmarks"
            if profile
            else "Benchmarks",
            disabled={
                str(i): reasons[a]
                for i, (a, _) in enumerate(actions, 1)
                if a in reasons
            },
        )
        if choice is None:
            return None
        phase = actions[int(choice) - 1][0]
        if phase == "compare":
            command = _saved_comparison_argv(pairs)
            if command is None or _show_readonly(command, execute):
                continue
            return command
        devices = choices[phase]
        if len(devices) == 1:
            device = devices[0]
        else:
            selected = _menu_choice(
                tuple(
                    (str(i), f"{d['name']} · {d['pci']}")
                    for i, d in enumerate(devices, 1)
                ),
                title="Select GPU",
                prompt="GPU",
            )
            if selected is None:
                continue
            device = devices[int(selected) - 1]
        command = ["benchmark", phase, "--pci", device["pci"]]
        return command if phase == "run" else [*command, "--mode", "configuration"]


def _efi_argv(execute=None) -> list[str] | None:
    while True:
        action = _menu_choice(
            (
                ("1", "Profiles and detected GPUs"),
                ("2", "Prepare experimental EFI files"),
                ("3", "Verify staged files"),
                ("4", "Remove staged files"),
            ),
            title="EFI boot media",
        )
        if action is None:
            return None
        command = [
            "efi",
            {"1": "status", "2": "prepare", "3": "verify", "4": "remove"}[action],
        ]
        if action == "2":
            print_result(efi.catalog())
            pci = input("Target PCI address › ").strip()
            destination = input("New staging directory › ").strip()
            if not pci or not destination:
                continue
            command.extend(
                ["--pci", pci, "--destination", destination, "--experimental"]
            )
            platform_profile = input(
                "Mobile platform profile (Return for desktop) › "
            ).strip()
            if platform_profile:
                command.extend(["--platform-profile", platform_profile])
        elif action in {"3", "4"}:
            destination = input("Staging directory › ").strip()
            if not destination:
                continue
            command.extend(["--destination", destination])
        if not _show_readonly(command, execute):
            return command


def _qualification_argv(execute=None) -> list[str] | None:
    while True:
        action = _menu_choice(
            (
                ("1", "Inspect detected GPUs"),
                ("2", "Run correctness checks"),
                ("3", "Show saved result"),
            ),
            title="GA100 qualification",
        )
        if action is None:
            return None
        command = ["qualify", {"1": "inspect", "2": "run", "3": "show"}[action]]
        if action in {"2", "3"}:
            pci = input("Target PCI address › ").strip()
            if not pci:
                continue
            command.extend(["--pci", pci])
        if action == "2":
            print(
                "This allocates most available VRAM. Stop GPU workloads before running it.",
                file=sys.stderr,
            )
            checks = _menu_choice(
                (("1", "Memory and primary CUDA context"), ("2", "Also test PyTorch")),
                title="Qualification checks",
            )
            if checks is None:
                continue
            if checks == "2":
                command.append("--torch")
                interpreter = input(
                    "PyTorch Python executable (Return for bundled Python) › "
                ).strip()
                if interpreter:
                    command.extend(["--torch-python", interpreter])
            peer = input("Peer PCI address (Return to skip peer checks) › ").strip()
            if peer:
                command.extend(["--peer", peer])
        if not _show_readonly(command, execute):
            return command


def _libraries_argv(execute=None) -> list[str] | None:
    while True:
        action = _menu_choice(
            (
                ("1", "Available features and driver versions"),
                ("2", "Prepare local library"),
                ("3", "Status"),
                ("4", "Verify"),
                ("5", "Remove local library"),
            ),
            title="Vulkan and video libraries",
        )
        if action is None:
            return None
        command = [
            "libraries",
            {"1": "list", "2": "prepare", "3": "status", "4": "verify", "5": "remove"}[
                action
            ],
        ]
        if action == "2":
            feature = _menu_choice(
                (
                    ("1", "CMP40 Vulkan pipeline binding"),
                    ("2", "NVENC session limit"),
                    ("3", "NvFBC capture"),
                ),
                title="Library feature",
            )
            if feature is None:
                continue
            source = input("Original NVIDIA library file › ").strip()
            version = input("Exact NVIDIA driver version › ").strip()
            if not source or not version:
                continue
            command.extend(
                [
                    "--feature",
                    {"1": "cmp40-vulkan", "2": "nvenc", "3": "nvfbc"}[feature],
                    "--source",
                    source,
                    "--driver-version",
                    version,
                ]
            )
        if action != "1":
            destination = input("Local library directory › ").strip()
            if not destination:
                continue
            command.extend(["--destination", destination])
        if not _show_readonly(command, execute):
            return command


def _links_argv(execute=None) -> list[str] | None:
    while True:
        action = _menu_choice(
            (
                ("1", "Inspect PCIe and BAR1"),
                ("2", "Check peer reads and writes"),
                ("3", "Show saved peer result"),
                ("4", "Measure CMP 90HX host transfers"),
            ),
            title="PCIe / BAR1 / peer checks",
        )
        if action is None:
            return None
        command = [
            "links",
            {"1": "inspect", "2": "run", "3": "show", "4": "bandwidth"}[action],
        ]
        if action != "1":
            pci = input("Target PCI address › ").strip()
            if not pci:
                continue
            command.extend(["--pci", pci])
        if action == "2":
            peer = input("Peer PCI address › ").strip()
            if not peer:
                continue
            command.extend(["--peer", peer])
        if not _show_readonly(command, execute):
            return command


def _pcie_argv(execute=None) -> list[str] | None:
    while True:
        action = _menu_choice(
            (
                ("1", "Status"),
                ("2", "Enable experimental PLX Gen2"),
                ("3", "Disable PLX Gen2"),
            ),
            title="CMP50 PCIe Gen2",
        )
        if action is None:
            return None
        command = ["pcie", {"1": "status", "2": "enable", "3": "disable"}[action]]
        if not _show_readonly(command, execute):
            return command


def _maintenance_argv(
    kind: str, profile: str | None = None, execute=None
) -> list[str] | None:
    actions = {
        "driver": (
            (
                ("install", "Driver only / rebuild")
                if profile == "cmp170hx"
                else ("install", "Enable / rebuild")
            ),
            ("status", "Status"),
            ("rollback", "Restore previous driver"),
        ),
        "p2p": (
            ("enable", "Enable"),
            ("status", "Status"),
            ("verify", "Verify transfers"),
            ("disable", "Disable"),
        ),
        "ecc": (("enable", "Enable"), ("status", "Status"), ("disable", "Disable")),
        "cmp100": (
            ("enable", "Enable"),
            ("status", "Status"),
            ("disable", "Disable"),
            ("recover", "Recover firmware"),
        ),
    }[kind]
    card = _menu_card_name(profile or ("cmp100" if kind == "cmp100" else "cmp170hx"))
    control = {
        "driver": "Driver unlock",
        "p2p": "P2P",
        "ecc": "ECC",
        "cmp100": "Tensor / PCIe",
    }[kind]
    while True:
        reasons = menu_state.maintenance(kind, profile)
        choice = _menu_choice(
            tuple((str(i), label) for i, (_, label) in enumerate(actions, 1)),
            title=f"{card} · {control}",
            disabled={
                str(i): reasons[a]
                for i, (a, _) in enumerate(actions, 1)
                if a in reasons
            },
        )
        if choice is None:
            return None
        action = actions[int(choice) - 1][0]
        command = [kind, action] + (
            ["--gpu", profile] if profile and action == "install" else []
        )
        if not _show_readonly(command, execute):
            return command
