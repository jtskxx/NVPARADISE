"""Command definitions and error messages, separate from command execution."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Callable, Mapping

from .. import __version__, operations
from ..cmp_profiles import CMP_BY_KEY
from ..constants import (
    AUTO_TUNE_TARGETS,
    DEFAULT_CONFIG_PATH,
    DEFAULT_INSTALL_ROOT,
    DEFAULT_RESULTS_ROOT,
    DEFAULT_SERVICE_PATH,
    DEFAULT_STATE_PATH,
)
from ..gpu_profiles import PROFILES_BY_KEY
from .help import (
    CommandHelpAction,
    configure_advanced_help,
    configure_help,
    subparser_action,
)


def is_readonly_action(argv: list[str]) -> bool:
    return (
        argv[0] in {"status", "supported", "overview"}
        or len(argv) > 1
        and (
            (
                argv[0] in {"tensor", "driver", "cmp100", "p2p", "ecc"}
                and argv[1] == "status"
            )
            or argv[:2] == ["benchmark", "compare"]
            or (
                argv[0] == "efi"
                and (argv[1] in {"status", "verify"} or "--dry-run" in argv)
            )
            or (argv[0] in {"qualify", "links"} and argv[1] in {"inspect", "show"})
            or argv[:2] == ["workflow", "status"]
            or (argv[0] == "libraries" and argv[1] in {"list", "status", "verify"})
            or argv[:2] == ["pcie", "status"]
        )
    )


class _ArgumentParser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        add_help = kwargs.pop("add_help", True)
        super().__init__(*args, add_help=False, **kwargs)
        if add_help:
            self.add_argument(
                "-h",
                "--help",
                action=CommandHelpAction,
                help="show this help message and exit",
            )
        self._help_namespace = None

    def parse_known_args(self, args=None, namespace=None):
        # Keep only parser-defined command/action names when directing users to
        # help. Unknown arguments and their values must never be echoed.
        if namespace is None:
            namespace = argparse.Namespace()
        self._help_namespace = namespace
        return super().parse_known_args(args, namespace)

    def _help_command(self):
        parser = self
        namespace = self._help_namespace
        while namespace is not None:
            subparsers = subparser_action(parser)
            if subparsers is None:
                break
            selected = getattr(namespace, subparsers.dest, None)
            if selected not in subparsers.choices:
                break
            parser = subparsers.choices[selected]
        command = parser.prog
        if namespace is not None:
            for action in parser._actions:
                if (
                    action.option_strings
                    or not action.choices
                    or isinstance(action, argparse._SubParsersAction)
                ):
                    continue
                selected = getattr(namespace, action.dest, None)
                if selected in action.choices:
                    command += " " + str(selected)
                    break
        return command + " --help"

    def error(self, message):
        # argparse messages can contain arbitrary private input. Rebuild the
        # explanation from known action metadata, rather than echoing values.
        explanation = "Invalid command line."
        help_command = self._help_command()
        if message.startswith("unrecognized arguments:"):
            explanation = "Unknown option or extra argument."
        elif message.startswith("ambiguous option:"):
            explanation = "Ambiguous option. Use the full option name."
        elif message.startswith("the following arguments are required:"):
            # All names in this error come from the parser, not user input.
            explanation = (
                "Required arguments: " + message.split(":", 1)[1].strip() + "."
            )
            missing_action = next(
                (
                    action
                    for action in self._actions
                    if action.required
                    and not action.option_strings
                    and action.choices
                    and getattr(self._help_namespace, action.dest, None) is None
                ),
                None,
            )
            if missing_action is not None:
                explanation = (
                    "Choose a command: "
                    if missing_action.dest == "command"
                    else "Choose an action: "
                )
                choices = (
                    getattr(self, "visible_commands", missing_action.choices)
                    if missing_action.dest == "command"
                    else missing_action.choices
                )
                explanation += ", ".join(map(str, choices)) + "."
                missing_options = [
                    action.option_strings[0]
                    for action in self._actions
                    if action.required
                    and action.option_strings
                    and getattr(self._help_namespace, action.dest, None) is None
                ]
                if missing_options:
                    explanation += (
                        " Required arguments: " + ", ".join(missing_options) + "."
                    )
        else:
            for action in self._actions:
                name = argparse._get_action_name(action)
                prefix = f"argument {name}: "
                if not message.startswith(prefix):
                    continue
                detail = message[len(prefix) :]
                if getattr(self, "simple_benchmark_help", False) and action.dest in {
                    "gpu",
                    "mode",
                    "benchmark_action",
                }:
                    help_command = "nvparadise advanced benchmark --help"
                if isinstance(action, argparse._SubParsersAction):
                    explanation = (
                        "Choose a command: "
                        if action.dest == "command"
                        else "Choose an action: "
                    )
                    choices = (
                        getattr(self, "visible_commands", action.choices)
                        if action.dest == "command"
                        else action.choices
                    )
                    explanation += ", ".join(choices) + "."
                elif not action.option_strings and action.choices:
                    explanation = (
                        "Choose an action: " + ", ".join(map(str, action.choices)) + "."
                    )
                elif detail.startswith("expected "):
                    explanation = f"{name} requires a value."
                elif detail.startswith("ignored explicit argument"):
                    explanation = f"{name} does not take a value."
                elif action.dest == "gpu":
                    explanation = f"Invalid GPU profile for {name}."
                elif action.type is int and detail.startswith("invalid int value:"):
                    explanation = f"{name} requires a whole number."
                    if action.choices:
                        explanation += (
                            " Choose: " + ", ".join(map(str, action.choices)) + "."
                        )
                else:
                    explanation = f"Invalid value for {name}."
                    if action.choices:
                        explanation += (
                            " Choose: " + ", ".join(map(str, action.choices)) + "."
                        )
                break
        super().error(operations.safe_text(explanation) + "\nRun: " + help_command)


def build_parser(
    command_handlers: Mapping[str, Callable[[argparse.Namespace], int]],
    *,
    cmp_checkout: Path,
    qualification_results_root: Path,
    link_results_root: Path,
) -> argparse.ArgumentParser:
    """Build command syntax with handlers and runtime paths supplied by the CLI."""
    parser = _ArgumentParser(
        prog="nvparadise",
        description="GPU-specific unlocks: CMP topology tuning and Turing/Ampere/Ada Tensor Core settings",
        epilog="Run without an action for the guided menu.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    overview_parser = subparsers.add_parser(
        "overview",
        help="show every GPU's support, readiness, boot state and next action",
    )
    overview_parser.add_argument("--pci", help="show only this physical PCI address")
    overview_parser.add_argument(
        "--details",
        action="store_true",
        help="include technical prerequisites and evidence",
    )
    overview_parser.set_defaults(func=command_handlers["overview"])
    for name in ("enable", "disable"):
        common = subparsers.add_parser(
            name, help=f"{name} the managed unlock for a selected GPU"
        )
        common.add_argument(
            "--pci", required=True, help="physical GPU address shown by overview"
        )
        common.set_defaults(func=command_handlers["common"])
    workflow_parser = subparsers.add_parser(
        "workflow", help="save and resume a guided before/after unlock experiment"
    )
    workflow_actions = workflow_parser.add_subparsers(
        dest="workflow_action", required=True
    )
    workflow_start = workflow_actions.add_parser(
        "start", help="save a new per-GPU workflow; benchmarks run on resume"
    )
    workflow_start.add_argument("--pci", required=True)
    workflow_start.add_argument(
        "--new",
        action="store_true",
        help="archive previous progress and start fresh; retain evidence and GPU settings",
    )
    workflow_resume = workflow_actions.add_parser(
        "resume", help="perform the next stage of a saved workflow"
    )
    workflow_resume.add_argument("--pci", required=True)
    workflow_resume.add_argument(
        "--yes",
        action="store_true",
        help="confirm the displayed next benchmark or boot-configuration stage",
    )
    workflow_status = workflow_actions.add_parser(
        "status", help="read saved progress/results without changing the host"
    )
    workflow_status.add_argument("--pci", help="show only this saved workflow")
    workflow_status.add_argument(
        "--details", action="store_true", help="include evidence and comparison details"
    )
    workflow_parser.set_defaults(func=command_handlers["workflow"])

    tune_defaults = {
        "profile": "balanced",
        "duration_seconds": 600,
        "safety_confirmed": False,
    }
    start = subparsers.add_parser("start", help="install or continue automatic tuning")
    start.set_defaults(
        func=command_handlers["start"],
        install_root=DEFAULT_INSTALL_ROOT,
        state_path=DEFAULT_STATE_PATH,
        config_path=DEFAULT_CONFIG_PATH,
        service_path=DEFAULT_SERVICE_PATH,
        results_root=DEFAULT_RESULTS_ROOT,
        target=AUTO_TUNE_TARGETS[0],
        cmpunlocker_checkout=cmp_checkout,
        **tune_defaults,
    )

    status = subparsers.add_parser(
        "status", help="show installed, armed, and live GPU state"
    )
    status.set_defaults(
        func=command_handlers["status"],
        install_root=DEFAULT_INSTALL_ROOT,
        state_path=DEFAULT_STATE_PATH,
    )

    force = subparsers.add_parser(
        "force", help="prompt for and arm one specific SM count"
    )
    force.set_defaults(
        func=command_handlers["force"],
        install_root=DEFAULT_INSTALL_ROOT,
        state_path=DEFAULT_STATE_PATH,
        config_path=DEFAULT_CONFIG_PATH,
        service_path=DEFAULT_SERVICE_PATH,
        target=None,
        safety_confirmed=False,
        cmpunlocker_checkout=cmp_checkout,
    )

    rollback = subparsers.add_parser(
        "rollback", help="remove only the NVParadise pre-driver hook"
    )
    rollback.set_defaults(
        func=command_handlers["rollback"],
        install_root=DEFAULT_INSTALL_ROOT,
        state_path=DEFAULT_STATE_PATH,
        config_path=DEFAULT_CONFIG_PATH,
        service_path=DEFAULT_SERVICE_PATH,
    )
    tensor_parser = subparsers.add_parser(
        "tensor", help="manage per-GPU Turing/Ampere/Ada Tensor Core unlock"
    )
    tensor_parser.add_argument("tensor_action", choices=("enable", "status", "disable"))
    tensor_parser.add_argument(
        "--gpu", choices=tuple(PROFILES_BY_KEY), help="GPU model profile"
    )
    tensor_parser.add_argument(
        "--pci", help="physical PCI address, such as 0000:01:00.0"
    )
    tensor_parser.set_defaults(func=command_handlers["tensor"])
    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="measure native Tensor throughput; TF32 on Ampere/Ada and plain FP8 on Ada/SM120",
    )
    benchmark_parser.add_argument(
        "benchmark_action",
        choices=("before", "after", "compare", "run"),
        nargs="?",
        default="run",
    )
    benchmark_parser.add_argument(
        "--gpu", choices=tuple(PROFILES_BY_KEY), help="optional GPU model check"
    )
    benchmark_parser.add_argument("--pci", required=True, help="physical PCI address")
    benchmark_parser.add_argument(
        "--mode",
        choices=("unlock", "configuration"),
        default="unlock",
        help="unlock requires a verified consumer unlock; configuration compares CMP/other GPU changes",
    )
    benchmark_parser.set_defaults(func=command_handlers["benchmark"])
    driver_parser = subparsers.add_parser(
        "driver", help="manage the bundled CMP driver"
    )
    driver_parser.add_argument(
        "driver_action", choices=("install", "status", "rollback")
    )
    driver_parser.add_argument(
        "--gpu",
        choices=tuple(CMP_BY_KEY),
        help="exact CMP driver profile (install only; otherwise auto-detected)",
    )
    driver_parser.set_defaults(func=command_handlers["driver"])
    supported_parser = subparsers.add_parser(
        "supported",
        help="list Tensor/CMP controls for detected GPUs without changing the host",
    )
    supported_parser.add_argument(
        "--all",
        action="store_true",
        help="also show every supported profile and research-only models",
    )
    supported_parser.set_defaults(func=command_handlers["supported"])
    rig_parser = subparsers.add_parser(
        "unlock", help="detect and stage compatible Tensor/CMP unlocks across the rig"
    )
    rig_parser.add_argument(
        "--all",
        action="store_true",
        required=True,
        help="target every compatible detected NVIDIA GPU",
    )
    rig_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="preview GPU selection and conflicts without making changes",
    )
    rig_parser.add_argument(
        "--yes",
        action="store_true",
        help="apply the displayed plan without an interactive prompt; for a "
        "CMP 170HX this also confirms the SM tuning that follows the power cycle",
    )
    rig_parser.add_argument(
        "--ecc", action="store_true", help="also opt in to experimental CMP170 ECC"
    )
    rig_parser.set_defaults(func=command_handlers["unlock"])
    p2p_parser = subparsers.add_parser(
        "p2p", help="manage and verify CMP GPU-to-GPU transfers"
    )
    p2p_parser.add_argument(
        "p2p_action", choices=("enable", "status", "verify", "disable")
    )
    p2p_parser.set_defaults(func=command_handlers["p2p"])
    cmp100_parser = subparsers.add_parser(
        "cmp100", help="manage the separate CMP 100-210 boot unlock"
    )
    cmp100_parser.add_argument(
        "cmp100_action", choices=("enable", "status", "disable", "recover")
    )
    cmp100_parser.add_argument(
        "--pcie",
        choices=(0, 2, 3),
        type=int,
        default=2,
        help="0=Tensor only, 2=Gen2, 3=experimental Gen3; enable only",
    )
    cmp100_parser.add_argument("--yes", action="store_true")
    cmp100_parser.set_defaults(func=command_handlers["cmp100"])
    ecc_parser = subparsers.add_parser(
        "ecc", help="manage experimental CMP170 ECC without synthetic reporting"
    )
    ecc_parser.add_argument("ecc_action", choices=("enable", "status", "disable"))
    ecc_parser.add_argument("--yes", action="store_true")
    ecc_parser.set_defaults(func=command_handlers["ecc"])
    efi_parser = subparsers.add_parser(
        "efi", help="prepare pinned experimental EFI boot files for one GPU"
    )
    efi_actions = efi_parser.add_subparsers(dest="efi_action", required=True)
    efi_actions.add_parser(
        "status", help="show reviewed EFI profiles and detected GPUs"
    )
    efi_prepare = efi_actions.add_parser(
        "prepare", help="stage a complete runtime into a new ordinary directory"
    )
    efi_prepare.add_argument("--pci", required=True)
    efi_prepare.add_argument("--destination", type=Path, required=True)
    efi_prepare.add_argument(
        "--experimental",
        action="store_true",
        help="acknowledge experimental EFI support",
    )
    efi_prepare.add_argument("--platform-profile", choices=("timi-a7r-dgpu-direct",))
    efi_prepare.add_argument(
        "--package", type=Path, help="offline archive matching the pinned release"
    )
    efi_prepare.add_argument(
        "--dry-run",
        action="store_true",
        help="check eligibility and destination without writing",
    )
    for action in ("verify", "remove"):
        efi_action = efi_actions.add_parser(
            action, help=action + " the managed staging directory"
        )
        efi_action.add_argument("--destination", type=Path, required=True)
    efi_parser.set_defaults(func=command_handlers["efi"])
    qualify_parser = subparsers.add_parser(
        "qualify",
        help="save GA100 memory, primary-context and optional application/peer evidence",
    )
    qualify_actions = qualify_parser.add_subparsers(
        dest="qualification_action", required=True
    )
    qualify_actions.add_parser("inspect", help="read-only GA100 diagnostic inventory")
    qualify_run = qualify_actions.add_parser(
        "run", help="run correctness checks on an idle GPU; requires root"
    )
    qualify_run.add_argument("--pci", required=True)
    qualify_run.add_argument(
        "--peer", help="also check transfers in both directions with this GA100 GPU"
    )
    qualify_run.add_argument(
        "--torch",
        action="store_true",
        help="also require real PyTorch correctness tests",
    )
    qualify_run.add_argument(
        "--torch-python", help="absolute Python executable with PyTorch installed"
    )
    qualify_run.add_argument(
        "--repeats",
        type=int,
        default=2,
        help="memory and PyTorch passes, 2..16 (default: 2)",
    )
    qualify_run.add_argument(
        "--timeout",
        type=int,
        default=900,
        help="total timeout in seconds, 30..7200 (default: 900)",
    )
    qualify_show = qualify_actions.add_parser(
        "show", help="read the latest saved result, including failures"
    )
    qualify_show.add_argument("--pci", required=True)
    for action_parser in (qualify_run, qualify_show):
        action_parser.add_argument(
            "--results-dir", type=Path, default=qualification_results_root
        )
    qualify_parser.set_defaults(func=command_handlers["qualify"])
    libraries = subparsers.add_parser(
        "libraries",
        help="prepare reversible local Vulkan, NVENC or NvFBC library copies",
    )
    library_actions = libraries.add_subparsers(dest="library_action", required=True)
    library_actions.add_parser(
        "list", help="list features and pinned driver-version recipes"
    )
    library_prepare = library_actions.add_parser(
        "prepare",
        help="patch a copy into a new directory; preserve the original library",
    )
    library_prepare.add_argument(
        "--feature", choices=("cmp40-vulkan", "nvenc", "nvfbc"), required=True
    )
    library_prepare.add_argument("--source", type=Path, required=True)
    library_prepare.add_argument("--destination", type=Path, required=True)
    library_prepare.add_argument("--driver-version", required=True)
    for action in ("status", "verify", "remove"):
        library_actions.add_parser(action).add_argument(
            "--destination", type=Path, required=True
        )
    libraries.set_defaults(func=command_handlers["libraries"])
    links = subparsers.add_parser(
        "links", help="inspect PCIe/BAR1 and check host or peer transfers"
    )
    link_actions = links.add_subparsers(dest="link_action", required=True)
    link_actions.add_parser(
        "inspect", help="read PCIe link and assigned BAR1 observations"
    )
    link_run = link_actions.add_parser(
        "run", help="run bounded checks on an idle GPU pair; requires root"
    )
    link_run.add_argument("--pci", required=True)
    link_run.add_argument("--peer", required=True)
    link_run.add_argument("--timeout", type=int, default=300)
    link_bandwidth = link_actions.add_parser(
        "bandwidth",
        help="measure verified host transfers on one idle CMP 90HX; requires root",
    )
    link_bandwidth.add_argument("--pci", required=True)
    link_show = link_actions.add_parser(
        "show", help="read saved evidence without accessing GPUs"
    )
    link_show.add_argument("--pci", required=True)
    for action in (link_run, link_show):
        action.add_argument("--results-dir", type=Path, default=link_results_root)
    links.set_defaults(func=command_handlers["links"])
    tuning = subparsers.add_parser(
        "tuning", help="run optional GPU clock and memory tuning tools"
    )
    tuning_tools = tuning.add_subparsers(dest="tuning_tool", required=True)
    v100 = tuning_tools.add_parser("v100", help="Tesla V100 HBM clock tuning with FBR")
    v100_actions = v100.add_subparsers(dest="tuning_action", required=True)
    v100_actions.add_parser("prepare", help="download and verify the pinned FBR agent")
    for action in ("status", "apply", "restore"):
        action_parser = v100_actions.add_parser(action)
        action_parser.add_argument("--pci", required=True)
        if action in {"apply", "restore"}:
            action_parser.add_argument("--yes", action="store_true")
            action_parser.add_argument("--dry-run", action="store_true")
        if action == "apply":
            action_parser.add_argument("--sprint", action="store_true")
    cmp100100 = tuning_tools.add_parser(
        "cmp100-100",
        help="CMP 100-100 (GP100) 6-to-12 GiB memory unlock",
    )
    cmp100100_actions = cmp100100.add_subparsers(dest="tuning_action", required=True)
    cmp100100_actions.add_parser(
        "prepare", help="download and verify the pinned CMP 100-100 unlock"
    )
    check = cmp100100_actions.add_parser(
        "check", help="read-only inventory and prerequisite check"
    )
    check.add_argument(
        "--pci", help="select one card; the default is every detected CMP 100-100"
    )
    apply_parser = cmp100100_actions.add_parser(
        "apply", help="initialize the selected cards to 12288 MiB"
    )
    apply_parser.add_argument(
        "--pci", help="select one card; the default is every detected CMP 100-100"
    )
    apply_parser.add_argument("--yes", action="store_true")
    for action, help_text in (
        ("install-boot", "install the managed boot entry for the next boot"),
        ("uninstall-boot", "remove the managed boot entry"),
    ):
        boot_parser = cmp100100_actions.add_parser(action, help=help_text)
        boot_parser.add_argument("--yes", action="store_true")
    cmp170 = tuning_tools.add_parser(
        "cmp170", help="CMP 170HX clock and memory tuning with 170tune"
    )
    cmp170_actions = cmp170.add_subparsers(dest="tuning_action", required=True)
    cmp170_actions.add_parser(
        "prepare", help="build the pinned 170tune tools using GCC and CUDA"
    )
    for action in (
        "preflight",
        "status",
        "apply",
        "reset",
        "snapshot-stock",
        "mclk-status",
        "hbm-gate",
        "hbm-stock",
    ):
        action_parser = cmp170_actions.add_parser(action)
        action_parser.add_argument("--pci", required=True)
        if action not in {"preflight", "status", "mclk-status"}:
            action_parser.add_argument("--yes", action="store_true")
        if action == "apply":
            action_parser.add_argument("--offset", type=int, required=True)
            action_parser.add_argument("--clock", type=int, required=True)
            action_parser.add_argument("--power", type=int, required=True)
        if action == "hbm-gate":
            action_parser.add_argument("--ndiv", type=int, required=True)
            action_parser.add_argument("--timings")
            action_parser.add_argument("--sweeps", type=int, default=4)
            action_parser.add_argument("--timeout", type=int, default=1800)
    tuning.set_defaults(func=command_handlers["tuning"])
    pcie_parser = subparsers.add_parser(
        "pcie",
        help="manage experimental CMP50 Gen2 retraining through PEX8747 switches",
    )
    pcie_parser.add_argument("pcie_action", choices=("status", "enable", "disable"))
    pcie_parser.add_argument("--yes", action="store_true")
    pcie_parser.set_defaults(func=command_handlers["pcie"])
    configure_help(parser)
    # Independent parser trees keep canonical advanced help separate from legacy
    # direct aliases. The handler objects themselves must remain identical.
    advanced = subparsers.add_parser(
        "advanced", help="specialist tools and saved experiments"
    )
    advanced_actions = advanced.add_subparsers(dest="advanced_command", required=True)

    def handlers(node):
        values = [node._defaults["func"]] if "func" in node._defaults else []
        for action in node._actions:
            if isinstance(action, argparse._SubParsersAction):
                for child in action.choices.values():
                    values.extend(handlers(child))
        return values

    for name, child in tuple(subparsers.choices.items()):
        if name in {"overview", "enable", "disable", "advanced"}:
            continue
        cloned = copy.deepcopy(
            child, {id(handler): handler for handler in handlers(child)}
        )
        advanced_actions.choices[name] = cloned
        advanced_actions._choices_actions.append(
            advanced_actions._ChoicesPseudoAction(name, (), child.description or "")
        )
    configure_advanced_help(advanced)
    return parser
