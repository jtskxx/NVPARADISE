"""Readable command help without changing accepted command syntax."""

from __future__ import annotations

import argparse
import copy
import re
import sys
import textwrap

_PUBLIC_COMMANDS = ("overview", "unlock", "enable", "disable", "benchmark", "advanced")
_PUBLIC_GROUPS = (
    ("Everyday commands", _PUBLIC_COMMANDS[:5]),
    ("More tools", ("advanced",)),
)

_ADVANCED_GROUPS = (
    (
        "Unlocks and experiments",
        ("supported", "tensor", "workflow", "benchmark", "unlock"),
    ),
    ("CMP driver controls", ("driver", "p2p", "ecc", "cmp100", "pcie")),
    ("Diagnostics and local files", ("efi", "qualify", "links", "libraries", "tuning")),
    ("CMP170 SM tuning", ("status", "start", "force", "rollback")),
)
ADVANCED_COMMANDS = tuple(name for _, names in _ADVANCED_GROUPS for name in names)

_SUMMARIES = {
    "overview": "Check all GPUs and the next step (read-only)",
    "enable": "Enable the supported unlock for a selected GPU",
    "disable": "Remove a managed unlock; confirm the affected GPUs",
    "advanced": "Open specialist controls and saved experiments",
    "supported": "List supported GPUs and unlocks (read-only)",
    "tensor": "Manage one GPU's Tensor unlock",
    "workflow": "Start, resume or view a before/after experiment",
    "benchmark": "Measure performance or compare saved results",
    "unlock": "Unlock every compatible GPU; preview with --dry-run",
    "driver": "Install, inspect or restore the CMP driver",
    "p2p": "Manage or verify CMP170 peer transfers",
    "ecc": "Manage experimental CMP170 ECC",
    "cmp100": "Manage the separate CMP 100-210 boot unlock",
    "pcie": "Manage experimental CMP50 PLX Gen2 settings",
    "efi": "Prepare or check local experimental EFI files",
    "qualify": "Run or view GA100 correctness checks",
    "links": "Inspect PCIe/BAR1 or check existing peer access",
    "libraries": "Prepare or check local Vulkan/video libraries",
    "tuning": "Run optional GPU clock and memory tuning tools",
    "status": "CMP170 SM tuning state; overall status: overview",
    "start": "Start or continue CMP170 SM tuning",
    "force": "Choose and arm a CMP170 SM count",
    "rollback": "Remove the CMP170 SM tuning boot hook",
}

_DESCRIPTIONS = {
    "overview": "Show all GPUs, readiness and the next recommended step. Read-only.",
    "enable": "Detect the selected GPU's supported unlock method and confirm the changes.\n"
    "CMP methods can affect the shared driver or boot configuration; all affected\n"
    "GPUs are shown before applying the change.",
    "disable": "Remove the selected GPU's managed unlock. Shared CMP driver or CMP100\n"
    "changes can affect the whole managed configuration; the affected GPUs\n"
    "are shown before confirmation.",
    "advanced": "Specialist controls, saved experiments and recovery commands.",
    "supported": "List supported GPUs, controls and limits. Read-only; preview rig changes with unlock --all --dry-run.",
    "tensor": "Enable, inspect or disable the Tensor unlock for one physical GPU.",
    "workflow": "Save a before/after experiment and resume one stage at a time.",
    "benchmark": "Measure GPU performance or compare saved before/after results.",
    "unlock": "Apply supported unlocks across the rig, including P2P for two or more CMP 170HX cards. Use --dry-run to preview first.",
    "driver": "Install, inspect or restore the maintained CMP driver.",
    "p2p": "Enable, inspect or verify peer transfers between supported CMP170 GPUs.",
    "ecc": "Enable, inspect or disable experimental CMP170 ECC.",
    "cmp100": "Manage the separate CMP 100-210 Tensor and PCIe boot unlock.",
    "pcie": "Manage experimental CMP50 Gen2 retraining behind PEX8747 bridges.",
    "efi": "Prepare, verify or remove local experimental EFI boot files.",
    "qualify": "Inspect GA100 GPUs or run and read saved correctness checks.",
    "links": "Inspect PCIe/BAR1 or check existing GPU peer access.",
    "libraries": "Prepare and verify local Vulkan, NVENC or NvFBC library copies.",
    "tuning": "Prepare optional tuning tools and run an explicit action on one GPU.",
    "status": "Read CMP170 SM tuning state. For overall GPU status, use nvparadise overview.",
    "start": "Start or continue CMP170 SM tuning, with reliability checks and power cycles.",
    "force": "Choose and arm an audited CMP170 SM count without automatic reliability checks.",
    "rollback": "Remove the CMP170 SM tuning boot hook and restore its managed configuration.",
}

_EXAMPLES = {
    "overview": "nvparadise overview\nnvparadise overview --pci 0000:01:00.0 --details",
    "enable": "sudo nvparadise enable --pci 0000:01:00.0",
    "disable": "sudo nvparadise disable --pci 0000:01:00.0",
    "supported": "nvparadise supported\nnvparadise supported --all",
    "tensor": "sudo nvparadise tensor enable --gpu rtx3070 --pci 0000:01:00.0",
    "workflow": "sudo nvparadise workflow start --pci 0000:01:00.0\n"
    "sudo nvparadise workflow resume --pci 0000:01:00.0\n"
    "nvparadise workflow status",
    "benchmark": "sudo nvparadise benchmark before --pci 0000:01:00.0\n"
    "nvparadise benchmark compare --pci 0000:01:00.0 --mode configuration",
    "unlock": "nvparadise unlock --all --dry-run\nsudo nvparadise unlock --all",
    "driver": "nvparadise driver status\nsudo nvparadise driver install --gpu cmp170hx",
}

_TENSOR_ACTIONS = {
    "enable": (
        "Stage the selected GPU's Tensor unlock. A full power cycle is required.",
        ("--gpu", "--pci"),
        "sudo nvparadise tensor enable --gpu rtx3070 --pci 0000:01:00.0",
    ),
    "status": (
        "Read configured and observed Tensor state without changing settings.",
        (),
        "nvparadise tensor status --pci 0000:01:00.0",
    ),
    "disable": (
        "Remove one GPU's managed Tensor setting. A full power cycle is required.",
        ("--pci",),
        "sudo nvparadise tensor disable --pci 0000:01:00.0",
    ),
}

_OPTION_HELP = {
    "--pci": "physical GPU address, such as 0000:01:00.0",
    "--peer": "physical address of the second GPU",
    "--destination": "local staging directory; prepare requires a new directory",
    "--source": "original library file to copy and patch",
    "--driver-version": "exact driver version for the pinned library recipe",
    "--feature": "library feature to prepare",
    "--results-dir": "directory for saved check results",
    "--yes": "accept this command's confirmation without prompting",
    "--timeout": "maximum check duration in seconds",
}


class HelpFormatter(argparse.RawDescriptionHelpFormatter):
    def add_argument(self, action):
        super().add_argument(action)
        if getattr(action, "help_groups", None):
            # Group titles add an extra indentation level around command rows.
            longest = max(len(entry.dest) for entry in action._choices_actions)
            self._action_max_length = max(
                self._action_max_length, self._current_indent + 2 + longest
            )

    def _format_action(self, action):
        groups = getattr(action, "help_groups", None)
        if groups is None:
            return super()._format_action(action)
        choices = {entry.dest: entry for entry in action._choices_actions}
        parts = []
        for title, names in groups:
            parts.append(" " * self._current_indent + title + ":\n")
            self._indent()
            for name in names:
                if name in choices:
                    parts.append(super()._format_action(choices[name]))
            self._dedent()
            parts.append("\n")
        return "".join(parts).rstrip() + "\n"


class CommandHelpAction(argparse._HelpAction):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(parser, "simple_benchmark_help", False):
            if getattr(namespace, "benchmark_action", None) in {
                "before",
                "after",
                "compare",
            }:
                view = copy.copy(parser)
                view.usage = None
                parser._print_message(view.format_help(), sys.stdout)
                parser.exit()
            view = argparse.ArgumentParser(
                prog=parser.prog,
                description="Measure the selected GPU's current performance and save the result.\n"
                "Requires sudo and an idle GPU.",
                formatter_class=HelpFormatter,
                epilog="Example:\n  sudo nvparadise benchmark --pci 0000:01:00.0\n\n"
                "Before/after measurements and saved comparisons:\n"
                "  nvparadise advanced benchmark --help",
            )
            for original in parser._actions:
                if "--pci" in original.option_strings:
                    view._add_action(copy.copy(original))
            parser._print_message(view.format_help(), sys.stdout)
            parser.exit()
        action = getattr(namespace, "tensor_action", None)
        if getattr(parser, "tensor_action_help", False) and action in _TENSOR_ACTIONS:
            # This parser only renders help. Copies keep the real parser's optional
            # selectors and options-before-action compatibility unchanged.
            description, required, example = _TENSOR_ACTIONS[action]
            example = example.replace("nvparadise tensor", parser.prog)
            view = argparse.ArgumentParser(
                prog=f"{parser.prog} {action}",
                description=description,
                formatter_class=HelpFormatter,
                epilog="Example:\n  "
                + example
                + "\n\nProfiles: "
                + parser.prog
                + " --help",
            )
            for original in parser._actions:
                if not original.option_strings or isinstance(
                    original, argparse._HelpAction
                ):
                    continue
                option = copy.copy(original)
                option.required = any(
                    name in required for name in option.option_strings
                )
                view._add_action(option)
            parser._print_message(view.format_help(), sys.stdout)
            parser.exit()
        else:
            super().__call__(parser, namespace, values, option_string)


def subparser_action(parser):
    return next(
        (
            action
            for action in parser._actions
            if isinstance(action, argparse._SubParsersAction)
        ),
        None,
    )


def _configure_children(parser):
    """Give every existing command its own description and useful selector labels."""
    parser.formatter_class = HelpFormatter
    for option in parser._actions:
        if "--gpu" in option.option_strings:
            option.metavar = "PROFILE"
        if not option.help:
            option.help = next(
                (
                    _OPTION_HELP[name]
                    for name in option.option_strings
                    if name in _OPTION_HELP
                ),
                option.help,
            )
    children = subparser_action(parser)
    if children is not None:
        descriptions = {entry.dest: entry.help for entry in children._choices_actions}
        for name, child in children.choices.items():
            if not child.description:
                child.description = descriptions.get(name)
            _configure_children(child)


def configure_help(parser):
    """Apply presentation metadata; keep all actions, defaults and choices intact."""
    _configure_children(parser)
    children = subparser_action(parser)
    if children is None:
        return
    parser.description = (
        "Inspect GPUs, manage supported unlocks and compare performance."
    )
    parser.usage = "%(prog)s [--version] <command> [options]"
    parser._positionals.title = "Commands"
    children.metavar = "<command>"
    children.help_groups = _PUBLIC_GROUPS
    parser.visible_commands = _PUBLIC_COMMANDS
    parser.epilog = (
        "Examples:\n"
        "  nvparadise overview                             # Check all GPUs\n"
        "  sudo nvparadise unlock --all --dry-run          # Preview the whole rig\n"
        "  sudo nvparadise enable --pci 0000:01:00.0       # Select one GPU\n"
        "  sudo nvparadise benchmark --pci 0000:01:00.0    # Measure performance\n\n"
        "Run nvparadise without arguments for the menu.\n"
        "Run nvparadise advanced --help for specialist tools.\n"
        "Run nvparadise <command> --help for options."
    )
    for entry in children._choices_actions:
        entry.help = _SUMMARIES.get(entry.dest, entry.help)
        if entry.dest == "benchmark":
            entry.help = "Measure the selected GPU's current performance"
    for name, child in children.choices.items():
        child.description = _DESCRIPTIONS.get(name, child.description)
        notes = []
        if name == "libraries":
            library_actions = subparser_action(child)
            descriptions = {
                "status": "Read local library integrity and loaded-driver compatibility.",
                "verify": "Verify local library integrity and show launch instructions.",
                "remove": "Remove the verified managed local library copy.",
            }
            listed = {entry.dest for entry in library_actions._choices_actions}
            for action, description in descriptions.items():
                library_actions.choices[action].description = description
                if action not in listed:
                    library_actions._choices_actions.append(
                        library_actions._ChoicesPseudoAction(action, (), description)
                    )
        if name == "tensor":
            child.tensor_action_help = True
            notes.append(
                "Required selectors:\n"
                "  enable   --gpu PROFILE --pci PCI\n"
                "  disable  --pci PCI\n"
                "  status   optional --gpu PROFILE and --pci PCI\n\n"
                "Run nvparadise tensor <action> --help for that action."
            )
        if name == "benchmark":
            child.simple_benchmark_help = True
            child.usage = "%(prog)s [-h] --pci PCI"
            notes.append(
                "before/after: measure around a configuration change.\n"
                "compare: read saved results. run: measure current performance.\n"
                "Use --mode configuration for CMP comparisons; default unlock checks\n"
                "consumer Tensor configuration and boot evidence. Measurements need sudo."
            )
        if name in {"start", "force"}:
            notes.append(
                "Initial CMP170 setup may program permanent DSOV repair records.\n"
                "Read the confirmation before continuing."
            )
        if name == "rollback":
            notes.append(
                "This does not undo permanent DSOV repair records.\n"
                "Use nvparadise driver rollback to restore the maintained CMP driver."
            )
        if name in _EXAMPLES:
            notes.append("Examples:\n" + textwrap.indent(_EXAMPLES[name], "  "))
        profiles = next(
            (
                option.choices
                for option in child._actions
                if "--gpu" in option.option_strings
            ),
            None,
        )
        if profiles:
            notes.append(
                "Profiles:\n"
                + textwrap.fill(
                    ", ".join(profiles),
                    width=76,
                    initial_indent="  ",
                    subsequent_indent="  ",
                )
            )
        if notes:
            child.epilog = "\n\n".join(notes)
    workflow = children.choices.get("workflow")
    workflow_actions = subparser_action(workflow) if workflow is not None else None
    if workflow_actions is not None:
        resume = workflow_actions.choices["resume"]
        resume.description = (
            "Perform the next stage of a saved before/after experiment. "
            "Benchmark and configuration stages ask for confirmation."
        )
        resume.epilog = "Example:\n  sudo nvparadise workflow resume --pci 0000:01:00.0"


def configure_advanced_help(parser):
    """Present copied specialist parsers under their canonical advanced paths."""
    _configure_children(parser)
    children = subparser_action(parser)
    if children is None:
        return
    parser.description = _DESCRIPTIONS["advanced"]
    parser.usage = "%(prog)s <command> [options]"
    parser._positionals.title = "Advanced commands"
    children.metavar = "<command>"
    children.help_groups = _ADVANCED_GROUPS
    parser.visible_commands = tuple(
        name for name in ADVANCED_COMMANDS if name in children.choices
    )
    parser.epilog = (
        "Examples:\n"
        "  nvparadise advanced workflow status\n"
        "  nvparadise advanced driver status\n"
        "  nvparadise advanced tensor enable --help\n\n"
        "Run nvparadise <command> for overview, unlock, enable, disable or benchmark."
    )
    pattern = re.compile(
        r"\bnvparadise (" + "|".join(map(re.escape, ADVANCED_COMMANDS)) + r")\b"
    )

    def rebase(child, prog):
        child.prog = prog
        for attribute in ("description", "epilog"):
            text = getattr(child, attribute, None)
            if text:
                setattr(child, attribute, pattern.sub(r"nvparadise advanced \1", text))
        if getattr(child, "simple_benchmark_help", False):
            child.simple_benchmark_help = False
            child.usage = None
        nested = subparser_action(child)
        if nested is not None:
            for name, descendant in nested.choices.items():
                rebase(descendant, prog + " " + name)

    for entry in children._choices_actions:
        entry.help = _SUMMARIES.get(entry.dest, entry.help)
    for name, child in children.choices.items():
        rebase(child, parser.prog + " " + name)
