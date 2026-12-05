from __future__ import annotations

import hashlib
import itertools
import json
import os
import shutil
import signal
import struct
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from nvparadise import cli
from nvparadise.host import (
    CMP_MODULE_NAMES,
    DRIVERLESS_MODPROBE_GUARD_CONTENT,
    I1500_GATE_CLOSED,
    I1500_GATE_OPEN,
    I1500_GATE_REGISTER,
    HostError,
    _arm_driverless_modprobe_guard,
    _remove_driverless_modprobe_guard,
    _repair_cmp_module_selection,
    _restore_driver_stack,
    _secure_cmp_build_root,
    arm_target,
    close_driverless_i1500_gate,
    current_sm_report,
    embedded_cmpunlocker_checkout,
    ensure_cmp_build_tools,
    gpu_client_processes,
    install_cmpunlocker,
    iommu_translated,
    live_cuda_sm_counts,
    normalize_bdf,
    pci_memory_decode,
    quiesce_driverless_pci_command,
    read_driverless_registers,
    render_modprobe_config,
    render_service,
    require_gpu_modules_unloaded,
    require_no_gpu_workloads,
    require_secure_boot_disabled,
    select_supported_devices,
    topology_boot_failure,
    topology_boot_succeeded,
    transition_to_driverless,
    validate_managed_paths,
    validate_reference_die,
    verify_driverless_10gb_device,
    verify_effective_hook,
    watch_gpu_workload_exclusivity,
)
from tests import requires_root


def write_device(root: Path, bdf: str, vendor: str, device: str) -> None:
    path = root / bdf
    path.mkdir(parents=True)
    (path / "vendor").write_text(vendor)
    (path / "device").write_text(device)


def package_reference_registers() -> dict[str, int]:
    registers = {
        "boot": 0x170000A1,
        "max_gpcs": 8,
        "max_tpcs": 8,
        "fusectrl": 0xE0040000,
        "dsov": 0,
        "gpc_defective": 0x80,
        "gpc_disable": 0x85,
        "packed_pes_disable": 0x00E001C7,
    }
    opt = (0xFF, 0x01, 0xFF, 0x01, 0x00, 0x00, 0x01, 0xFF)
    reconfig = (0, 0, 0, 0, 1, 1, 0, 0)
    for gpc in range(8):
        registers[f"tpc_opt_{gpc}"] = opt[gpc]
        registers[f"tpc_reconfig_{gpc}"] = reconfig[gpc]
    return registers


def permute_package_registers(permutation: tuple[int, ...]) -> dict[str, int]:
    source = package_reference_registers()
    registers = {
        key: value
        for key, value in source.items()
        if not key.startswith("tpc_opt_") and not key.startswith("tpc_reconfig_")
    }
    registers["gpc_defective"] = sum(
        ((source["gpc_defective"] >> old) & 1) << new
        for old, new in enumerate(permutation)
    )
    registers["gpc_disable"] = sum(
        ((source["gpc_disable"] >> old) & 1) << new
        for old, new in enumerate(permutation)
    )
    registers["packed_pes_disable"] = sum(
        ((source["packed_pes_disable"] >> (3 * old)) & 0x7) << (3 * new)
        for old, new in enumerate(permutation)
    )
    for old, new in enumerate(permutation):
        registers[f"tpc_opt_{new}"] = source[f"tpc_opt_{old}"]
        registers[f"tpc_reconfig_{new}"] = source[f"tpc_reconfig_{old}"]
    return registers


class HostTests(unittest.TestCase):
    def test_cmp_build_tools_installs_missing_gpp_on_apt_host(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tools = {}
            for name in ("bash", "make", "gcc"):
                path = root / name
                path.write_text("#!/bin/sh\n", encoding="ascii")
                path.chmod(0o755)
                tools[name] = path
            tools["g++"] = root / "g++"
            apt_get = root / "apt-get"
            apt_get.write_text("#!/bin/sh\n", encoding="ascii")
            apt_get.chmod(0o755)

            def install(_command: list[str], **_kwargs: object) -> None:
                tools["g++"].write_text("#!/bin/sh\n", encoding="ascii")
                tools["g++"].chmod(0o755)

            with patch("nvparadise.host.run", side_effect=install) as execute:
                installed = ensure_cmp_build_tools(tools, apt_get)

        self.assertEqual(installed, ("g++",))
        self.assertEqual(
            execute.call_args.args[0],
            [str(apt_get), "install", "-y", "--no-install-recommends", "g++"],
        )
        self.assertEqual(
            execute.call_args.kwargs["env"]["DEBIAN_FRONTEND"], "noninteractive"
        )

    def test_cmp_build_tools_reports_missing_tool_without_apt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tools = {"g++": root / "missing-g++"}
            with self.assertRaisesRegex(HostError, "g\\+\\+.*build toolchain"):
                ensure_cmp_build_tools(tools, root / "missing-apt-get")

    def test_live_cuda_sm_counts_maps_selected_pci_devices(self) -> None:
        payload = json.dumps(
            {
                "devices": {
                    "0000:06:00.0": 74,
                    "0000:07:00.0": 78,
                }
            }
        )
        completed = subprocess.CompletedProcess(["/usr/bin/python3"], 0, payload, "")
        with patch("nvparadise.host.run", return_value=completed) as execute:
            counts = live_cuda_sm_counts(["06:00.0", "0000:07:00.0"])

        self.assertEqual(
            counts,
            {"0000:06:00.0": 74, "0000:07:00.0": 78},
        )
        self.assertEqual(execute.call_args.kwargs["timeout"], 45)

    def test_workload_check_refuses_running_workload_without_signalling(self) -> None:
        miner = {"pid": 4200, "command": "miner", "devices": [], "start_time": "100"}
        with (
            patch("nvparadise.host.gpu_client_processes", return_value=[miner]),
            patch("nvparadise.host.time.monotonic", side_effect=itertools.count()),
            patch("nvparadise.host.time.sleep"),
            patch("nvparadise.host.os.kill") as signal_process,
        ):
            with self.assertRaisesRegex(HostError, "stop GPU workloads.*4200:miner"):
                require_no_gpu_workloads("reliability testing")
        signal_process.assert_not_called()

    def test_workload_check_ignores_short_queries_and_persistenced(self) -> None:
        query = {"pid": 4300, "command": "nvidia-smi", "devices": [], "start_time": "1"}
        persistence = {
            "pid": 4301,
            "command": "nvidia-persiste",
            "devices": [],
            "start_time": "2",
        }
        with (
            patch(
                "nvparadise.host.gpu_client_processes",
                side_effect=[[query, persistence], [persistence]],
            ),
            patch("nvparadise.host.time.monotonic", side_effect=itertools.count()),
            patch("nvparadise.host.time.sleep"),
        ):
            require_no_gpu_workloads("reliability testing")

    def test_exclusivity_watch_reports_outsider_without_signalling(self) -> None:
        outsider = {"pid": 4400, "command": "miner", "devices": [], "start_time": "2"}
        stop_event = threading.Event()
        errors: list[Exception] = []
        with (
            patch("nvparadise.host.gpu_client_processes", return_value=[outsider]),
            patch("nvparadise.host._process_is_descendant", return_value=False),
            patch("nvparadise.host.time.monotonic", side_effect=itertools.count()),
            patch("nvparadise.host.os.kill") as signal_process,
        ):
            watch_gpu_workload_exclusivity(
                1000, stop_event, errors, poll_seconds=0, grace_seconds=3
            )
        signal_process.assert_not_called()
        self.assertTrue(stop_event.is_set())
        self.assertRegex(str(errors[0]), "another GPU workload.*4400:miner")

    def test_exclusivity_watch_tolerates_short_queries(self) -> None:
        query = {"pid": 4500, "command": "nvidia-smi", "devices": [], "start_time": "3"}
        stop_event = threading.Event()
        errors: list[Exception] = []
        scans = iter([[query], [query], [], []])

        def scan() -> list[dict[str, object]]:
            result = next(scans, None)
            if result is None:
                stop_event.set()
                return []
            return result

        with (
            patch("nvparadise.host.gpu_client_processes", side_effect=scan),
            patch("nvparadise.host._process_is_descendant", return_value=False),
            patch("nvparadise.host.time.monotonic", side_effect=itertools.count()),
        ):
            watch_gpu_workload_exclusivity(
                1000, stop_event, errors, poll_seconds=0, grace_seconds=3
            )
        self.assertEqual(errors, [])

    @requires_root
    def test_embedded_cmp_cache_quarantines_differing_contents(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "package"
            embedded = package / "_cmpunlocker"
            embedded.mkdir(parents=True)
            payload = b"#!/bin/sh\nexit 0\n"
            digest = hashlib.sha256(payload).hexdigest()
            mode = 0o755
            identity = hashlib.sha256(
                f"install.sh\0{digest}\0{mode:o}\n".encode()
            ).hexdigest()
            (embedded / "install.sh").write_bytes(payload)
            (embedded / "install.sh").chmod(mode)
            (embedded / "manifest.json").write_text(
                json.dumps(
                    {
                        "schema": "nvparadise.embedded-cmpunlocker.v1",
                        "bundle_id": identity,
                        "files": [
                            {
                                "path": "install.sh",
                                "sha256": digest,
                                "mode": mode,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            cache_root = root / "cache/cmpunlocker-source"
            with patch("nvparadise.host.resources.files", return_value=package):
                checkout = embedded_cmpunlocker_checkout(cache_root)
                generated = checkout / "driver/.build/generated"
                generated.parent.mkdir(parents=True)
                generated.write_text("stale", encoding="utf-8")
                repaired = embedded_cmpunlocker_checkout(cache_root)

            self.assertEqual(repaired, checkout)
            self.assertFalse((repaired / "driver").exists())
            self.assertEqual((repaired / "install.sh").read_bytes(), payload)
            quarantines = list(cache_root.glob(f".stale-{identity}-*"))
            self.assertEqual(len(quarantines), 1)
            self.assertEqual(
                (quarantines[0] / "driver/.build/generated").read_text(), "stale"
            )

    def test_normalize_bdf(self) -> None:
        self.assertEqual(normalize_bdf("06:00.0"), "0000:06:00.0")
        self.assertEqual(normalize_bdf("0000:AB:0c.7"), "0000:ab:0c.7")
        with self.assertRaises(HostError):
            normalize_bdf("6:0.0")

    def test_rejects_8gb_profile(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_device(root, "0000:06:00.0", "0x10de", "0x20c2")
            with self.assertRaisesRegex(HostError, "10 GB"):
                select_supported_devices(None, root)

    def test_selects_multiple_10gb_devices(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_device(root, "0000:06:00.0", "0x10de", "0x2082")
            write_device(root, "0000:07:00.0", "0x10de", "0x2082")
            write_device(root, "0000:08:00.0", "0x10de", "0x20c2")
            self.assertEqual(
                select_supported_devices(None, root),
                ["0000:06:00.0", "0000:07:00.0"],
            )

    def test_explicit_multi_gpu_selection_rejects_8gb_device(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_device(root, "0000:06:00.0", "0x10de", "0x2082")
            write_device(root, "0000:08:00.0", "0x10de", "0x20c2")
            with self.assertRaisesRegex(HostError, "unsupported card selection"):
                select_supported_devices(["06:00.0", "08:00.0"], root)

    def test_reference_die_requires_dsov_clear(self) -> None:
        registers = {
            "boot": 0x170000A1,
            "max_gpcs": 8,
            "max_tpcs": 8,
            "fusectrl": 0xE0040000,
            "dsov": 1,
            "gpc_defective": 0x80,
        }
        with self.assertRaisesRegex(HostError, "DSOV provisioning phase"):
            validate_reference_die(registers)

    def test_reference_die_accepts_exact_package_source_profile(self) -> None:
        registers = package_reference_registers()
        profile = validate_reference_die(registers)
        self.assertEqual(profile["name"], "package-reference")
        self.assertEqual(profile["equivalent_permutations"], 24)

    def test_reference_die_accepts_exact_gpc_cycle_profile(self) -> None:
        registers = package_reference_registers()
        registers.update(
            gpc_defective=0x04,
            gpc_disable=0x45,
            packed_pes_disable=0x1C01C7,
        )
        opt = (0xFF, 0x01, 0xFF, 0x01, 0x00, 0x00, 0xFF, 0x01)
        for gpc, value in enumerate(opt):
            registers[f"tpc_opt_{gpc}"] = value
        profile = validate_reference_die(registers)
        self.assertEqual(profile["name"], "package-isomorphic-01634572")
        self.assertEqual(profile["gpc_permutation"], [0, 1, 6, 3, 4, 5, 7, 2])
        self.assertEqual(profile["defective_mapping"], "single-bit-shadow-tie-break")

    def test_reference_die_accepts_zero_defect_shadow_isomorphism(self) -> None:
        registers = package_reference_registers()
        registers.update(
            gpc_defective=0,
            gpc_disable=0x23,
            packed_pes_disable=0x03803F,
        )
        opt = (0xFF, 0xFF, 0x01, 0x00, 0x00, 0xFF, 0x01, 0x01)
        reconfig = (0, 0, 0, 1, 1, 0, 0, 0)
        for gpc in range(8):
            registers[f"tpc_opt_{gpc}"] = opt[gpc]
            registers[f"tpc_reconfig_{gpc}"] = reconfig[gpc]

        profile = validate_reference_die(registers)

        self.assertEqual(profile["name"], "package-isomorphic-02163475")
        self.assertEqual(profile["gpc_permutation"], [0, 2, 1, 6, 3, 4, 7, 5])
        self.assertEqual(profile["equivalent_permutations"], 72)
        self.assertEqual(
            profile["defective_mapping"], "zero-shadow-structural-equivalence"
        )

    def test_reference_die_uses_nonzero_defect_shadow_as_tie_break(self) -> None:
        registers = package_reference_registers()
        registers.update(
            gpc_defective=0x02,
            gpc_disable=0x86,
            packed_pes_disable=0xE001F8,
        )
        opt = (0x01, 0xFF, 0xFF, 0x01, 0x00, 0x00, 0x01, 0xFF)
        reconfig = (0, 0, 0, 0, 1, 1, 0, 0)
        for gpc in range(8):
            registers[f"tpc_opt_{gpc}"] = opt[gpc]
            registers[f"tpc_reconfig_{gpc}"] = reconfig[gpc]

        profile = validate_reference_die(registers)

        self.assertEqual(profile["gpc_permutation"], [2, 0, 7, 3, 4, 5, 6, 1])
        self.assertEqual(profile["equivalent_permutations"], 24)
        self.assertEqual(profile["gpc_defective_shadow"], 0x02)

    def test_reference_die_derives_an_unregistered_full_tuple_permutation(self) -> None:
        # The matcher is algorithmic: this permutation is intentionally not a
        # named profile in production code.
        requested = (3, 5, 0, 7, 2, 6, 1, 4)
        profile = validate_reference_die(permute_package_registers(requested))
        # Equal-signature GPCs are paired in ascending physical order, so the
        # canonical mapping can differ from the permutation used to construct
        # the equivalent input while still reproducing the complete tuple.
        self.assertEqual(profile["gpc_permutation"], [0, 1, 3, 5, 2, 6, 7, 4])
        self.assertEqual(profile["qualification"], "exact-isomorphic-candidate")
        self.assertEqual(profile["equivalent_permutations"], 24)

    def test_reference_die_rejects_partial_gpc_cycle_match(self) -> None:
        registers = package_reference_registers()
        registers.update(
            gpc_defective=0x04,
            gpc_disable=0x45,
            packed_pes_disable=0x1C01C7,
        )
        opt = (0xFF, 0x01, 0xFF, 0x01, 0x00, 0x00, 0xFF, 0x00)
        for gpc, value in enumerate(opt):
            registers[f"tpc_opt_{gpc}"] = value
        with self.assertRaisesRegex(HostError, "no topology recipe was armed"):
            validate_reference_die(registers)

    def test_reference_die_rejects_other_10gb_topology(self) -> None:
        registers = package_reference_registers()
        registers["gpc_defective"] = 0x40
        with self.assertRaisesRegex(HostError, "no topology recipe was armed"):
            validate_reference_die(registers)

    def test_reference_die_rejects_multiple_defect_shadow_bits(self) -> None:
        registers = package_reference_registers()
        registers["gpc_defective"] = 0x81
        with self.assertRaisesRegex(HostError, "no topology recipe was armed"):
            validate_reference_die(registers)

    def test_rendered_hook_is_early_driver_applier(self) -> None:
        root = Path("/opt/nvparadise")
        config = render_modprobe_config(root, 124, "0000:06:00.0")
        self.assertIn("nvparadise_sm124_boot.py --pci 0000:06:00.0", config)
        self.assertIn("modprobe --ignore-install nvidia", config)
        self.assertIn("/usr/bin/flock --exclusive --nonblock", config)
        self.assertIn("nvparadise-topology-apply.lock", config)
        self.assertIn("CmpUnlockerSmReconfig=1", config)
        multi_config = render_modprobe_config(
            root, 124, ["0000:06:00.0", "0000:07:00.0"]
        )
        self.assertIn("--pci 0000:06:00.0", multi_config)
        self.assertIn("--pci 0000:07:00.0", multi_config)
        self.assertLess(
            multi_config.index("--pci 0000:06:00.0"),
            multi_config.index("--pci 0000:07:00.0"),
        )
        self.assertEqual(multi_config.count("/usr/bin/flock"), 1)
        service = render_service(root, 124)
        self.assertIn("Before=nvidia-persistenced.service", service)
        self.assertIn("After=local-fs.target systemd-sysctl.service", service)
        self.assertIn("ExecStart=/usr/sbin/modprobe nvidia", service)
        before_line = next(
            line for line in service.splitlines() if line.startswith("Before=")
        )
        self.assertNotIn("multi-user.target", before_line)
        self.assertIn("WantedBy=multi-user.target", service)

    def test_rendered_hook_selects_only_the_requested_gpu_variant(self) -> None:
        root = Path("/opt/nvparadise")
        bdfs = ["0000:06:00.0", "0000:07:00.0"]
        config = render_modprobe_config(
            root,
            {bdfs[0]: 124, bdfs[1]: 126},
            bdfs,
            {bdfs[0]: 1, bdfs[1]: 0},
        )
        self.assertIn(
            "nvparadise_sm124_boot.py --pci 0000:06:00.0 --mapping-variant 1",
            config,
        )
        second = config.index("nvparadise_sm126_boot.py --pci 0000:07:00.0")
        self.assertNotIn("--mapping-variant", config[second:])

    def test_effective_hook_must_match_exact_target_and_gpu_set(self) -> None:
        root = Path("/opt/nvparadise")
        bdfs = ["0000:06:00.0", "0000:07:00.0"]
        expected = next(
            line
            for line in render_modprobe_config(root, 124, bdfs).splitlines()
            if line.startswith("install nvidia ")
        )
        with patch("nvparadise.host.effective_install_hook", return_value=expected):
            verify_effective_hook(root, 124, bdfs)
        with (
            patch(
                "nvparadise.host.effective_install_hook",
                return_value=expected + " extra",
            ),
            self.assertRaisesRegex(HostError, "exact effective"),
        ):
            verify_effective_hook(root, 124, bdfs)

    def test_arm_target_persists_multi_gpu_state(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("nvparadise.host.require_root"),
        ):
            root = Path(directory)
            install_root = root / "opt/nvparadise"
            tool = install_root / "tools/nvparadise_sm124_boot.py"
            tool.parent.mkdir(parents=True)
            tool.write_text("# test\n")
            state_path = root / "state.json"
            config_path = root / "zz-nvparadise.conf"
            service_path = root / "nvparadise.service"
            state = arm_target(
                install_root=install_root,
                config_path=config_path,
                service_path=service_path,
                state_path=state_path,
                target=124,
                bdf=["06:00.0", "07:00.0"],
                enable_service=False,
            )
            config = config_path.read_text()
        self.assertEqual(state["schema"], "nvparadise.state.v2")
        self.assertEqual(state["pcis"], ["0000:06:00.0", "0000:07:00.0"])
        self.assertEqual(len(state["devices"]), 2)
        self.assertIn("--pci 0000:07:00.0", config)

    def test_arm_target_supports_independent_per_gpu_recipes(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("nvparadise.host.require_root"),
        ):
            root = Path(directory)
            install_root = root / "opt/nvparadise"
            tools = install_root / "tools"
            tools.mkdir(parents=True)
            (tools / "nvparadise_sm124_boot.py").write_text("# test\n")
            (tools / "nvparadise_sm122_boot.py").write_text("# test\n")
            state_path = root / "state.json"
            config_path = root / "zz-nvparadise.conf"
            service_path = root / "nvparadise.service"
            targets = {
                "0000:06:00.0": 124,
                "0000:07:00.0": 122,
            }
            state = arm_target(
                install_root=install_root,
                config_path=config_path,
                service_path=service_path,
                state_path=state_path,
                target=targets,
                bdf=list(targets),
                enable_service=False,
            )
            config = config_path.read_text()
            service = service_path.read_text()
        self.assertIsNone(state["target_sm"])
        self.assertEqual(state["targets_by_pci"], targets)
        self.assertEqual(
            {entry["pci"]: entry["target_sm"] for entry in state["devices"]},
            targets,
        )
        self.assertIn("nvparadise_sm124_boot.py --pci 0000:06:00.0", config)
        self.assertIn("nvparadise_sm122_boot.py --pci 0000:07:00.0", config)
        self.assertIn("nvparadise_sm124_boot.py", service)
        self.assertIn("nvparadise_sm122_boot.py", service)

    def test_rejects_broad_managed_paths(self) -> None:
        with self.assertRaisesRegex(HostError, "too broad"):
            validate_managed_paths(
                Path("/"),
                Path("/etc/modprobe.d/zz-nvparadise.conf"),
                Path("/etc/systemd/system/nvparadise.service"),
                Path("/var/lib/nvparadise/state.json"),
                Path("/etc/sysctl.d/99-nvparadise-hugepages.conf"),
            )

    def test_dsov_driverless_check_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            modules = Path(directory) / "modules"
            modules.write_text("nvidia 123 0 - Live 0x0\n", encoding="ascii")
            with self.assertRaisesRegex(HostError, "unload nvidia"):
                require_gpu_modules_unloaded(modules)
            modules.write_text("i2c_core 123 0 - Live 0x0\n", encoding="ascii")
            require_gpu_modules_unloaded(modules)
            modules.unlink()
            with self.assertRaisesRegex(HostError, "cannot verify"):
                require_gpu_modules_unloaded(modules)

    def test_gpu_client_scan_handles_commands_with_spaces(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            proc = Path(directory)
            process = proc / "987654"
            descriptors = process / "fd"
            descriptors.mkdir(parents=True)
            suffix = ["S", *("0" for _ in range(18)), "4242"]
            (process / "stat").write_text(
                f"987654 (gpu worker name) {' '.join(suffix)}\n"
            )
            (process / "comm").write_text("gpu worker\n")
            os.symlink("/dev/nvidia0", descriptors / "3")

            clients = gpu_client_processes(proc)

        self.assertEqual(
            clients,
            [
                {
                    "pid": 987654,
                    "command": "gpu worker",
                    "devices": ["/dev/nvidia0"],
                    "start_time": "4242",
                }
            ],
        )

    def test_gpu_client_scan_finds_verified_persistenced_without_device_fd(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            proc = Path(directory)
            process = proc / "5612"
            descriptors = process / "fd"
            descriptors.mkdir(parents=True)
            suffix = ["S", *("0" for _ in range(18)), "9293"]
            (process / "stat").write_text(
                f"5612 (nvidia-persiste) {' '.join(suffix)}\n",
                encoding="utf-8",
            )
            (process / "comm").write_text("nvidia-persiste\n", encoding="utf-8")
            os.symlink("/usr/bin/nvidia-persistenced", process / "exe")

            clients = gpu_client_processes(proc)

        self.assertEqual(
            clients,
            [
                {
                    "pid": 5612,
                    "command": "nvidia-persiste",
                    "devices": [],
                    "start_time": "9293",
                }
            ],
        )

    def test_gpu_client_scan_ignores_lookalike_without_device_fd(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            proc = Path(directory)
            process = proc / "5613"
            (process / "fd").mkdir(parents=True)
            suffix = ["S", *("0" for _ in range(18)), "9294"]
            (process / "stat").write_text(
                f"5613 (nvidia-persiste) {' '.join(suffix)}\n",
                encoding="utf-8",
            )
            (process / "comm").write_text("nvidia-persiste\n", encoding="utf-8")
            os.symlink("/tmp/not-the-daemon", process / "exe")

            clients = gpu_client_processes(proc)

        self.assertEqual(clients, [])

    def test_driverless_transition_refuses_gpu_workload_without_signalling(
        self,
    ) -> None:
        pci = "0000:06:00.0"
        miner = {"pid": 4242, "command": "miner", "devices": [], "start_time": "9"}
        initial = {
            "driverless": False,
            "loaded_modules": ["nvidia"],
            "bound_devices": {pci: "nvidia"},
            "gpu_clients": [miner],
        }
        with (
            patch("nvparadise.host.driverless_status", return_value=initial),
            patch("nvparadise.host._arm_driverless_modprobe_guard", return_value=None),
            patch("nvparadise.host._active_gpu_services", return_value=[]),
            patch("nvparadise.host.gpu_client_processes", return_value=[miner]),
            patch("nvparadise.host._restore_driver_stack", return_value=[]) as restore,
            patch("nvparadise.host.time.monotonic", side_effect=itertools.count()),
            patch("nvparadise.host.time.sleep"),
            patch("nvparadise.host.os.kill") as signal_process,
            patch("nvparadise.host.run") as execute,
        ):
            with self.assertRaisesRegex(HostError, "stop GPU workloads.*4242:miner"):
                transition_to_driverless([pci])

        signal_process.assert_not_called()
        execute.assert_not_called()
        restore.assert_called_once()

    def test_driverless_transition_stops_services_and_unloads_modules(self) -> None:
        pci = "0000:06:00.0"
        modules = {"nvidia", "nvidia_uvm"}
        commands: list[list[str]] = []

        def fake_run(
            command: list[str], **_kwargs: object
        ) -> subprocess.CompletedProcess:
            commands.append(command)
            if "--remove" in command:
                return subprocess.CompletedProcess(command, 1, "", "module not found")
            if command[0].endswith("rmmod"):
                modules.discard(command[-1])
            return subprocess.CompletedProcess(command, 0, "", "")

        def prove_unloaded() -> None:
            self.assertFalse(modules)

        initial = {
            "driverless": False,
            "loaded_modules": ["nvidia_uvm", "nvidia"],
            "bound_devices": {pci: "nvidia"},
            "gpu_clients": [],
        }
        with (
            patch("nvparadise.host.driverless_status", return_value=initial),
            patch("nvparadise.host._arm_driverless_modprobe_guard", return_value=None),
            patch(
                "nvparadise.host._active_gpu_services",
                return_value=["nvidia-persistenced.service"],
            ),
            patch("nvparadise.host.gpu_client_processes", return_value=[]),
            patch(
                "nvparadise.host.loaded_gpu_modules",
                side_effect=lambda: sorted(modules),
            ),
            patch(
                "nvparadise.host.require_gpu_modules_unloaded",
                side_effect=prove_unloaded,
            ),
            patch(
                "nvparadise.host.quiesce_driverless_pci_command",
                return_value={"before": 6, "after": 2, "changed": True},
            ) as quiesce,
            patch("nvparadise.host.run", side_effect=fake_run),
        ):
            receipt = transition_to_driverless([pci])

        self.assertTrue(receipt["driverless"])
        self.assertEqual(receipt["stopped_services"], ["nvidia-persistenced.service"])
        self.assertIn(["systemctl", "stop", "nvidia-persistenced.service"], commands)
        self.assertIn(["/usr/sbin/modprobe", "--remove", "nvidia_uvm"], commands)
        self.assertIn(["/usr/sbin/modprobe", "--remove", "nvidia"], commands)
        self.assertTrue(any(command[0].endswith("rmmod") for command in commands))
        quiesce.assert_called_once_with(pci)
        self.assertEqual(receipt["pci_command_quiesce"][0]["after"], 2)

    def test_driverless_transition_stops_standalone_persistenced(self) -> None:
        pci = "0000:06:00.0"
        persistence = {
            "pid": 1088,
            "command": "nvidia-persiste",
            "devices": [],
            "start_time": "101",
        }
        modules = {"nvidia"}

        def fake_run(
            command: list[str], **_kwargs: object
        ) -> subprocess.CompletedProcess:
            if "--remove" in command or command[0].endswith("rmmod"):
                modules.discard(command[-1])
            return subprocess.CompletedProcess(command, 0, "", "")

        initial = {
            "driverless": False,
            "loaded_modules": ["nvidia"],
            "bound_devices": {pci: "nvidia"},
            "gpu_clients": [persistence],
        }
        with (
            patch("nvparadise.host.driverless_status", return_value=initial),
            patch("nvparadise.host._arm_driverless_modprobe_guard", return_value=None),
            patch("nvparadise.host._active_gpu_services", return_value=[]),
            patch(
                "nvparadise.host.gpu_client_processes",
                side_effect=[[persistence], [persistence], [], []],
            ),
            patch("nvparadise.host._same_process", return_value=True),
            patch("nvparadise.host.os.kill") as signal_process,
            patch(
                "nvparadise.host.loaded_gpu_modules",
                side_effect=lambda: sorted(modules),
            ),
            patch("nvparadise.host.require_gpu_modules_unloaded"),
            patch(
                "nvparadise.host.quiesce_driverless_pci_command",
                return_value={"before": 6, "after": 2, "changed": True},
            ),
            patch("nvparadise.host.run", side_effect=fake_run),
            patch("nvparadise.host.time.sleep"),
        ):
            receipt = transition_to_driverless([pci])

        signal_process.assert_called_once_with(1088, signal.SIGTERM)
        self.assertTrue(receipt["restart_standalone_persistenced"])
        self.assertEqual(receipt["terminated_clients"], [persistence])

    def test_driverless_transition_retries_transient_uvm_teardown(self) -> None:
        pci = "0000:06:00.0"
        modules = {"nvidia_uvm", "nvidia"}
        uvm_attempts = 0

        def fake_run(
            command: list[str], **_kwargs: object
        ) -> subprocess.CompletedProcess:
            nonlocal uvm_attempts
            module = command[-1]
            if command[0] == "systemctl":
                return subprocess.CompletedProcess(command, 0, "", "")
            if module == "nvidia_uvm":
                uvm_attempts += 1
                if uvm_attempts < 3:
                    return subprocess.CompletedProcess(
                        command, 1, "", "module is in use"
                    )
                modules.discard(module)
                return subprocess.CompletedProcess(command, 0, "", "")
            if module == "nvidia" and "nvidia_uvm" in modules:
                return subprocess.CompletedProcess(command, 1, "", "nvidia_uvm")
            modules.discard(module)
            return subprocess.CompletedProcess(command, 0, "", "")

        initial = {
            "driverless": False,
            "loaded_modules": ["nvidia_uvm", "nvidia"],
            "bound_devices": {pci: "nvidia"},
            "gpu_clients": [],
        }
        with (
            patch("nvparadise.host.driverless_status", return_value=initial),
            patch("nvparadise.host._arm_driverless_modprobe_guard", return_value=None),
            patch("nvparadise.host._active_gpu_services", return_value=[]),
            patch("nvparadise.host.gpu_client_processes", return_value=[]),
            patch(
                "nvparadise.host.loaded_gpu_modules",
                side_effect=lambda: sorted(modules),
            ),
            patch("nvparadise.host.require_gpu_modules_unloaded"),
            patch(
                "nvparadise.host.quiesce_driverless_pci_command",
                return_value={"before": 6, "after": 2, "changed": True},
            ),
            patch("nvparadise.host.run", side_effect=fake_run),
            patch("nvparadise.host.time.sleep"),
        ):
            receipt = transition_to_driverless([pci])

        self.assertFalse(modules)
        self.assertGreaterEqual(receipt["module_unload"]["attempts"], 2)
        self.assertGreaterEqual(uvm_attempts, 3)

    def test_existing_driverless_state_is_guarded_against_module_autoload(self) -> None:
        pci = "0000:06:00.0"
        initial = {
            "driverless": True,
            "loaded_modules": [],
            "bound_devices": {},
            "gpu_clients": [],
        }
        guard = {"path": "/run/modprobe.d/test.conf"}
        with (
            patch("nvparadise.host.driverless_status", return_value=initial),
            patch(
                "nvparadise.host._arm_driverless_modprobe_guard", return_value=guard
            ) as arm,
            patch(
                "nvparadise.host.quiesce_driverless_pci_command",
                return_value={"before": 6, "after": 2, "changed": True},
            ) as quiesce,
        ):
            receipt = transition_to_driverless([pci])

        arm.assert_called_once_with()
        self.assertTrue(receipt["driverless"])
        self.assertTrue(receipt["changed"])
        self.assertEqual(receipt["modprobe_guard"], guard)
        quiesce.assert_called_once_with(pci)

    def test_interrupted_driverless_transition_restores_before_propagating(
        self,
    ) -> None:
        pci = "0000:06:00.0"
        initial = {
            "driverless": False,
            "loaded_modules": ["nvidia"],
            "bound_devices": {pci: "nvidia"},
            "gpu_clients": [],
        }
        services = ["nvidia-persistenced.service", "display-manager.service"]
        for errors in ([], ["driver recovery failed"]):
            with (
                self.subTest(errors=errors),
                patch("nvparadise.host.driverless_status", return_value=initial),
                patch(
                    "nvparadise.host._arm_driverless_modprobe_guard",
                    return_value={"guard": True},
                ),
                patch("nvparadise.host._active_gpu_services", return_value=services),
                patch("nvparadise.host.run", side_effect=KeyboardInterrupt),
                patch(
                    "nvparadise.host._restore_driver_stack", return_value=errors
                ) as restore,
            ):
                if errors:
                    with self.assertRaisesRegex(
                        HostError, "restoration errors: driver recovery failed"
                    ):
                        transition_to_driverless([pci])
                else:
                    with self.assertRaises(KeyboardInterrupt):
                        transition_to_driverless([pci])
            restore.assert_called_once()
            receipt = restore.call_args.args[0]
            self.assertEqual(receipt["stopped_services"], services)
            self.assertEqual(receipt["initial_modules"], ["nvidia"])
            self.assertEqual(receipt["modprobe_guard"], {"guard": True})

    def test_failed_unload_does_not_reload_modules_that_never_left(self) -> None:
        pci = "0000:06:00.0"
        modules = {"nvidia"}
        commands: list[list[str]] = []

        def fake_run(
            command: list[str], **_kwargs: object
        ) -> subprocess.CompletedProcess:
            commands.append(command)
            return subprocess.CompletedProcess(command, 1, "", "module is in use")

        initial = {
            "driverless": False,
            "loaded_modules": ["nvidia"],
            "bound_devices": {pci: "nvidia"},
            "gpu_clients": [],
        }
        with (
            patch("nvparadise.host.driverless_status", return_value=initial),
            patch("nvparadise.host._arm_driverless_modprobe_guard", return_value=None),
            patch("nvparadise.host._active_gpu_services", return_value=[]),
            patch("nvparadise.host.gpu_client_processes", return_value=[]),
            patch(
                "nvparadise.host.loaded_gpu_modules",
                side_effect=lambda: sorted(modules),
            ),
            patch("nvparadise.host.run", side_effect=fake_run),
            patch("nvparadise.host.GPU_MODULE_UNLOAD_TIMEOUT_SECONDS", 0),
        ):
            with self.assertRaisesRegex(
                HostError,
                "automatic driverless transition could not unload nvidia.*module is in use",
            ) as raised:
                transition_to_driverless([pci])

        self.assertNotIn("restoration errors", str(raised.exception))
        self.assertFalse(
            any(command[:2] == ["/usr/sbin/modprobe", "nvidia"] for command in commands)
        )

    @requires_root
    def test_transient_modprobe_guard_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run/modprobe.d/zzzz-nvparadise.conf"
            receipt = _arm_driverless_modprobe_guard(path)
            self.assertEqual(
                path.read_text(encoding="ascii"), DRIVERLESS_MODPROBE_GUARD_CONTENT
            )
            self.assertTrue(receipt["created"])
            self.assertIsNone(
                _remove_driverless_modprobe_guard({"modprobe_guard": receipt})
            )
            self.assertFalse(path.exists())

    @requires_root
    def test_transient_modprobe_guard_refuses_changed_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run/modprobe.d/zzzz-nvparadise.conf"
            receipt = _arm_driverless_modprobe_guard(path)
            path.write_text("install nvidia /bin/true\n", encoding="ascii")
            error = _remove_driverless_modprobe_guard({"modprobe_guard": receipt})
            self.assertIn("refusing to remove changed", error or "")
            self.assertTrue(path.exists())

    @requires_root
    def test_cmp_install_ignores_checkout_build_output_and_uses_private_cache(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkout = root / "cmpunlocker"
            generated = checkout / "driver/.build/open-gpu-kernel-modules"
            generated.mkdir(parents=True)
            (checkout / "install.sh").write_text("#!/bin/bash\n")
            artifact = generated / "generated.sh"
            artifact.write_text("untrusted generated output\n")
            artifact.chmod(0o666)
            build_root = root / "cache/cmpunlocker-build/test-kernel"
            completed = subprocess.CompletedProcess([], 0, "", "")

            with (
                patch("nvparadise.host.kernel_release", return_value="test-kernel"),
                patch("nvparadise.host.run", return_value=completed) as execute,
                patch(
                    "nvparadise.host.validate_cmp_install",
                    side_effect=[HostError("incomplete"), None],
                ),
            ):
                install_cmpunlocker(
                    checkout,
                    "10gb",
                    build_root=build_root,
                )

        self.assertEqual(
            execute.call_args.kwargs["env"]["CMPUNLOCKER_BUILD_DIR"],
            str(build_root),
        )

    def test_cmp_install_still_rejects_writable_trusted_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkout = Path(directory) / "cmpunlocker"
            checkout.mkdir()
            (checkout / "install.sh").write_text("#!/bin/bash\n")
            trusted = checkout / "driver"
            trusted.mkdir()
            source = trusted / "build.sh"
            source.write_text("#!/bin/bash\n")
            source.chmod(0o666)

            with self.assertRaisesRegex(HostError, "root-owned"):
                install_cmpunlocker(
                    checkout, build_root=Path(directory) / "cache/build"
                )

    @requires_root
    def test_cmp_install_repairs_marker_failure_from_cache_before_rebuilding(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkout = root / "cmpunlocker"
            checkout.mkdir()
            (checkout / "install.sh").write_text("#!/bin/bash\n")
            build_root = root / "cache/cmpunlocker-build/test-kernel"
            marker_error = HostError(
                "installed cmpunlocker nvidia.ko lacks the mode-1 SM recovery markers"
            )

            with (
                patch("nvparadise.host.kernel_release", return_value="test-kernel"),
                patch(
                    "nvparadise.host.validate_cmp_install",
                    side_effect=[marker_error, None],
                ),
                patch("nvparadise.host._repair_cmp_module_selection") as repair,
                patch("nvparadise.host.run") as execute,
            ):
                install_cmpunlocker(checkout, build_root=build_root)

        repair.assert_called_once_with(build_root, "test-kernel")
        execute.assert_not_called()

    @requires_root
    def test_cmp_install_isolates_embedded_source_build_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bundle_id = "a" * 64
            checkout = Path(directory) / bundle_id
            checkout.mkdir()
            (checkout / "install.sh").write_text("#!/bin/bash\n")
            completed = subprocess.CompletedProcess([], 0, "", "")

            with (
                patch("nvparadise.host.kernel_release", return_value="test-kernel"),
                patch(
                    "nvparadise.host.validate_cmp_install",
                    side_effect=[HostError("incomplete"), None],
                ),
                patch(
                    "nvparadise.host._secure_cmp_build_root",
                    side_effect=lambda path: path,
                ),
                patch("nvparadise.host.run", return_value=completed) as execute,
            ):
                install_cmpunlocker(checkout, "10gb")

        self.assertEqual(
            execute.call_args.kwargs["env"]["CMPUNLOCKER_BUILD_DIR"],
            "/var/cache/nvparadise/cmpunlocker-build/test-kernel/" + bundle_id,
        )

    def test_secure_boot_blocks_module_staging_with_one_clear_message(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            efivars = Path(directory)
            require_secure_boot_disabled(efivars)  # Legacy boot: no variable.
            variable = efivars / "SecureBoot-8be4df61-93ca-11d2-aa0d-00e098032b8c"
            variable.write_bytes(b"\x06\x00\x00\x00\x00")
            require_secure_boot_disabled(efivars)
            variable.write_bytes(b"\x06\x00\x00\x00\x01")
            with self.assertRaisesRegex(HostError, "Turn Secure Boot off"):
                require_secure_boot_disabled(efivars)

    @requires_root
    def test_cmp_build_root_creates_missing_parents_on_a_fresh_host(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "var/cache/nvparadise/build/kernel/source"
            self.assertEqual(_secure_cmp_build_root(path), path)
            self.assertTrue(path.is_dir())

    @requires_root
    def test_cmp_repair_selects_one_complete_marker_bearing_module_set(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            build_root = root / "build"
            good = build_root / "source/kernel-open"
            stock = build_root / "source/duplicate"
            install = root / "modules"
            good.mkdir(parents=True)
            stock.mkdir(parents=True)
            install.mkdir()
            for name in CMP_MODULE_NAMES:
                good_payload = (
                    b"patched SM-RECONFIG recoveredTPC\n"
                    if name == "nvidia.ko"
                    else f"patched {name}\n".encode()
                )
                (good / name).write_bytes(good_payload)
                (stock / name).write_bytes(f"stock {name}\n".encode())

            with (
                patch("nvparadise.host.cmp_install_dir", return_value=install),
                patch("nvparadise.host.run") as execute,
                patch("nvparadise.host._refresh_initramfs") as refresh,
            ):
                _repair_cmp_module_selection(build_root, "test-kernel")

            installed = (install / "nvidia.ko").read_bytes()

        self.assertIn(b"SM-RECONFIG", installed)
        self.assertIn(b"recoveredTPC", installed)
        execute.assert_called_once_with(["depmod", "-a", "test-kernel"], timeout=300)
        refresh.assert_called_once_with("test-kernel")

    def test_dsov_bar_access_requires_unbound_10gb_device(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bdf = "0000:06:00.0"
            write_device(root, bdf, "0x10de", "0x2082")
            self.assertEqual(
                verify_driverless_10gb_device(bdf, root), root / bdf / "resource0"
            )

            (root / bdf / "device").write_text("0x20c2")
            with self.assertRaisesRegex(HostError, "CMP 170HX 10 GB"):
                verify_driverless_10gb_device(bdf, root)

            (root / bdf / "device").write_text("0x2082")
            driver = root / "drivers/nvidia"
            driver.mkdir(parents=True)
            (root / bdf / "driver").symlink_to(driver)
            with self.assertRaisesRegex(HostError, "bound to nvidia"):
                verify_driverless_10gb_device(bdf, root)

    @requires_root
    def test_pci_memory_decode_is_bounded_and_restored(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bdf = "0000:06:00.0"
            write_device(root, bdf, "0x10de", "0x2082")
            config = bytearray(256)
            struct.pack_into("<H", config, 4, 0x0400)
            config_path = root / bdf / "config"
            config_path.write_bytes(config)

            with patch("nvparadise.host.require_gpu_modules_unloaded"):
                with pci_memory_decode(bdf, root) as receipt:
                    active = struct.unpack_from("<H", config_path.read_bytes(), 4)[0]
                    self.assertEqual(active, 0x0402)
                    self.assertEqual(receipt, {"before": 0x0400, "active": 0x0402})

            restored = struct.unpack_from("<H", config_path.read_bytes(), 4)[0]
            self.assertEqual(restored, 0x0400)

    @requires_root
    def test_pci_memory_decode_rejects_driverless_bus_mastering(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bdf = "0000:06:00.0"
            write_device(root, bdf, "0x10de", "0x2082")
            config = bytearray(256)
            struct.pack_into("<H", config, 4, 0x0404)
            (root / bdf / "config").write_bytes(config)

            with (
                patch("nvparadise.host.require_gpu_modules_unloaded"),
                self.assertRaisesRegex(HostError, "bus mastering"),
            ):
                with pci_memory_decode(bdf, root):
                    self.fail("unsafe PCI Command must not open a BAR lease")

    @requires_root
    def test_driverless_quiesce_only_clears_io_and_bus_master(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bdf = "0000:06:00.0"
            write_device(root, bdf, "0x10de", "0x2082")
            config = bytearray(256)
            struct.pack_into("<H", config, 4, 0x0407)
            config_path = root / bdf / "config"
            config_path.write_bytes(config)

            with patch("nvparadise.host.require_gpu_modules_unloaded"):
                receipt = quiesce_driverless_pci_command(bdf, root)

            observed = struct.unpack_from("<H", config_path.read_bytes(), 4)[0]
            self.assertEqual(
                receipt, {"before": 0x0407, "after": 0x0402, "changed": True}
            )
            self.assertEqual(observed, 0x0402)

    @requires_root
    def test_driverless_quiesce_does_not_enable_memory_decode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bdf = "0000:06:00.0"
            write_device(root, bdf, "0x10de", "0x2082")
            config = bytearray(256)
            struct.pack_into("<H", config, 4, 0x0404)
            config_path = root / bdf / "config"
            config_path.write_bytes(config)

            with patch("nvparadise.host.require_gpu_modules_unloaded"):
                receipt = quiesce_driverless_pci_command(bdf, root)

            observed = struct.unpack_from("<H", config_path.read_bytes(), 4)[0]
            self.assertEqual(receipt["after"], 0x0400)
            self.assertEqual(observed, 0x0400)

    @requires_root
    def test_driverless_register_read_enables_and_restores_memory_decode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bdf = "0000:06:00.0"
            write_device(root, bdf, "0x10de", "0x2082")
            config = bytearray(256)
            struct.pack_into("<H", config, 4, 0x0400)
            config_path = root / bdf / "config"
            config_path.write_bytes(config)
            resource_path = root / bdf / "resource0"
            with resource_path.open("wb") as resource:
                resource.truncate(0x01000000)
            values = {
                0x00000000: 0x170000A1,
                0x00022430: 8,
                0x00022434: 8,
                0x00820000: 0xE0040000,
                0x00820084: 1,
                0x00820350: 0x85,
                0x008205C4: 0,
                0x00820C1C: 0x85,
            }
            descriptor = os.open(resource_path, os.O_RDWR)
            try:
                for offset, value in values.items():
                    self.assertEqual(
                        os.pwrite(descriptor, struct.pack("<I", value), offset), 4
                    )
            finally:
                os.close(descriptor)

            with patch("nvparadise.host.require_gpu_modules_unloaded"):
                registers = read_driverless_registers(bdf, root)

            self.assertEqual(registers["dsov"], 1)
            self.assertEqual(registers["boot"], 0x170000A1)
            restored = struct.unpack_from("<H", config_path.read_bytes(), 4)[0]
            self.assertEqual(restored, 0x0400)

    @requires_root
    def test_i1500_gate_is_closed_before_driver_reload(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bdf = "0000:06:00.0"
            write_device(root, bdf, "0x10de", "0x2082")
            config = bytearray(256)
            struct.pack_into("<H", config, 4, 0x0400)
            config_path = root / bdf / "config"
            config_path.write_bytes(config)
            resource_path = root / bdf / "resource0"
            with resource_path.open("wb") as resource:
                resource.truncate(0x01000000)
            descriptor = os.open(resource_path, os.O_RDWR)
            try:
                os.pwrite(descriptor, struct.pack("<I", 0x170000A1), 0)
                os.pwrite(
                    descriptor,
                    struct.pack("<I", I1500_GATE_OPEN),
                    I1500_GATE_REGISTER,
                )
            finally:
                os.close(descriptor)

            with patch("nvparadise.host.require_gpu_modules_unloaded"):
                receipt = close_driverless_i1500_gate(bdf, root)

            descriptor = os.open(resource_path, os.O_RDONLY)
            try:
                observed = struct.unpack(
                    "<I", os.pread(descriptor, 4, I1500_GATE_REGISTER)
                )[0]
            finally:
                os.close(descriptor)
            self.assertEqual(
                receipt,
                {
                    "before": I1500_GATE_OPEN,
                    "after": I1500_GATE_CLOSED,
                    "changed": True,
                    "pci_command": {
                        "before": 0x0400,
                        "after": 0x0400,
                        "changed": False,
                    },
                },
            )
            self.assertEqual(observed, I1500_GATE_CLOSED)
            self.assertEqual(
                struct.unpack_from("<H", config_path.read_bytes(), 4)[0], 0x0400
            )

    def test_driver_restore_secures_i1500_before_removing_guard(self) -> None:
        events: list[str] = []
        modules: set[str] = set()

        def execute(
            command: list[str], **_kwargs: object
        ) -> subprocess.CompletedProcess:
            events.append(f"run:{command[-1]}")
            if command[:2] == ["/usr/sbin/modprobe", "nvidia"]:
                modules.add("nvidia")
            return subprocess.CompletedProcess(command, 0, "", "")

        with (
            patch(
                "nvparadise.host.loaded_gpu_modules",
                side_effect=lambda: sorted(modules),
            ),
            patch(
                "nvparadise.host.close_driverless_i1500_gate",
                side_effect=lambda _bdf: events.append("i1500"),
            ),
            patch(
                "nvparadise.host._remove_driverless_modprobe_guard",
                side_effect=lambda _receipt: events.append("guard") or None,
            ),
            patch("nvparadise.host.run", side_effect=execute),
        ):
            errors = _restore_driver_stack(
                {
                    "initial_modules": ["nvidia"],
                    "bdfs": ["0000:06:00.0"],
                    "stopped_services": [],
                }
            )

        self.assertEqual(errors, [])
        self.assertEqual(events[:3], ["i1500", "guard", "run:nvidia"])

    def test_driver_restore_stays_driverless_if_i1500_cannot_close(self) -> None:
        with (
            patch("nvparadise.host.loaded_gpu_modules", return_value=[]),
            patch(
                "nvparadise.host.close_driverless_i1500_gate",
                side_effect=HostError("gate readback failed"),
            ),
            patch("nvparadise.host._remove_driverless_modprobe_guard") as remove,
            patch("nvparadise.host.run") as execute,
        ):
            errors = _restore_driver_stack(
                {
                    "initial_modules": ["nvidia"],
                    "bdfs": ["0000:06:00.0"],
                    "stopped_services": ["nvidia-persistenced.service"],
                }
            )

        self.assertIn("IEEE-1500 gate could not be secured", errors[0])
        remove.assert_not_called()
        execute.assert_not_called()

    def test_driver_restore_restarts_prior_standalone_persistenced(self) -> None:
        with (
            patch("nvparadise.host.loaded_gpu_modules", return_value=["nvidia"]),
            patch(
                "nvparadise.host._remove_driverless_modprobe_guard", return_value=None
            ),
            patch(
                "nvparadise.host._restart_standalone_nvidia_persistenced",
                return_value=None,
            ) as restart,
        ):
            errors = _restore_driver_stack(
                {
                    "initial_modules": ["nvidia"],
                    "stopped_services": [],
                    "restart_standalone_persistenced": True,
                }
            )

        self.assertEqual(errors, [])
        restart.assert_called_once_with()

    def test_driver_restore_does_not_restart_unrecorded_persistenced(self) -> None:
        with (
            patch("nvparadise.host.loaded_gpu_modules", return_value=["nvidia"]),
            patch(
                "nvparadise.host._remove_driverless_modprobe_guard", return_value=None
            ),
            patch("nvparadise.host._restart_standalone_nvidia_persistenced") as restart,
        ):
            errors = _restore_driver_stack(
                {"initial_modules": ["nvidia"], "stopped_services": []}
            )

        self.assertEqual(errors, [])
        restart.assert_not_called()

    def test_sm_probe_reports_current_boot_helper_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            probe = root / "tools/nvparadise_sm_probe.py"
            probe.parent.mkdir(parents=True)
            probe.write_text("# test probe\n", encoding="utf-8")
            receipt = root / "logs/nvparadise/sm120/failure-1.json"
            receipt.parent.mkdir(parents=True)
            receipt.write_text(
                json.dumps(
                    {
                        "schema": "nvparadise.sm120-boot-failure.v1",
                        "boot_id": "boot-a",
                        "pci": "0000:06:00.0",
                        "target_sm": 120,
                        "error": (
                            "entry topology is not a valid driverless source: "
                            "gpc_defective=0x0, expected 0x80"
                        ),
                        "passed": False,
                    }
                ),
                encoding="utf-8",
            )
            completed = subprocess.CompletedProcess(
                [], 1, "", "sm_probe: cuInit: b'CUDA_ERROR_NO_DEVICE' (100)"
            )
            with (
                patch("nvparadise.host.run", return_value=completed),
                patch("nvparadise.host.boot_id", return_value="boot-a"),
                patch("nvparadise.host.loaded_gpu_modules", return_value=[]),
            ):
                with self.assertRaisesRegex(
                    HostError,
                    "boot helper failed before the NVIDIA driver loaded.*gpc_defective=0x0",
                ):
                    current_sm_report(root, "0000:06:00.0")

    def test_current_boot_success_receipt_is_target_and_gpu_specific(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            receipt = root / "logs/nvparadise/sm120/boot-1.json"
            receipt.parent.mkdir(parents=True)
            receipt.write_text(
                json.dumps(
                    {
                        "schema": "nvparadise.sm120-boot.v1",
                        "boot_id": "boot-a",
                        "pci": "0000:06:00.0",
                        "classification": {"runtime_permitted": True},
                        "passed": True,
                    }
                ),
                encoding="utf-8",
            )
            with patch("nvparadise.host.boot_id", return_value="boot-a"):
                self.assertTrue(topology_boot_succeeded(root, "0000:06:00.0", 120))
                self.assertFalse(topology_boot_succeeded(root, "0000:07:00.0", 120))
                self.assertFalse(topology_boot_succeeded(root, "0000:06:00.0", 118))

    def test_current_boot_failure_receipt_is_target_and_gpu_specific(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            receipt = root / "logs/nvparadise/sm120/failure-1.json"
            receipt.parent.mkdir(parents=True)
            receipt.write_text(
                json.dumps(
                    {
                        "schema": "nvparadise.sm120-boot-failure.v1",
                        "boot_id": "boot-a",
                        "pci": "0000:06:00.0",
                        "target_sm": 120,
                        "error": "adaptive stream rejected",
                        "passed": False,
                    }
                ),
                encoding="utf-8",
            )
            with patch("nvparadise.host.boot_id", return_value="boot-a"):
                failure = topology_boot_failure(root, "0000:06:00.0", 120)
                self.assertEqual(failure["error"], "adaptive stream rejected")
                self.assertIsNone(topology_boot_failure(root, "0000:07:00.0", 120))
                self.assertIsNone(topology_boot_failure(root, "0000:06:00.0", 118))

    def test_current_boot_success_wins_over_later_modprobe_retry_failure(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            receipt_root = root / "logs/nvparadise/sm106"
            receipt_root.mkdir(parents=True)
            (receipt_root / "boot-1.json").write_text(
                json.dumps(
                    {
                        "schema": "nvparadise.sm106-boot.v1",
                        "boot_id": "boot-a",
                        "pci": "0000:06:00.0",
                        "target_sm": 106,
                        "classification": {"runtime_permitted": True},
                        "passed": True,
                    }
                ),
                encoding="utf-8",
            )
            (receipt_root / "failure-2.json").write_text(
                json.dumps(
                    {
                        "schema": "nvparadise.sm106-boot-failure.v1",
                        "boot_id": "boot-a",
                        "pci": "0000:06:00.0",
                        "target_sm": 106,
                        "error": (
                            "signed topology transport is unavailable in this "
                            "power cycle"
                        ),
                        "passed": False,
                    }
                ),
                encoding="utf-8",
            )
            with patch("nvparadise.host.boot_id", return_value="boot-a"):
                self.assertTrue(topology_boot_succeeded(root, "0000:06:00.0", 106))
                self.assertIsNone(topology_boot_failure(root, "0000:06:00.0", 106))

    def test_sm_probe_timeout_includes_boot_diagnosis(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            probe = root / "tools/nvparadise_sm_probe.py"
            probe.parent.mkdir(parents=True)
            probe.write_text("# test probe\n", encoding="utf-8")
            with (
                patch("nvparadise.host.run", side_effect=HostError("timed out")),
                patch(
                    "nvparadise.host._topology_boot_diagnostic",
                    return_value="topology helper completed but CUDA did not enumerate",
                ),
            ):
                with self.assertRaisesRegex(
                    HostError,
                    "within 60 seconds.*topology helper completed",
                ):
                    current_sm_report(root, "0000:06:00.0")


class IommuTranslationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def group(self, pci, domain):
        path = self.root / pci / "iommu_group"
        path.mkdir(parents=True)
        (path / "type").write_text(domain + "\n", encoding="utf-8")

    def test_translated_domains_block_the_transport(self):
        for domain in ("DMA", "DMA-FQ"):
            self.group("0000:03:00.0", domain)
            self.assertTrue(iommu_translated("03:00.0", root=self.root))
            shutil.rmtree(self.root / "0000:03:00.0")

    def test_passthrough_or_missing_group_is_allowed(self):
        for domain in ("identity", "unmanaged"):
            self.group("0000:03:00.0", domain)
            self.assertFalse(iommu_translated("0000:03:00.0", root=self.root))
            shutil.rmtree(self.root / "0000:03:00.0")
        self.assertFalse(iommu_translated("0000:03:00.0", root=self.root))

    def test_arming_refuses_translated_dma_with_the_boot_fix(self):
        self.group("0000:03:00.0", "DMA-FQ")
        with patch("nvparadise.cli.iommu_translated", return_value=True):
            with self.assertRaisesRegex(HostError, "IOMMU translates DMA.*iommu=pt"):
                cli._require_untranslated_dma(["0000:03:00.0"])


if __name__ == "__main__":
    unittest.main()
