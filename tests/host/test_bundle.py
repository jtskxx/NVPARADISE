from __future__ import annotations

import contextlib
import hashlib
import io
import json
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from nvparadise.bundle import (
    BundleError,
    _brand_helper,
    _brand_plan,
    _derive_applier,
    _expected_runtime_modes,
    _read_assets,
    install_runtime,
    validate_runtime,
)
from nvparadise.constants import (
    CORE_ASSETS,
    CORE_BUNDLE_SHA256,
    CORE_BUNDLE_SIZE,
    HELPER_BUNDLE_SHA256,
    HELPER_BUNDLE_SIZE,
    TARGETS,
    RuntimeAsset,
)
from tools.build_executable import _helper_source_bundle, _recovery_source_bundle

ORIGINAL_BUNDLE_HASHES = (
    "90f1a5b3a9f27d6e7f33cbfe730d0c4af4c7eecd0b9430e147d04d28c2fa28cf",
    "38f0c32333c39fd361c9e29a0e975859a44904c38585059540d7f3af21a540a5",
)

CURATED_0_0_15_BUNDLE_HASHES = (
    "67e89405bc1fcb33d067fa8915e93e6014e6c49d4c70475708401909a7ab00ab",
    "90b2930db729d7c2fb258282eb636329e98058afe168fb0b4c1a8ff31a7a0c98",
)


def make_archive(
    path: Path, name: str, payload: bytes, *, kind: bytes | None = None
) -> None:
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo(name)
        info.size = len(payload)
        if kind is not None:
            info.type = kind
        archive.addfile(info, io.BytesIO(payload))


def asset(payload: bytes) -> RuntimeAsset:
    return RuntimeAsset(
        "example",
        "tools/example.py",
        hashlib.sha256(payload).hexdigest(),
        0o644,
        len(payload),
    )


def supplied_bundle(expected_hash: str, expected_size: int) -> Path | None:
    locators = {
        (CORE_BUNDLE_SHA256, CORE_BUNDLE_SIZE): _recovery_source_bundle,
        (HELPER_BUNDLE_SHA256, HELPER_BUNDLE_SIZE): _helper_source_bundle,
    }
    try:
        return locators[(expected_hash, expected_size)]()
    except RuntimeError:
        return None


class BundleTests(unittest.TestCase):
    def runtime_fixture(self, root, bundle_hashes):
        records = []
        for name, mode in _expected_runtime_modes().items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = f"asset:{name}\n".encode()
            path.write_bytes(payload)
            path.chmod(mode)
            records.append(
                {
                    "path": str(path),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "mode": oct(mode),
                }
            )
        manifest = {
            "schema": "nvparadise.runtime-manifest.v2",
            "core_bundle_sha256": bundle_hashes[0],
            "helper_bundle_sha256": bundle_hashes[1],
            "assets": records,
        }
        (root / "runtime-manifest.json").write_text(json.dumps(manifest))
        (root / "runtime-manifest.json").chmod(0o644)
        return manifest

    def test_helper_defaults_do_not_depend_on_a_build_account(self) -> None:
        source = (
            b'image = "/home/example-a/build/verified_hs/image.bin"\n'
            b"signature = '/home/example-b/work/build/verified_hs/sig.bin'\n"
            b'other = "/home/example-a/build/keep"\n'
        )
        expected = (
            b'image = "/opt/nvparadise/runtime/nvparadise_helper/image.bin"\n'
            b"signature = '/opt/nvparadise/runtime/nvparadise_helper/sig.bin'\n"
            b'other = "/home/example-a/build/keep"\n'
        )
        self.assertEqual(_brand_helper(source), expected)

    def test_missing_runtime_manifest_is_a_bundle_error(self) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaisesRegex(BundleError, "runtime manifest is missing"),
        ):
            validate_runtime(Path(directory))

    def test_runtime_manifest_detects_asset_corruption(self) -> None:
        for hashes in (
            (CORE_BUNDLE_SHA256, HELPER_BUNDLE_SHA256),
            ORIGINAL_BUNDLE_HASHES,
            CURATED_0_0_15_BUNDLE_HASHES,
        ):
            with (
                self.subTest(hashes=hashes),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                manifest = self.runtime_fixture(root, hashes)
                self.assertEqual(validate_runtime(root), manifest)
                (root / next(iter(_expected_runtime_modes()))).write_text("corrupt")
                with self.assertRaisesRegex(BundleError, "hash mismatch"):
                    validate_runtime(root)

    def test_runtime_manifest_rejects_mixed_or_unknown_archive_pairs(self) -> None:
        valid = (
            ORIGINAL_BUNDLE_HASHES,
            CURATED_0_0_15_BUNDLE_HASHES,
            (CORE_BUNDLE_SHA256, HELPER_BUNDLE_SHA256),
        )
        pairs = [
            (core, helper)
            for i, (core, _) in enumerate(valid)
            for j, (_, helper) in enumerate(valid)
            if i != j
        ]
        pairs.extend(
            (
                ("0" * 64, HELPER_BUNDLE_SHA256),
                (CORE_BUNDLE_SHA256, "0" * 64),
                (None, HELPER_BUNDLE_SHA256),
                (CORE_BUNDLE_SHA256, []),
            )
        )
        for hashes in pairs:
            with (
                self.subTest(hashes=hashes),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                self.runtime_fixture(root, hashes)
                with self.assertRaisesRegex(BundleError, "bundle hash pair"):
                    validate_runtime(root)

    def test_legacy_runtime_still_requires_complete_assets_and_correct_modes(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.runtime_fixture(root, ORIGINAL_BUNDLE_HASHES)
            asset_path = Path(manifest["assets"][0]["path"])
            asset_path.chmod(0o600)
            with self.assertRaisesRegex(BundleError, "mode mismatch"):
                validate_runtime(root)
            asset_path.chmod(int(manifest["assets"][0]["mode"], 8))
            manifest["assets"].pop()
            (root / "runtime-manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(BundleError, "asset set differs"):
                validate_runtime(root)

    def test_external_archive_compatibility_does_not_bypass_embedded_schema(
        self,
    ) -> None:
        for hashes in (
            (CORE_BUNDLE_SHA256, HELPER_BUNDLE_SHA256),
            ORIGINAL_BUNDLE_HASHES,
            CURATED_0_0_15_BUNDLE_HASHES,
        ):
            with (
                self.subTest(hashes=hashes),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                self.runtime_fixture(root, hashes)
                with (
                    patch(
                        "nvparadise.bundle.embedded_runtime_info",
                        return_value={"bundle_id": "a" * 64},
                    ),
                    self.assertRaisesRegex(
                        BundleError, "older external-bundle release"
                    ),
                ):
                    validate_runtime(root)

    def test_new_installations_reject_previous_archives(self) -> None:
        old_core, old_helper = ORIGINAL_BUNDLE_HASHES
        for hashes in (
            (old_core, old_helper),
            CURATED_0_0_15_BUNDLE_HASHES,
            (CORE_BUNDLE_SHA256, CURATED_0_0_15_BUNDLE_HASHES[1]),
            (old_core, HELPER_BUNDLE_SHA256),
            (CORE_BUNDLE_SHA256, old_helper),
        ):
            with (
                self.subTest(hashes=hashes),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                with (
                    patch("nvparadise.bundle.sha256_file", side_effect=hashes),
                    self.assertRaisesRegex(BundleError, "bundle hash mismatch"),
                ):
                    install_runtime(
                        root / "core.tar.gz", root / "helper.tar.gz", root / "runtime"
                    )
                self.assertFalse((root / "runtime").exists())

    def test_reads_only_exact_hashed_regular_member(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "bundle.tar.gz"
            payload = b"print('ok')\n"
            make_archive(archive, "./tools/example.py", payload)
            self.assertEqual(
                _read_assets(archive, (asset(payload),)), {"example": payload}
            )

    def test_rejects_hash_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "bundle.tar.gz"
            make_archive(archive, "tools/example.py", b"changed!")
            with self.assertRaisesRegex(BundleError, "missing required runtime assets"):
                _read_assets(archive, (asset(b"expected"),))

    def test_rejects_link_member(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "bundle.tar.gz"
            with tarfile.open(archive, "w:gz") as bundle:
                info = tarfile.TarInfo("tools/example.py")
                info.type = tarfile.SYMTYPE
                info.linkname = "/etc/passwd"
                bundle.addfile(info)
            with self.assertRaisesRegex(BundleError, "missing required runtime assets"):
                _read_assets(archive, (asset(b"x"),))

    def test_supplied_archives_have_expected_runtime_members(self) -> None:
        core = supplied_bundle(CORE_BUNDLE_SHA256, CORE_BUNDLE_SIZE)
        helper = supplied_bundle(HELPER_BUNDLE_SHA256, HELPER_BUNDLE_SIZE)
        if core is None or helper is None:
            self.skipTest("supplied NVParadise bundles are not available")
        with tempfile.TemporaryDirectory() as directory:
            manifest = install_runtime(core, helper, Path(directory))
            installed = {Path(entry["path"]).name for entry in manifest["assets"]}
            plan = (Path(directory) / "tools/nvparadise_sm120_plan.py").read_text()
            runtime_text = "\n".join(
                path.read_text(encoding="utf-8")
                for path in Path(directory).rglob("*.py")
            )
        self.assertEqual(manifest["core_bundle_sha256"], CORE_BUNDLE_SHA256)
        self.assertEqual(manifest["helper_bundle_sha256"], HELPER_BUNDLE_SHA256)
        self.assertEqual(len(manifest["assets"]), len(_expected_runtime_modes()))
        self.assertNotIn("nvparadise_sm76_boot.py", installed)
        self.assertIn("nvparadise_sm78_boot.py", installed)
        self.assertIn("nvparadise_sm118_boot.py", installed)
        self.assertIn("nvparadise_sm120_boot.py", installed)
        self.assertIn("nvparadise_sm124_boot.py", installed)
        self.assertIn("nvparadise.sm120", plan)
        self.assertIn("GPC_DEFECTIVE = 0x80", plan)
        self.assertNotIn("cmpunlocker.", plan)
        self.assertIn("NVPARADISE_AUDITED_PACKAGE_PLAN = True", plan)
        self.assertNotIn("NVPARADISE_ADAPTIVE_ONLY", runtime_text)
        self.assertNotIn("pkg" + "120", runtime_text)
        self.assertNotIn("refire" + "_chain", runtime_text)
        self.assertNotIn("booter" + "_load_580", runtime_text)

    def test_derived_appliers_are_nvparadise_branded(self) -> None:
        core = supplied_bundle(CORE_BUNDLE_SHA256, CORE_BUNDLE_SIZE)
        if core is None:
            self.skipTest("supplied NVParadise core bundle is not available")
        template_asset = next(asset for asset in CORE_ASSETS if not asset.install)
        template = _read_assets(core, (template_asset,))[template_asset.key]
        for target in TARGETS:
            derived = _derive_applier(template, target).decode()
            compile(derived, f"nvparadise_sm{target}_boot.py", "exec")
            self.assertIn(f"nvparadise_sm{target}_plan.py", derived)
            self.assertIn("runtime/nvparadise_helper", derived)
            self.assertIn(
                'not 0 <= snapshot["gpc_defective"] <= 0xFF',
                derived,
            )
            self.assertNotIn(
                '"gpc_defective": plan.GPC_DEFECTIVE,',
                derived,
            )
            self.assertIn(
                f'"schema": "nvparadise.sm{target}-boot-failure.v1"',
                derived,
            )
            self.assertIn("preinit_target = is_preinit_target_snapshot", derived)
            self.assertIn(f'"sm{target}-adaptive-target"', derived)
            self.assertIn("build_adaptive_words", derived)
            self.assertIn("adaptive_recovery_candidates", derived)
            self.assertIn("capture_settled_post_flr", derived)
            self.assertIn("post-FLR adaptive target did not settle", derived)
            self.assertIn("command_before & ~0x0005", derived)
            self.assertIn(
                "plan.classify_driverless_snapshot(post_flr_snapshot)", derived
            )
            self.assertIn("def close_i1500_gate(bar)", derived)
            self.assertIn("def apply_package_tpc_recovery(bar)", derived)
            self.assertIn('"deferred_to_mode1_driver": True', derived)
            self.assertIn('"formula": "RECONFIG & ~OPT_DISABLE"', derived)
            self.assertIn("union67 = recovery[6] | recovery[7]", derived)
            self.assertIn("0x009A3C80", derived)
            self.assertIn('"package_tpc_recovery": package_recovery', derived)
            self.assertIn('"i1500_gate": i1500_gate', derived)
            self.assertIn("pcie_capability_offset", derived)
            self.assertIn("flr_write = before | 0x8000", derived)
            self.assertNotIn("before != DEVICE_CONTROL_PREVALUE", derived)
            self.assertIn("derive_applied_card_target", derived)
            self.assertIn('entry_mode = "mapped-target"', derived)
            self.assertIn('lock_directory = Path("/var/lib/nvparadise")', derived)
            self.assertIn("deadline = time.monotonic() + 180", derived)
            self.assertNotIn(
                'raise ApplyError("another NVParadise topology apply is already active")',
                derived,
            )
            main_source = derived[derived.index("def main() -> int:") :]
            self.assertNotIn("apply_package_tpc_recovery(i1500_bar)", main_source)
            self.assertLess(
                main_source.index("if os.geteuid() != 0:"),
                main_source.index("acquire_boot_lock()"),
            )
            self.assertNotIn('"setpci"', derived)
            self.assertNotIn("pkg" + "120_", derived)
            self.assertNotIn("logs/sm-reconfig", derived)

    def test_applier_failure_handler_covers_helper_errors_and_lock_waits(self) -> None:
        core = supplied_bundle(CORE_BUNDLE_SHA256, CORE_BUNDLE_SIZE)
        if core is None:
            self.skipTest("supplied NVParadise core bundle is not available")
        template_asset = next(asset for asset in CORE_ASSETS if not asset.install)
        template = _read_assets(core, (template_asset,))[template_asset.key]
        body, footer = (
            _derive_applier(template, 124)
            .decode()
            .split('if __name__ == "__main__":', 1)
        )
        footer = 'if __name__ == "__main__":' + footer
        cases = (
            # Helper errors are plain RuntimeError, not ApplyError.
            ("scrub timeout", ["0x2"], 1),
            # Another apply owns the GPU: touch nothing and record nothing.
            ("timed out waiting for another NVParadise topology apply", [], 0),
        )
        for message, expected_writes, expected_receipts in cases:
            with (
                self.subTest(message=message),
                tempfile.TemporaryDirectory() as directory,
            ):
                namespace = {
                    "__name__": "applier",
                    "__file__": "/opt/nvparadise/tools/nvparadise_sm124_boot.py",
                }
                exec(compile(body, namespace["__file__"], "exec"), namespace)
                writes: list[str] = []

                def fail(message: str = message) -> int:
                    raise RuntimeError(message)

                namespace.update(
                    __name__="__main__",
                    main=fail,
                    OUTPUT_ROOT=Path(directory),
                    require_driverless=lambda: None,
                    require_pci_device=lambda _pci: None,
                    read_pci_config_u16=lambda *_args: 0x0007,
                    write_pci_config_u16=lambda _pci, _offset, value, _why: (
                        writes.append(hex(value))
                    ),
                )
                with (
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as exited,
                ):
                    exec(compile(footer, namespace["__file__"], "exec"), namespace)
                self.assertEqual(exited.exception.code, 1)
                self.assertEqual(writes, expected_writes)
                self.assertEqual(
                    len(list(Path(directory).iterdir())), expected_receipts
                )

    def test_derived_applier_runs_package_recovery_before_driver_load(self) -> None:
        core = supplied_bundle(CORE_BUNDLE_SHA256, CORE_BUNDLE_SIZE)
        if core is None:
            self.skipTest("supplied NVParadise core bundle is not available")
        template_asset = next(asset for asset in CORE_ASSETS if not asset.install)
        template = _read_assets(core, (template_asset,))[template_asset.key]
        derived = _derive_applier(template, 120).decode()
        namespace = {
            "__name__": "nvparadise_test_applier",
            "__file__": "/opt/nvparadise/tools/nvparadise_sm120_boot.py",
        }
        exec(compile(derived, "nvparadise_sm120_boot.py", "exec"), namespace)

        status_addresses = [0x00820C38 + 4 * gpc for gpc in range(8)]
        opt_addresses = [0x00820760 + 4 * gpc for gpc in range(8)]
        override_addresses = [0x00820A40 + 4 * gpc for gpc in range(8)]
        reconfig_addresses = [
            0x00820788,
            0x0082078C,
            0x00820790,
            0x00820794,
            0x00820798,
            0x0082079C,
            0x00820B94,
            0x00820B90,
        ]
        values = {
            **{address: 0 for address in opt_addresses},
            **{address: 0 for address in override_addresses},
            **{address: 0 for address in reconfig_addresses},
            **{address: 0 for address in status_addresses},
        }
        values[reconfig_addresses[0]] = values[status_addresses[0]] = 0x04
        values[reconfig_addresses[6]] = values[status_addresses[6]] = 0x01
        values[reconfig_addresses[7]] = values[status_addresses[7]] = 0x02
        writes: list[tuple[int, int]] = []

        class FakeBar:
            def rd(self, address: int) -> int:
                return values[address]

            def wr(self, address: int, value: int) -> None:
                writes.append((address, value))
                values[address] = value
                if address in override_addresses:
                    gpc = override_addresses.index(address)
                    values[status_addresses[gpc]] &= ~(
                        value & ~values[opt_addresses[gpc]]
                    )

        receipt = namespace["apply_package_tpc_recovery"](FakeBar())

        self.assertEqual(receipt["recovery"], [4, 0, 0, 0, 0, 0, 1, 2])
        self.assertEqual(receipt["gpc67_union"], 3)
        self.assertEqual(
            writes,
            [(0x00820A40, 4), (0x00820A58, 3), (0x00820A5C, 3)],
        )
        self.assertEqual(receipt["status_after"], [0] * 8)

    def test_derived_applier_accepts_only_known_preinit_gpc_shadows(self) -> None:
        core = supplied_bundle(CORE_BUNDLE_SHA256, CORE_BUNDLE_SIZE)
        if core is None:
            self.skipTest("supplied NVParadise core bundle is not available")
        template_asset = next(asset for asset in CORE_ASSETS if not asset.install)
        template = _read_assets(core, (template_asset,))[template_asset.key]
        derived = _derive_applier(template, 120).decode()
        namespace = {
            "__name__": "nvparadise_test_applier",
            "__file__": "/opt/nvparadise/tools/nvparadise_sm120_boot.py",
        }
        exec(compile(derived, "nvparadise_sm120_boot.py", "exec"), namespace)

        class Plan:
            EXPECTED_BOOT = 0x170000A1
            EXPECTED_MAX_GPCS = 8
            EXPECTED_MAX_TPCS = 8
            EXPECTED_FUSECTRL_IDLE = 0xE0040000
            EXPECTED_IFF_RECORD = 0x5A
            GPC_DEFECTIVE = 0x80
            TARGET_GPC_DISABLE = 0x85
            TARGET_PACKED_PES_DISABLE = 0x1234
            TARGET_TPC_OPT = (1,) * 8
            TARGET_DRIVERLESS_TPC_STATUS = (1,) * 8
            TARGET_PES_STATUS = (1,) * 8
            TARGET_RING_GPCS = 0x1234

            @staticmethod
            def classify_driverless_snapshot(_snapshot):
                return {"runtime_permitted": False, "errors": ["reference mismatch"]}

        snapshot = {
            "boot": Plan.EXPECTED_BOOT,
            "max_gpcs": Plan.EXPECTED_MAX_GPCS,
            "max_tpcs": Plan.EXPECTED_MAX_TPCS,
            "fusectrl": Plan.EXPECTED_FUSECTRL_IDLE,
            "fuseaddr": 0,
            "fusewdata": 0,
            "iff_record": Plan.EXPECTED_IFF_RECORD,
            "dsov": 0,
            "gpc_defective": 0,
            "gpc_ctrl": 0,
            "gpc_disable": 0,
            "packed_pes_disable": 0,
            "gpc_status": 0,
            "ring_gpcs": 0,
            "en": 0,
            "iff": 0,
        }
        for gpc in range(8):
            snapshot.update(
                {
                    f"tpc_opt_{gpc}": 0,
                    f"tpc_ctrl_{gpc}": 0,
                    f"tpc_status_{gpc}": 0,
                    f"pes_status_{gpc}": 0,
                    f"tpc_override_{gpc}": 0,
                    f"tpc_reconfig_{gpc}": 0,
                }
            )

        require_entry = namespace["require_apply_entry"]
        self.assertEqual(require_entry(snapshot, Plan), "stock")
        snapshot["gpc_defective"] = Plan.GPC_DEFECTIVE
        self.assertEqual(require_entry(snapshot, Plan), "stock")
        snapshot["gpc_defective"] = 0x40
        self.assertEqual(require_entry(snapshot, Plan), "stock")
        snapshot["gpc_defective"] = 0x100
        with self.assertRaisesRegex(
            namespace["ApplyError"], "expected an 8-bit per-die GPC shadow"
        ):
            require_entry(snapshot, Plan)

        snapshot["gpc_defective"] = 0
        snapshot["gpc_disable"] = Plan.TARGET_GPC_DISABLE
        snapshot["packed_pes_disable"] = Plan.TARGET_PACKED_PES_DISABLE
        snapshot["gpc_status"] = Plan.TARGET_GPC_DISABLE
        snapshot["ring_gpcs"] = Plan.TARGET_RING_GPCS
        for gpc in range(8):
            snapshot[f"tpc_opt_{gpc}"] = Plan.TARGET_TPC_OPT[gpc]
            snapshot[f"tpc_status_{gpc}"] = Plan.TARGET_DRIVERLESS_TPC_STATUS[gpc]
            snapshot[f"pes_status_{gpc}"] = Plan.TARGET_PES_STATUS[gpc]
            snapshot[f"tpc_override_{gpc}"] = 0
            snapshot[f"tpc_reconfig_{gpc}"] = 0
        preinit_target = namespace["is_preinit_target_snapshot"]
        self.assertTrue(preinit_target(snapshot, Plan))
        snapshot["tpc_status_7"] ^= 1
        self.assertFalse(preinit_target(snapshot, Plan))
        snapshot["tpc_status_7"] ^= 1
        snapshot["tpc_reconfig_4"] = 1
        self.assertFalse(preinit_target(snapshot, Plan))

        adaptive = namespace["adaptive_recovery_candidates"]
        snapshot["tpc_status_3"] = 0x03
        snapshot["tpc_reconfig_3"] = 0x02
        candidates = adaptive(snapshot, Plan)
        self.assertIsNotNone(candidates)
        self.assertEqual(candidates[3], 0x02)
        snapshot["pes_status_7"] = 0
        self.assertIsNotNone(adaptive(snapshot, Plan))
        snapshot["pes_status_7"] = 2
        self.assertIsNone(adaptive(snapshot, Plan))
        snapshot["pes_status_7"] = Plan.TARGET_PES_STATUS[7]
        snapshot["gpc_defective"] = 1 << 3
        self.assertIsNone(adaptive(snapshot, Plan))

        snapshot["gpc_defective"] = 0x40
        snapshot["tpc_status_3"] = Plan.TARGET_DRIVERLESS_TPC_STATUS[3]
        snapshot["tpc_reconfig_3"] = 0
        snapshot["tpc_reconfig_4"] = 0
        waiting = dict(snapshot)
        waiting["ring_gpcs"] = 0
        settled = dict(snapshot)
        settled["ring_gpcs"] = Plan.TARGET_RING_GPCS
        card_target = {
            "gpc_disable": Plan.TARGET_GPC_DISABLE,
            "packed_pes_disable": Plan.TARGET_PACKED_PES_DISABLE,
            "tpc_opt": list(Plan.TARGET_TPC_OPT),
            "ring_gpcs": Plan.TARGET_RING_GPCS,
            "pes_status": list(Plan.TARGET_PES_STATUS),
        }
        observations = iter((waiting, settled))
        namespace["capture_snapshot"] = lambda _bar, _plan: next(observations)
        clock = {"value": 0.0}

        class FakeTime:
            @staticmethod
            def monotonic() -> float:
                return clock["value"]

            @staticmethod
            def sleep(seconds: float) -> None:
                clock["value"] += seconds

        namespace["time"] = FakeTime
        observed, settle_receipt = namespace["capture_settled_post_flr"](
            object(), Plan, card_target, timeout_seconds=1.0, interval_seconds=0.1
        )
        self.assertEqual(observed["ring_gpcs"], Plan.TARGET_RING_GPCS)
        self.assertEqual(settle_receipt["attempts"], 2)
        self.assertTrue(settle_receipt["settled"])

    def test_derived_applier_discovers_pcie_capability_without_setpci(self) -> None:
        core = supplied_bundle(CORE_BUNDLE_SHA256, CORE_BUNDLE_SIZE)
        if core is None:
            self.skipTest("supplied NVParadise core bundle is not available")
        template_asset = next(asset for asset in CORE_ASSETS if not asset.install)
        template = _read_assets(core, (template_asset,))[template_asset.key]
        derived = _derive_applier(template, 120).decode()
        namespace = {
            "__name__": "nvparadise_test_applier",
            "__file__": "/opt/nvparadise/tools/nvparadise_sm120_boot.py",
        }
        exec(compile(derived, "nvparadise_sm120_boot.py", "exec"), namespace)
        byte_values = {
            0x34: 0x40,
            0x40: 0x05,
            0x41: 0x60,
            0x60: 0x10,
            0x61: 0x00,
        }
        namespace["read_pci_config_u16"] = lambda _bdf, offset, _label: (
            0x0010 if offset == 0x06 else 0
        )
        namespace["read_pci_config_u8"] = lambda _bdf, offset, _label: byte_values[
            offset
        ]

        self.assertEqual(namespace["pcie_capability_offset"]("0000:06:00.0"), 0x60)

        byte_values[0x41] = 0x40
        with self.assertRaisesRegex(namespace["ApplyError"], "malformed at 0x40"):
            namespace["pcie_capability_offset"]("0000:06:00.0")

    def test_derived_applier_stages_iff_through_signed_transport(self) -> None:
        core = supplied_bundle(CORE_BUNDLE_SHA256, CORE_BUNDLE_SIZE)
        if core is None:
            self.skipTest("supplied NVParadise core bundle is not available")
        template_asset = next(asset for asset in CORE_ASSETS if not asset.install)
        template = _read_assets(core, (template_asset,))[template_asset.key]
        derived = _derive_applier(template, 120).decode()
        namespace = {
            "__name__": "nvparadise_test_applier",
            "__file__": "/opt/nvparadise/tools/nvparadise_sm120_boot.py",
        }
        exec(compile(derived, "nvparadise_sm120_boot.py", "exec"), namespace)

        class Plan:
            DIRECT_WRITE_OPCODE = 0x3D
            EN_SW_OVERRIDE = 0x00820040
            OPT_GPC_DISABLE = 0x00820350
            PACKED_PES_DISABLE = 0x00820690
            OPT_TPC_DISABLE_BASE = 0x00820760
            TARGET_GPC_DISABLE = 0
            TARGET_PACKED_PES_DISABLE = 0
            TARGET_TPC_OPT = (0, 0, 0, 0, 0, 0, 0, 0xA6)
            TARGET_RING_GPCS = 8
            TARGET_PES_STATUS = (0, 0, 0, 0, 0, 0, 0, 0)
            EXPECTED_RUNTIME_SMS = 120
            START_ROW = 488
            END_ROW = 507

            @staticmethod
            def encode_direct_header(address: int) -> int:
                return ((address >> 2) << 6) | 0x3D

            @staticmethod
            def decode_direct_header(header: int) -> tuple[int, int]:
                return header & 0x3F, (header >> 6) << 2

            @classmethod
            def build_trial_words(cls) -> list[int]:
                records = [
                    (cls.EN_SW_OVERRIDE, 1),
                    (cls.OPT_GPC_DISABLE, cls.TARGET_GPC_DISABLE),
                    (cls.PACKED_PES_DISABLE, cls.TARGET_PACKED_PES_DISABLE),
                ]
                records.extend(
                    (cls.OPT_TPC_DISABLE_BASE + 4 * gpc, mask)
                    for gpc, mask in enumerate(cls.TARGET_TPC_OPT[:7])
                )
                words = []
                for address, value in records:
                    words.extend((cls.encode_direct_header(address), value))
                return words

        class FakeBar:
            def __init__(self, *, reset_plm: int = 0xFF) -> None:
                self.registers = {
                    0x000014FC: 0,
                    0x00820000: 0xE0040000,
                    0x00820004: 0,
                    0x00820008: 0,
                    0x0082000C: 0,
                    0x00820040: 0,
                    0x00820084: 0,
                    0x00820088: 0,
                }
                self.pending = 0
                self.rows: dict[int, int] = {}
                self.reset_plm = reset_plm

            def rd(self, address: int) -> int:
                if address == 0x0082000C:
                    return 0
                return self.registers[address]

            def fr(self, address: int) -> int:
                self.assert_reset_plm_address(address)
                return self.reset_plm

            @staticmethod
            def assert_reset_plm_address(address: int) -> None:
                if address != 0x3C4:
                    raise AssertionError(f"unexpected Falcon register {address:#x}")

            def wr(self, address: int, value: int) -> None:
                if address == 0x0082000C:
                    self.pending = value
                    return
                if address == 0x00820088 and value == 1:
                    self.rows[self.registers[0x00820004]] = self.pending
                    self.registers[address] = 0
                    return
                if address == 0x00820000 and value == 1:
                    row = self.registers[0x00820004]
                    self.registers[0x00820008] = self.rows[row]
                    return
                self.registers[address] = value

        class FakeRefire:
            def __init__(self, *, transport_lands: bool = True) -> None:
                self.transport_lands = transport_lands
                self.calls: list[tuple[tuple[int, int], ...]] = []

            def run(self, bar, _context, writes, **_kwargs) -> int:
                normalized = tuple(writes)
                self.calls.append(normalized)
                if not self.transport_lands:
                    return 0
                for address, value in normalized:
                    bar.wr(address, value)
                return sum(bar.rd(address) == value for address, value in normalized)

        stage_window = namespace["stage_window"]
        bar = FakeBar()
        refire = FakeRefire()
        entry = {
            "gpc_disable": 0x85,
            "packed_pes_disable": 0xE001C7,
            "gpc_defective": 0x80,
            "tpc_opt_0": 0xFF,
            "tpc_opt_1": 0x01,
            "tpc_opt_2": 0xFF,
            "tpc_opt_3": 0x01,
            "tpc_opt_4": 0x00,
            "tpc_opt_5": 0x00,
            "tpc_opt_6": 0x01,
            "tpc_opt_7": 0xFF,
            "tpc_reconfig_0": 0,
            "tpc_reconfig_1": 0,
            "tpc_reconfig_2": 0,
            "tpc_reconfig_3": 0,
            "tpc_reconfig_4": 1,
            "tpc_reconfig_5": 1,
            "tpc_reconfig_6": 0,
            "tpc_reconfig_7": 0,
        }
        receipts, card_target = stage_window(bar, refire, object(), Plan, entry)
        self.assertEqual(card_target["mode"], "audited-package-stream")
        self.assertEqual(card_target["expected_runtime_sms"], 120)
        adaptive_records = [
            item for item in receipts if item["phase"] == "adaptive-record"
        ]
        self.assertEqual(len(adaptive_records), 10)
        self.assertTrue(
            all(item["reason"] == "audited-package-record" for item in adaptive_records)
        )
        self.assertEqual(
            len([item for item in receipts if item["phase"] == "stage"]),
            20,
        )
        self.assertEqual(set(bar.rows), set(range(488, 508)))
        self.assertEqual(refire.calls[0], ((0x000014FC, 0x534D14FC),))
        self.assertEqual(refire.calls[1], ((0x000014FC, 0),))

        with self.assertRaisesRegex(
            namespace["ApplyError"],
            r"signed topology transport is unavailable.*reset_plm=0x8f",
        ):
            stage_window(
                FakeBar(reset_plm=0x8F),
                FakeRefire(transport_lands=False),
                object(),
                Plan,
                entry,
            )

    def test_derived_applier_uses_only_audited_package_streams(self) -> None:
        core = supplied_bundle(CORE_BUNDLE_SHA256, CORE_BUNDLE_SIZE)
        if core is None:
            self.skipTest("supplied NVParadise core bundle is not available")
        assets = _read_assets(core, CORE_ASSETS)
        derived = _derive_applier(assets["topology-template"], 78).decode()
        namespace = {
            "__name__": "nvparadise_test_applier",
            "__file__": "/opt/nvparadise/tools/nvparadise_sm78_boot.py",
        }
        exec(compile(derived, "nvparadise_sm78_boot.py", "exec"), namespace)
        plan = types.ModuleType("nvparadise_test_sm78_plan")
        plan_text = _brand_plan(assets["sm78-plan"], 78).decode()
        exec(compile(plan_text, "nvparadise_sm78_plan.py", "exec"), plan.__dict__)

        reference_entry = {
            "gpc_disable": plan.ENTRY_GPC_DISABLE,
            "packed_pes_disable": plan.ENTRY_PACKED_PES_DISABLE,
            "gpc_defective": plan.GPC_DEFECTIVE,
            **{f"tpc_opt_{gpc}": mask for gpc, mask in enumerate(plan.ENTRY_TPC_OPT)},
            **{
                f"tpc_reconfig_{gpc}": mask
                for gpc, mask in enumerate(plan.ENTRY_TPC_RECONFIG)
            },
        }
        words, records, reference_target = namespace["build_adaptive_words"](
            reference_entry, plan
        )
        self.assertEqual(reference_target["mode"], "audited-package-stream")
        self.assertEqual(reference_target["expected_runtime_sms"], 78)
        self.assertEqual(reference_target["gpc_disable"], plan.TARGET_GPC_DISABLE)
        self.assertEqual(
            reference_target["packed_pes_disable"],
            plan.TARGET_PACKED_PES_DISABLE,
        )
        self.assertEqual(len(words), 20)
        self.assertTrue(
            all(item["reason"] == "audited-package-record" for item in records)
        )

        zero_shadow_entry = {
            "gpc_disable": 0x23,
            "packed_pes_disable": 0x03803F,
            "gpc_defective": 0,
            **{
                f"tpc_opt_{gpc}": mask
                for gpc, mask in enumerate((0xFF, 0xFF, 1, 0, 0, 0xFF, 1, 1))
            },
            **{
                f"tpc_reconfig_{gpc}": mask
                for gpc, mask in enumerate((0, 0, 0, 1, 1, 0, 0, 0))
            },
        }
        zero_shadow_target = namespace["derive_card_target"](zero_shadow_entry, plan)
        self.assertEqual(zero_shadow_target["profile"], "package-isomorphic-02163475")
        self.assertEqual(
            zero_shadow_target["gpc_permutation"], [0, 2, 1, 6, 3, 4, 7, 5]
        )
        self.assertEqual(zero_shadow_target["equivalent_permutations"], 72)
        self.assertEqual(
            zero_shadow_target["defective_mapping"],
            "zero-shadow-structural-equivalence",
        )

        incompatible_shadow = dict(zero_shadow_entry, gpc_defective=1 << 2)
        with self.assertRaisesRegex(
            namespace["ApplyError"], "no synthesized stream was applied"
        ):
            namespace["derive_card_target"](incompatible_shadow, plan)

    def test_exact_second_profile_is_permuted_and_synthetic_104_is_rejected(
        self,
    ) -> None:
        core = supplied_bundle(CORE_BUNDLE_SHA256, CORE_BUNDLE_SIZE)
        if core is None:
            self.skipTest("supplied NVParadise core bundle is not available")
        template_asset = next(asset for asset in CORE_ASSETS if not asset.install)
        template = _read_assets(core, (template_asset,))[template_asset.key]
        derived = _derive_applier(template, 106).decode()
        namespace = {
            "__name__": "nvparadise_test_applier",
            "__file__": "/opt/nvparadise/tools/nvparadise_sm106_boot.py",
        }
        exec(compile(derived, "nvparadise_sm106_boot.py", "exec"), namespace)

        plan = types.ModuleType("nvparadise_test_sm106_plan")
        plan_text = _brand_plan(
            _read_assets(core, CORE_ASSETS)["sm106-plan"], 106
        ).decode()
        exec(compile(plan_text, "nvparadise_sm106_plan.py", "exec"), plan.__dict__)

        # This second profile is a complete isomorphism of the package source,
        # under the explicit 2 -> 6 -> 7 -> 2 GPC cycle.
        entry = {
            "gpc_disable": 0x45,
            "packed_pes_disable": 0x1C01C7,
            "gpc_defective": 0x04,
        }
        opt = (0xFF, 0x01, 0xFF, 0x01, 0x00, 0x00, 0xFF, 0x01)
        reconfig = (0, 0, 0, 0, 1, 1, 0, 0)
        for gpc in range(8):
            entry[f"tpc_opt_{gpc}"] = opt[gpc]
            entry[f"tpc_reconfig_{gpc}"] = reconfig[gpc]

        target = namespace["derive_card_target"](entry, plan)
        self.assertEqual(target["profile"], "package-isomorphic-01634572")
        self.assertEqual(target["equivalent_permutations"], 24)
        self.assertEqual(target["gpc_disable"], 0x04)
        self.assertEqual(
            target["tpc_opt"], [0x00, 0x01, 0xFF, 0x01, 0x00, 0x00, 0x00, 0x01]
        )
        words, records, _target = namespace["build_adaptive_words"](entry, plan)
        self.assertEqual(len(words), 20)
        self.assertTrue(
            all(item["reason"] == "audited-package-record-permuted" for item in records)
        )
        writes = [
            (plan.decode_direct_header(words[index])[1], words[index + 1])
            for index in range(0, len(words), 2)
        ]
        self.assertIn((plan.OPT_TPC_DISABLE_BASE + 4 * 7, 0x01), writes)
        self.assertNotIn((plan.OPT_TPC_DISABLE_BASE + 4 * 6, 0x01), writes)

        # A third, unnamed layout is discovered from the complete tuple rather
        # than a profile whitelist.  Equal-signature GPCs are canonicalized in
        # ascending physical order.
        arbitrary = (3, 5, 0, 7, 2, 6, 1, 4)
        reference_opt = (0xFF, 0x01, 0xFF, 0x01, 0x00, 0x00, 0x01, 0xFF)
        reference_reconfig = (0, 0, 0, 0, 1, 1, 0, 0)
        arbitrary_entry = {
            "gpc_defective": sum(
                ((0x80 >> old) & 1) << new for old, new in enumerate(arbitrary)
            ),
            "gpc_disable": sum(
                ((0x85 >> old) & 1) << new for old, new in enumerate(arbitrary)
            ),
            "packed_pes_disable": sum(
                ((0x00E001C7 >> (3 * old)) & 0x7) << (3 * new)
                for old, new in enumerate(arbitrary)
            ),
        }
        for old, new in enumerate(arbitrary):
            arbitrary_entry[f"tpc_opt_{new}"] = reference_opt[old]
            arbitrary_entry[f"tpc_reconfig_{new}"] = reference_reconfig[old]
        arbitrary_target = namespace["derive_card_target"](arbitrary_entry, plan)
        self.assertEqual(arbitrary_target["gpc_permutation"], [0, 1, 3, 5, 2, 6, 7, 4])
        self.assertEqual(arbitrary_target["equivalent_permutations"], 24)
        self.assertEqual(arbitrary_target["profile"], "package-isomorphic-01352674")
        arbitrary_words, _records, mapped = namespace["build_adaptive_words"](
            arbitrary_entry, plan
        )
        self.assertEqual(len(arbitrary_words), 20)
        self.assertEqual(mapped["expected_runtime_sms"], 106)

        # A source left by an older generated 104-SM build is rejected too.
        rebound = {
            "gpc_disable": 0x04,
            "packed_pes_disable": 0x0001C0,
            "gpc_defective": 0x04,
        }
        rebound_opt = (0, 0, 0xFF, 0, 0, 0, 0xE0, 0)
        for gpc in range(8):
            rebound[f"tpc_opt_{gpc}"] = rebound_opt[gpc]
            rebound[f"tpc_reconfig_{gpc}"] = reconfig[gpc]
        plan104 = types.SimpleNamespace(EXPECTED_RUNTIME_SMS=104)
        with self.assertRaisesRegex(
            namespace["ApplyError"], "no synthesized stream was applied"
        ):
            namespace["derive_card_target"](rebound, plan104)

    def test_distinct_audited_mapping_variants_are_stable_and_bounded(self) -> None:
        core = supplied_bundle(CORE_BUNDLE_SHA256, CORE_BUNDLE_SIZE)
        if core is None:
            self.skipTest("supplied NVParadise core bundle is not available")
        assets = _read_assets(core, CORE_ASSETS)
        namespace = {
            "__name__": "nvparadise_test_applier",
            "__file__": "/opt/nvparadise/tools/nvparadise_sm124_boot.py",
        }
        exec(
            compile(
                _derive_applier(assets["topology-template"], 124).decode(),
                namespace["__file__"],
                "exec",
            ),
            namespace,
        )
        plan = types.ModuleType("nvparadise_test_sm124_plan")
        exec(
            compile(
                _brand_plan(assets["sm124-plan"], 124).decode(),
                "nvparadise_sm124_plan.py",
                "exec",
            ),
            plan.__dict__,
        )
        source = {
            "gpc_defective": 0,
            "gpc_disable": 0x23,
            "packed_pes_disable": 0x03803F,
        }
        for gpc, value in enumerate((0xFF, 0xFF, 1, 0, 0, 0xFF, 1, 1)):
            source[f"tpc_opt_{gpc}"] = value
        for gpc, value in enumerate((0, 0, 0, 1, 1, 0, 0, 0)):
            source[f"tpc_reconfig_{gpc}"] = value

        variants = [
            namespace["derive_card_target"](source, plan, index) for index in range(3)
        ]
        self.assertEqual([item["mapping_variant"] for item in variants], [0, 1, 2])
        self.assertTrue(all(item["unique_topology_variants"] == 3 for item in variants))
        self.assertEqual(
            [item["tpc_opt"] for item in variants],
            [
                [0, 0, 0, 0, 0, 0x22, 0, 0],
                [0, 0x22, 0, 0, 0, 0, 0, 0],
                [0x22, 0, 0, 0, 0, 0, 0, 0],
            ],
        )
        for item in variants:
            self.assertEqual(
                2 * sum(8 - mask.bit_count() for mask in item["tpc_opt"]),
                124,
            )
        with self.assertRaisesRegex(
            namespace["ApplyError"], "mapping variant 3 is unavailable"
        ):
            namespace["derive_card_target"](source, plan, 3)

    def test_observed_multigpu_layouts_map_to_audited_stream(self) -> None:
        core = supplied_bundle(CORE_BUNDLE_SHA256, CORE_BUNDLE_SIZE)
        if core is None:
            self.skipTest("supplied NVParadise core bundle is not available")
        assets = _read_assets(core, CORE_ASSETS)
        namespace = {
            "__name__": "nvparadise_test_applier",
            "__file__": "/opt/nvparadise/tools/nvparadise_sm106_boot.py",
        }
        exec(
            compile(
                _derive_applier(assets["topology-template"], 106).decode(),
                namespace["__file__"],
                "exec",
            ),
            namespace,
        )
        plan = types.ModuleType("nvparadise_test_sm106_plan")
        exec(
            compile(
                _brand_plan(assets["sm106-plan"], 106).decode(),
                "nvparadise_sm106_plan.py",
                "exec",
            ),
            plan.__dict__,
        )
        layouts = (
            (
                0x00,
                0x23,
                0x03803F,
                (0xFF, 0xFF, 1, 0, 0, 0xFF, 1, 1),
                (0, 0, 0, 1, 1, 0, 0, 0),
                [0, 2, 1, 6, 3, 4, 7, 5],
                72,
            ),
            (
                0x20,
                0x23,
                0x03803F,
                (0xFF, 0xFF, 1, 0, 0, 0xFF, 1, 1),
                (0, 0, 0, 1, 1, 0, 0, 0),
                [0, 2, 1, 6, 3, 4, 7, 5],
                24,
            ),
            (
                0x02,
                0x86,
                0xE001F8,
                (1, 0xFF, 0xFF, 1, 0, 0, 1, 0xFF),
                (0, 0, 0, 0, 1, 1, 0, 0),
                [2, 0, 7, 3, 4, 5, 6, 1],
                24,
            ),
            (
                0x00,
                0x45,
                0x1C01C7,
                (0xFF, 1, 0xFF, 1, 0, 0, 0xFF, 1),
                (0, 0, 0, 0, 1, 1, 0, 0),
                [0, 1, 2, 3, 4, 5, 7, 6],
                72,
            ),
        )
        for (
            defective,
            disable,
            pes,
            opt,
            reconfig,
            permutation,
            equivalents,
        ) in layouts:
            source = {
                "gpc_defective": defective,
                "gpc_disable": disable,
                "packed_pes_disable": pes,
            }
            for gpc in range(8):
                source[f"tpc_opt_{gpc}"] = opt[gpc]
                source[f"tpc_reconfig_{gpc}"] = reconfig[gpc]

            words, _records, mapped = namespace["build_adaptive_words"](source, plan)

            self.assertEqual(mapped["gpc_permutation"], permutation)
            self.assertEqual(mapped["equivalent_permutations"], equivalents)
            self.assertEqual(len(words), 20)
            calculated_sms = 2 * sum(
                8 - mask.bit_count()
                for gpc, mask in enumerate(mapped["tpc_opt"])
                if not mapped["gpc_disable"] & (1 << gpc)
            )
            self.assertEqual(calculated_sms, 106)

            applied = {
                "boot": plan.EXPECTED_BOOT,
                "max_gpcs": plan.EXPECTED_MAX_GPCS,
                "max_tpcs": plan.EXPECTED_MAX_TPCS,
                "fusectrl": plan.EXPECTED_FUSECTRL_IDLE,
                "fuseaddr": 0,
                "fusewdata": 0,
                "iff_record": plan.EXPECTED_IFF_RECORD,
                "dsov": 0,
                "gpc_defective": defective,
                "gpc_ctrl": 0,
                "gpc_disable": mapped["gpc_disable"],
                "gpc_status": mapped["gpc_disable"],
                "packed_pes_disable": mapped["packed_pes_disable"],
                "ring_gpcs": mapped["ring_gpcs"],
                "en": 1,
                "iff": 0,
            }
            for gpc in range(8):
                applied[f"tpc_opt_{gpc}"] = mapped["tpc_opt"][gpc]
                applied[f"tpc_ctrl_{gpc}"] = 0
                applied[f"tpc_status_{gpc}"] = mapped["tpc_opt"][gpc] | reconfig[gpc]
                applied[f"tpc_override_{gpc}"] = 0
                applied[f"tpc_reconfig_{gpc}"] = reconfig[gpc]
                applied[f"pes_status_{gpc}"] = mapped["pes_status"][gpc]

            resumed = namespace["derive_applied_card_target"](applied, plan)

            self.assertIsNotNone(resumed)
            self.assertEqual(resumed["source_state"], "already-applied-target")
            self.assertEqual(resumed["gpc_disable"], mapped["gpc_disable"])
            self.assertEqual(resumed["tpc_opt"], mapped["tpc_opt"])

            for gpc in range(8):
                applied[f"tpc_status_{gpc}"] = mapped["tpc_opt"][gpc]
                applied[f"tpc_reconfig_{gpc}"] = 0
            preinit_resumed = namespace["derive_applied_card_target"](applied, plan)
            self.assertIsNotNone(preinit_resumed)
            self.assertEqual(preinit_resumed["source_state"], "already-applied-target")

    def test_every_package_stream_maps_exactly_to_second_profile(self) -> None:
        core = supplied_bundle(CORE_BUNDLE_SHA256, CORE_BUNDLE_SIZE)
        if core is None:
            self.skipTest("supplied NVParadise core bundle is not available")
        assets = _read_assets(core, CORE_ASSETS)
        permutation = (0, 1, 6, 3, 4, 5, 7, 2)
        source = {
            "gpc_disable": 0x45,
            "packed_pes_disable": 0x1C01C7,
            "gpc_defective": 0x04,
        }
        opt = (0xFF, 0x01, 0xFF, 0x01, 0x00, 0x00, 0xFF, 0x01)
        reconfig = (0, 0, 0, 0, 1, 1, 0, 0)
        for gpc in range(8):
            source[f"tpc_opt_{gpc}"] = opt[gpc]
            source[f"tpc_reconfig_{gpc}"] = reconfig[gpc]

        for target_sm in TARGETS:
            derived = _derive_applier(assets["topology-template"], target_sm).decode()
            namespace = {
                "__name__": "nvparadise_test_applier",
                "__file__": f"/opt/nvparadise/tools/nvparadise_sm{target_sm}_boot.py",
            }
            exec(compile(derived, namespace["__file__"], "exec"), namespace)
            plan = types.ModuleType(f"nvparadise_test_sm{target_sm}_plan")
            plan_text = _brand_plan(assets[f"sm{target_sm}-plan"], target_sm).decode()
            exec(compile(plan_text, f"sm{target_sm}-plan.py", "exec"), plan.__dict__)

            words, records, mapped = namespace["build_adaptive_words"](source, plan)
            self.assertEqual(len(words), 20, target_sm)
            self.assertEqual(mapped["profile"], "package-isomorphic-01634572")
            self.assertTrue(
                all(
                    record["reason"] == "audited-package-record-permuted"
                    for record in records
                ),
                target_sm,
            )
            calculated_sms = 2 * sum(
                8 - mask.bit_count()
                for gpc, mask in enumerate(mapped["tpc_opt"])
                if not mapped["gpc_disable"] & (1 << gpc)
            )
            self.assertEqual(calculated_sms, target_sm)

            reference_words = plan.build_trial_words()
            for index in range(10):
                source_opcode, source_address = plan.decode_direct_header(
                    reference_words[2 * index]
                )
                mapped_opcode, mapped_address = plan.decode_direct_header(
                    words[2 * index]
                )
                self.assertEqual(mapped_opcode, source_opcode)
                if (
                    plan.OPT_TPC_DISABLE_BASE
                    <= source_address
                    < plan.OPT_TPC_DISABLE_BASE + 32
                ):
                    source_gpc = (source_address - plan.OPT_TPC_DISABLE_BASE) // 4
                    self.assertEqual(
                        mapped_address,
                        plan.OPT_TPC_DISABLE_BASE + 4 * permutation[source_gpc],
                    )

    def test_derived_applier_accepts_committed_remove_enodev(self) -> None:
        core = supplied_bundle(CORE_BUNDLE_SHA256, CORE_BUNDLE_SIZE)
        if core is None:
            self.skipTest("supplied NVParadise core bundle is not available")
        template_asset = next(asset for asset in CORE_ASSETS if not asset.install)
        template = _read_assets(core, (template_asset,))[template_asset.key]
        derived = _derive_applier(template, 120).decode()
        namespace = {
            "__name__": "nvparadise_test_applier",
            "__file__": "/opt/nvparadise/tools/nvparadise_sm120_boot.py",
        }
        exec(compile(derived, "nvparadise_sm120_boot.py", "exec"), namespace)

        state = {"present": True, "rescanned": False}

        class FakePath:
            def __init__(self, value: str) -> None:
                self.value = value

            def __truediv__(self, child: str) -> "FakePath":
                return FakePath(f"{self.value}/{child}")

            def exists(self) -> bool:
                return state["present"]

            def write_text(self, _payload: str) -> None:
                if self.value.endswith("/remove"):
                    state["present"] = False
                    raise OSError(namespace["errno"].ENODEV, "No such device")
                if self.value == "/sys/bus/pci/rescan":
                    state["rescanned"] = True
                    state["present"] = True
                    return
                raise AssertionError(f"unexpected write: {self.value}")

        namespace["Path"] = FakePath
        namespace["require_pci_device"] = lambda _bdf: None
        restores: list[tuple[str, int, int, str]] = []
        namespace["write_pci_config_u16"] = lambda bdf, offset, value, label: (
            restores.append((bdf, offset, value, label))
        )

        namespace["pci_remove_rescan_and_restore_command"]("0000:06:00.0")
        self.assertTrue(state["rescanned"])
        self.assertEqual(
            restores,
            [("0000:06:00.0", 0x04, 0x0006, "PCI Command restore")],
        )


if __name__ == "__main__":
    unittest.main()
