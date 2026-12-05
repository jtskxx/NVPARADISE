"""Offline binary fixtures; no NVIDIA code is executed or installed."""

import copy
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nvparadise import userspace
from nvparadise.branding import render_result
from nvparadise.host import HostError


def library(soname, payload, *, executable=True):
    """Small ELF64 fixture with a dynamic SONAME and executable payload."""
    result = bytearray(4096)
    result[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<HHI", result, 16, 3, 62, 1)
    struct.pack_into("<Q", result, 32, 64)
    struct.pack_into("<HHH", result, 52, 64, 56, 2)
    struct.pack_into(
        "<IIQQQQQQ",
        result,
        64,
        1,
        5 if executable else 4,
        0,
        0x1000,
        0x1000,
        len(result),
        len(result),
        4096,
    )
    struct.pack_into("<IIQQQQQQ", result, 120, 2, 4, 256, 0x1100, 0x1100, 64, 64, 8)
    strings = b"\0" + soname.encode() + b"\0"
    for i, (tag, value) in enumerate(
        [(5, 0x1200), (10, len(strings)), (14, 1), (0, 0)]
    ):
        struct.pack_into("<qQ", result, 256 + i * 16, tag, value)
    result[512 : 512 + len(strings)] = strings
    result[1024 : 1024 + len(payload)] = payload
    return bytes(result)


def media_fixture(feature="nvenc", version="580.173.02", **kwargs):
    _, recipe = userspace._feature(feature, version)
    return library(recipe["soname"], bytes.fromhex(recipe["before"]), **kwargs)


def glcore_fixture(version="620.70.06"):
    _, recipe = userspace._feature("cmp40-vulkan", version)
    constant = bytes([recipe["method"]]) + bytes.fromhex("0e0120f0000000")
    payload = userspace.MME_PROGRAM + b"\xcc" * 16
    payload += b"\x48\xbf" + constant + b"\x48\x89\x38"
    payload += b"\xcc" * 16 + b"\x48\xbe" + constant + b"\x48\x89\x30"
    return library(recipe["soname"], payload)


class UserspaceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.destination = self.root / "local library"
        self.feature, self.version = "nvenc", "580.173.02"
        self.source = self.root / "libnvidia-encode.so.580.173.02"
        self.source.write_bytes(media_fixture())

    def prepare(self, **kwargs):
        values = {
            "feature": self.feature,
            "source": self.source,
            "destination": self.destination,
            "driver_version": self.version,
        }
        values.update(kwargs)
        return userspace.prepare(**values)

    def receipt(self):
        return self.destination / userspace.MANIFEST_NAME

    def rewrite_receipt(self, change):
        state = json.loads(self.receipt().read_bytes())
        change(state)
        self.receipt().write_text(json.dumps(state))

    def test_catalog_pinned_data_contains_current_and_legacy_object_mapping(self):
        result = userspace.catalog()
        features = {row["feature"]: row for row in result["features"]}
        self.assertEqual(set(features), {"cmp40-vulkan", "nvenc", "nvfbc"})
        self.assertEqual(len(features["nvenc"]["driver_versions"]), 260)
        self.assertEqual(len(features["nvfbc"]["driver_versions"]), 217)
        self.assertEqual(
            userspace._feature("nvenc", "418.30")[1]["library"], "libnvcuvid.so"
        )
        self.assertIn("580.173.02", features["cmp40-vulkan"]["driver_versions"])
        self.assertTrue(all("source" not in row for row in features.values()))

    def test_prepare_verify_remove_preserves_original_and_isolated_activation(self):
        before = self.source.read_bytes()
        result = self.prepare()
        self.assertTrue(result["verified"])
        self.assertFalse(result["hardware_verified"])
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(
            (self.destination / "original" / self.source.name).read_bytes(), before
        )
        self.assertNotEqual(
            (self.destination / "lib" / self.source.name).read_bytes(), before
        )
        self.assertEqual(
            os.readlink(self.destination / "lib/libnvidia-encode.so.1"),
            self.source.name,
        )
        self.assertEqual(
            result["environment"], {"LD_LIBRARY_PATH": str(self.destination / "lib")}
        )
        self.assertIn("'LD_LIBRARY_PATH=", result["command_prefix"])
        self.assertEqual(len(result["changes"]), 1)
        self.assertTrue(userspace.verify(self.destination)["verified"])
        self.assertEqual(
            userspace.remove(self.destination)["status"], "userspace-removed"
        )
        self.assertFalse(self.destination.exists())
        self.assertEqual(self.source.read_bytes(), before)

    def test_private_home_launch_instruction_remains_usable(self):
        result = self.prepare()
        result.update(
            destination="/home/alice/private copy",
            command_prefix="env 'LD_LIBRARY_PATH=/home/alice/private copy/lib'",
        )
        rendered = render_result(result, color=False)
        plain = " ".join(rendered.replace("│", "").split())
        self.assertIn('env LD_LIBRARY_PATH="$PWD/lib" <application>', plain)
        self.assertIn("From the prepared directory", rendered)
        self.assertNotIn("alice", rendered)
        result["driver_matches"] = False
        rendered = render_result(result, color=False)
        self.assertNotIn("LD_LIBRARY_PATH=", rendered)
        self.assertIn("loaded driver differs", rendered)

    def test_nvfbc_and_all_four_glcore_versions(self):
        for feature, versions in [
            ("nvfbc", ["580.173.02"]),
            ("cmp40-vulkan", ["580.173.02", "610.57.04", "615.78.08", "620.70.06"]),
        ]:
            for version in versions:
                with self.subTest(feature=feature, version=version):
                    _, recipe = userspace._feature(feature, version)
                    source = self.root / (recipe["library"] + "." + version)
                    original = (
                        glcore_fixture(version)
                        if feature == "cmp40-vulkan"
                        else media_fixture(feature, version)
                    )
                    source.write_bytes(original)
                    result = self.prepare(
                        feature=feature, source=source, driver_version=version
                    )
                    patched = (self.destination / "lib" / source.name).read_bytes()
                    self.assertEqual(
                        len(result["changes"]), 2 if feature == "cmp40-vulkan" else 1
                    )
                    if feature == "cmp40-vulkan":
                        self.assertEqual(
                            sum(a != b for a, b in zip(original, patched)), 2
                        )
                    userspace.remove(self.destination)

    def test_all_media_recipes_round_trip_and_length_preservation(self):
        for feature in ("nvenc", "nvfbc"):
            for version, recipe in userspace._release()["features"][feature][
                "recipes"
            ].items():
                with self.subTest(feature=feature, version=version):
                    source = media_fixture(feature, version)
                    output, changes = userspace._transform(source, feature, recipe)
                    self.assertEqual(len(source), len(output))
                    self.assertEqual(len(changes), 1)
                    self.assertNotEqual(source, output)

    def test_manifest_pin_rejects_tampering(self):
        with (
            patch.object(userspace, "ASSET_SHA256", "0" * 64),
            self.assertRaisesRegex(HostError, "checksum"),
        ):
            userspace.catalog()

    def test_no_guessing_unknown_version_or_wrong_object(self):
        with self.assertRaisesRegex(HostError, "exact driver version"):
            self.prepare(driver_version="580.173.03")
        with self.assertRaisesRegex(HostError, "exact versioned filename"):
            self.prepare(driver_version="580.178.04")
        with self.assertRaisesRegex(HostError, "unknown userspace feature"):
            self.prepare(feature="other")
        self.assertFalse(self.destination.exists())

    def test_renamed_library_wrong_soname_and_non_x86_64_are_rejected(self):
        self.source.write_bytes(
            library(
                "libunrelated.so.1",
                bytes.fromhex(
                    userspace._feature(self.feature, self.version)[1]["before"]
                ),
            )
        )
        with self.assertRaisesRegex(HostError, "SONAME"):
            self.prepare()
        bad = bytearray(media_fixture())
        bad[18:20] = b"\xb7\x00"
        self.source.write_bytes(bad)
        with self.assertRaisesRegex(HostError, "x86-64"):
            self.prepare()

    def test_signature_must_be_unique_original_and_executable(self):
        _, recipe = userspace._feature(self.feature, self.version)
        for payload in (
            bytes.fromhex(recipe["before"]) * 2,
            bytes.fromhex(recipe["after"]),
            bytes.fromhex(recipe["before"] + recipe["after"]),
        ):
            self.source.write_bytes(library(recipe["soname"], payload))
            with self.assertRaisesRegex(HostError, "original signature"):
                self.prepare()
        self.source.write_bytes(media_fixture(executable=False))
        with self.assertRaisesRegex(HostError, "executable segments"):
            self.prepare()
        self.assertFalse(self.destination.exists())

    def test_bad_program_headers_and_soname_bounds_fail_closed(self):
        for offset, fmt, value in [
            (32, "<Q", 100000),
            (54, "<H", 1),
            (120 + 32, "<Q", 100000),
            (256 + 16 + 8, "<Q", 100000),
            (256 + 32 + 8, "<Q", 100000),
        ]:
            bad = bytearray(media_fixture())
            struct.pack_into(fmt, bad, offset, value)
            self.source.write_bytes(bad)
            with self.subTest(offset=offset), self.assertRaises(HostError):
                self.prepare()

    def test_glcore_requires_mme_program_matching_family_and_emitter_context(self):
        version = "620.70.06"
        source = self.root / ("libnvidia-glcore.so." + version)
        base = glcore_fixture(version)
        constant = bytes.fromhex("680e0120f0000000")
        variants = [
            base.replace(userspace.MME_PROGRAM, bytes(len(userspace.MME_PROGRAM))),
            base.replace(b"\x48\xbf" + constant, b"\x90\xbf" + constant),
            base.replace(constant, bytes.fromhex("660e0120f0000000"), 1),
            base.replace(constant, bytes.fromhex("680e012000000000"), 1),
        ]
        for data in variants:
            source.write_bytes(data)
            with self.assertRaises(HostError):
                self.prepare(
                    feature="cmp40-vulkan", source=source, driver_version=version
                )
        self.assertFalse(self.destination.exists())

    def test_symlink_source_is_read_only_resolved_to_full_version(self):
        alias = self.root / "libnvidia-encode.so.1"
        alias.symlink_to(self.source.name)
        result = self.prepare(source=alias)
        self.assertEqual(result["source"], str(self.source))
        self.assertTrue(alias.is_symlink())

    def test_existing_destination_and_publication_race_are_preserved(self):
        self.destination.mkdir()
        marker = self.destination / "unrelated"
        marker.write_text("keep")
        with self.assertRaisesRegex(HostError, "already exists"):
            self.prepare()
        self.assertEqual(marker.read_text(), "keep")
        marker.unlink()
        self.destination.rmdir()
        rename = userspace._rename_new

        def concurrent(source, destination):
            destination.mkdir()
            (destination / "new user file").write_text("keep")
            rename(source, destination)

        with (
            patch.object(userspace, "_rename_new", side_effect=concurrent),
            self.assertRaisesRegex(HostError, "not overwritten"),
        ):
            self.prepare()
        self.assertEqual((self.destination / "new user file").read_text(), "keep")
        self.assertEqual(list(self.root.glob(".*.prepare-*")), [])

    def test_interrupted_prepare_cleans_staging_and_never_publishes_partial_copy(self):
        write = userspace._write

        def fail(path, data, mode):
            if path.name == userspace.MANIFEST_NAME:
                raise OSError("injected disk failure")
            write(path, data, mode)

        with (
            patch.object(userspace, "_write", side_effect=fail),
            self.assertRaisesRegex(HostError, "injected disk failure"),
        ):
            self.prepare()
        self.assertFalse(self.destination.exists())
        self.assertEqual(list(self.root.glob(".*.prepare-*")), [])
        self.assertEqual(self.source.read_bytes(), media_fixture())

    def test_system_paths_linker_expansion_and_symlink_ancestors_are_rejected(self):
        for path in [
            Path("/usr/local/lib/nvp"),
            Path("/etc/nvp"),
            self.root / "a:b",
            self.root / "$ORIGIN",
            self.root / "line\nbreak",
        ]:
            with self.subTest(path=path), self.assertRaises(HostError):
                self.prepare(destination=path)
        alias = self.root / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(HostError, "symlink"):
            self.prepare(destination=alias / "child")

    def test_modified_output_backup_receipt_and_own_alias_block_remove(self):
        self.prepare()
        for target in (
            self.destination / "lib" / self.source.name,
            self.destination / "original" / self.source.name,
        ):
            data = target.read_bytes()
            target.chmod(0o600)
            bad = bytearray(data)
            bad[-1] ^= 1
            target.write_bytes(bad)
            with self.assertRaisesRegex(HostError, "mismatch"):
                userspace.remove(self.destination)
            self.assertTrue(self.destination.exists())
            target.write_bytes(data)
        original_receipt = self.receipt().read_bytes()
        self.rewrite_receipt(lambda state: state.update(changes=[]))
        with self.assertRaisesRegex(HostError, "mismatch"):
            userspace.verify(self.destination)
        self.receipt().write_bytes(original_receipt)
        alias = self.destination / "lib/libnvidia-encode.so.1"
        alias.unlink()
        alias.symlink_to(self.source)
        with self.assertRaisesRegex(HostError, "alias"):
            userspace.remove(self.destination)
        self.assertEqual(self.source.read_bytes(), media_fixture())

    def test_rehashed_tampered_output_cannot_hide_extra_changes(self):
        self.prepare()
        target = self.destination / "lib" / self.source.name
        target.chmod(0o600)
        modified = target.read_bytes()[:-1] + b"\x01"
        target.write_bytes(modified)
        self.rewrite_receipt(
            lambda state: state.update(patched_sha256=userspace._digest(modified))
        )
        with self.assertRaisesRegex(HostError, "transformation mismatch"):
            userspace.verify(self.destination)

    def test_malformed_receipts_are_reported_without_tracebacks(self):
        self.prepare()
        original = self.receipt().read_bytes()
        for change in (
            lambda state: state.pop("source"),
            lambda state: state.update(driver_version={}),
            lambda state: state.update(source=[]),
            lambda state: state.update(feature=[]),
            lambda state: state.update(extra="unexpected"),
        ):
            self.receipt().write_bytes(original)
            self.rewrite_receipt(change)
            self.assertFalse(userspace.status(self.destination)["verified"])
            with self.assertRaises(HostError):
                userspace.remove(self.destination)
        self.receipt().write_bytes(b'{"schema":1,"schema":2}')
        self.assertFalse(userspace.status(self.destination)["verified"])

    def test_foreign_file_hardlink_and_symlinked_directory_are_preserved(self):
        self.prepare()
        foreign = self.destination / "foreign"
        foreign.write_text("keep")
        with self.assertRaisesRegex(HostError, "unexpected"):
            userspace.remove(self.destination)
        self.assertEqual(foreign.read_text(), "keep")
        foreign.unlink()
        hardlink = self.root / "linked-copy"
        hardlink.hardlink_to(self.destination / "lib" / self.source.name)
        with self.assertRaisesRegex(HostError, "linked"):
            userspace.remove(self.destination)
        hardlink.unlink()
        lib = self.destination / "lib"
        lib.rename(self.root / "outside")
        lib.symlink_to(self.root / "outside", target_is_directory=True)
        with self.assertRaisesRegex(HostError, "directory"):
            userspace.remove(self.destination)
        self.assertTrue((self.root / "outside" / self.source.name).is_file())

    def test_removal_revalidation_failure_restores_original_name(self):
        self.prepare()
        verify = userspace.verify

        def fail_after_rename(path):
            if ".remove-" in Path(path).name:
                raise HostError("injected revalidation failure")
            return verify(path)

        with (
            patch.object(userspace, "verify", side_effect=fail_after_rename),
            self.assertRaisesRegex(HostError, "revalidation"),
        ):
            userspace.remove(self.destination)
        self.assertTrue(userspace.verify(self.destination)["verified"])
        self.assertEqual(list(self.root.glob(".*.remove-*")), [])

    def test_status_distinguishes_integrity_and_active_driver(self):
        self.assertFalse(userspace.status(self.destination)["verified"])
        self.prepare()
        original = Path.read_text
        for version, expected in [("580.173.02", True), ("620.70.06", False)]:

            def version_text(path, *args, **kwargs):
                return (
                    f"NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  {version} Wed"
                    if str(path) == "/proc/driver/nvidia/version"
                    else original(path, *args, **kwargs)
                )

            with patch.object(Path, "read_text", version_text):
                result = userspace.status(self.destination)
            self.assertTrue(result["verified"])
            self.assertEqual(result["driver_matches"], expected)
            self.assertEqual(bool(result["blockers"]), not expected)

    def test_recipe_data_is_not_mutated_by_catalog_callers(self):
        before = copy.deepcopy(userspace.catalog())
        changed = userspace.catalog()
        changed["features"][0]["driver_versions"].append("0.0")
        self.assertEqual(userspace.catalog(), before)


if __name__ == "__main__":
    unittest.main()
