"""Exercise EFI file preparation without invoking firmware or touching GPUs."""

import copy
import io
import json
import struct
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nvparadise import efi
from nvparadise.host import HostError


def loader(machine=0x8664, subsystem=10):
    result = bytearray(256)
    result[:2] = b"MZ"
    struct.pack_into("<I", result, 0x3C, 0x40)
    result[0x40:0x44] = b"PE\0\0"
    struct.pack_into("<H", result, 0x44, machine)
    struct.pack_into("<H", result, 0x54, 112)
    struct.pack_into("<H", result, 0x58, 0x20B)
    struct.pack_into("<H", result, 0x58 + 68, subsystem)
    return bytes(result)


def archive(entries):
    result = io.BytesIO()
    with tarfile.open(
        fileobj=result, mode="w:gz", format=tarfile.USTAR_FORMAT
    ) as stream:
        for name, content in entries:
            if isinstance(name, tarfile.TarInfo):
                item = name
            else:
                item = tarfile.TarInfo(name)
                item.size = len(content)
            stream.addfile(item, io.BytesIO(content) if content is not None else None)
    return result.getvalue()


class EfiTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.destination = self.root / "boot-media"
        self.package = self.root / "runtime.tar.gz"
        self.contents = {
            "EFI/BOOT/BOOTX64.EFI": loader(),
            "fwimage_tu10x.bin": b"firmware",
            "licenses/NOTICE.txt": b"license",
        }
        self.spec = {
            "schema": "nvparadise.efi-release.v1",
            "version": "v2.1.11",
            "revision": "a" * 40,
            "files": {
                name: {"sha256": efi._digest(data), "bytes": len(data)}
                for name, data in self.contents.items()
            },
        }
        self.set_archive(list(self.contents.items()))
        self.release = patch.object(efi, "_release", return_value=self.spec)
        self.release.start()
        self.addCleanup(self.release.stop)
        self.devices = [
            {
                "pci": "0000:01:00.0",
                "vendor": "10de",
                "device": "1f03",
                "subsystem": "1234:5678",
            }
        ]
        self.dmi = self.root / "dmi"
        self.dmi.mkdir()

    def set_archive(self, entries):
        payload = archive(entries)
        self.package.write_bytes(payload)
        self.spec["runtime_archive"] = {
            "name": self.package.name,
            "sha256": efi._digest(payload),
            "bytes": len(payload),
        }

    def prepare(self, **kwargs):
        values = {
            "package": self.package,
            "devices": self.devices,
            "experimental": True,
            "dmi_root": self.dmi,
        }
        values.update(kwargs)
        return efi.prepare(self.destination, "01:00.0", **values)

    def test_prepare_verify_remove_complete_runtime_and_selector(self):
        result = self.prepare()
        self.assertEqual(result["status"], "efi-prepared")
        self.assertTrue(result["verified"])
        self.assertFalse(result["hardware_verified"])
        self.assertEqual(
            (self.destination / efi.SELECTOR_NAME).read_bytes(), b"0000:01:00.0\n"
        )
        self.assertFalse((self.destination / "i_know_what_i_am_doing.txt").exists())
        for name, content in self.contents.items():
            self.assertEqual((self.destination / name).read_bytes(), content)
        self.assertTrue(efi.verify(self.destination)["verified"])
        removed = efi.remove(self.destination)
        self.assertFalse(removed["boot_configuration_changed"])
        self.assertFalse(self.destination.exists())
        self.assertTrue(self.package.exists())

    def test_multiple_gpus_use_enforced_explicit_target(self):
        self.devices.append(
            {
                "pci": "0000:02:00.0",
                "vendor": "10de",
                "device": "2684",
                "subsystem": "4321:8765",
            }
        )
        result = self.prepare()
        self.assertEqual(result["target"]["pci"], "0000:01:00.0")
        self.assertEqual(
            (self.destination / efi.SELECTOR_NAME).read_text(), "0000:01:00.0\n"
        )

    def test_requires_exact_target_and_experimental_acknowledgement(self):
        with self.assertRaisesRegex(HostError, "experimental"):
            self.prepare(experimental=False)
        with self.assertRaisesRegex(HostError, "exactly one"):
            self.prepare(devices=[])
        self.devices[0]["device"] = "25a0"
        with self.assertRaisesRegex(HostError, "no reviewed EFI profile"):
            self.prepare()
        self.assertFalse(self.destination.exists())

    def test_new_desktop_candidates_use_stable_runtime_and_keep_explicit_selector(self):
        for device in (
            "2204",
            "2208",
            "2216",
            "2482",
            "2489",
            "2702",
            "2704",
            "2705",
            "2709",
            "2783",
            "2803",
            "2805",
            "2882",
        ):
            with self.subTest(device=device):
                self.devices[0]["device"] = device
                plan = efi.plan(
                    self.destination,
                    "01:00.0",
                    devices=self.devices,
                    experimental=True,
                    dmi_root=self.dmi,
                )
                self.assertTrue(plan["ready"])
                self.assertEqual(plan["release"], "v2.1.11")
                self.assertEqual(plan["selector"], "0000:01:00.0\n")
        # Routing alone, a different fork's success or a prerelease-specific
        # handoff fix must not expand the stable runtime candidate list.
        for device in ("2484", "2782", "24e0", "249d", "28a1", "2b85"):
            self.devices[0]["device"] = device
            with (
                self.subTest(device=device),
                self.assertRaisesRegex(HostError, "no reviewed EFI profile"),
            ):
                efi.plan(
                    self.destination,
                    "01:00.0",
                    devices=self.devices,
                    experimental=True,
                    dmi_root=self.dmi,
                )

    def test_mobile_requires_profile_subsystem_and_every_platform_field(self):
        self.devices[0].update(device="25a2", subsystem="1d72:2101")
        mobile = efi.PROFILES["25a2"]
        for key in ("sys_vendor", "product_name", "board_name", "bios_version"):
            (self.dmi / key).write_text(mobile[key])
        with self.assertRaisesRegex(HostError, "platform-profile"):
            self.prepare()
        for key in ("sys_vendor", "product_name", "board_name", "bios_version"):
            with self.subTest(field=key):
                (self.dmi / key).write_text("wrong")
                with self.assertRaisesRegex(HostError, key):
                    self.prepare(platform_profile=mobile["platform_profile"])
                (self.dmi / key).write_text(mobile[key])
        self.devices[0]["subsystem"] = "103c:0001"
        with self.assertRaisesRegex(HostError, "subsystem"):
            self.prepare(platform_profile=mobile["platform_profile"])
        self.devices[0]["subsystem"] = mobile["subsystem"]
        self.assertTrue(
            self.prepare(platform_profile=mobile["platform_profile"])["verified"]
        )

    def test_existing_directory_is_never_overwritten(self):
        self.destination.mkdir()
        with self.assertRaisesRegex(HostError, "already exists"):
            self.prepare()
        marker = self.destination / "original-bootloader"
        marker.write_bytes(b"keep")
        with self.assertRaises(HostError):
            self.prepare()
        self.assertEqual(marker.read_bytes(), b"keep")

    def test_symlink_destination_and_ancestor_are_rejected(self):
        self.destination.symlink_to(self.dmi, target_is_directory=True)
        with self.assertRaisesRegex(HostError, "symlink"):
            self.prepare()
        self.destination = self.destination / "nested"
        with self.assertRaisesRegex(HostError, "symlink"):
            self.prepare()
        self.assertEqual(list(self.dmi.iterdir()), [])

    def test_protected_and_mounted_fat_paths_are_rejected(self):
        with self.assertRaises(HostError):
            efi._path(Path("/boot/nvparadise-efi"), new=True)
        read_text = Path.read_text

        def mounted(path, *args, **kwargs):
            if str(path) == "/proc/self/mountinfo":
                return f"30 20 8:1 / {self.root} rw - vfat /dev/fake rw\n"
            return read_text(path, *args, **kwargs)

        with (
            patch.object(Path, "read_text", mounted),
            self.assertRaisesRegex(HostError, "mounted FAT"),
        ):
            self.prepare()

    def test_bad_archive_digest_leaves_no_destination(self):
        payload = bytearray(self.package.read_bytes())
        payload[-1] ^= 0xFF
        self.package.write_bytes(payload)
        with self.assertRaisesRegex(HostError, "checksum"):
            self.prepare()
        self.assertFalse(self.destination.exists())
        self.assertEqual(list(self.root.glob(".*.prepare-*")), [])

    def test_member_digest_and_missing_firmware_are_checked_independently(self):
        entries = list(self.contents.items())
        entries[1] = (entries[1][0], b"tampered")
        self.set_archive(entries)
        with self.assertRaisesRegex(HostError, "member checksum"):
            self.prepare()
        self.set_archive([entries[0], entries[2]])
        with self.assertRaisesRegex(HostError, "incomplete"):
            self.prepare()

    def test_rejects_traversal_duplicates_links_and_unexpected_size(self):
        symlink = tarfile.TarInfo("linked")
        symlink.type, symlink.linkname = tarfile.SYMTYPE, "EFI/BOOT/BOOTX64.EFI"
        hardlink = tarfile.TarInfo("linked")
        hardlink.type, hardlink.linkname = tarfile.LNKTYPE, "EFI/BOOT/BOOTX64.EFI"
        variations = [
            [("../outside", b"bad")],
            [("/outside", b"bad")],
            [("EFI\\BOOT\\outside", b"bad")],
            [("EFI/BOOT/BOOTX64.EFI", loader())],
            [("efi/boot/bootx64.efi", loader())],
            [(symlink, None)],
            [(hardlink, None)],
            [("unexpected.bin", b"bad")],
        ]
        for extra in variations:
            with self.subTest(extra=extra[0][0]):
                self.set_archive(list(self.contents.items()) + extra)
                with self.assertRaises(HostError):
                    self.prepare()
                self.assertFalse(self.destination.exists())
        self.set_archive(
            [
                (name, data + b"x" if name.endswith(".bin") else data)
                for name, data in self.contents.items()
            ]
        )
        with self.assertRaisesRegex(HostError, "size"):
            self.prepare()

    def test_rejects_non_x64_and_non_efi_pe_images(self):
        for bad in (b"not a PE", loader(machine=0xAA64), loader(subsystem=3)):
            with self.subTest(payload=bad[:2]):
                self.contents["EFI/BOOT/BOOTX64.EFI"] = bad
                self.spec["files"]["EFI/BOOT/BOOTX64.EFI"] = {
                    "sha256": efi._digest(bad),
                    "bytes": len(bad),
                }
                self.set_archive(list(self.contents.items()))
                with self.assertRaisesRegex(HostError, "PE"):
                    self.prepare()

    def test_interruption_cleans_unpublished_tree(self):
        with (
            patch.object(efi, "_rename_new", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.prepare()
        self.assertFalse(self.destination.exists())
        self.assertEqual(list(self.root.glob(".*.prepare-*")), [])

    def test_publish_race_preserves_even_new_empty_destination(self):
        rename = efi._rename_new

        def raced(source, destination):
            destination.mkdir()
            rename(source, destination)

        with (
            patch.object(efi, "_rename_new", side_effect=raced),
            self.assertRaisesRegex(HostError, "not replaced"),
        ):
            self.prepare()
        self.assertTrue(self.destination.is_dir())
        self.assertEqual(list(self.destination.iterdir()), [])
        self.assertEqual(list(self.root.glob(".*.prepare-*")), [])

    def test_selector_corruption_cannot_be_hidden_by_editing_inventory(self):
        self.prepare()
        target = self.destination / efi.SELECTOR_NAME
        target.write_text("0000:02:00.0\n")
        manifest = self.destination / efi.MANIFEST_NAME
        state = json.loads(manifest.read_text())
        state["files"][efi.SELECTOR_NAME]["sha256"] = efi._digest(target.read_bytes())
        manifest.write_text(json.dumps(state))
        with self.assertRaisesRegex(HostError, "inventory"):
            efi.verify(self.destination)
        with self.assertRaises(HostError):
            efi.remove(self.destination)
        self.assertTrue(target.exists())

    def test_remove_refuses_unknown_corrupt_and_symlink_files(self):
        self.prepare()
        foreign = self.destination / "loader.log"
        foreign.write_bytes(b"user evidence")
        with self.assertRaisesRegex(HostError, "unmanaged"):
            efi.remove(self.destination)
        self.assertEqual(foreign.read_bytes(), b"user evidence")
        foreign.unlink()
        foreign.symlink_to(self.package)
        with self.assertRaisesRegex(HostError, "symlink"):
            efi.remove(self.destination)
        foreign.unlink()
        (self.destination / "fwimage_tu10x.bin").write_bytes(b"modified")
        with self.assertRaisesRegex(HostError, "checksum"):
            efi.remove(self.destination)
        self.assertTrue(self.destination.exists())

    def test_remove_rechecks_after_quarantine_and_rolls_back_on_change(self):
        self.prepare()
        rename = efi._rename_new

        def raced(source, destination):
            rename(source, destination)
            if ".remove-" in destination.name:
                (destination / "foreign.txt").write_bytes(b"keep")

        with (
            patch.object(efi, "_rename_new", side_effect=raced),
            self.assertRaisesRegex(HostError, "unmanaged"),
        ):
            efi.remove(self.destination)
        self.assertEqual((self.destination / "foreign.txt").read_bytes(), b"keep")
        self.assertTrue((self.destination / "EFI/BOOT/BOOTX64.EFI").exists())
        self.assertEqual(list(self.root.glob(".*.remove-*")), [])

    def test_remove_never_recursively_deletes_new_foreign_file(self):
        self.prepare()
        unlink = Path.unlink
        injected = False

        def raced(path, *args, **kwargs):
            nonlocal injected
            if ".remove-" in str(path) and not injected:
                quarantine = next(
                    parent for parent in path.parents if ".remove-" in parent.name
                )
                (quarantine / "foreign.txt").write_bytes(b"keep")
                injected = True
            return unlink(path, *args, **kwargs)

        with (
            patch.object(Path, "unlink", raced),
            self.assertRaisesRegex(HostError, "preserved"),
        ):
            efi.remove(self.destination)
        remaining = list(self.root.glob(".*.remove-*"))
        self.assertEqual(len(remaining), 1)
        self.assertEqual((remaining[0] / "foreign.txt").read_bytes(), b"keep")

    def test_verify_rejects_unknown_release_and_duplicate_json_keys(self):
        self.prepare()
        manifest = self.destination / efi.MANIFEST_NAME
        state = json.loads(manifest.read_text())
        state["revision"] = "b" * 40
        manifest.write_text(json.dumps(state))
        with self.assertRaisesRegex(HostError, "identity"):
            efi.verify(self.destination)
        manifest.write_text('{"schema":"one","schema":"two"}')
        with self.assertRaisesRegex(HostError, "invalid EFI media manifest"):
            efi.verify(self.destination)

    def test_malformed_target_identity_is_rejected_without_touching_media(self):
        self.prepare()
        manifest = self.destination / efi.MANIFEST_NAME
        state = json.loads(manifest.read_text())
        for malformed in ([], {}, None, 123):
            state["target"]["device"] = malformed
            manifest.write_text(json.dumps(state))
            for action in (efi.verify, efi.remove):
                with (
                    self.subTest(value=malformed, action=action.__name__),
                    self.assertRaisesRegex(HostError, "identity"),
                ):
                    action(self.destination)
            self.assertEqual(
                (self.destination / "EFI/BOOT/BOOTX64.EFI").read_bytes(), loader()
            )

    def test_pinned_manifest_rejects_conflicting_reserved_and_oversized_records(self):
        self.release.stop()
        assets = self.root / "assets"
        assets.mkdir()
        spec = copy.deepcopy(self.spec)
        mutations = [
            lambda value: value["files"].update(
                {"EFI": {"bytes": 1, "sha256": "a" * 64}}
            ),
            lambda value: value["files"].update(
                {"tx-select-bdf.txt": {"bytes": 1, "sha256": "a" * 64}}
            ),
            lambda value: value["files"]["fwimage_tu10x.bin"].update(
                bytes=efi.MAX_FILE_BYTES + 1
            ),
            lambda value: value["runtime_archive"].update(
                bytes=efi.MAX_ARCHIVE_BYTES + 1
            ),
            lambda value: value["files"].update(
                {"../outside": {"bytes": 1, "sha256": "a" * 64}}
            ),
        ]
        with patch.object(efi, "files", return_value=self.root):
            (assets / efi.ASSET_MANIFEST).write_text(json.dumps(spec))
            self.assertEqual(efi._release()["version"], "v2.1.11")
            for mutate in mutations:
                bad = copy.deepcopy(spec)
                mutate(bad)
                (assets / efi.ASSET_MANIFEST).write_text(json.dumps(bad))
                with self.assertRaises(HostError):
                    efi._release()


if __name__ == "__main__":
    unittest.main()
