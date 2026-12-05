"""Build input assembly: pins, plain sources, rebuilds and verified downloads."""

import gzip
import hashlib
import io
import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests import PROJECT_ROOT
from tools import fetch_build_inputs
from tools.fetch_build_inputs import InputError, Item

VENDOR = PROJECT_ROOT / "vendor"
COMPRESSED = {".gz", ".tgz", ".xz", ".zst", ".bz2", ".zip", ".tar", ".7z"}


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.items = fetch_build_inputs.plan(PROJECT_ROOT)

    def test_inputs_are_unique_and_pinned(self):
        rels = [item.rel for item in self.items]
        self.assertEqual(len(rels), len(set(rels)))
        for item in self.items:
            with self.subTest(item.rel):
                self.assertRegex(item.sha256, r"^[0-9a-f]{64}$")

    def test_every_input_is_vendored_rebuildable_or_downloadable(self):
        for item in self.items:
            with self.subTest(item.rel):
                self.assertTrue(
                    (VENDOR / item.rel).is_file()
                    or (
                        item.rel in fetch_build_inputs.REPACK
                        and (
                            VENDOR / "src" / fetch_build_inputs.REPACK[item.rel]
                        ).is_dir()
                    )
                    or item.url
                )

    def test_no_compressed_file_is_vendored(self):
        compressed = [
            path.relative_to(VENDOR).as_posix()
            for path in VENDOR.rglob("*")
            if path.suffix.lower() in COMPRESSED
        ]
        self.assertEqual(compressed, [])

    def test_six_archives_are_rebuilt_from_plain_sources(self):
        self.assertEqual(
            set(fetch_build_inputs.REPACK),
            {
                "nvparadise-core.tar.gz",
                "nvparadise-helper.tar.gz",
                "backend-sources/turing-unlock-417f333.tar.gz",
                "backend-sources/gpu-unlock-ada-d28c485.tar.gz",
                "backend-sources/gpu-unlock-4189b17.tar.gz",
                "backend-sources/cmp100-unlock-8abaad2.tar.gz",
            },
        )

    def test_rebuild_reproduces_every_pinned_archive(self):
        items = {item.rel: item for item in self.items}
        for rel, name in fetch_build_inputs.REPACK.items():
            with self.subTest(rel):
                payload = fetch_build_inputs.repack(
                    VENDOR / "src" / name,
                    fetch_build_inputs.EXECUTABLE.get(name, set()),
                )
                self.assertEqual(digest(payload), items[rel].sha256)

    def test_rebuild_does_not_depend_on_file_modes(self):
        # A browser upload to GitHub stores every file as 0644.
        items = {item.rel: item for item in self.items}
        with tempfile.TemporaryDirectory() as directory:
            for rel, name in fetch_build_inputs.REPACK.items():
                with self.subTest(rel):
                    copy = Path(directory) / name
                    shutil.copytree(
                        VENDOR / "src" / name, copy, copy_function=shutil.copyfile
                    )
                    for path in copy.rglob("*"):
                        path.chmod(0o700 if path.is_dir() else 0o600)
                    payload = fetch_build_inputs.repack(
                        copy, fetch_build_inputs.EXECUTABLE.get(name, set())
                    )
                    self.assertEqual(digest(payload), items[rel].sha256)

    def test_executable_paths_exist_in_the_plain_sources(self):
        self.assertTrue(
            set(fetch_build_inputs.EXECUTABLE)
            <= set(fetch_build_inputs.REPACK.values())
        )
        for name, paths in fetch_build_inputs.EXECUTABLE.items():
            for path in paths:
                with self.subTest(f"{name}/{path}"):
                    self.assertTrue((VENDOR / "src" / name / path).is_file())

    def test_downloads_are_https_and_unique(self):
        urls = [item.url for item in self.items if item.url]
        self.assertTrue(urls)
        self.assertTrue(all(url.startswith("https://") for url in urls))
        self.assertEqual(len(urls), len(set(urls)))

    def test_nvidia_sources_are_downloadable(self):
        nvidia = [item for item in self.items if item.rel.startswith("nvidia/")]
        self.assertTrue(nvidia)
        self.assertTrue(all(item.url for item in nvidia))


class RepackTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.source = Path(temporary.name) / "src"
        (self.source / "pkg").mkdir(parents=True)
        (self.source / "pkg" / "run.sh").write_bytes(b"#!/bin/sh\n")
        (self.source / "doc.txt").write_bytes(b"plain text\n")
        self.executable = frozenset({"pkg/run.sh"})

    def test_repack_is_deterministic(self):
        first = fetch_build_inputs.repack(self.source, self.executable)
        self.assertEqual(first, fetch_build_inputs.repack(self.source, self.executable))

    def test_repack_ignores_the_modes_on_disk(self):
        expected = fetch_build_inputs.repack(self.source, self.executable)
        (self.source / "pkg" / "run.sh").chmod(0o644)
        (self.source / "doc.txt").chmod(0o755)
        self.assertEqual(
            fetch_build_inputs.repack(self.source, self.executable), expected
        )

    def test_repack_layout(self):
        payload = fetch_build_inputs.repack(self.source, self.executable)
        with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
            members = list(archive)
        self.assertEqual([m.name for m in members], ["doc.txt", "pkg/run.sh"])
        self.assertTrue(all(m.isfile() for m in members))
        self.assertEqual(sorted({m.mtime for m in members}), [0])
        self.assertEqual(sorted({oct(m.mode) for m in members}), ["0o644", "0o755"])
        with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
            self.assertEqual(archive.extractfile("pkg/run.sh").read(), b"#!/bin/sh\n")
        self.assertEqual(gzip.decompress(payload)[:5], b"doc.t")


class FetchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.inputs = self.root / "inputs"
        self.vendor = self.root / "vendor"
        self.remote = self.root / "remote.bin"
        self.payload = b"pinned payload"
        self.remote.write_bytes(self.payload)

    def item(self, rel="sub/file.bin", **changes):
        fields = {
            "rel": rel,
            "sha256": digest(self.payload),
            "size": len(self.payload),
            "url": self.remote.as_uri(),
        }
        return Item(**{**fields, **changes})

    def test_download_is_verified_and_installed(self):
        item = self.item()
        self.assertEqual(
            fetch_build_inputs.fetch(item, self.inputs, self.vendor), "downloaded"
        )
        target = self.inputs / item.rel
        self.assertEqual(target.read_bytes(), self.payload)
        self.assertEqual(target.stat().st_mode & 0o777, 0o644)
        self.assertEqual(list(target.parent.iterdir()), [target])

    def test_existing_file_is_verified_and_left_alone(self):
        item = self.item()
        fetch_build_inputs.fetch(item, self.inputs, self.vendor)
        self.remote.unlink()
        self.assertEqual(
            fetch_build_inputs.fetch(item, self.inputs, self.vendor), "present"
        )

    def test_wrong_download_is_discarded(self):
        item = self.item(sha256="0" * 64)
        with self.assertRaises(InputError):
            fetch_build_inputs.fetch(item, self.inputs, self.vendor)
        self.assertEqual(list((self.inputs / "sub").iterdir()), [])

    def test_download_longer_than_the_pinned_size_is_refused(self):
        item = self.item(size=len(self.payload) - 1)
        with self.assertRaisesRegex(InputError, "larger"):
            fetch_build_inputs.fetch(item, self.inputs, self.vendor)
        self.assertEqual(list((self.inputs / "sub").iterdir()), [])

    def test_existing_wrong_file_is_never_overwritten(self):
        item = self.item()
        target = self.inputs / item.rel
        target.parent.mkdir(parents=True)
        target.write_bytes(b"local edit")
        with self.assertRaises(InputError):
            fetch_build_inputs.fetch(item, self.inputs, self.vendor)
        self.assertEqual(target.read_bytes(), b"local edit")

    def test_linked_input_is_refused(self):
        item = self.item()
        target = self.inputs / item.rel
        target.parent.mkdir(parents=True)
        target.symlink_to(self.remote)
        with self.assertRaisesRegex(InputError, "regular file"):
            fetch_build_inputs.fetch(item, self.inputs, self.vendor)

    def test_vendored_copy_is_used_before_rebuild_or_network(self):
        item = self.item(url=None)
        (self.vendor / "sub").mkdir(parents=True)
        (self.vendor / item.rel).write_bytes(self.payload)
        self.assertEqual(
            fetch_build_inputs.fetch(item, self.inputs, self.vendor), "vendored"
        )
        self.assertEqual((self.inputs / item.rel).read_bytes(), self.payload)

    def test_rebuildable_archive_is_rebuilt_from_plain_sources(self):
        rel = "backend-sources/turing-unlock-417f333.tar.gz"
        source = self.vendor / "src" / fetch_build_inputs.REPACK[rel]
        source.mkdir(parents=True)
        (source / "kernel.c").write_bytes(b"int main(void);\n")
        payload = fetch_build_inputs.repack(source)
        item = self.item(rel=rel, sha256=digest(payload), size=None, url=None)
        self.assertEqual(
            fetch_build_inputs.fetch(item, self.inputs, self.vendor), "rebuilt"
        )
        self.assertEqual((self.inputs / rel).read_bytes(), payload)

    def test_modified_source_fails_the_pin_and_installs_nothing(self):
        rel = "backend-sources/cmp100-unlock-8abaad2.tar.gz"
        source = self.vendor / "src" / fetch_build_inputs.REPACK[rel]
        source.mkdir(parents=True)
        (source / "kernel.c").write_bytes(b"int main(void);\n")
        item = self.item(rel=rel, sha256="0" * 64, size=None, url=None)
        with self.assertRaisesRegex(InputError, "does not match"):
            fetch_build_inputs.fetch(item, self.inputs, self.vendor)
        self.assertFalse((self.inputs / "backend-sources").exists())

    def test_unreachable_download_names_the_url(self):
        missing = (self.root / "absent.bin").as_uri()
        with self.assertRaisesRegex(InputError, "cannot download " + missing):
            fetch_build_inputs.fetch(self.item(url=missing), self.inputs, self.vendor)
        self.assertFalse((self.inputs / "sub").exists())

    def test_input_without_a_source_is_reported(self):
        with self.assertRaisesRegex(InputError, "no vendored copy"):
            fetch_build_inputs.fetch(self.item(url=None), self.inputs, self.vendor)

    def test_missing_inputs_ignores_vendored_rebuildable_and_downloadable(self):
        in_vendor = self.item("a.bin", url=None)
        in_inputs = self.item("b.bin", url=None)
        rebuildable = self.item(
            "backend-sources/turing-unlock-417f333.tar.gz", url=None
        )
        absent = self.item("c.bin", url=None)
        downloadable = self.item("d.bin")
        self.vendor.mkdir()
        (self.vendor / "a.bin").write_bytes(self.payload)
        (self.vendor / "src" / fetch_build_inputs.REPACK[rebuildable.rel]).mkdir(
            parents=True
        )
        self.inputs.mkdir()
        (self.inputs / "b.bin").write_bytes(self.payload)
        items = [in_vendor, in_inputs, rebuildable, absent, downloadable]
        self.assertEqual(
            fetch_build_inputs.missing_inputs(items, self.inputs, self.vendor),
            ["c.bin"],
        )

    def test_main_stops_before_downloading_when_inputs_are_missing(self):
        items = [self.item("local.bin", url=None), self.item("remote.bin")]
        with (
            patch.object(fetch_build_inputs, "plan", return_value=items),
            patch.object(fetch_build_inputs, "VENDOR", self.vendor),
            patch.object(
                fetch_build_inputs, "build_input_directory", return_value=self.inputs
            ),
            patch.object(fetch_build_inputs.urllib.request, "urlopen") as urlopen,
            patch("sys.stdout"),
            patch("sys.stderr"),
        ):
            self.assertEqual(fetch_build_inputs.main(), 1)
        urlopen.assert_not_called()
        self.assertFalse((self.inputs / "remote.bin").exists())

    def test_efi_manifest_copy_must_match_the_embedded_one(self):
        embedded = PROJECT_ROOT / fetch_build_inputs.EFI_MANIFEST
        self.assertEqual(fetch_build_inputs.ensure_efi_manifest(self.inputs), "copied")
        self.assertEqual(
            (self.inputs / "efi/efi-release.json").read_bytes(), embedded.read_bytes()
        )
        self.assertEqual(fetch_build_inputs.ensure_efi_manifest(self.inputs), "present")
        (self.inputs / "efi/efi-release.json").write_text("{}")
        with self.assertRaises(InputError):
            fetch_build_inputs.ensure_efi_manifest(self.inputs)


if __name__ == "__main__":
    unittest.main()
