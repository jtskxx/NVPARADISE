#!/usr/bin/env python3
"""Assemble the pinned build inputs so a plain clone can build the executable.

The plain sources of six pinned third-party archives and the license texts live
in vendor/. The archives are rebuilt from vendor/src/ deterministically and
checked against their SHA-256 pins, so a modified source file stops the build.
The large NVIDIA and EFI inputs are downloaded from their original public
sources. Every input is verified against a pin recorded in this repository.
Existing files are verified and never overwritten.

Inputs go to build-inputs/, or to NVPARADISE_BUILD_INPUTS when it is set. No
network access is needed once everything is present.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nvparadise.constants import (
    CORE_BUNDLE_SHA256,
    CORE_BUNDLE_SIZE,
    HELPER_BUNDLE_SHA256,
    HELPER_BUNDLE_SIZE,
)
from nvparadise.files import build_input_directory
from tools.build_executable import backend_archive_pins
from tools.package_files import RUNTIME_LICENSES

VENDOR = ROOT / "vendor"
EFI_MANIFEST = "nvparadise/assets/efi-release.json"
# Archives rebuilt from plain sources in vendor/src/<name>/, in this repository.
REPACK: dict[str, str] = {
    "nvparadise-core.tar.gz": "nvparadise-core",
    "nvparadise-helper.tar.gz": "nvparadise-helper",
    "backend-sources/turing-unlock-417f333.tar.gz": "turing-unlock-417f333",
    "backend-sources/gpu-unlock-ada-d28c485.tar.gz": "gpu-unlock-ada-d28c485",
    "backend-sources/gpu-unlock-4189b17.tar.gz": "gpu-unlock-4189b17",
    "backend-sources/cmp100-unlock-8abaad2.tar.gz": "cmp100-unlock-8abaad2",
}
# Archive members that are executable, by source directory. They are listed here
# instead of read from the files, because uploading to GitHub in a browser (and
# some unpackers) drop file modes, and the modes are part of the pinned bytes.
EXECUTABLE: dict[str, frozenset[str]] = {
    "nvparadise-core": frozenset(
        {
            "sources/fma-benchmark.py",
            "sources/sm-probe.py",
            "sources/tensor-benchmark.py",
        }
    ),
    "gpu-unlock-4189b17": frozenset({"debian/rules"}),
    "cmp100-unlock-8abaad2": frozenset(
        {
            "install.sh",
            "sbin/cmp100-unlock",
            "tools/build_payloads.py",
            "tools/cmp100-bench",
            "tools/cmp100-pcie-bw",
            "tools/cmp100-verify",
            "uninstall.sh",
        }
    ),
}
# Ceiling for downloads whose size is not pinned (the NVIDIA source archives).
UNPINNED_LIMIT = 256 * 1024 * 1024
TIMEOUT = 120


class InputError(Exception):
    """A pinned input is missing, linked, or does not match its pin."""


@dataclass(frozen=True)
class Item:
    rel: str  # Path below the build input directory.
    sha256: str
    size: int | None = None
    url: str | None = None  # None: not downloadable, so it must be local.


def plan(root: Path = ROOT) -> list[Item]:
    """Every input the build reads, with the pin it must match."""
    items = [
        Item("nvparadise-core.tar.gz", CORE_BUNDLE_SHA256, CORE_BUNDLE_SIZE),
        Item("nvparadise-helper.tar.gz", HELPER_BUNDLE_SHA256, HELPER_BUNDLE_SIZE),
    ]
    items += [
        Item(f"backend-sources/{name}", digest)
        for name, digest in backend_archive_pins().items()
    ]
    items += [Item(f"licenses/{name}", d) for name, d in RUNTIME_LICENSES.items()]
    driver = json.loads((root / "driver/manifest.json").read_text())
    items += [
        Item(f"nvidia/{source['file']}", source["sha256"], url=source["url"])
        for source in driver["sources"].values()
    ]
    efi = json.loads((root / EFI_MANIFEST).read_text())
    for record in (efi["archive"], efi["source_archive"], *efi["firmware_inputs"]):
        items.append(
            Item(
                f"efi/inputs/{record['name']}",
                record["sha256"],
                record["bytes"],
                record["url"],
            )
        )
    for name, record in efi["files"].items():
        if name.startswith("licenses/"):
            items.append(Item(f"efi/{name}", record["sha256"], record["bytes"]))
    return items


def repack(source: Path, executable: frozenset[str] = frozenset()) -> bytes:
    """Deterministically rebuild an archive from a directory of plain files.

    Regular files only, sorted by name, fixed metadata (mode 0755 for the paths in
    `executable`, 0644 for the rest), PAX tar, gzip level 9. The recipe is pinned
    by the SHA-256 recorded for each archive.
    """
    files = sorted(
        (path for path in source.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(source).as_posix(),
    )
    if not files:
        raise InputError(f"no source files under {source}")
    tar = io.BytesIO()
    with tarfile.open(fileobj=tar, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for path in files:
            name = path.relative_to(source).as_posix()
            info = tarfile.TarInfo(name)
            info.size = path.stat().st_size
            info.mtime = 0
            info.mode = 0o755 if name in executable else 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.type = tarfile.REGTYPE
            with path.open("rb") as stream:
                archive.addfile(info, stream)
    raw = io.BytesIO()
    with gzip.GzipFile(
        filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9
    ) as gz:
        gz.write(tar.getvalue())
    return raw.getvalue()


def missing_inputs(items: list[Item], inputs: Path, vendor: Path = VENDOR) -> list[str]:
    """Inputs that are nowhere: not present, not vendored, not rebuildable, no URL."""
    missing = []
    for item in items:
        if (inputs / item.rel).exists() or (inputs / item.rel).is_symlink():
            continue
        if (vendor / item.rel).is_file():
            continue
        if item.rel in REPACK and (vendor / "src" / REPACK[item.rel]).is_dir():
            continue
        if item.url:
            continue
        missing.append(item.rel)
    return missing


def _check(path: Path, item: Item, digest: str, size: int) -> None:
    if (item.size is not None and size != item.size) or digest != item.sha256:
        raise InputError(f"{path} does not match its pinned size and SHA-256")


def verify(path: Path, item: Item) -> None:
    if path.is_symlink() or not path.is_file():
        raise InputError(f"{path} must be a regular file")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    _check(path, item, digest.hexdigest(), path.stat().st_size)


def _install(payload: bytes, item: Item, destination: Path) -> None:
    digest = hashlib.sha256(payload).hexdigest()
    _check(destination, item, digest, len(payload))
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=destination.name + ".", dir=destination.parent
    )
    partial = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
        partial.chmod(0o644)
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)


def fetch(item: Item, inputs: Path, vendor: Path = VENDOR) -> str:
    """Make inputs/<rel> hold the pinned bytes; returns how it got there."""
    destination = inputs / item.rel
    if destination.exists() or destination.is_symlink():
        verify(destination, item)
        return "present"
    vendored = vendor / item.rel
    if vendored.is_file() and not vendored.is_symlink():
        _install(vendored.read_bytes(), item, destination)
        return "vendored"
    if item.rel in REPACK:
        source = vendor / "src" / REPACK[item.rel]
        if source.is_dir() and not source.is_symlink():
            executable = EXECUTABLE.get(REPACK[item.rel], frozenset())
            _install(repack(source, executable), item, destination)
            return "rebuilt"
    if item.url:
        try:
            source = urllib.request.urlopen(item.url, timeout=TIMEOUT)
        except OSError as error:
            raise InputError(f"cannot download {item.url}: {error}") from error
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(
            prefix=destination.name + ".", dir=destination.parent
        )
        partial = Path(name)
        limit = item.size if item.size is not None else UNPINNED_LIMIT
        try:
            digest, size = hashlib.sha256(), 0
            with source, os.fdopen(descriptor, "wb") as output:
                while chunk := source.read(1024 * 1024):
                    size += len(chunk)
                    if size > limit:
                        raise InputError(f"{item.rel} is larger than its pinned size")
                    digest.update(chunk)
                    output.write(chunk)
            _check(destination, item, digest.hexdigest(), size)
            partial.chmod(0o644)
            os.replace(partial, destination)
        finally:
            partial.unlink(missing_ok=True)
        return "downloaded"
    raise InputError(
        f"no vendored copy, rebuildable source or download URL for {item.rel}"
    )


def ensure_efi_manifest(inputs: Path, root: Path = ROOT) -> str:
    """The EFI recipe reads a copy of the manifest embedded in the application."""
    embedded = root / EFI_MANIFEST
    destination = inputs / "efi/efi-release.json"
    if destination.exists() or destination.is_symlink():
        if (
            destination.is_symlink()
            or destination.read_bytes() != embedded.read_bytes()
        ):
            raise InputError(f"{destination} differs from {EFI_MANIFEST}")
        return "present"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(embedded, destination)
    return "copied"


def main() -> int:
    inputs = build_input_directory(ROOT)
    items = plan()
    print(f"Build inputs: {inputs}")
    # Fail before downloading hundreds of MB that cannot complete the build.
    if missing := missing_inputs(items, inputs):
        print(
            f"fetch_build_inputs: not in {inputs} or {VENDOR} and not downloadable:\n  "
            + "\n  ".join(missing),
            file=sys.stderr,
        )
        return 1
    try:
        for item in items:
            how = fetch(item, inputs)
            print(f"  {how:<10} {item.rel}")
        print(f"  {ensure_efi_manifest(inputs):<10} efi/efi-release.json")
    except InputError as error:
        print(f"fetch_build_inputs: {error}", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"fetch_build_inputs: download failed: {error}", file=sys.stderr)
        return 1
    print(f"All {len(items) + 1} build inputs match their pins.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
