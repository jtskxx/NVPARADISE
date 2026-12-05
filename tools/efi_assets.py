#!/usr/bin/env python3
"""Recreate the pinned local EFI package without installing or touching hardware.

Run with Python 3.10+ on Linux x86_64. Inputs live under efi/inputs/ in the
pinned build input directory. --download fetches missing exact pinned inputs only.
The only executed upstream program is the SHA256-pinned host asset generator;
BOOTX64.EFI and driver installers are never executed.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from nvparadise.files import build_input_directory

ROOT = build_input_directory(PROJECT) / "efi"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def verify(path: Path, record: dict) -> None:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Expected a regular input file: {path}")
    if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
        raise ValueError(f"Pinned bytes/SHA256 mismatch: {path}")


def get_input(record: dict, download: bool) -> Path:
    path = ROOT / "inputs" / record["name"]
    if not path.exists() and download:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
        temp_path = Path(temp)
        try:
            with (
                os.fdopen(fd, "wb") as output,
                urllib.request.urlopen(record["url"], timeout=120) as response,
            ):
                total = 0
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > record["bytes"]:
                        raise ValueError(
                            f"Input exceeds pinned length: {record['name']}"
                        )
                    output.write(chunk)
            verify(temp_path, record)
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
    if not path.exists():
        raise ValueError(
            f"Missing {path}; provide the exact pinned input or pass --download"
        )
    verify(path, record)
    return path


def verify_archive(path: Path, manifest: dict) -> None:
    verify(path, manifest["runtime_archive"])
    seen = set()
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            if (
                not member.isfile()
                or member.name in seen
                or member.name not in manifest["files"]
            ):
                raise ValueError(
                    f"Unexpected/duplicate/non-regular archive member: {member.name}"
                )
            seen.add(member.name)
            record = manifest["files"][member.name]
            if member.size != record["bytes"]:
                raise ValueError(f"Incorrect member size: {member.name}")
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"Unreadable member: {member.name}")
            value = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                value.update(chunk)
            if value.hexdigest() != record["sha256"]:
                raise ValueError(f"Incorrect member SHA256: {member.name}")
    if seen != set(manifest["files"]):
        raise ValueError("Runtime archive is missing required files")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing hash-pinned upstream inputs",
    )
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--output", type=Path, help="New output archive (refuses overwriting)"
    )
    options.add_argument(
        "--verify",
        type=Path,
        help="Verify an existing runtime archive without generation",
    )
    args = parser.parse_args()
    manifest = json.loads((ROOT / "efi-release.json").read_text())
    if args.verify:
        verify_archive(args.verify, manifest)
        print(f"Verified {args.verify}: {len(manifest['files'])} pinned regular files")
        return 0
    if platform.system() != "Linux" or platform.machine().lower() not in (
        "x86_64",
        "amd64",
    ):
        parser.error(
            "The pinned host generator requires Linux x86_64; this does not execute EFI"
        )
    output = args.output or ROOT / manifest["runtime_archive"]["name"]
    if output.exists() or output.is_symlink():
        parser.error(f"Output already exists: {output}; choose a new --output path")
    output.parent.mkdir(parents=True, exist_ok=True)
    source = get_input(manifest["source_archive"], args.download)
    release = get_input(manifest["archive"], args.download)
    inputs = {
        item["name"]: get_input(item, args.download)
        for item in manifest["firmware_inputs"]
    }
    with tempfile.TemporaryDirectory(prefix="nvparadise-efi-") as work_name:
        work = Path(work_name)
        generated = work / "generated"
        generated.mkdir()
        generator = work / "assets"
        with zipfile.ZipFile(release) as z:
            for name, path, record in [
                (manifest["generator"]["member"], generator, manifest["generator"]),
                (
                    manifest["loader"]["member"],
                    work / "BOOTX64.EFI",
                    manifest["loader"],
                ),
            ]:
                matches = [item for item in z.infolist() if item.filename == name]
                if len(matches) != 1 or matches[0].file_size != record["bytes"]:
                    raise ValueError(
                        f"Missing/duplicate/incorrect release member: {name}"
                    )
                path.write_bytes(z.read(matches[0]))
                verify(path, record)
        generator.chmod(0o700)
        source_input = inputs["NVIDIA-kernel-module-source-610.43.03.tar.xz"]
        commands = [
            ["fw", inputs["nvidia-utils-610.43.03-1-x86_64.pkg.tar.zst"], generated],
            ["extract", source_input, generated],
            ["extract-ad102", source_input, generated],
            ["extract-tu10x", source_input, generated],
            ["extract-scrub", source_input, generated],
            ["slice-proven-rm-boot", inputs["gsp_rm_boot_dbg.bin"], generated],
            ["generate", generated / "v67-ga102-four-plm.bin"],
            ["generate-ad102", generated / "v67-ad102-four-plm.bin"],
            ["generate-tu10x", generated / "v67-tu10x-four-plm.bin"],
            ["gsp-sections", generated / "gsp_ga10x.bin", generated],
            ["gsp-sections", generated / "gsp_tu10x.bin", generated],
        ]
        for command in commands:
            subprocess.run(
                [str(generator), *(str(value) for value in command)],
                check=True,
                cwd=work,
            )
        paths = {}
        for name, record in manifest["files"].items():
            if name == manifest["loader"]["path"]:
                path = work / "BOOTX64.EFI"
            elif name.startswith("licenses/"):
                path = ROOT / name
            elif name == "sources/" + source.name:
                path = source
            else:
                derived_name = name
                if name.startswith(("fwimage_", "fwsignature_")):
                    derived_name = name.replace("ga102", "ga10x").replace(
                        "ad102", "ad10x"
                    )
                path = generated / derived_name
            verify(path, record)
            paths[name] = path
        fd, temp = tempfile.mkstemp(prefix=output.name + ".", dir=output.parent)
        temp_path = Path(temp)
        try:
            with (
                os.fdopen(fd, "wb") as raw,
                gzip.GzipFile(
                    filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9
                ) as gz,
                tarfile.open(
                    fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT
                ) as archive,
            ):
                for name, path in sorted(paths.items()):
                    info = tarfile.TarInfo(name)
                    info.size = path.stat().st_size
                    info.mode = 0o644
                    info.mtime = 0
                    with path.open("rb") as stream:
                        archive.addfile(info, stream)
            verify_archive(temp_path, manifest)
            # Atomic no-overwrite publish. Removing the private temporary name
            # leaves an ordinary final regular file with one link.
            os.link(temp_path, output)
        finally:
            temp_path.unlink(missing_ok=True)
    print(f"Created verified local boot-media input: {output}")
    print(f"SHA256 {manifest['runtime_archive']['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
