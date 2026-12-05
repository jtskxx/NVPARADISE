#!/usr/bin/env python3
"""Reproduce or verify the small, pinned runtime input archives offline."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nvparadise.bundle import _normal_name
from nvparadise.constants import CORE_ASSETS, HELPER_ASSETS, RuntimeAsset
from nvparadise.files import sha256_file as sha256


@dataclass(frozen=True)
class Notice:
    member: str
    destination: str
    size: int
    sha256: str


@dataclass(frozen=True)
class Source:
    name: str
    size: int
    sha256: str
    assets: tuple[RuntimeAsset, ...]
    notices: tuple[Notice, ...]


SOURCES = {
    "core": Source(
        "nvparadise-core.tar.gz",
        746_018_944,
        "90f1a5b3a9f27d6e7f33cbfe730d0c4af4c7eecd0b9430e147d04d28c2fa28cf",
        CORE_ASSETS,
        (
            Notice(
                "LICENSE",
                "LICENSE",
                18_092,
                "8177f97513213526df2cf6184d8ff986c675afb514d4e68a404010521b880643",
            ),
            Notice(
                "CREDITS.md",
                "provenance/original-CREDITS.md",
                135,
                "566f259a432e42bb4d27ff145b481c469f091a54a6e8af3d176e88347779d657",
            ),
        ),
    ),
    "helper": Source(
        "nvparadise-helper.tar.gz",
        340_509,
        "38f0c32333c39fd361c9e29a0e975859a44904c38585059540d7f3af21a540a5",
        HELPER_ASSETS,
        (
            Notice(
                "pkg-120sm-unlock/README.md",
                "provenance/original-README.md",
                7_434,
                "1cde2bebd58f42bfd13a980a4e144b79d3a4c46cbf47f9d0b506cbe909848e87",
            ),
            Notice(
                "pkg-120sm-unlock/MANIFEST.md5",
                "provenance/original-MANIFEST.md5",
                423,
                "41962facaaa6baad39c94db4995884e9cfa7d7b4844a5521892d890a91a48074",
            ),
        ),
    ),
}


def asset_name(asset: RuntimeAsset) -> str:
    suffix = ".bin" if asset.destination.endswith(".bin") else ".py"
    directory = "firmware" if suffix == ".bin" else "sources"
    return f"{directory}/{asset.key}{suffix}"


def collect(source: Path, spec: Source) -> dict[str, tuple[bytes, int]]:
    """Select only individually pinned assets and their original notices."""
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"original input must be a regular file: {source}")
    if source.stat().st_size != spec.size or sha256(source) != spec.sha256:
        raise ValueError(f"original input identity mismatch: {source}")
    assets = {(asset.size, asset.sha256): asset for asset in spec.assets}
    notices = {notice.member: notice for notice in spec.notices}
    sizes = {asset.size for asset in spec.assets}
    files: dict[str, tuple[bytes, int]] = {}
    with tarfile.open(source, "r:gz") as archive:
        for member in archive:
            name = _normal_name(member.name)
            notice = notices.get(name)
            if notice is None and member.size not in sizes:
                continue
            if not member.isfile():
                if notice is not None:
                    raise ValueError(f"notice is not a regular file: {name}")
                continue
            if notice is not None and member.size != notice.size:
                raise ValueError(f"notice size mismatch: {name}")
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"unreadable original member: {name}")
            payload = stream.read(member.size + 1)
            digest = hashlib.sha256(payload).hexdigest()
            if len(payload) != member.size:
                raise ValueError(f"original member size mismatch: {name}")
            if notice is not None:
                if digest != notice.sha256:
                    raise ValueError(f"notice identity mismatch: {name}")
                destination, mode = notice.destination, 0o644
            else:
                asset = assets.get((len(payload), digest))
                if asset is None:
                    continue
                destination, mode = asset_name(asset), asset.mode
            if destination in files:
                raise ValueError(f"duplicate selected member: {destination}")
            files[destination] = payload, mode
    expected = {asset_name(asset) for asset in spec.assets}
    expected.update(notice.destination for notice in spec.notices)
    if set(files) != expected:
        raise ValueError(
            f"missing selected members: {', '.join(sorted(expected - set(files)))}"
        )
    return files


def verify(path: Path, spec: Source) -> None:
    expected = {
        asset_name(asset): (asset.size, asset.sha256, asset.mode)
        for asset in spec.assets
    }
    expected.update(
        {
            notice.destination: (notice.size, notice.sha256, 0o644)
            for notice in spec.notices
        }
    )
    seen = set()
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            if not member.isfile() or member.name in seen:
                raise ValueError(
                    "curated archive contains a duplicate or non-regular member"
                )
            if member.name not in expected:
                raise ValueError(f"unexpected curated member: {member.name}")
            if member.size > 64 * 1024 or member.uid or member.gid or member.mtime:
                raise ValueError(f"unexpected curated member metadata: {member.name}")
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError(f"unreadable curated member: {member.name}")
            payload = stream.read(member.size + 1)
            seen.add(member.name)
            identity = (len(payload), hashlib.sha256(payload).hexdigest(), member.mode)
            if identity != expected[member.name]:
                raise ValueError(f"curated member identity mismatch: {member.name}")
    if seen != expected.keys():
        raise ValueError("curated archive is missing required members")


def curate(source: Path, output: Path, spec: Source) -> None:
    """Publish a deterministic archive without changing or overwriting inputs."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output already exists: {output}")
    files = collect(source, spec)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".nvparadise-curate-", dir=output.parent
    ) as directory:
        staged = Path(directory) / output.name
        with (
            staged.open("wb") as raw,
            gzip.GzipFile(
                filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9
            ) as compressed,
        ):
            with tarfile.open(
                fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT
            ) as archive:
                for name, (payload, mode) in sorted(files.items()):
                    member = tarfile.TarInfo(name)
                    member.size, member.mode = len(payload), mode
                    archive.addfile(member, io.BytesIO(payload))
        verify(staged, spec)
        os.link(staged, output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", type=Path, help="verify curated archives in this directory"
    )
    parser.add_argument(
        "--originals",
        type=Path,
        help="directory containing the pinned original archives",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="destination directory; existing archives are never overwritten",
    )
    args = parser.parse_args()
    if args.verify is not None:
        if args.originals is not None or args.output is not None:
            parser.error("--verify cannot be combined with --originals or --output")
        for spec in SOURCES.values():
            path = args.verify / spec.name
            verify(path, spec)
            print(f"Verified {path.name}: {sha256(path)} ({path.stat().st_size} bytes)")
    else:
        if args.originals is None or args.output is None:
            parser.error("use --verify DIR or --originals DIR --output DIR")
        for spec in SOURCES.values():
            if (args.output / spec.name).exists() or (
                args.output / spec.name
            ).is_symlink():
                parser.error(f"output already exists: {args.output / spec.name}")
        for spec in SOURCES.values():
            path = args.output / spec.name
            curate(args.originals / spec.name, path, spec)
            print(f"Created {path.name}: {sha256(path)} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
