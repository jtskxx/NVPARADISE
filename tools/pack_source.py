#!/usr/bin/env python3
"""Create a source release, including its pinned build inputs."""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nvparadise import __version__, cmp_driver
from nvparadise.constants import CORE_BUNDLE_SHA256, HELPER_BUNDLE_SHA256
from nvparadise.files import build_input_directory
from nvparadise.files import sha256_file as sha256
from tools.build_executable import ROOT, _cmp_upstream_metadata, backend_archive_pins
from tools.package_files import RUNTIME_LICENSES, application_sources

PROJECT_FILES = {
    "Makefile",
    "build.sh",
    "pyproject.toml",
    "setup.py",
    "tools/build_executable.py",
    "tools/check_release.py",
    "tools/curate_build_inputs.py",
    "tools/driver_sources.py",
    "tools/efi_assets.py",
    "tools/fetch_build_inputs.py",
    "tools/native_launcher.c",
    "tools/pack_source.py",
    "tools/package_files.py",
}
MANIFEST = "SOURCE_MANIFEST.sha256"


def project_source_files(root: Path, driver_files: dict[str, str]):
    """Export known project content; unrelated workspace files stay local."""
    tools = root / "tools"
    if tools.is_symlink():
        raise RuntimeError(f"source release requires a regular directory: {tools}")
    for name in sorted(PROJECT_FILES):
        path = root / name
        if path.is_symlink():
            raise RuntimeError(f"source release requires a regular file: {path}")
        if path.is_file():
            yield Path(name), path
        elif name.startswith("tools/"):
            raise RuntimeError(f"missing build tool: {path}")
    for path in application_sources(root / "nvparadise"):
        yield path.relative_to(root), path
    for name in ("manifest.json", *driver_files):
        relative = Path("driver") / name
        path = root / relative
        if path.is_symlink() or any(
            (root / parent).is_symlink() for parent in relative.parents
        ):
            raise RuntimeError(f"linked driver source path: {path}")
        yield relative, path


def offline_input_files(
    project: Path, input_root: Path, driver: dict, *, require_all: bool
):
    """Select original build inputs from the release inventories in the project."""
    efi_manifest = project / "nvparadise/assets/efi-release.json"
    efi = json.loads(efi_manifest.read_bytes())
    pins = {
        "README.md": None,
        "nvparadise-core.tar.gz": CORE_BUNDLE_SHA256,
        "nvparadise-helper.tar.gz": HELPER_BUNDLE_SHA256,
        "efi/README.md": None,
        "efi/efi-release.json": sha256(efi_manifest),
        "efi/inputs/SHA256SUMS.txt": None,
    }
    for name, digest in backend_archive_pins().items():
        pins[f"backend-sources/{name}"] = digest
    for name, digest in RUNTIME_LICENSES.items():
        pins[f"licenses/{name}"] = digest
    for source in driver["sources"].values():
        pins["nvidia/" + source["file"]] = source["sha256"]
    for source in (efi["archive"], efi["source_archive"], *efi["firmware_inputs"]):
        pins["efi/inputs/" + source["name"]] = source["sha256"]
    for name, record in efi["files"].items():
        if name.startswith("licenses/"):
            pins["efi/" + name] = record["sha256"]

    for name, digest in pins.items():
        relative = Path(name)
        path = input_root / relative
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"invalid build input path: {name}")
        if path.is_symlink() or any(
            (input_root / parent).is_symlink() for parent in relative.parents
        ):
            raise RuntimeError(f"linked build input: {path}")
        if not require_all and not path.exists():
            continue
        if not path.is_file():
            raise RuntimeError(f"missing build input: {path}")
        if digest is not None and sha256(path) != digest:
            raise RuntimeError(f"build input checksum mismatch: {path}")
        yield Path("build-inputs") / relative, path, digest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    # The archive must live outside the project tree it packs.
    default = ROOT.parent / (
        f"NVParadise-v{__version__}-source-"
        + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
        + ".tar.gz"
    )
    parser.add_argument("--output", type=Path, default=default)
    args = parser.parse_args()
    from nvparadise.tensor import source_members

    for backend in ("ampere", "ada", "ad103", "turing", "mobile"):
        source_members(backend)
    from nvparadise import cmp100

    cmp100.source_members()
    from nvparadise import userspace

    userspace.catalog()
    output = args.output.resolve()
    if output == ROOT or ROOT in output.parents:
        parser.error("write the source archive outside the project directory")
    checksum = output.with_name(output.name + ".sha256")
    if output.exists() or checksum.exists():
        parser.error("output or checksum already exists; choose another --output path")

    upstream = _cmp_upstream_metadata()
    driver = cmp_driver.load_source(ROOT)
    files = dict(project_source_files(ROOT, driver["files"]))
    input_pins = {}
    for name, path, digest in offline_input_files(
        ROOT, build_input_directory(ROOT), driver, require_all=True
    ):
        files[name] = path
        if digest is not None:
            input_pins[name] = digest
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = []
    print(f"Packing {len(files)} files; cmpunlocker {upstream['revision']}", flush=True)
    # A failed pack must not leave a truncated file under the release name.
    with tempfile.TemporaryDirectory(
        prefix=".nvparadise-pack-", dir=output.parent
    ) as directory:
        staged = Path(directory) / output.name
        with tarfile.open(staged, "x:gz", compresslevel=1) as archive:
            for name, path in sorted(files.items()):
                digest = sha256(path)
                if name in input_pins and digest != input_pins[name]:
                    raise RuntimeError(f"build input checksum mismatch: {path}")
                info = archive.gettarinfo(str(path), arcname=f"NVParadise/{name}")
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                with path.open("rb") as stream:
                    archive.addfile(info, stream)
                if sha256(path) != digest:
                    raise RuntimeError(f"source changed while packing: {path}")
                manifest.append(f"{digest}  {name}\n")
            payload = "".join(manifest).encode("utf-8")
            info = tarfile.TarInfo(f"NVParadise/{MANIFEST}")
            info.size = len(payload)
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(payload))
        digest = sha256(staged)
        staged_checksum = Path(directory) / checksum.name
        staged_checksum.write_text(f"{digest}  {output.name}\n", encoding="ascii")
        # link() publishes the complete file without overwriting another pack.
        os.link(staged, output)
        try:
            os.link(staged_checksum, checksum)
        except BaseException:
            output.unlink()
            raise
    print(f"Created {output} ({output.stat().st_size:,} bytes)")
    print(f"Checksum {checksum}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
