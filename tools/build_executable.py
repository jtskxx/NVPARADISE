#!/usr/bin/env python3
"""Build the dependency-free, single-file NVParadise executable."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nvparadise.bundle import (
    EMBEDDED_RUNTIME_SCHEMA,
    _brand_helper,
    _brand_plan,
    _derive_applier,
    _expected_runtime_modes,
    _instrument_sm_probe,
    _read_assets,
)
from nvparadise.constants import (
    CORE_ASSETS,
    CORE_BUNDLE_SHA256,
    CORE_BUNDLE_SIZE,
    HELPER_ASSETS,
    HELPER_BUNDLE_SHA256,
    HELPER_BUNDLE_SIZE,
    LOCAL_RUNTIME_ASSETS,
    TARGETS,
)
from nvparadise.files import (
    atomic_write,
    atomic_write_text,
    build_input_directory,
)
from nvparadise.files import (
    sha256_file as _sha256_file,
)
from tools.package_files import (
    RUNTIME_LICENSES,
    application_sources,
    pinned_input_files,
)

DIST = ROOT / "dist"
TARGET = DIST / "nvparadise"
BUILD_INPUTS = build_input_directory(ROOT)
CMP_UPSTREAM_REPOSITORY = "https://github.com/amoghmunikote/cmpunlocker"


def _cmp_upstream_metadata() -> dict[str, str]:
    """Read the driver revision recorded for installed bundles."""
    metadata = json.loads((ROOT / "driver/manifest.json").read_text())["upstream"]
    revision, tag, remote = (
        metadata.get("revision", ""),
        metadata.get("tag", ""),
        metadata.get("repository", ""),
    )
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise RuntimeError(f"invalid cmpunlocker upstream revision: {revision!r}")
    if not re.fullmatch(r"v[0-9]+(?:\.[0-9]+)+", tag):
        raise RuntimeError(f"invalid cmpunlocker upstream tag: {tag!r}")
    if remote != CMP_UPSTREAM_REPOSITORY:
        raise RuntimeError(
            f"cmpunlocker origin is {remote!r}, expected {CMP_UPSTREAM_REPOSITORY!r}"
        )
    return {
        "schema": "nvparadise.cmpunlocker-upstream.v1",
        "repository": CMP_UPSTREAM_REPOSITORY,
        "tag": tag,
        "revision": revision,
    }


def _recovery_source_bundle() -> Path:
    """Require the curated, pinned core source input."""
    candidate = BUILD_INPUTS / "nvparadise-core.tar.gz"
    if candidate.is_file() and candidate.stat().st_size == CORE_BUNDLE_SIZE:
        if _sha256_file(candidate) == CORE_BUNDLE_SHA256:
            return candidate
    raise RuntimeError(
        f"{candidate} is missing or failed SHA-256 validation; use the complete source archive"
    )


def _helper_source_bundle() -> Path:
    """Require the pinned helper input."""
    candidate = BUILD_INPUTS / "nvparadise-helper.tar.gz"
    if candidate.is_file() and candidate.stat().st_size == HELPER_BUNDLE_SIZE:
        if _sha256_file(candidate) == HELPER_BUNDLE_SHA256:
            return candidate
    raise RuntimeError(
        f"{candidate} is missing or failed SHA-256 validation; use the complete source archive"
    )


def backend_archive_pins() -> dict[str, str]:
    from nvparadise import cmp100, tensor

    return {
        backend.SOURCE_NAME: backend.SOURCE_SHA256
        for backend in (tensor, *tensor.BACKEND_ADAPTERS.values(), cmp100)
    }


def backend_source_files(input_root: Path) -> dict[Path, str]:
    """Pair original input paths with the digests required in release artifacts."""
    return pinned_input_files(input_root / "backend-sources", backend_archive_pins())


def stage_pinned_inputs(stage: Path) -> None:
    groups = {
        "assets": backend_source_files(BUILD_INPUTS),
        "licenses": pinned_input_files(BUILD_INPUTS / "licenses", RUNTIME_LICENSES),
    }
    for directory, sources in groups.items():
        for source, digest in sources.items():
            payload = source.read_bytes()
            if hashlib.sha256(payload).hexdigest() != digest:
                raise RuntimeError(f"build input checksum mismatch: {source}")
            atomic_write(stage / "nvparadise" / directory / source.name, payload)


def stage_runtime(stage: Path) -> None:
    """Embed the complete branded runtime so release hosts need no sidecar archive."""
    core_payloads = _read_assets(_recovery_source_bundle(), CORE_ASSETS)
    helper_payloads = _read_assets(_helper_source_bundle(), HELPER_ASSETS)
    payloads: dict[str, tuple[bytes, int]] = {}

    for asset in (*CORE_ASSETS, *HELPER_ASSETS):
        if not asset.install:
            continue
        source = core_payloads if asset in CORE_ASSETS else helper_payloads
        payload = source[asset.key]
        if asset.destination.endswith("_plan.py"):
            target = int(asset.key.removeprefix("sm").removesuffix("-plan"))
            payload = _brand_plan(payload, target)
        elif asset.key == "refire-helper":
            payload = _brand_helper(payload)
        elif asset.key == "sm-probe":
            payload = _instrument_sm_probe(payload)
        payloads[asset.destination] = (payload, asset.mode)

    template = core_payloads["topology-template"]
    for target, profile in TARGETS.items():
        payloads[profile.applier] = (_derive_applier(template, target), 0o755)

    for source_name, destination, mode in LOCAL_RUNTIME_ASSETS:
        payloads[destination] = ((ROOT / "nvparadise" / source_name).read_bytes(), mode)

    expected_modes = _expected_runtime_modes()
    if set(payloads) != set(expected_modes):
        raise RuntimeError(
            "embedded runtime asset set differs from the application contract"
        )

    destination = stage / "nvparadise/_runtime"
    files_root = destination / "files"
    records = []
    for path_value in sorted(payloads):
        payload, mode = payloads[path_value]
        if mode != expected_modes[path_value]:
            raise RuntimeError(f"embedded runtime mode differs for {path_value}")
        output = files_root / path_value
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(payload)
        output.chmod(mode)
        records.append(
            {
                "path": path_value,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "mode": mode,
            }
        )

    identity = hashlib.sha256(
        "".join(
            f"{entry['path']}\0{entry['sha256']}\0{entry['mode']:o}\n"
            for entry in records
        ).encode()
    ).hexdigest()
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "manifest.json").write_text(
        json.dumps(
            {
                "schema": EMBEDDED_RUNTIME_SCHEMA,
                "bundle_id": identity,
                "files": records,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def stage_cmpunlocker(stage: Path) -> None:
    """Embed the maintained patches AND full pinned NVIDIA source archives."""
    from nvparadise.cmp_driver import load_source, manager_source_names

    spec = load_source(ROOT)
    destination = stage / "nvparadise/_cmpunlocker"
    destination.mkdir(parents=True)
    # The validated driver manifest owns the complete maintained source tree.
    for name in ("manifest.json", *spec["files"]):
        target = destination / "driver" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "driver" / name, target)
    # Installer/rebuild fixes must change the bundle identity too, so existing
    # hosts do not mistake a newly maintained build for their older installation.
    (destination / "manager-sources").mkdir()
    for name in manager_source_names():
        target = destination / "manager-sources" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "nvparadise" / name, target)
    (destination / "sources").mkdir()
    for version, record in spec["sources"].items():
        archive = BUILD_INPUTS / "nvidia" / record["file"]
        if _sha256_file(archive) != record["sha256"]:
            raise RuntimeError(f"pinned NVIDIA source checksum mismatch: {version}")
        shutil.copy2(archive, destination / "sources" / archive.name)
    upstream = _cmp_upstream_metadata()
    (destination / ".nvparadise-upstream.json").write_text(
        json.dumps(upstream, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    entries = []
    for path in sorted(item for item in destination.rglob("*") if item.is_file()):
        # The runtime accepts only 0644/0755. Do not inherit the builder's umask
        # or the checkout's modes, which also keeps bundle_id reproducible.
        path.chmod(0o755 if path.stat().st_mode & 0o111 else 0o644)
        relative = path.relative_to(destination).as_posix()
        entries.append(
            {
                "path": relative,
                "sha256": _sha256_file(path),
                "mode": path.stat().st_mode & 0o777,
            }
        )
    identity = hashlib.sha256(
        "".join(
            f"{entry['path']}\0{entry['sha256']}\0{entry['mode']:o}\n"
            for entry in entries
        ).encode()
    ).hexdigest()
    (destination / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "nvparadise.embedded-cmpunlocker.v1",
                "bundle_id": identity,
                "nvparadise_source_sha256": CORE_BUNDLE_SHA256,
                "recovery_driver_versions": sorted(spec["sources"]),
                "maintainer": "NVParadise",
                "driver_release": spec["release"],
                "p2p_upstream": spec["p2p_upstream"],
                "ecc_upstream": spec["ecc_upstream"],
                "upstream": upstream,
                "files": entries,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def clean_package_build(stage: Path) -> None:
    """Discard obsolete package files before setuptools reuses its build tree."""
    destination = stage / "nvparadise"
    source = (ROOT / "nvparadise").resolve()
    resolved = destination.resolve()
    if (
        destination.is_symlink()
        or resolved == source
        or source in resolved.parents
        or resolved in source.parents
    ):
        raise RuntimeError(
            "package build destination overlaps or links to application sources"
        )
    if destination.exists():
        shutil.rmtree(destination)


def stage_package_artifacts(stage: Path) -> None:
    """Use the same validated runtime and driver inputs in native and wheel builds."""
    from nvparadise import cmp100, userspace
    from nvparadise.tensor import source_members

    for backend in ("ampere", "ada", "ad103", "turing", "mobile"):
        source_members(backend)
    cmp100.source_members()
    userspace.catalog()  # Validate the pinned recipe asset before packaging.
    stage_pinned_inputs(stage)
    stage_runtime(stage)
    stage_cmpunlocker(stage)
    stage_efi(stage)


def stage_efi(stage: Path) -> None:
    """Embed locally generated, pinned EFI files; never run the EFI loader."""
    from tools import efi_assets

    source = BUILD_INPUTS / "efi/efi-release.json"
    embedded = ROOT / "nvparadise/assets/efi-release.json"
    if source.read_bytes() != embedded.read_bytes():
        raise RuntimeError("EFI source and embedded manifests differ")
    spec = json.loads(source.read_text())
    archive = source.parent / spec["runtime_archive"]["name"]
    if not archive.exists():
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/efi_assets.py"),
                "--output",
                str(archive),
            ],
            check=True,
        )
    efi_assets.verify_archive(archive, spec)
    destination = stage / "nvparadise/assets"
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(embedded, destination / embedded.name)
    packaged_archive = destination / archive.name
    shutil.copy2(archive, packaged_archive)
    # A freshly generated archive may retain mkstemp's private mode. Normalize
    # only the packaged copy so cached and rebuilt inputs produce the same ZIP.
    packaged_archive.chmod(0o644)


def write_application_archive(stage: Path, output: Path) -> None:
    """Stable timestamps/order make identical sources produce identical payloads."""
    with zipfile.ZipFile(
        output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for path in sorted(stage.rglob("*")):
            if path.is_symlink():
                raise RuntimeError(f"linked application asset: {path}")
            if not path.is_file():
                continue
            info = zipfile.ZipInfo(
                path.relative_to(stage).as_posix(), (1980, 1, 1, 0, 0, 0)
            )
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = (0o100000 | (path.stat().st_mode & 0o777)) << 16
            with path.open("rb") as source, archive.open(info, "w") as destination:
                shutil.copyfileobj(source, destination)


def main() -> int:
    compiler = shutil.which("musl-gcc")
    if compiler is None:
        raise RuntimeError("install musl-tools to build the portable static launcher")
    DIST.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nvparadise-build-") as temporary:
        workspace = Path(temporary)
        stage = workspace / "app"
        for source in application_sources(ROOT / "nvparadise"):
            target = stage / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        stage_package_artifacts(stage)
        shutil.copy2(ROOT / "nvparadise/__main__.py", stage / "__main__.py")
        payload = workspace / "nvparadise.pyz"
        write_application_archive(stage, payload)
        launcher = workspace / "nvparadise-launcher"
        subprocess.run(
            [
                compiler,
                "-static",
                "-std=c11",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-o",
                str(launcher),
                str(ROOT / "tools/native_launcher.c"),
            ],
            check=True,
        )
        atomic_write(TARGET, launcher.read_bytes() + payload.read_bytes(), mode=0o755)
    digest = _sha256_file(TARGET)
    checksum = DIST / "nvparadise.sha256"
    atomic_write_text(checksum, f"{digest}  dist/{TARGET.name}\n")
    print(f"built {TARGET} ({TARGET.stat().st_size} bytes, native ELF launcher)")
    print(f"sha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
