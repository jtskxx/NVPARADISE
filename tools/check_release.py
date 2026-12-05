#!/usr/bin/env python3
"""Check embedded release bytes and exercise informational commands only."""

import argparse
import configparser
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from email.parser import Parser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nvparadise import __version__
from nvparadise.files import sha256_file
from tools.build_executable import backend_archive_pins
from tools.package_files import (
    RUNTIME_LICENSES,
    application_sources,
)


def check(executable: Path) -> dict:
    executable = executable.resolve()
    with zipfile.ZipFile(executable) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise RuntimeError("duplicate release members")
        expected = {"__main__.py"}
        if (
            archive.read("__main__.py")
            != (ROOT / "nvparadise/__main__.py").read_bytes()
        ):
            raise RuntimeError("release launcher does not match current source")
        for path in application_sources(ROOT / "nvparadise"):
            name = path.relative_to(ROOT).as_posix()
            expected.add(name)
            if archive.read(name) != path.read_bytes():
                raise RuntimeError(f"release does not match current source: {name}")
        for directory, digests in (
            ("assets", backend_archive_pins()),
            ("licenses", RUNTIME_LICENSES),
        ):
            for filename, digest in digests.items():
                name = f"nvparadise/{directory}/{filename}"
                expected.add(name)
                if _member_digest(archive, name) != digest:
                    raise RuntimeError(f"damaged package input: {name}")
        manifests = {}
        for directory, files_prefix in (("_runtime", "files/"), ("_cmpunlocker", "")):
            prefix = f"nvparadise/{directory}/"
            manifest = json.loads(archive.read(prefix + "manifest.json"))
            expected.add(prefix + "manifest.json")
            for record in manifest["files"]:
                if record.get("mode") not in {0o644, 0o755}:
                    raise RuntimeError(f"unsupported embedded mode: {record['path']}")
                expected.add(prefix + files_prefix + record["path"])
                payload = archive.read(prefix + files_prefix + record["path"])
                if hashlib.sha256(payload).hexdigest() != record["sha256"]:
                    raise RuntimeError(f"damaged embedded asset: {record['path']}")
            identity = hashlib.sha256(
                "".join(
                    f"{record['path']}\0{record['sha256']}\0{record['mode']:o}\n"
                    for record in manifest["files"]
                ).encode()
            ).hexdigest()
            if identity != manifest["bundle_id"]:
                raise RuntimeError(f"invalid {directory} identity")
            manifests[directory] = {
                "bundle_id": identity,
                "files_checked": len(manifest["files"]),
            }
        from tools import efi_assets

        spec = json.loads(archive.read("nvparadise/assets/efi-release.json"))
        expected.add("nvparadise/assets/" + spec["runtime_archive"]["name"])
        actual = {name for name in names if not name.endswith("/")}
        if actual != expected:
            raise RuntimeError(
                f"release package inventory differs: {sorted(actual ^ expected)}"
            )
        with tempfile.TemporaryDirectory(prefix="nvparadise-efi-check-") as directory:
            path = Path(directory) / spec["runtime_archive"]["name"]
            with (
                archive.open("nvparadise/assets/" + path.name) as source,
                path.open("wb") as target,
            ):
                import shutil

                shutil.copyfileobj(source, target)
            efi_assets.verify_archive(path, spec)
        manifests["efi"] = {
            "sha256": spec["runtime_archive"]["sha256"],
            "files_checked": len(spec["files"]),
        }
    commands = (
        ("--version",),
        ("--help",),
        ("supported", "--all"),
        ("unlock", "--all", "--dry-run"),
        ("tensor", "status"),
        ("driver", "status"),
        ("cmp100", "status"),
        ("p2p", "status"),
        ("ecc", "status"),
        ("efi", "status"),
        ("qualify", "inspect"),
        ("libraries", "list"),
        ("links", "inspect"),
        ("pcie", "status"),
        ("overview",),
        ("workflow", "status"),
        ("overview", "--details"),
        ("workflow", "status", "--details"),
        ("tensor", "enable", "--help"),
        ("tensor", "disable", "--help"),
        ("tensor", "status", "--help"),
        ("workflow", "resume", "--help"),
        ("enable", "--help"),
        ("disable", "--help"),
        ("benchmark", "--help"),
        ("advanced", "--help"),
        ("advanced", "driver", "status"),
        ("advanced", "workflow", "status"),
        ("advanced", "tensor", "enable", "--help"),
    )
    results = []
    with tempfile.TemporaryDirectory(prefix="nvparadise-release-smoke-") as directory:
        # Prove the native launcher ignores hostile/unrelated Python environment
        # settings and does not depend on running from the source directory.
        (Path(directory) / "sitecustomize.py").write_text(
            "raise RuntimeError('injected user startup')\n"
        )
        env = {**os.environ, "PYTHONHOME": directory, "PYTHONPATH": directory}
        for args in commands:
            completed = subprocess.run(
                [str(executable), *args],
                cwd=directory,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"release smoke {' '.join(args)} failed: {completed.stderr[-1500:]}"
                )
            if args == ("--version",) and __version__ not in completed.stdout:
                raise RuntimeError("release version mismatch")
            results.append({"argv": list(args), "exit_code": completed.returncode})
    return {
        "version": __version__,
        "binary_sha256": sha256_file(executable),
        "embedded_manifests": manifests,
        "commands": results,
        "hardware_tests": False,
        "passed": True,
    }


def _package_members(archive: zipfile.ZipFile) -> dict[str, str]:
    members = {}
    for name in archive.namelist():
        if name.endswith("/"):
            continue
        normalized = re.sub(r"^[^/]+\.data/(?:purelib|platlib)/", "", name)
        if not normalized.startswith("nvparadise/"):
            continue
        if normalized in members:
            raise RuntimeError(f"duplicate package member: {normalized}")
        members[normalized] = name
    if not members:
        raise RuntimeError("archive contains no NVParadise package files")
    return members


def _member_digest(archive: zipfile.ZipFile, name: str) -> str:
    digest = hashlib.sha256()
    with archive.open(name) as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_wheel(wheel: Path, executable: Path) -> dict:
    """Require identical application and offline asset bytes in both formats."""
    with zipfile.ZipFile(executable) as native, zipfile.ZipFile(wheel) as installed:
        left, right = _package_members(native), _package_members(installed)
        if left.keys() != right.keys():
            raise RuntimeError(
                f"wheel package inventory differs: {sorted(left.keys() ^ right.keys())}"
            )
        for name in left:
            if _member_digest(native, left[name]) != _member_digest(
                installed, right[name]
            ):
                raise RuntimeError(f"wheel package bytes differ: {name}")
        metadata_names = [
            name
            for name in installed.namelist()
            if name.endswith(".dist-info/METADATA")
        ]
        if len(metadata_names) != 1:
            raise RuntimeError("wheel must contain exactly one package metadata record")
        metadata = Parser().parsestr(installed.read(metadata_names[0]).decode("utf-8"))
        if (
            metadata.get("Name") != "nvparadise"
            or metadata.get("Version") != __version__
        ):
            raise RuntimeError("wheel package name or version mismatch")
        info_prefix = metadata_names[0].removesuffix("METADATA")
        names = {name for name in installed.namelist() if not name.endswith("/")}
        unexpected = (
            names
            - set(right.values())
            - {name for name in names if name.startswith(info_prefix)}
        )
        if unexpected:
            raise RuntimeError(f"wheel contains unrelated files: {sorted(unexpected)}")
        if any(name.startswith(info_prefix + "licenses/") for name in names):
            raise RuntimeError("wheel contains unexpected license material")

        try:
            wheel_info = Parser().parsestr(
                installed.read(info_prefix + "WHEEL").decode("utf-8")
            )
            entry_points = configparser.ConfigParser(interpolation=None)
            entry_points.read_string(
                installed.read(info_prefix + "entry_points.txt").decode("utf-8")
            )
        except (KeyError, UnicodeDecodeError, configparser.Error) as error:
            raise RuntimeError(
                "wheel installation metadata is missing or malformed"
            ) from error
        if (
            wheel_info.get_all("Tag") != ["py3-none-linux_x86_64"]
            or wheel_info.get("Root-Is-Purelib") != "false"
        ):
            raise RuntimeError("wheel must declare the Linux x86_64 runtime platform")
        if (
            entry_points.get("console_scripts", "nvparadise", fallback=None)
            != "nvparadise.cli:main"
        ):
            raise RuntimeError("wheel nvparadise console entry point is invalid")
    return {
        "file": wheel.name,
        "package_files_checked": len(left),
        "sha256": sha256_file(wheel),
        "passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, default=ROOT / "dist/nvparadise")
    parser.add_argument(
        "--wheel", type=Path, help="also verify wheel parity with the native release"
    )
    args = parser.parse_args()
    result = check(args.executable)
    if args.wheel:
        result["wheel"] = check_wheel(args.wheel, args.executable)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
