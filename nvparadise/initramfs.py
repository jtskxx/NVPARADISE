"""Verify rebuilt boot-image contents before publishing a successful state."""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path, PurePosixPath

from .files import sha256_file
from .host import HostError, run


def image_paths(root: Path, name: str) -> list[Path]:
    """Accept merged-/usr layouts, but never follow a link outside the image."""
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise HostError(f"invalid boot-image path: {name}")
    names = {name}
    if name.startswith("lib/"):
        names.add("usr/" + name)
    elif name.startswith("usr/lib/"):
        names.add(name.removeprefix("usr/"))
    found = []
    base = root.resolve()
    for candidate in sorted(names):
        path = root / candidate
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError) as error:
            raise HostError(f"invalid link in boot image: {candidate}") from error
        if base not in resolved.parents:
            raise HostError(
                f"boot-image link escapes extraction directory: {candidate}"
            )
        if path.is_symlink() and not path.exists():
            raise HostError(f"broken boot-image link: {candidate}")
        if path.exists():
            if not path.is_file():
                raise HostError(f"boot-image entry is not a regular file: {candidate}")
            found.append(path)
    return found


def verify(
    kernel: str,
    expected: dict[str, str],
    *,
    executable: tuple[str, ...] = (),
    absent: tuple[str, ...] = (),
    contains: dict[str, bytes] | None = None,
    forbidden: dict[str, bytes] | None = None,
    modules: dict[str, str | None] | None = None,
    symlinks: dict[str, str] | None = None,
) -> None:
    image = Path("/boot") / f"initrd.img-{kernel}"
    with tempfile.TemporaryDirectory(prefix="nvparadise-initrd-") as temporary:
        destination = Path(temporary) / "image"
        run(["unmkinitramfs", str(image), str(destination)], timeout=180)
        # Images with an early microcode archive use a separate main directory.
        root = destination / "main" if (destination / "main").is_dir() else destination
        if not image_paths(root, "init"):
            raise HostError(f"boot image for {kernel} has no init program")
        for name, target in (symlinks or {}).items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise HostError(f"invalid boot-image link path: {name}")
            path = root / name
            if root.resolve() not in path.parent.resolve().parents:
                raise HostError(f"boot-image link parent escapes extraction: {name}")
            if not path.is_symlink() or os.readlink(path) != target:
                raise HostError(
                    f"boot image for {kernel} has a missing or changed symbolic link: {name}"
                )
        for name, digest in expected.items():
            entries = image_paths(root, name)
            if not entries or any(sha256_file(path) != digest for path in entries):
                raise HostError(
                    f"boot image for {kernel} has missing or stale contents: {name}"
                )
        for name in executable:
            entries = image_paths(root, name)
            if not entries or any(
                not path.stat().st_mode & stat.S_IXUSR for path in entries
            ):
                raise HostError(
                    f"boot image for {kernel} has a non-executable loader: {name}"
                )
        for name in absent:
            if image_paths(root, name):
                raise HostError(
                    f"boot image for {kernel} still contains disabled loader: {name}"
                )
        for name, marker in (contains or {}).items():
            entries = image_paths(root, name)
            if not entries or any(marker not in path.read_bytes() for path in entries):
                raise HostError(
                    f"boot image for {kernel} is missing loader ordering: {name}"
                )
        for name, marker in (forbidden or {}).items():
            if any(marker in path.read_bytes() for path in image_paths(root, name)):
                raise HostError(
                    f"boot image for {kernel} retains disabled loader ordering: {name}"
                )
        # Some hosts load NVIDIA only after leaving the initramfs. If modules
        # are embedded, every copy must match the module selected on disk.
        for directory in (
            root / "lib/modules" / kernel,
            root / "usr/lib/modules" / kernel,
        ):
            if root.resolve() not in directory.resolve().parents:
                raise HostError(
                    "boot-image module directory escapes extraction directory"
                )
            for name, digest in (modules or {}).items():
                for path in directory.rglob(name + "*"):
                    if path.name not in {
                        name,
                        name + ".xz",
                        name + ".gz",
                        name + ".zst",
                    }:
                        continue
                    entries = image_paths(root, str(path.relative_to(root)))
                    if digest is None or any(
                        sha256_file(entry) != digest for entry in entries
                    ):
                        raise HostError(
                            f"boot image for {kernel} contains a stale driver module: {name}"
                        )
