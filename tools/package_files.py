"""Select application files shipped in native releases and checked against wheels."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from nvparadise.gpus import model_profile_names

APPLICATION_ASSETS = (
    "assets/efi-release.json",
    "assets/nvparadise_memory_mix.py",
    "assets/p2p_probe.c",
    "assets/qualification_worker.py",
    "assets/tensor_bench.py",
    "assets/userspace-recipes.json",
)
RUNTIME_LICENSES = {
    "musl-COPYRIGHT": "304c1ab92ce62ee7fc6356c741164505e256af317c849ab9d3ebbfa1cfdb544b",
    "userspace-recipes.txt": "0c3d99260ff56bf9ced2e9290e759f25940150a3cadfed875a7676d689d5dca0",
}


def pinned_input_files(directory: Path, digests: dict[str, str]) -> dict[Path, str]:
    """Locate the regular input files named in a release inventory."""
    if directory.is_symlink():
        raise RuntimeError(f"linked build input directory: {directory}")
    paths = {}
    for name, digest in digests.items():
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"missing or linked build input: {path}")
        paths[path] = digest
    return paths


def application_sources(package: Path) -> list[Path]:
    """Collect and validate modules and runtime assets for the Python package."""
    profiles = package / "gpus"
    assets = package / "assets"

    def modules(directory: Path) -> Iterator[Path]:
        for path in sorted(directory.iterdir()):
            if path.name.startswith(".") or path.name == "__pycache__":
                continue
            if path.suffix == ".py" and (path.is_file() or path.is_symlink()):
                if path.is_symlink():
                    raise RuntimeError(f"linked application module: {path}")
                yield path
            elif (
                directory != profiles
                and path != assets
                and "." not in path.name
                and path.is_dir()
                and (path / "__init__.py").is_file()
            ):
                if path.is_symlink():
                    raise RuntimeError(f"linked application package: {path}")
                yield from modules(path)

    if package.is_symlink() or not (package / "__init__.py").is_file():
        raise RuntimeError(f"expected a regular application package: {package}")
    result = list(modules(package))
    for name in model_profile_names():
        path = profiles / name
        if not path.is_file() or any(
            part.is_symlink()
            for part in (profiles, path.parent.parent, path.parent, path)
        ):
            raise RuntimeError(f"missing or linked GPU model profile: {path}")
        result.append(path)
    if assets.is_symlink():
        raise RuntimeError(f"linked application assets directory: {assets}")
    # Compressed assets are staged separately from the pinned build inputs.
    for name in APPLICATION_ASSETS:
        path = package / name
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"expected a regular application asset: {path}")
        result.append(path)
    return result
