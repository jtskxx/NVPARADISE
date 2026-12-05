from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from importlib.abc import Traversable


class FileError(RuntimeError):
    pass


def build_input_directory(project: Path) -> Path:
    """Locate pinned inputs: NVPARADISE_BUILD_INPUTS, else build-inputs/ in the project."""
    override = os.environ.get("NVPARADISE_BUILD_INPUTS")
    if override:
        return Path(override).expanduser().resolve()
    return project / "build-inputs"


def read_backend_source(package: Traversable, name: str) -> bytes:
    """Read an embedded source archive, or its offline input in a source checkout."""
    embedded = package.joinpath("assets", name)
    try:
        return embedded.read_bytes()
    except FileNotFoundError:
        if (
            not isinstance(package, Path)
            or not (package.parent / "tools/package_files.py").is_file()
        ):
            raise
    source = build_input_directory(package.parent) / "backend-sources" / name
    return source.read_bytes()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write(path: Path, payload: bytes, mode: int = 0o644) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink():
            raise FileError(f"refusing to replace symlink: {path}")
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.", dir=path.parent
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                os.fchmod(stream.fileno(), mode)
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            directory = os.open(path.parent, directory_flags)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if temporary.exists():
                temporary.unlink()
    except FileError:
        raise
    except OSError as error:
        raise FileError(f"cannot atomically write {path}: {error}") from error


def atomic_write_text(path: Path, text: str, mode: int = 0o644) -> None:
    atomic_write(path, text.encode(), mode)


def read_json(path: Path, default: Any = None) -> Any:
    try:
        if path.is_symlink():
            raise FileError(f"refusing to read non-regular JSON file: {path}")
        if not path.exists():
            return default
        if not path.is_file():
            raise FileError(f"refusing to read non-regular JSON file: {path}")
        with path.open("r", encoding="utf-8") as stream:
            return json.load(stream)
    except FileError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise FileError(f"cannot read JSON file {path}: {error}") from error


def write_json(path: Path, document: Any, mode: int = 0o600) -> None:
    atomic_write(
        path, (json.dumps(document, indent=2, sort_keys=True) + "\n").encode(), mode
    )
