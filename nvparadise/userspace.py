"""Version-gated NVIDIA userspace recipes applied to private local copies.

No installer, driver library, GPU, global environment or linker cache is changed.
The recipe manifest identifies the source of each driver signature.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import struct
import tempfile
import uuid
from importlib.resources import files
from pathlib import Path

from .host import HostError

ASSET_NAME = "userspace-recipes.json"
ASSET_SHA256 = "8d6b004bada782b954b1d0224f2e556ecf9f7b8c2bee714590b43fe9e6647ee9"
MANIFEST_NAME = "nvparadise-userspace.json"
SCHEMA = "nvparadise.userspace-copy.v1"
RECEIPT_FIELDS = {
    "schema",
    "feature",
    "driver_version",
    "recipe_sha256",
    "upstream",
    "source",
    "source_sha256",
    "patched_sha256",
    "bytes",
    "changes",
    "aliases",
}
MAX_LIBRARY_BYTES = 256 * 1024 * 1024
MAX_JSON_BYTES = 1024 * 1024
MME_PROGRAM = bytes.fromhex(
    "030000000000c01c005fccb11301149da201c01800038cf1"
    "030000000000c01801038c31030000000000c01800038c31"
)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(data: bytes) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    try:
        result = json.loads(data, object_pairs_hook=unique)
        if not isinstance(result, dict):
            raise ValueError("not an object")
        return result
    except (ValueError, UnicodeError) as error:
        raise HostError("invalid userspace manifest") from error


def _release() -> dict:
    try:
        data = files("nvparadise").joinpath("assets", ASSET_NAME).read_bytes()
    except OSError as error:
        raise HostError("missing pinned userspace recipes") from error
    if _digest(data) != ASSET_SHA256:
        raise HostError("userspace recipe checksum mismatch")
    return _json(data)


def _feature(feature: str, version: str) -> tuple[dict, dict]:
    spec = _release()["features"].get(feature)
    if spec is None:
        raise HostError("unknown userspace feature; use libraries list")
    if not isinstance(version, str) or version not in spec["recipes"]:
        raise HostError(
            f"no pinned {feature} recipe for exact driver version {version!r}"
        )
    return spec, spec["recipes"][version]


def catalog() -> dict:
    """List exact supported releases without inspecting or changing the host."""
    features = []
    for key, value in _release()["features"].items():
        features.append(
            {
                "feature": key,
                "title": value["title"],
                "driver_versions": sorted(
                    value["recipes"], key=lambda v: tuple(map(int, v.split(".")))
                ),
                "qualification": value["qualification"],
                "notes": value["notes"],
            }
        )
    return {
        "status": "userspace-catalog",
        "features": features,
        "recipe_sha256": ASSET_SHA256,
        "system_libraries_changed": False,
    }


def _read(path: Path, limit: int) -> bytes:
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= limit:
                raise HostError(f"expected a bounded regular file: {path}")
            data = stream.read(limit + 1)
            after = os.fstat(stream.fileno())
            if len(data) != before.st_size or (
                before.st_size,
                before.st_mtime_ns,
                before.st_ctime_ns,
            ) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise HostError(f"file changed while reading: {path}")
            return data
    except OSError as error:
        raise HostError(
            f"cannot read regular userspace file: {path}: {error}"
        ) from error


def _destination(value: Path, *, new: bool = False) -> Path:
    raw = Path(value).expanduser()
    if ".." in raw.parts:
        raise HostError("userspace destination cannot contain '..'")
    path = Path(os.path.abspath(raw))
    if any(c in str(path) for c in (":", "$")) or any(ord(c) < 32 for c in str(path)):
        raise HostError("destination contains unsafe dynamic-linker path characters")
    protected = {
        "usr",
        "lib",
        "lib32",
        "lib64",
        "bin",
        "sbin",
        "etc",
        "boot",
        "dev",
        "proc",
        "sys",
        "run",
        "opt",
    }
    if (
        path == Path("/")
        or path.parts[1] in protected
        or path in {Path("/tmp"), Path("/var"), Path("/home"), Path("/root")}
    ):
        raise HostError(
            "userspace destination must be a private local directory outside system paths"
        )
    if len(path.parts) > 2 and path.parts[1] == "var" and path.parts[2] != "tmp":
        raise HostError("userspace destination must be outside system /var paths")
    for ancestor in (path, *path.parents):
        if ancestor.is_symlink():
            raise HostError("userspace destination or ancestor is a symlink")
    if not path.parent.is_dir():
        raise HostError("userspace destination parent must already exist")
    if new and path.exists():
        raise HostError(
            "userspace destination already exists; it will not be overwritten"
        )
    return path


def _elf(data: bytes, soname: str) -> list[tuple[int, int]]:
    """Validate ELF64 structure/SONAME and return executable file intervals."""
    if (
        len(data) < 64
        or data[:7] != b"\x7fELF\x02\x01\x01"
        or struct.unpack_from("<HHI", data, 16) != (3, 62, 1)
    ):
        raise HostError("source must be a little-endian x86-64 ELF shared library")
    phoff = struct.unpack_from("<Q", data, 32)[0]
    ehsize, phentsize, phnum = struct.unpack_from("<HHH", data, 52)
    if (
        ehsize != 64
        or phentsize != 56
        or not 1 <= phnum <= 4096
        or phoff < 64
        or phoff + phnum * 56 > len(data)
    ):
        raise HostError("invalid ELF program header table")
    loads, executable, dynamic = [], [], []
    for i in range(phnum):
        kind, flags, offset, vaddr, _, size, memsize, _ = struct.unpack_from(
            "<IIQQQQQQ", data, phoff + i * 56
        )
        if kind not in (1, 2):
            continue
        if offset + size > len(data) or size > memsize:
            raise HostError("invalid ELF segment bounds")
        if kind == 1:
            loads.append((vaddr, vaddr + size, offset))
            if flags & 1:
                executable.append((offset, offset + size))
        else:
            dynamic.append((offset, size))
    if len(dynamic) != 1 or not executable:
        raise HostError("expected one ELF dynamic table and executable segments")
    offset, size = dynamic[0]
    if size % 16:
        raise HostError("invalid ELF dynamic table size")
    tags = {}
    terminated = False
    for i in range(offset, offset + size, 16):
        tag, value = struct.unpack_from("<qQ", data, i)
        if tag == 0:
            terminated = True
            break
        if tag in (5, 10, 14):
            if tag in tags:
                raise HostError("ambiguous ELF dynamic string table")
            tags[tag] = value
    if (
        not terminated
        or set(tags) != {5, 10, 14}
        or not 0 < tags[10] <= len(data)
        or tags[14] >= tags[10]
    ):
        raise HostError("missing or invalid ELF SONAME metadata")
    positions = [
        start + tags[5] - low
        for low, high, start in loads
        if low <= tags[5] and tags[5] + tags[10] <= high
    ]
    if len(positions) != 1:
        raise HostError("invalid ELF string table mapping")
    strings = data[positions[0] : positions[0] + tags[10]]
    end = strings.find(b"\0", tags[14])
    if end < 0 or strings[tags[14] : end] != soname.encode("ascii"):
        raise HostError(f"ELF SONAME does not match {soname}")
    return executable


def _offsets(data: bytes, pattern: bytes) -> list[int]:
    found, start = [], 0
    while True:
        index = data.find(pattern, start)
        if index < 0:
            return found
        found.append(index)
        start = index + 1


def _transform(data: bytes, feature: str, recipe: dict) -> tuple[bytes, list[dict]]:
    executable = _elf(data, recipe["soname"])
    if feature == "cmp40-vulkan":
        if MME_PROGRAM not in data:
            raise HostError("known MME delay program not found")
        original = bytes([recipe["method"]]) + bytes.fromhex("0e0120f0000000")
        other = bytes([0x66 if recipe["method"] == 0x68 else 0x68]) + original[1:]
        if other in data:
            raise HostError("conflicting MME command signature")
        replacement = original[:4] + bytes(4)
    else:
        original, replacement = (
            bytes.fromhex(recipe["before"]),
            bytes.fromhex(recipe["after"]),
        )
    matches = _offsets(data, original)
    if len(matches) != recipe["matches"] or replacement in data:
        raise HostError(
            f"expected exactly {recipe['matches']} original signature occurrence(s); source is patched or unsupported"
        )
    if len(original) != len(replacement):
        raise HostError("invalid unequal-length patch recipe")
    patched, changes = bytearray(data), []
    for offset in matches:
        start, end = offset, offset + len(original)
        if feature == "cmp40-vulkan":
            start, end = offset - 2, offset + 11
            if (
                start < 0
                or end > len(data)
                or data[offset - 2] != 0x48
                or not 0xB8 <= data[offset - 1] <= 0xBF
                or data[offset + 8 : offset + 11]
                != bytes([0x48, 0x89, (data[offset - 1] - 0xB8) << 3])
            ):
                raise HostError("MME constant is not in a known x86-64 emitter")
        if not any(low <= start and end <= high for low, high in executable):
            raise HostError("patch signature is outside an executable ELF segment")
        patched[offset : offset + len(original)] = replacement
        changes.append(
            {"offset": offset, "before": original.hex(), "after": replacement.hex()}
        )
    return bytes(patched), changes


def _names(recipe: dict, version: str) -> tuple[str, dict[str, str]]:
    name = recipe["library"] + "." + version
    aliases = {recipe["library"]: name}
    if recipe["soname"] != name:
        aliases[recipe["soname"]] = name
    return name, aliases


def _write(path: Path, data: bytes, mode: int) -> None:
    with path.open("xb") as stream:
        os.fchmod(stream.fileno(), mode)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _sync(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _rename_new(source: Path, destination: Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    function = getattr(libc, "renameat2", None)
    if function is None:
        raise HostError("atomic userspace publication requires Linux renameat2")
    function.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    function.restype = ctypes.c_int
    if function(-100, os.fsencode(source), -100, os.fsencode(destination), 1):
        error = ctypes.get_errno()
        if error in (errno.EEXIST, errno.ENOTEMPTY):
            raise HostError("userspace destination appeared; it was not overwritten")
        raise HostError(f"cannot publish userspace directory: {os.strerror(error)}")


def prepare(
    feature: str, source: Path, destination: Path, *, driver_version: str
) -> dict:
    """Prepare one exact recipe in a new private directory, keeping the source."""
    spec, recipe = _feature(feature, driver_version)
    destination = _destination(destination, new=True)
    try:
        source = Path(source).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise HostError(
            "source library does not resolve to an existing file"
        ) from error
    name, aliases = _names(recipe, driver_version)
    if source.name != name:
        raise HostError(f"source must resolve to the exact versioned filename {name}")
    original = _read(source, MAX_LIBRARY_BYTES)
    patched, changes = _transform(original, feature, recipe)
    state = {
        "schema": SCHEMA,
        "feature": feature,
        "driver_version": driver_version,
        "recipe_sha256": ASSET_SHA256,
        "upstream": spec["source"],
        "source": str(source),
        "source_sha256": _digest(original),
        "patched_sha256": _digest(patched),
        "bytes": len(original),
        "changes": changes,
        "aliases": aliases,
    }
    if shutil.disk_usage(destination.parent).free < 2 * len(original) + MAX_JSON_BYTES:
        raise HostError("insufficient space for patched library and original backup")
    stage = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.prepare-", dir=destination.parent)
    )
    published = False
    try:
        (stage / "original").mkdir(mode=0o700)
        (stage / "lib").mkdir(mode=0o755)
        _write(stage / "original" / name, original, 0o400)
        _write(stage / "lib" / name, patched, 0o444)
        for alias, target in aliases.items():
            (stage / "lib" / alias).symlink_to(target)
        _write(
            stage / MANIFEST_NAME,
            (json.dumps(state, sort_keys=True, indent=2) + "\n").encode(),
            0o600,
        )
        verify(stage)
        _sync(stage / "original")
        _sync(stage / "lib")
        _sync(stage)
        _destination(destination, new=True)
        _rename_new(stage, destination)
        published = True
        _sync(destination.parent)
    except OSError as error:
        suffix = f"; the complete copy remains at {destination}" if published else ""
        raise HostError(f"userspace preparation failed: {error}{suffix}") from error
    finally:
        if not published and stage.exists():
            shutil.rmtree(stage)
    result = verify(destination)
    result["status"] = "userspace-prepared"
    return result


def _tree(path: Path, name: str, aliases: dict) -> None:
    expected = {
        MANIFEST_NAME,
        "original",
        "lib",
        f"original/{name}",
        f"lib/{name}",
        *(f"lib/{alias}" for alias in aliases),
    }
    found = set()
    for parent, directories, filenames in os.walk(path, followlinks=False):
        for entry in directories + filenames:
            item = Path(parent) / entry
            relative = item.relative_to(path).as_posix()
            found.add(relative)
            mode = item.lstat()
            if relative in ("original", "lib"):
                if not stat.S_ISDIR(mode.st_mode) or mode.st_mode & 0o022:
                    raise HostError("unsafe userspace managed directory")
            elif relative.startswith("lib/") and entry in aliases:
                if (
                    not stat.S_ISLNK(mode.st_mode)
                    or os.readlink(item) != aliases[entry]
                ):
                    raise HostError("userspace library alias was modified")
            elif (
                relative not in expected
                or not stat.S_ISREG(mode.st_mode)
                or mode.st_nlink != 1
                or mode.st_mode & 0o022
            ):
                raise HostError("unexpected, linked or writable userspace file")
    if found != expected:
        raise HostError("userspace managed files are missing or unexpected")


def verify(destination: Path) -> dict:
    """Verify all managed bytes, aliases and the exact original-to-patched diff."""
    path = _destination(destination)
    try:
        if not path.is_dir() or path.stat().st_mode & 0o022:
            raise HostError("userspace destination must be an intact private directory")
        manifest = _read(path / MANIFEST_NAME, MAX_JSON_BYTES)
        state = _json(manifest)
        if (
            set(state) != RECEIPT_FIELDS
            or state.get("schema") != SCHEMA
            or state.get("recipe_sha256") != ASSET_SHA256
            or not isinstance(state.get("feature"), str)
            or not isinstance(state.get("source"), str)
            or not Path(state["source"]).is_absolute()
        ):
            raise HostError("unsupported userspace receipt or recipe checksum")
        spec, recipe = _feature(state["feature"], state.get("driver_version"))
        name, aliases = _names(recipe, state["driver_version"])
        if state.get("upstream") != spec["source"] or state.get("aliases") != aliases:
            raise HostError("userspace receipt provenance or aliases changed")
        _tree(path, name, aliases)
        original = _read(path / "original" / name, MAX_LIBRARY_BYTES)
        patched = _read(path / "lib" / name, MAX_LIBRARY_BYTES)
        expected, changes = _transform(original, state["feature"], recipe)
        if (
            state.get("bytes") != len(original)
            or state.get("source_sha256") != _digest(original)
            or state.get("patched_sha256") != _digest(patched)
            or state.get("changes") != changes
            or patched != expected
        ):
            raise HostError(
                "userspace backup, library or receipt checksum/transformation mismatch"
            )
    except OSError as error:
        raise HostError(
            f"cannot verify userspace managed directory: {error}"
        ) from error
    library_path = str(path / "lib")
    return {
        "status": "userspace-verified",
        "verified": True,
        "destination": str(path),
        "feature": state["feature"],
        "driver_version": state["driver_version"],
        "source": state["source"],
        "source_sha256": state["source_sha256"],
        "patched_sha256": state["patched_sha256"],
        "receipt_sha256": _digest(manifest),
        "changes": changes,
        "upstream": spec["source"],
        "hardware_verified": False,
        "system_libraries_changed": False,
        "environment": {"LD_LIBRARY_PATH": library_path},
        "command_prefix": "env " + shlex.quote("LD_LIBRARY_PATH=" + library_path),
        "notes": spec["notes"]
        + [
            "Use this prefix only with a matching active NVIDIA driver; no application was launched.",
            "Stop using the launch prefix to roll back. Running processes retain already loaded libraries.",
        ],
    }


def status(destination: Path) -> dict:
    """Report local integrity and whether the loaded NVIDIA driver matches."""
    try:
        result = verify(destination)
    except HostError as error:
        return {
            "status": "userspace-invalid",
            "verified": False,
            "reason": str(error),
            "hardware_verified": False,
            "system_libraries_changed": False,
        }
    try:
        version_text = Path("/proc/driver/nvidia/version").read_text()
    except OSError:
        version_text = ""
    match = re.search(
        r"Kernel Module(?: for [A-Za-z0-9_]+)?\s+(\d+(?:\.\d+){1,2})\b", version_text
    )
    loaded = match.group(1) if match else None
    result.update(
        status="userspace-status",
        loaded_driver_version=loaded,
        driver_matches=loaded == result["driver_version"] if loaded else None,
        blockers=[
            "The loaded NVIDIA driver differs from this copy; prepare a matching release before use."
        ]
        if loaded and loaded != result["driver_version"]
        else [],
    )
    return result


def remove(destination: Path) -> dict:
    """Remove only a verified managed copy; the system original is untouched."""
    result = verify(destination)
    path = _destination(destination)
    quarantine = path.with_name(f".{path.name}.remove-{uuid.uuid4().hex}")
    _rename_new(path, quarantine)
    try:
        verify(quarantine)
    except BaseException:
        # Restore the user's original name only if nobody has replaced it.
        _rename_new(quarantine, path)
        raise
    try:
        _, recipe = _feature(result["feature"], result["driver_version"])
        name, aliases = _names(recipe, result["driver_version"])
        # Open each directory without following links. Deletion stays anchored to
        # these directory objects if a concurrent process replaces a path name.
        directory = os.open(quarantine, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            descriptors = []
            try:
                for child in ("lib", "original"):
                    descriptors.append(
                        os.open(
                            child,
                            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                            dir_fd=directory,
                        )
                    )
                for alias in aliases:
                    os.unlink(alias, dir_fd=descriptors[0])
                os.unlink(name, dir_fd=descriptors[0])
                os.unlink(name, dir_fd=descriptors[1])
            finally:
                for descriptor in descriptors:
                    os.close(descriptor)
            os.rmdir("lib", dir_fd=directory)
            os.rmdir("original", dir_fd=directory)
            os.unlink(MANIFEST_NAME, dir_fd=directory)
        finally:
            os.close(directory)
        quarantine.rmdir()
        _sync(path.parent)
    except OSError as error:
        raise HostError(
            f"userspace removal interrupted; remaining managed files are at {quarantine}: {error}"
        ) from error
    return {
        "status": "userspace-removed",
        "destination": str(path),
        "feature": result["feature"],
        "system_libraries_changed": False,
        "notes": [
            "Remove the launch prefix from your application settings; existing processes must restart."
        ],
    }
