"""Checked source-only adaptations shared by the standalone Tensor modules."""

from __future__ import annotations

import re

from .host import HostError


def replace_exactly_once(source: bytes, old: bytes, new: bytes, error: str) -> bytes:
    """Apply a pinned literal adaptation only when its expected anchor is unique."""
    if source.count(old) != 1:
        raise HostError(error)
    return source.replace(old, new)


def python310_verifier(source: bytes) -> bytes:
    """Keep the pinned firmware verifier usable on supported Python 3.10 hosts."""
    if b"hashlib.file_digest" not in source:
        return source
    return replace_exactly_once(
        source,
        b'        return hashlib.file_digest(stream, "sha256").hexdigest()',
        b"        digest = hashlib.sha256()\n"
        b'        for chunk in iter(lambda: stream.read(1024 * 1024), b""):\n'
        b"            digest.update(chunk)\n"
        b"        return digest.hexdigest()",
        "pinned firmware verifier adaptation mismatch",
    )


_CARRIER_SHA256_CACHYOS = (
    b"e17e7c92eeffa178b0fe1f40eb17a47095f8fc3ce4a77bf115cf5bd5a4df86e9"
)
_CARRIER_SHA256_ARCH = (
    b"c3367ff68632ac7daf6ca50ef7cbdd1cb5d09f7fe0b26125b312c73e52a34cf4"
)


def _carrier_url(source: bytes) -> bytes:
    if b"archive.cachyos.org" not in source:
        return source
    return replace_exactly_once(
        source,
        b"https://archive.cachyos.org/archive/cachyos-v3/"
        b"nvidia-utils-610.43.03-1-x86_64_v3.pkg.tar.zst",
        b"https://archive.archlinux.org/packages/n/nvidia-utils/"
        b"nvidia-utils-610.43.03-1-x86_64.pkg.tar.zst",
        "pinned nvidia-utils carrier URL adaptation mismatch",
    )


def _carrier_checksum(source: bytes) -> bytes:
    if _CARRIER_SHA256_CACHYOS not in source:
        return source
    return replace_exactly_once(
        source,
        _CARRIER_SHA256_CACHYOS,
        _CARRIER_SHA256_ARCH,
        "pinned nvidia-utils carrier checksum adaptation mismatch",
    )


def archived_carrier(source: bytes) -> bytes:
    """Re-point the pruned CachyOS carrier package at the Arch archive.

    The rolling CachyOS archive removed the pinned nvidia-utils package; the
    Arch archive keeps the same 610.43.03-1 build. The extracted GSP
    firmware is still verified against its own pinned SHA-256, which the
    replacement carrier matches byte for byte.
    """
    return _carrier_checksum(_carrier_url(source))


def firmware_inputs(members: dict[str, bytes]) -> dict[str, bytes]:
    """Apply the shared firmware-input adaptations to a backend's members."""
    result = dict(members)
    verifier = "firmware/fetch_artifacts.py"
    if verifier in result:
        result[verifier] = python310_verifier(result[verifier])
    for name in ("firmware/artifacts-610.43.03.json", "firmware/generate_v67.py"):
        if name in result:
            result[name] = archived_carrier(result[name])
    return result


def allowlist(source: bytes, ids: tuple[str, ...]) -> bytes:
    replacement = (
        "static const unsigned short supported_ids[] = {\n"
        + "".join(f"\t0x{device},\n" for device in ids)
        + "};"
    ).encode()
    result, count = re.subn(
        rb"static const unsigned short supported_ids\[\] = \{.*?\n\};",
        lambda _: replacement,
        source,
        flags=re.S,
    )
    if count != 1:
        raise HostError("pinned Tensor allowlist could not be adapted")
    return result


def namespace(
    members: dict[str, bytes],
    *,
    prefix: str,
    original: str,
    module: str,
    package: str,
    version: str,
    firmware: str,
) -> dict[str, bytes]:
    result = dict(members)
    original_package = original.replace("_", "-")
    for name, data in result.items():
        if not name.startswith(prefix):
            continue
        if name.endswith("Kbuild"):
            data = data.replace((original + ".o").encode(), (module + ".o").encode())
            data = data.replace((original + "-y").encode(), (module + "-y").encode())
        elif name.endswith("dkms.conf"):
            data = data.replace(
                f'PACKAGE_NAME="{original_package}"'.encode(),
                f'PACKAGE_NAME="{package}"'.encode(),
            )
            data = data.replace(
                f'BUILT_MODULE_NAME[0]="{original}"'.encode(),
                f'BUILT_MODULE_NAME[0]="{module}"'.encode(),
            )
            data, count = re.subn(
                rb'PACKAGE_VERSION="[^"\n]+"',
                f'PACKAGE_VERSION="{version}"'.encode(),
                data,
            )
            if count != 1:
                raise HostError("pinned Tensor DKMS version could not be adapted")
        elif name.endswith((".c", ".h")):
            data = data.replace(
                (original_package + "/610.43.03/").encode(), (firmware + "/").encode()
            )
            data = data.replace(
                ('"' + original + ":").encode(), ('"' + module + ":").encode()
            )
            data = re.sub(
                rb'MODULE_VERSION\("[^"\n]+"\)',
                f'MODULE_VERSION("{version}")'.encode(),
                data,
            )
        result[name] = data
    return firmware_inputs(result)
