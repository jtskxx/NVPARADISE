"""Pinned Ada/GA107 backend with exact desktop admission and isolated names."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import TYPE_CHECKING

from .host import HostError
from .tensor_source import allowlist, namespace

if TYPE_CHECKING:
    from .tensor import TensorPaths


REVISION = "d28c485418c3d9d034cd4bac19200bc33dd3453b"
SOURCE_NAME = "gpu-unlock-ada-d28c485.tar.gz"
SOURCE_SHA256 = "136568483028ff6b4d92b278ded92b0cbf58fa3c19afdeaf99a2a77843a91377"
MODULE = "nvparadise_ada_unlock"
PACKAGE = "nvparadise-ada-unlock"
VERSION = "1.1.1.nvp2"
FIRMWARE_PREFIX = "nvparadise-ada-unlock/610.43.03"
KERNEL_PREFIX = "kernel/gpu_unlock/"
MIN_KERNEL = (6, 1)

# Symbol -> (PCI identity, upstream opt-in). RTX 4080 SUPER retains its separate
# namespace so existing 0.0.2 boot configurations keep their backend identity.
TARGETS = {
    "GU_AD102_RTX_4090_D": ("2685", "rtx4090d_experimental"),
    "GU_AD102_RTX_4070_TI_SUPER": ("2689", "rtx4070tis_ad102_experimental"),
    "GU_AD103_RTX_4080_SUPER": ("2702", "ad103_experimental"),
    "GU_AD103_RTX_4080": ("2704", "rtx4080_experimental"),
    "GU_AD103_RTX_4070_TI_SUPER": ("2705", "ad103_experimental"),
    "GU_AD103_RTX_4070": ("2709", "ad103_experimental"),
    "GU_AD104_RTX_4070_TI": ("2782", "ad104_experimental"),
    "GU_AD104_RTX_4070_SUPER": ("2783", "ad104_experimental"),
    "GU_AD104_RTX_4070": ("2786", "ad104_experimental"),
    "GU_AD106_RTX_4060_TI": ("2803", "ad106_experimental"),
    "GU_AD106_RTX_4060_TI_16GB": ("2805", "ad106_experimental"),
    "GU_AD107_RTX_4060": ("2882", "ad107_experimental"),
}
OPTIONS_BY_ID = {device: flag for device, flag in TARGETS.values()}


def backend_paths(paths: TensorPaths) -> TensorPaths:
    return replace(
        paths,
        backend=paths.backend_ada,
        cache=paths.cache_ada,
        source=paths.source_ada,
        firmware=paths.firmware_ada,
    )


def adapt_targets(
    members: dict[str, bytes],
    *,
    regular: tuple[str, ...],
    experimental: tuple[str, ...],
    module: str,
    package: str,
    version: str,
    firmware: str,
) -> dict[str, bytes]:
    result = dict(members)
    name = KERNEL_PREFIX + "main.c"
    main = allowlist(result[name], regular)
    pattern = rb"(\} experimental_ids\[\] = \{\n)(.*?)(\n\};)"
    match = re.search(pattern, main, re.S)
    if not match:
        raise HostError("pinned Ada opt-in table could not be adapted")
    lines = []
    for symbol in experimental:
        rows = [
            line
            for line in match[2].splitlines()
            if re.search(rb"\b" + symbol.encode() + rb"\b", line)
        ]
        if len(rows) != 1:
            raise HostError("pinned Ada target identity is missing or duplicated")
        lines.extend(rows)
    main = main[: match.start(2)] + b"\n".join(lines) + main[match.end(2) :]
    if not experimental:
        # A backend with only regular IDs has no opt-in table. Avoid a zero-size
        # array and keep the upstream dispatch interface for the shared code.
        main = main.replace(
            b"static const struct experimental_id {", b"struct experimental_id {"
        )
        main, count = re.subn(
            rb"\} experimental_ids\[\] = \{\n.*?\n\};", b"};", main, flags=re.S
        )
        if count != 1:
            raise HostError("pinned Ada empty opt-in table could not be adapted")
        main, count = re.subn(
            rb"static const struct experimental_id \*experimental\(const struct pci_dev \*pdev\)\n\{.*?\n\}",
            b"static const struct experimental_id *experimental(const struct pci_dev *pdev)\n{\n\t(void)pdev;\n\treturn NULL;\n}",
            main,
            flags=re.S,
        )
        if count != 1:
            raise HostError("pinned Ada opt-in dispatch could not be adapted")
    result[name] = main
    return namespace(
        result,
        prefix=KERNEL_PREFIX,
        original="gpu_unlock",
        module=module,
        package=package,
        version=version,
        firmware=firmware,
    )


def adapt(members: dict[str, bytes]) -> dict[str, bytes]:
    return adapt_targets(
        members,
        regular=("2684", "2584"),
        experimental=tuple(
            key for key, (device, _) in TARGETS.items() if device != "2702"
        ),
        module=MODULE,
        package=PACKAGE,
        version=VERSION,
        firmware=FIRMWARE_PREFIX,
    )
