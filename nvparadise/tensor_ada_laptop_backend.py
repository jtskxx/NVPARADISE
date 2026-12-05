"""Isolated AD106M laptop module adapted from the pinned Ada source."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from . import tensor_ada
from .tensor_source import replace_exactly_once

if TYPE_CHECKING:
    from .tensor import TensorPaths


REVISION = tensor_ada.REVISION
SOURCE_NAME = tensor_ada.SOURCE_NAME
SOURCE_SHA256 = tensor_ada.SOURCE_SHA256
MIN_KERNEL = tensor_ada.MIN_KERNEL
KERNEL_PREFIX = tensor_ada.KERNEL_PREFIX
MODULE = "nvparadise_ada_laptop_unlock"
PACKAGE = "nvparadise-ada-laptop-unlock"
VERSION = "1.0.0.nvp1"
FIRMWARE_PREFIX = "nvparadise-ada-laptop-unlock/610.43.03"

TARGETS = (
    ("GU_AD106M_RTX_4070_LAPTOP_2820", "2820"),
    ("GU_AD106M_RTX_4070_LAPTOP", "2860"),
)
OPTIONS_BY_ID = {device: "ad106_experimental" for _, device in TARGETS}


def backend_paths(paths: TensorPaths) -> TensorPaths:
    return replace(
        paths,
        backend=paths.backend_ada_laptop,
        cache=paths.cache_ada_laptop,
        source=paths.source_ada_laptop,
        firmware=paths.firmware_ada_laptop,
    )


def adapt(members: dict[str, bytes]) -> dict[str, bytes]:
    """Add only the two reviewed AD106M IDs to an isolated module."""
    result = dict(members)
    symbols = "\n".join(
        f"#define {symbol} 0x{device}u" for symbol, device in TARGETS
    ).encode()
    header = KERNEL_PREFIX + "arch_610.h"
    result[header] = replace_exactly_once(
        result[header],
        b"#define GU_AD106_RTX_4060_TI_16GB 0x2805u\n",
        b"#define GU_AD106_RTX_4060_TI_16GB 0x2805u\n" + symbols + b"\n",
        "pinned Ada laptop PCI definitions changed",
    )

    rows = b"\n".join(
        b"\t{ " + symbol.encode() + b', &ad106_experimental, true, "AD106M mobile" },'
        for symbol, _ in TARGETS
    )
    main = KERNEL_PREFIX + "main.c"
    existing_row = (
        b'\t{ GU_AD106_RTX_4060_TI_16GB, &ad106_experimental, true, "AD106" },\n'
    )
    result[main] = replace_exactly_once(
        result[main],
        existing_row,
        existing_row + rows + b"\n",
        "pinned Ada laptop target table changed",
    )

    cases = b"\n".join(b"\tcase " + symbol.encode() + b":" for symbol, _ in TARGETS)
    unlock = KERNEL_PREFIX + "unlock_610.c"
    existing_case = b"\tcase GU_AD106_RTX_4060_TI_16GB:\n"
    result[unlock] = replace_exactly_once(
        result[unlock],
        existing_case,
        existing_case + cases + b"\n",
        "pinned Ada laptop firmware dispatch changed",
    )

    result = tensor_ada.adapt_targets(
        result,
        regular=(),
        experimental=tuple(symbol for symbol, _ in TARGETS),
        module=MODULE,
        package=PACKAGE,
        version=VERSION,
        firmware=FIRMWARE_PREFIX,
    )
    result[main] = replace_exactly_once(
        result[main],
        b"static const unsigned short supported_ids[] = {\n};\n",
        b"",
        "pinned Ada laptop regular target table changed",
    )
    result[main] = replace_exactly_once(
        result[main],
        b"static bool supported(const struct pci_dev *pdev)\n"
        b"{\n"
        b"\tconst struct experimental_id *id = experimental(pdev);\n"
        b"\tunsigned int i;\n\n"
        b"\tif (id)\n"
        b"\t\treturn *id->enabled;\n"
        b"\tfor (i = 0; i < ARRAY_SIZE(supported_ids); i++)\n"
        b"\t\tif (pdev->device == supported_ids[i])\n"
        b"\t\t\treturn true;\n"
        b"\treturn false;\n"
        b"}\n",
        b"static bool supported(const struct pci_dev *pdev)\n"
        b"{\n"
        b"\tconst struct experimental_id *id = experimental(pdev);\n\n"
        b"\treturn id && *id->enabled;\n"
        b"}\n",
        "pinned Ada laptop admission changed",
    )
    return result
