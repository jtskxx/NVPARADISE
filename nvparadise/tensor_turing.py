"""Standalone Turing module restricted to desktop identities with owner evidence."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from .tensor_source import allowlist, namespace

if TYPE_CHECKING:
    from .tensor import TensorPaths


REVISION = "417f333263ff169e8f449c931b70db9dfd7b8ef4"
SOURCE_NAME = "turing-unlock-417f333.tar.gz"
SOURCE_SHA256 = "301e3bdf969a0f1fbc50ce87804e373198e20e38b7c580220d5f611d14c69fa3"
MODULE = "nvparadise_turing_unlock"
PACKAGE = "nvparadise-turing-unlock"
VERSION = "2.0.0.nvp1"
FIRMWARE_PREFIX = "nvparadise-turing-unlock/610.43.03"
KERNEL_PREFIX = "kernel/turing_unlock/"
MIN_KERNEL = (6, 1)
OPTIONS_BY_ID = {}


def backend_paths(paths: TensorPaths) -> TensorPaths:
    return replace(
        paths,
        backend=paths.backend_turing,
        cache=paths.cache_turing,
        source=paths.source_turing,
        firmware=paths.firmware_turing,
    )


def adapt(members: dict[str, bytes]) -> dict[str, bytes]:
    result = dict(members)
    name = KERNEL_PREFIX + "main.c"
    result[name] = allowlist(result[name], ("1e07", "1e84", "1e87", "1f07"))
    return namespace(
        result,
        prefix=KERNEL_PREFIX,
        original="turing_unlock",
        module=MODULE,
        package=PACKAGE,
        version=VERSION,
        firmware=FIRMWARE_PREFIX,
    )
