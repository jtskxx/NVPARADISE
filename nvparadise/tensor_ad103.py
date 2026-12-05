"""RTX 4080 SUPER namespace retained across the Ada backend upgrade."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from . import tensor_ada

if TYPE_CHECKING:
    from .tensor import TensorPaths


REVISION = tensor_ada.REVISION
SOURCE_NAME = tensor_ada.SOURCE_NAME
SOURCE_SHA256 = tensor_ada.SOURCE_SHA256
MODULE = "nvparadise_ad103_unlock"
PACKAGE = "nvparadise-ad103-unlock"
VERSION = tensor_ada.VERSION
FIRMWARE_PREFIX = "nvparadise-ad103-unlock/610.43.03"
KERNEL_PREFIX = tensor_ada.KERNEL_PREFIX
MIN_KERNEL = tensor_ada.MIN_KERNEL
# Keep the existing 0.0.2 module parameter contract so a failed boot-file
# publication can still restore its old script after the DKMS module upgrade.
OPTIONS_BY_ID = {}


def backend_paths(paths: TensorPaths) -> TensorPaths:
    return replace(
        paths,
        backend=paths.backend_ad103,
        cache=paths.cache_ad103,
        source=paths.source_ad103,
        firmware=paths.firmware_ad103,
    )


def adapt(members: dict[str, bytes]) -> dict[str, bytes]:
    return tensor_ada.adapt_targets(
        members,
        regular=("2702",),
        experimental=(),
        module=MODULE,
        package=PACKAGE,
        version=VERSION,
        firmware=FIRMWARE_PREFIX,
    )
