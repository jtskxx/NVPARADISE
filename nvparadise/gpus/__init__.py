"""Per-model GPU profiles and shared catalog metadata."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

from .models import MODEL_KEYS_BY_SERIES

if TYPE_CHECKING:
    from importlib.abc import Traversable


def model_profile_names() -> tuple[str, ...]:
    """Return the data files registered in the model catalog."""
    return tuple(
        f"{series}/{key}/profile.json"
        for series, keys in MODEL_KEYS_BY_SERIES.items()
        for key in keys
    )


def profile_source_names(directory: Traversable) -> Iterator[str]:
    """Yield the shared code and model data needed by the standalone managers."""
    if not directory.is_dir():
        raise FileNotFoundError("gpus")
    for item in sorted(directory.iterdir(), key=lambda member: member.name):
        if (
            item.is_file()
            and item.name.endswith(".py")
            and not item.name.startswith(".")
        ):
            yield f"gpus/{item.name}"
    for name in model_profile_names():
        if not directory.joinpath(name).is_file():
            raise FileNotFoundError(f"gpus/{name}")
        yield f"gpus/{name}"
