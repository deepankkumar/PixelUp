from __future__ import annotations

from typing import Any

from .base import Upsampler
from .pixelup import PixelUp

__all__ = ["PixelUp", "Upsampler", "build_upsampler"]

_REGISTRY = {
    "pixelup": "pixelup.models.pixelup:PixelUp",
    "nearest": "pixelup.models.baselines.nearest:Nearest",
    "bilinear": "pixelup.models.baselines.bilinear:Bilinear",
}


def build_upsampler(name: str, **kwargs: Any) -> Upsampler:
    from importlib import import_module

    try:
        target = _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown upsampler {name!r}; known: {sorted(_REGISTRY)}") from None
    module_path, _, attribute = target.partition(":")
    return getattr(import_module(module_path), attribute)(**kwargs)
