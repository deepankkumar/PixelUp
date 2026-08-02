"""Feature upsamplers: PixelUp and the baselines it is compared against.

Baselines are imported lazily so that a task needing only PixelUp never pays for
their optional dependencies.
"""

from __future__ import annotations

from typing import Any

from .base import Upsampler
from .pixelup import PixelUp

__all__ = ["PixelUp", "Upsampler", "build_upsampler"]

#: Upsampler name -> "module:attribute", resolved on first use.
_REGISTRY = {
    "pixelup": "pixelup.models.pixelup:PixelUp",
    "nearest": "pixelup.models.baselines.nearest:Nearest",
    "bilinear": "pixelup.models.baselines.bilinear:Bilinear",
}


def build_upsampler(name: str, **kwargs: Any) -> Upsampler:
    """Instantiate an upsampler by registry name.

    Args:
        name: Key of :data:`_REGISTRY`, e.g. ``"pixelup"`` or ``"bilinear"``.
        **kwargs: Forwarded to the upsampler's constructor.

    Returns:
        The constructed :class:`Upsampler`.

    Raises:
        KeyError: If ``name`` is not registered.
    """
    from importlib import import_module

    try:
        target = _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown upsampler {name!r}; known: {sorted(_REGISTRY)}") from None
    module_path, _, attribute = target.partition(":")
    return getattr(import_module(module_path), attribute)(**kwargs)
