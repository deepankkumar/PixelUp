from __future__ import annotations

from typing import Any

__version__ = "1.0.0"

__all__ = [
    "PixelUp",
    "Upsampler",
    "__version__",
    "config",
    "models",
    "paths",
    "utils",
    "vfm",
]

_SUBMODULES = frozenset({"config", "models", "paths", "utils", "vfm"})

_ATTRIBUTES = {
    "PixelUp": ("pixelup.models.pixelup", "PixelUp"),
    "Upsampler": ("pixelup.models.base", "Upsampler"),
}


def __getattr__(name: str) -> Any:
    from importlib import import_module

    if name in _SUBMODULES:
        return import_module(f"pixelup.{name}")
    target = _ATTRIBUTES.get(name)
    if target is not None:
        module, attribute = target
        return getattr(import_module(module), attribute)
    raise AttributeError(f"module 'pixelup' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
