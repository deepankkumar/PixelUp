from __future__ import annotations

from omegaconf import OmegaConf

from pixelup import paths

__all__ = ["register_resolvers"]


def register_resolvers(replace: bool = False) -> None:
    for name, resolver in (
        ("repo_root", lambda: str(paths.repo_root())),
        ("weights", lambda *parts: str(paths.weights_file(*[str(p) for p in parts]))),
    ):
        if replace or not OmegaConf.has_resolver(name):
            OmegaConf.register_new_resolver(name, resolver, replace=replace)
