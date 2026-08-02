"""The two OmegaConf resolvers PixelUp configs are allowed to use.

Registration is explicit: every entry point calls :func:`register_resolvers`
before Hydra composes a config. Nothing is discovered through a ``hydra_plugins``
namespace package, so which resolver is in force never depends on ``sys.path``
ordering.

Resolvers
    ``${repo_root:}``       absolute path of the repository root.
    ``${weights:a,b,...}``  absolute path of ``a/b/...`` under the weights root.

Feature dimension and patch size are explicit fields in ``configs/vfm/*.yaml``;
they are deliberately not resolvers.
"""

from __future__ import annotations

from omegaconf import OmegaConf

from pixelup import paths

__all__ = ["register_resolvers"]


def register_resolvers(replace: bool = False) -> None:
    """Register the ``repo_root`` and ``weights`` resolvers with OmegaConf.

    Args:
        replace: Re-register even if a resolver of the same name already exists.
            Left ``False``, the call is idempotent and safe to repeat.
    """
    for name, resolver in (
        ("repo_root", lambda: str(paths.repo_root())),
        ("weights", lambda *parts: str(paths.weights_file(*[str(p) for p in parts]))),
    ):
        if replace or not OmegaConf.has_resolver(name):
            OmegaConf.register_new_resolver(name, resolver, replace=replace)
