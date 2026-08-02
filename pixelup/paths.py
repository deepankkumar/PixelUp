"""Filesystem roots for PixelUp, resolved from the environment.

Every root is read from an environment variable with a documented fallback. This
module never writes to ``os.environ``: caches such as ``HF_HOME`` and
``TORCH_HOME`` are honoured if the caller exported them and are otherwise left to
the respective library's own default.

Environment variables
    PIXELUP_DATA_ROOT: datasets root. Default ``<repo>/data``.
    PIXELUP_WEIGHTS:   checkpoint root. Default ``<repo>/weights``.
    PIXELUP_OUTPUT:    run-output root. Default ``<repo>/outputs``.
    HF_HOME:           Hugging Face cache. No fallback (``None`` when unset).
    TORCH_HOME:        ``torch.hub`` cache. No fallback (``None`` when unset).
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "DATA_ROOT_ENV",
    "OUTPUT_ROOT_ENV",
    "WEIGHTS_ROOT_ENV",
    "data_root",
    "hf_home",
    "output_root",
    "repo_root",
    "semantic_encoder_dir",
    "torch_home",
    "weights_file",
    "weights_root",
]

DATA_ROOT_ENV = "PIXELUP_DATA_ROOT"
WEIGHTS_ROOT_ENV = "PIXELUP_WEIGHTS"
OUTPUT_ROOT_ENV = "PIXELUP_OUTPUT"

#: Pinned snapshot of the Semantic Encoder weights on the Hugging Face hub.
SEMANTIC_ENCODER_REVISION = "421020015aa4266363db803b6049a529999afb1e"


def _from_env(variable: str, default: Path) -> Path:
    value = os.environ.get(variable)
    return Path(value).expanduser() if value else default


def repo_root() -> Path:
    """Return the repository root.

    Derived from this file's location (``<root>/pixelup/paths.py``). For an
    editable or source install this is the checkout; for a wheel install it is
    the ``site-packages`` parent, in which case the data/weights/output roots
    should be set explicitly through the environment.
    """
    return Path(__file__).resolve().parents[1]


def data_root() -> Path:
    """Return the datasets root (``$PIXELUP_DATA_ROOT``, else ``<repo>/data``)."""
    return _from_env(DATA_ROOT_ENV, repo_root() / "data")


def weights_root() -> Path:
    """Return the checkpoint root (``$PIXELUP_WEIGHTS``, else ``<repo>/weights``)."""
    return _from_env(WEIGHTS_ROOT_ENV, repo_root() / "weights")


def output_root() -> Path:
    """Return the run-output root (``$PIXELUP_OUTPUT``, else ``<repo>/outputs``)."""
    return _from_env(OUTPUT_ROOT_ENV, repo_root() / "outputs")


def hf_home() -> Path | None:
    """Return ``$HF_HOME`` if the caller exported it, else ``None``."""
    value = os.environ.get("HF_HOME")
    return Path(value).expanduser() if value else None


def torch_home() -> Path | None:
    """Return ``$TORCH_HOME`` if the caller exported it, else ``None``."""
    value = os.environ.get("TORCH_HOME")
    return Path(value).expanduser() if value else None


def semantic_encoder_dir() -> Path:
    """Return the directory holding the frozen Semantic Encoder weights.

    Prefers the copy bundled under the weights root; falls back to the
    Hugging Face cache layout when only the downloaded snapshot is present.
    Existence of the fallback is not checked.
    """
    bundled = weights_root() / "semantic_encoder"
    if bundled.is_dir():
        return bundled
    cache = hf_home() or Path.home() / ".cache" / "huggingface"
    return (
        cache
        / "hub"
        / "models--facebook--dinov3-convnext-small-pretrain-lvd1689m"
        / "snapshots"
        / SEMANTIC_ENCODER_REVISION
    )


def weights_file(*parts: str) -> Path:
    """Join ``parts`` under the weights root.

    Args:
        *parts: Path components relative to the weights root, e.g.
            ``("ablations", "architecture", "d_enc_384.pt")``.

    Returns:
        The absolute path. Existence is not checked.
    """
    return weights_root().joinpath(*parts)
