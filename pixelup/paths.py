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

SEMANTIC_ENCODER_REVISION = "421020015aa4266363db803b6049a529999afb1e"


def _from_env(variable: str, default: Path) -> Path:
    value = os.environ.get(variable)
    return Path(value).expanduser() if value else default


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def data_root() -> Path:
    return _from_env(DATA_ROOT_ENV, repo_root() / "data")


def weights_root() -> Path:
    return _from_env(WEIGHTS_ROOT_ENV, repo_root() / "weights")


def output_root() -> Path:
    return _from_env(OUTPUT_ROOT_ENV, repo_root() / "outputs")


def hf_home() -> Path | None:
    value = os.environ.get("HF_HOME")
    return Path(value).expanduser() if value else None


def torch_home() -> Path | None:
    value = os.environ.get("TORCH_HOME")
    return Path(value).expanduser() if value else None


def semantic_encoder_dir() -> Path:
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
    return weights_root().joinpath(*parts)
