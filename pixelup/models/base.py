from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Tuple

import torch
import torch.nn as nn

__all__ = ["GUIDE_NORMALIZATIONS", "Upsampler"]

GUIDE_NORMALIZATIONS = ("imagenet", "vfm")


class Upsampler(nn.Module, ABC):
    guide_normalization: str = "imagenet"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()

    @abstractmethod
    def forward(
        self,
        image: torch.Tensor,
        features: torch.Tensor,
        output_size: Tuple[int, int],
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        ...
