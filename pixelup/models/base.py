"""The single interface every upsampler in this repo implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Tuple

import torch
import torch.nn as nn

__all__ = ["GUIDE_NORMALIZATIONS", "Upsampler"]

GUIDE_NORMALIZATIONS = ("imagenet", "vfm")


class Upsampler(nn.Module, ABC):
    """Base class for feature upsamplers.

    Subclasses implement exactly one method, :meth:`forward`, which lifts a
    low-resolution target-VFM feature map to a requested output grid using the
    input image as guidance.

    Attributes:
        guide_normalization: Which normalization the ``image`` argument carries.
            ``"imagenet"`` (the default, and what PixelUp is trained on) means
            ImageNet mean/std. ``"vfm"`` means the target VFM's own mean/std;
            only JAFAR declares it, because JAFAR's own image encoder was trained
            on backbone-normalized input. Tasks read this attribute to pick which
            of the two normalizations of the same image to hand over, so a
            subclass that gets it wrong is silently mis-fed rather than broken.
    """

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
        """Upsample ``features`` to ``output_size``, guided by ``image``.

        Args:
            image: Guidance image, ``(B, 3, H, W)`` float, normalized according
                to :attr:`guide_normalization`. ``H``/``W`` are the probe's input
                resolution (448 under the paper protocol), not ``output_size``.
            features: Frozen target-VFM feature map ``V_LR``, ``(B, C, h, w)``,
                where ``C`` is the VFM's channel width and ``h``/``w`` its patch
                grid. The upsampler must not assume any particular ``C``.
            output_size: ``(H_out, W_out)`` of the returned map.
            *args: Unused; accepted so tasks can pass extras uniformly.
            **kwargs: Unused; accepted so tasks can pass extras uniformly.

        Returns:
            ``V_HR``, ``(B, C, H_out, W_out)``, with the same channel count as
            ``features`` so a probe head sized on the VFM's width applies
            directly.
        """
