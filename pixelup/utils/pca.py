"""Shared-basis PCA for turning feature maps into comparable RGB images.

Every panel in a figure row must be projected through the *same* three
components, otherwise identical features get different colours and the figure
says nothing. Two fitting modes are used:

LR-fit
    Fit on the target VFM's low-resolution map and project every upsampler's
    output through it. All methods emit into that same space, and only the
    reference map has to be held in memory at once.
HR-fit
    Fit on the concatenation of the high-resolution maps being compared. Use it
    when the panels do not share a common low-resolution parent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

__all__ = ["FeaturePCA", "fit_feature_pca", "quantile_rgb"]


def _tokens(features: torch.Tensor) -> torch.Tensor:
    if features.ndim != 4 or features.shape[0] != 1:
        raise ValueError(f"expected a (1, C, H, W) feature map, got {tuple(features.shape)}")
    return features.flatten(2).squeeze(0).T.float()


@dataclass
class FeaturePCA:
    """A fitted projection shared by every map in one figure row.

    Attributes:
        mean: ``(1, C)`` token mean subtracted before projection.
        components: ``(C, n_components)`` projection basis.
        reference_mean: ``(C,)`` per-channel mean of the fitting tokens.
        reference_std: ``(C,)`` per-channel standard deviation of the fitting
            tokens, floored at ``1e-6``.
    """

    mean: torch.Tensor
    components: torch.Tensor
    reference_mean: torch.Tensor
    reference_std: torch.Tensor

    def project(self, features: torch.Tensor, match_reference_scale: bool = False) -> torch.Tensor:
        """Project one feature map onto the shared basis.

        Args:
            features: ``(1, C, H, W)`` feature map.
            match_reference_scale: Standardise the map and rescale it to the
                fitting tokens' per-channel mean and standard deviation first.
                Needed for methods whose output has a much smaller variance than
                the reference, which the shared basis would otherwise crush to a
                constant colour.

        Returns:
            ``(H, W, n_components)`` projection.
        """
        tokens = _tokens(features)
        if match_reference_scale:
            standardised = (tokens - tokens.mean(0)) / tokens.std(0).clamp_min(1e-6)
            tokens = standardised * self.reference_std + self.reference_mean
        height, width = features.shape[-2:]
        return ((tokens - self.mean) @ self.components).reshape(height, width, self.components.shape[1])


def fit_feature_pca(
    features: torch.Tensor | Sequence[torch.Tensor],
    n_components: int = 3,
    niter: int = 8,
) -> FeaturePCA:
    """Fit a shared PCA basis.

    Args:
        features: One ``(1, C, H, W)`` map for LR-fit mode, or a sequence of maps
            whose tokens are concatenated for HR-fit mode.
        n_components: Number of components to keep.
        niter: Subspace iterations for ``torch.pca_lowrank``.

    Returns:
        The fitted :class:`FeaturePCA`.
    """
    maps = [features] if isinstance(features, torch.Tensor) else list(features)
    tokens = torch.cat([_tokens(m) for m in maps], dim=0)
    mean = tokens.mean(0, keepdim=True)
    _, _, basis = torch.pca_lowrank(tokens - mean, q=n_components, niter=niter)
    return FeaturePCA(
        mean=mean,
        components=basis[:, :n_components],
        reference_mean=tokens.mean(0),
        reference_std=tokens.std(0).clamp_min(1e-6),
    )


def quantile_rgb(
    projections: Sequence[torch.Tensor],
    low: float = 0.02,
    high: float = 0.98,
) -> list[torch.Tensor]:
    """Map projections to ``[0, 1]`` RGB using one shared quantile range.

    Args:
        projections: ``(H, W, 3)`` projections from the same :class:`FeaturePCA`.
        low: Lower quantile mapped to 0.
        high: Upper quantile mapped to 1.

    Returns:
        One clamped ``(H, W, 3)`` image per input, in the same order.
    """
    flat = torch.cat([p.reshape(-1, p.shape[-1]) for p in projections], dim=0)
    lo = flat.quantile(low, dim=0)
    hi = flat.quantile(high, dim=0)
    return [((p - lo) / (hi - lo + 1e-8)).clamp(0, 1) for p in projections]
