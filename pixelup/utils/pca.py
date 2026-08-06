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
    mean: torch.Tensor
    components: torch.Tensor
    reference_mean: torch.Tensor
    reference_std: torch.Tensor

    def project(self, features: torch.Tensor, match_reference_scale: bool = False) -> torch.Tensor:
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
    flat = torch.cat([p.reshape(-1, p.shape[-1]) for p in projections], dim=0)
    lo = flat.quantile(low, dim=0)
    hi = flat.quantile(high, dim=0)
    return [((p - lo) / (hi - lo + 1e-8)).clamp(0, 1) for p in projections]
