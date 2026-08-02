import torch.nn.functional as F

from pixelup.models.base import Upsampler


class Nearest(Upsampler):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, image, features, output_size, *args, **kwargs):
        # Get upsampled features
        features = F.interpolate(features, size=output_size, mode="nearest-exact")
        return features
