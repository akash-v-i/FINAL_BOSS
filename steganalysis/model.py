"""EfficientNet-B0 adapted for steganalysis, plus image loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models import efficientnet_b0

from methods import CLASSES


class StegoNet(nn.Module):
    """Predicts the hiding method (or clean) and the embedding rate.

    The first convolution runs at stride 1 instead of 2: stego noise is a +-1
    change to single pixels and early downsampling throws much of it away.
    """

    def __init__(self, imagenet_weights: Path | None = None):
        super().__init__()
        base = efficientnet_b0()
        if imagenet_weights:
            base.load_state_dict(torch.load(imagenet_weights, map_location="cpu", weights_only=True))
        base.features[0][0].stride = (1, 1)
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.2)
        self.method = nn.Linear(1280, len(CLASSES))
        self.rate = nn.Linear(1280, 1)

    def forward(self, pixels: torch.Tensor):
        """pixels: (N, 3, H, W) in 0..255."""
        x = (pixels / 255.0 - 0.5) / 0.25
        x = self.drop(self.pool(self.features(x)).flatten(1))
        return self.method(x), self.rate(x).squeeze(1)


def to_tensor(pixels: np.ndarray) -> torch.Tensor:
    """HxW or HxWx3 uint8 -> 3xHxW float in 0..255."""
    if pixels.ndim == 2:
        pixels = np.repeat(pixels[..., None], 3, axis=2)
    return torch.from_numpy(np.array(pixels)).permute(2, 0, 1).float()
