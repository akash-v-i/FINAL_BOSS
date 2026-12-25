"""Aletheia's trained steganalysis networks, run with PyTorch.

Aletheia (https://github.com/daniellerch/aletheia, MIT, Daniel Lerch) trained
one EfficientNet-B0 per hiding method on ALASKA2. They are Keras models; the
weights are copied here into torchvision's EfficientNet-B0, with TensorFlow's
padding and batch-norm epsilon, so TensorFlow is not needed. Get them with
scripts/get_aletheia_models.py.

A probability here means "this looks like the method's traces". It never
reads the hidden data.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.fft import dctn
from torch import nn

MODELS = Path(__file__).resolve().parents[1] / "models" / "aletheia"
PATCH = 512
MAX_PATCHES = 4  # each costs a few tenths of a second per method

# method -> name shown to people
SPATIAL = {"lsbr": "LSB replacement", "lsbm": "LSB matching", "hill": "HILL", "uniw": "S-UNIWARD",
           "steganogan": "SteganoGAN"}
JPEG = {"steghide": "steghide", "outguess": "OutGuess", "nsf5": "F5 / nsF5", "juniw": "J-UNIWARD",
        "jmipod": "J-MiPOD"}


class _SamePadConv(nn.Conv2d):
    """TensorFlow's "SAME" padding, which is uneven for even-sized inputs."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pads = []
        for size, kernel, stride in zip(x.shape[:1:-1], self.kernel_size[::-1], self.stride[::-1]):
            total = max((math.ceil(size / stride) - 1) * stride + kernel - size, 0)
            pads += [total // 2, total - total // 2]
        return F.conv2d(F.pad(x, pads), self.weight, self.bias, self.stride, 0, self.dilation, self.groups)


def build() -> nn.Module:
    from torchvision.models import efficientnet_b0

    net = efficientnet_b0(weights=None, num_classes=2)
    for module in net.modules():
        if type(module) is nn.Conv2d:
            module.__class__ = _SamePadConv
        elif isinstance(module, nn.BatchNorm2d):
            module.eps = 1e-3
    return net.eval()


def _layers(net: nn.Module):
    """(Keras layer name, torch module) for every layer with weights."""
    yield "stem_conv", net.features[0][0]
    yield "stem_bn", net.features[0][1]
    for stage in range(1, 8):
        for index, block in enumerate(net.features[stage]):
            prefix = f"block{stage}{'abcd'[index]}_"
            parts = list(block.block)
            if len(parts) == 4:  # blocks that widen first
                expand = parts.pop(0)
                yield prefix + "expand_conv", expand[0]
                yield prefix + "expand_bn", expand[1]
            depthwise, squeeze, project = parts
            yield prefix + "dwconv", depthwise[0]
            yield prefix + "bn", depthwise[1]
            yield prefix + "se_reduce", squeeze.fc1
            yield prefix + "se_expand", squeeze.fc2
            yield prefix + "project_conv", project[0]
            yield prefix + "project_bn", project[1]
    yield "top_conv", net.features[8][0]
    yield "top_bn", net.features[8][1]


def convert(source: Path, target: Path) -> None:
    """Copy one Keras .h5 model into a PyTorch state dict."""
    import h5py

    net = build()
    with h5py.File(source, "r") as stored, torch.no_grad():
        base = stored["model_weights/efficientnet-b0"]

        def put(parameter: torch.Tensor, value: np.ndarray) -> None:
            assert tuple(parameter.shape) == value.shape, (parameter.shape, value.shape)
            parameter.copy_(torch.from_numpy(np.ascontiguousarray(value)))

        for name, module in _layers(net):
            group = base[name]
            if isinstance(module, nn.BatchNorm2d):
                put(module.weight, group["gamma:0"][()])
                put(module.bias, group["beta:0"][()])
                put(module.running_mean, group["moving_mean:0"][()])
                put(module.running_var, group["moving_variance:0"][()])
                continue
            if "depthwise_kernel:0" in group:  # (h, w, channels, 1)
                put(module.weight, group["depthwise_kernel:0"][()].transpose(2, 3, 0, 1))
            else:  # (h, w, in, out)
                put(module.weight, group["kernel:0"][()].transpose(3, 2, 0, 1))
            if module.bias is not None:
                put(module.bias, group["bias:0"][()])
        dense = stored["model_weights/dense/dense"]
        put(net.classifier[1].weight, dense["kernel:0"][()].T)
        put(net.classifier[1].bias, dense["bias:0"][()])
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), target)


def available(method: str) -> bool:
    return (MODELS / f"{method}.pt").exists()


@lru_cache(maxsize=len(SPATIAL) + len(JPEG))
def _network(method: str) -> nn.Module:
    net = build()
    net.load_state_dict(torch.load(MODELS / f"{method}.pt", map_location="cpu", weights_only=True))
    return net


def was_jpeg(rgb: np.ndarray) -> bool:
    """True if a lossless picture was once a JPEG: its 8x8 DCT values still sit
    on the grid the compression left. The pixel-image detectors learned from
    such pictures and call never-compressed ones hidden, so they are only used
    here. On clean test pictures this scored at most 0.03 for never-compressed
    ones and typically 0.6 for former JPEGs (0.2 is the line)."""
    grey = rgb.astype(np.float64) @ (0.299, 0.587, 0.114) - 128
    height, width = grey.shape[0] // 8 * 8, grey.shape[1] // 8 * 8
    blocks = grey[:height, :width].reshape(height // 8, 8, width // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
    coefficients = dctn(blocks, axes=(1, 2), norm="ortho")
    strengths = []
    for row, column in ((0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (1, 2), (2, 1)):
        values = coefficients[:, row, column]
        best = 0.0
        for step in range(2, 17):  # how tightly do the values cluster on multiples of step?
            far = values[np.abs(values) >= step / 2]
            if far.size >= 64:
                best = max(best, float(np.cos(2 * np.pi * far / step).mean()))
        strengths.append(best)
    return sorted(strengths)[-3] >= 0.2  # agreement in at least three frequencies


def patches(rgb: np.ndarray) -> np.ndarray:
    """512x512 pieces covering the picture, as Aletheia cuts them: a smaller
    picture is mirrored out to size, and the last row and column are aligned to
    the edge. Very large pictures are sampled evenly."""
    pad = [(0, max(0, PATCH - rgb.shape[0])), (0, max(0, PATCH - rgb.shape[1])), (0, 0)]
    rgb = np.pad(rgb, pad, mode="symmetric")

    def starts(length: int) -> list[int]:
        return sorted({*range(0, length - PATCH + 1, PATCH), length - PATCH})

    corners = [(y, x) for y in starts(rgb.shape[0]) for x in starts(rgb.shape[1])]
    if len(corners) > MAX_PATCHES:
        corners = [corners[i] for i in np.linspace(0, len(corners) - 1, MAX_PATCHES).astype(int)]
    return np.stack([rgb[y : y + PATCH, x : x + PATCH] for y, x in corners])


@torch.no_grad()
def probabilities(rgb: np.ndarray, methods) -> dict[str, float]:
    """Probability of each method's traces, averaged over the pieces."""
    batch = torch.from_numpy(patches(rgb).transpose(0, 3, 1, 2).copy()).float() / 255
    return {
        method: float(_network(method)(batch).softmax(1)[:, 1].mean())
        for method in methods
        if available(method)
    }
