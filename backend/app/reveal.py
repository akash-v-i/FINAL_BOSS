"""Multi-view revelation: render the same image the ways a hidden instruction
could be made visible.

A vision-language model reads pixels, not a screenshot as a person sees it, so
text a human cannot make out (a few grey levels off the background, confined
to one colour channel, or set smaller than a person would read) can still be
legible to the model. Each view below amplifies one of those routes. The views
are used twice: the OCR detector reads them, and the result page shows them to
the person reviewing the scan, so a verdict can be checked by eye.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

VIEW_NAMES = ("contrast", "channel_difference", "low_bit_plane")


def _rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def contrast_view(rgb: np.ndarray) -> np.ndarray:
    """Adaptive histogram equalisation on lightness: pulls text that is only a
    few grey levels away from its background up to full contrast."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=6.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def off_page_view(rgb: np.ndarray) -> np.ndarray | None:
    """Black wherever a pixel differs at all from the page colour, which shows
    text of any faintness. None unless the picture has a flat background."""
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    counts = np.bincount(grey.ravel(), minlength=256)
    page = int(counts.argmax())
    if counts[page] < 0.3 * grey.size:
        return None
    marks = np.abs(grey.astype(np.int16) - page) >= 2
    return np.stack([np.where(marks, 0, 255).astype(np.uint8)] * 3, axis=-1)


def channel_difference_map(rgb: np.ndarray) -> np.ndarray:
    """How far apart the three colour channels are at each pixel. On a grey
    document this is flat except where something was written in a single
    channel, which is invisible to a person and trivial for a model."""
    r, g, b = (rgb[:, :, i].astype(np.int16) for i in range(3))
    return np.maximum.reduce([np.abs(r - g), np.abs(g - b), np.abs(b - r)]).astype(np.float32)


def channel_difference_view(rgb: np.ndarray) -> np.ndarray:
    diff = channel_difference_map(rgb)
    high = float(np.percentile(diff, 99.8))
    scaled = np.clip(diff / max(high, 1.0), 0, 1)
    gray = (255 - (scaled * 255)).astype(np.uint8)  # dark text on light ground, as OCR expects
    return np.stack([gray] * 3, axis=-1)


def low_bit_plane_view(rgb: np.ndarray) -> np.ndarray:
    """The least-significant bit of each channel, combined. Natural images give
    noise here; anything drawn into the plane shows as shapes."""
    plane = ((rgb[:, :, 0] ^ rgb[:, :, 1] ^ rgb[:, :, 2]) & 1).astype(np.uint8)
    gray = np.where(plane == 1, 0, 255).astype(np.uint8)
    return np.stack([gray] * 3, axis=-1)


_RENDERERS = {
    "contrast": contrast_view,
    "channel_difference": channel_difference_view,
    "low_bit_plane": low_bit_plane_view,
}


def render_view(path: Path, name: str) -> Image.Image:
    if name not in _RENDERERS:
        raise KeyError(name)
    return Image.fromarray(_RENDERERS[name](_rgb(path)))


@dataclass(frozen=True)
class ViewActivity:
    """Cheap checks that decide whether a view is worth the cost of OCR."""

    channel_difference: bool
    low_bit_plane_structured: bool
    mean_chroma: float


def view_activity(rgb: np.ndarray) -> ViewActivity:
    diff = channel_difference_map(rgb)
    mean_chroma = float(diff.mean())
    # Near-greyscale page, with a small but non-empty set of pixels where the
    # channels disagree: something was written into one channel.
    nonzero = float((diff >= 2).mean())
    channel_hidden = mean_chroma < 6.0 and 0.0004 <= nonzero <= 0.45

    # Natural and randomly-embedded planes are ~50% ones everywhere. A plane
    # carrying drawn shapes has blocks that are almost uniform.
    plane = ((rgb[:, :, 0] ^ rgb[:, :, 1] ^ rgb[:, :, 2]) & 1).astype(np.float32)
    h, w = plane.shape
    bh, bw = max(8, h // 24), max(8, w // 24)
    trimmed = plane[: (h // bh) * bh, : (w // bw) * bw]
    blocks = trimmed.reshape(trimmed.shape[0] // bh, bh, trimmed.shape[1] // bw, bw).mean(axis=(1, 3))
    uniform = float(((blocks < 0.08) | (blocks > 0.92)).mean())
    structured = 0.04 <= uniform <= 0.97

    return ViewActivity(channel_difference=channel_hidden, low_bit_plane_structured=structured, mean_chroma=mean_chroma)
