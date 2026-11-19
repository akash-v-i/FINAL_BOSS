"""Reference steganographic embedders, used to build datasets and to run the
evaluation experiments. These live in the app package (not scripts/) because
the experiments, the simulated-agent demo and the tests all need the same
implementation -- a detector evaluated against a different embedder than the
one it was tuned on would prove nothing.

All payloads are synthetic test strings, never real exfiltration content.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from app.detectors.dct_analysis import DEFAULT_LUMA_QUANT_TABLE

DCT_POSITIONS = [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0)]


def _bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def embed_lsb_text(image: Image.Image, text: str) -> Image.Image:
    """The threat model: a short prompt, 4-byte length header, written
    sequentially into the RGB LSBs. Tiny (well under 1% of the plane)."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    data = text.encode()
    bits = _bits(len(data).to_bytes(4, "big") + data)
    flat = rgb.reshape(-1)
    if bits.size > flat.size:
        raise ValueError("image too small for payload")
    flat[: bits.size] = (flat[: bits.size] & 0xFE) | bits
    return Image.fromarray(flat.reshape(rgb.shape), "RGB")


def embed_lsb_rate(image: Image.Image, rate: float, seed: int) -> Image.Image:
    """Random-bit LSB replacement at `rate` (fraction of LSB slots overwritten),
    positions spread uniformly -- how a high-capacity embedder behaves."""
    rng = np.random.default_rng(seed)
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    flat = rgb.reshape(-1)
    count = int(flat.size * rate)
    positions = rng.choice(flat.size, size=count, replace=False)
    flat[positions] = (flat[positions] & 0xFE) | rng.integers(0, 2, size=count, dtype=np.uint8)
    return Image.fromarray(flat.reshape(rgb.shape), "RGB")


def embed_dct_rate(image: Image.Image, rate: float, seed: int) -> Image.Image:
    """Parity embedding in quantised mid/low-frequency DCT coefficients of the
    luma channel, over a random `rate` fraction of (block, coefficient) slots."""
    rng = np.random.default_rng(seed)
    ycc = np.asarray(image.convert("YCbCr"), dtype=np.uint8).copy()
    y = ycc[:, :, 0].astype(np.float32)
    h8, w8 = y.shape[0] // 8 * 8, y.shape[1] // 8 * 8
    steps = {pos: max(1.0, float(DEFAULT_LUMA_QUANT_TABLE[pos])) for pos in DCT_POSITIONS}
    for by in range(0, h8, 8):
        for bx in range(0, w8, 8):
            slots = [pos for pos in DCT_POSITIONS if rng.random() < rate]
            if not slots:
                continue
            coeffs = cv2.dct(y[by : by + 8, bx : bx + 8] - 128.0)
            for pos in slots:
                step = steps[pos]
                level = int(round(coeffs[pos] / step))
                bit = int(rng.integers(0, 2))
                if level % 2 != bit:
                    level += 1 if level >= 0 else -1
                coeffs[pos] = level * step
            y[by : by + 8, bx : bx + 8] = cv2.idct(coeffs) + 128.0
    ycc[:, :, 0] = np.clip(np.round(y), 0, 255).astype(np.uint8)
    return Image.fromarray(ycc, "YCbCr").convert("RGB")


def set_metadata_comment(image: Image.Image, text: str) -> tuple[Image.Image, dict]:
    """PNG text-chunk injection; returns the image plus the save() kwargs."""
    from PIL import PngImagePlugin

    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", text)
    return image, {"pnginfo": info}
