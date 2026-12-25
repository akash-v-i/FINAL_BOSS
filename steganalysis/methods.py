"""The hiding algorithms used to build the dataset (conseal's verified simulators).

Spatial methods change pixels; `rate` is bits per pixel (per channel).
JPEG methods change luminance DCT coefficients; `rate` is bits per non-zero AC
coefficient (bpnzAC).
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

# "Advanced" = content-adaptive (hides where changes are hardest to see).
# "Basic" = the classic methods that common tools still use.
ADVANCED_SPATIAL = ("hugo", "wow", "suniward", "hill", "mipod")
BASIC_SPATIAL = ("lsb", "lsbm", "lsbseq", "pvd", "dwtdct")
ADVANCED_JPEG = ("uerd", "juniward", "jmipod", "ebs")
BASIC_JPEG = ("jsteg", "f5", "nsf5")
SPATIAL = BASIC_SPATIAL + ADVANCED_SPATIAL
# dwtdct is the invisible watermark of Stable Diffusion and FLUX; it needs colour.
COLOUR_ONLY = ("dwtdct",)
JPEG = BASIC_JPEG + ADVANCED_JPEG

# Class ids for the model. "neural" is produced during training by hider.py.
CLASSES = ("clean", *SPATIAL, *JPEG, "neural")

RATES = {
    **{m: (0.1, 0.2, 0.4) for m in ADVANCED_SPATIAL},
    **{m: (0.1, 0.25, 0.5, 1.0) for m in ("lsb", "lsbm", "lsbseq")},
    "pvd": (0.25, 0.5, 1.0),
    "dwtdct": (1 / 64,),  # one bit in every 8x8 square
    **{m: (0.2, 0.4) for m in JPEG},
}
QUALITIES = (75, 90, 95)


def _lsb_sequential(pixels: np.ndarray, rate: float, seed: int) -> np.ndarray:
    """Overwrite LSBs from the first pixel on (R,G,B interleaved), as simple tools do."""
    out = pixels.copy().reshape(-1)
    count = int(rate * out.size)
    out[:count] = (out[:count] & 254) | np.random.default_rng(seed).integers(0, 2, count, dtype=np.uint8)
    return out.reshape(pixels.shape)


# OpenCV's 8-bit BGR<->YUV in numpy (checked to match it exactly), because the
# watermark library works in that space and the generator does not ship OpenCV.
def _bgr_to_yuv(bgr: np.ndarray) -> np.ndarray:
    b, g, r = (bgr[..., i].astype(np.int32) for i in range(3))
    y = (b * 1868 + g * 9617 + r * 4899 + (1 << 13)) >> 14
    delta = (128 << 14) + (1 << 13)
    u, v = ((b - y) * 8061 + delta) >> 14, ((r - y) * 14369 + delta) >> 14
    return np.clip(np.stack([y, u, v], -1), 0, 255).astype(np.uint8)


def _yuv_to_bgr(yuv: np.ndarray) -> np.ndarray:
    y, u, v = (yuv[..., i].astype(np.int32) for i in range(3))
    u, v, half = u - 128, v - 128, 1 << 13
    b = y + ((u * 33292 + half) >> 14)
    g = y + ((u * -6472 + v * -9519 + half) >> 14)
    r = y + ((v * 18678 + half) >> 14)
    return np.clip(np.stack([b, g, r], -1), 0, 255).astype(np.uint8)


def _watermark(rgb: np.ndarray, seed: int, bits: np.ndarray | None = None) -> np.ndarray:
    """The "dwtDct" method of the invisible-watermark library (ShieldMnt), ported
    faithfully: Haar approximation of the U channel, 4x4 blocks, one bit in the
    largest value of each block."""
    if rgb.ndim != 3:
        raise ValueError("the watermark needs a colour image")
    if bits is None:
        rng = np.random.default_rng(seed)
        bits = rng.integers(0, 2, int(rng.choice((32, 48, 136))))
    yuv = _bgr_to_yuv(rgb[..., ::-1])
    height, width = rgb.shape[0] // 4 * 4, rgb.shape[1] // 4 * 4
    u = yuv[:height, :width, 1].astype(np.float64)
    a, b, c, d = u[0::2, 0::2], u[0::2, 1::2], u[1::2, 0::2], u[1::2, 1::2]
    low = (a + b + c + d) / 2
    marked, number = low.copy(), 0
    for i in range(low.shape[0] // 4):
        for j in range(low.shape[1] // 4):
            block = marked[i * 4 : i * 4 + 4, j * 4 : j * 4 + 4]  # a view into marked
            at = divmod(1 + int(np.argmax(np.abs(block.ravel()[1:]))), 4)
            value = block[at]
            step = (abs(value) // 36 + 0.25 + 0.5 * bits[number % len(bits)]) * 36
            block[at] = step if value >= 0 else -step
            number += 1
    shift = (marked - low) / 2
    out = u.copy()
    # The library swaps the two detail bands when rebuilding, which transposes
    # each 2x2 square.
    out[0::2, 0::2], out[0::2, 1::2] = a + shift, c + shift
    out[1::2, 0::2], out[1::2, 1::2] = b + shift, d + shift
    yuv[:height, :width, 1] = np.clip(out, 0, 255).astype(np.uint8)
    return _yuv_to_bgr(yuv)[..., ::-1]


# Wu-Tsai ranges: the difference of a pixel pair picks how many bits it carries.
_PVD_LOWER = np.array([0, 8, 16, 32, 64, 128])
_PVD_BITS = np.array([3, 3, 4, 5, 6, 7])


def _pvd(plane: np.ndarray, rate: float, seed: int) -> np.ndarray:
    """Pixel-value differencing: rewrite the difference of neighbouring pixel pairs."""
    flat = plane.astype(np.int32).reshape(-1).copy()
    end = flat.size // 2 * 2
    first, second = flat[0:end:2].copy(), flat[1:end:2].copy()
    difference = second - first
    band = np.searchsorted(_PVD_LOWER, np.abs(difference), "right") - 1
    lower, width = _PVD_LOWER[band], _PVD_BITS[band]
    sign = np.where(difference < 0, -1, 1)

    def shifted(new_difference):
        change = new_difference - difference
        return first - np.ceil(change / 2).astype(np.int32), second + np.floor(change / 2).astype(np.int32)

    # A pair is usable only if even the largest value of its range stays in 0..255.
    low, high = shifted(sign * (lower + (1 << width) - 1))
    usable = (np.minimum(low, high) >= 0) & (np.maximum(low, high) <= 255)
    needed = int(rate * flat.size)
    used = np.cumsum(np.where(usable, width, 0))
    if not used.size or used[-1] < needed:
        raise ValueError("image has too little PVD capacity")
    usable[np.searchsorted(used, needed) + 1 :] = False
    values = np.random.default_rng(seed).integers(0, 1 << width)
    new_first, new_second = shifted(sign * (lower + values))
    flat[0:end:2] = np.where(usable, new_first, first)
    flat[1:end:2] = np.where(usable, new_second, second)
    return flat.reshape(plane.shape).astype(np.uint8)


def _jsteg(coefficients: np.ndarray, rate: float, seed: int) -> np.ndarray:
    """JSteg: sequential LSB replacement in AC coefficients other than 0 and 1."""
    flat = coefficients.copy().reshape(-1)
    ac = np.arange(flat.size) % 64 != 0
    count = int(rate * np.count_nonzero(flat[ac]))
    usable = np.flatnonzero(ac & (flat != 0) & (flat != 1))
    if usable.size < count:
        raise ValueError("image has too little JSteg capacity")
    chosen = usable[:count]
    bits = np.random.default_rng(seed).integers(0, 2, count, dtype=flat.dtype)
    flat[chosen] = (flat[chosen] & ~1) | bits
    return flat.reshape(coefficients.shape)


def _embed_plane(plane: np.ndarray, method: str, rate: float, seed: int) -> np.ndarray:
    import conseal as cl

    if method == "pvd":
        return _pvd(plane, rate, seed)
    if method in ("lsb", "lsbm"):
        modify = cl.LSB_REPLACEMENT if method == "lsb" else cl.LSB_MATCHING
        out = cl.lsb.simulate(plane, rate, modify=modify, seed=seed)
    else:
        out = getattr(cl, method).simulate_single_channel(plane, rate, seed=seed)
    return np.clip(out, 0, 255).astype(np.uint8)


def embed_spatial(pixels: np.ndarray, method: str, rate: float, seed: int) -> np.ndarray:
    """Embed into a uint8 HxW or HxWx3 image; colour channels are independent."""
    if method == "lsbseq":
        return _lsb_sequential(pixels, rate, seed)
    if method == "dwtdct":
        return _watermark(pixels, seed)
    if pixels.ndim == 2:
        return _embed_plane(pixels, method, rate, seed)
    return np.stack(
        [_embed_plane(pixels[..., c], method, rate, seed + c) for c in range(3)], axis=-1
    )


def to_jpeg(pixels: np.ndarray, quality: int) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "JPEG", quality=quality, subsampling=2)
    return buffer.getvalue()


def embed_jpeg(cover: bytes, method: str, rate: float, seed: int) -> bytes:
    """Embed into the luminance coefficients of a JPEG and return the new file."""
    import conseal as cl
    import jpeglib

    with tempfile.TemporaryDirectory() as tmp:
        source, target = Path(tmp) / "c.jpg", Path(tmp) / "s.jpg"
        source.write_bytes(cover)
        jpeg = jpeglib.read_dct(str(source))
        jpeg.load()
        if method == "jsteg":
            jpeg.Y = _jsteg(jpeg.Y, rate, seed)
        elif method == "f5":
            jpeg.Y = cl.F5.simulate_single_channel(jpeg.Y, rate, seed=seed)
        elif method == "nsf5":
            jpeg.Y = cl.nsF5.simulate_single_channel(jpeg.Y, rate, seed=seed)
        elif method == "ebs":
            jpeg.Y = cl.ebs.simulate_single_channel(jpeg.Y, jpeg.qt[0], rate, seed=seed)
        elif method == "uerd":
            jpeg.Y = cl.uerd.simulate_single_channel(jpeg.Y, jpeg.qt[0], rate, seed=seed)
        elif method == "jmipod":
            jpeg.Y = cl.jmipod.simulate_single_channel(jpeg.Y, jpeg.qt[0], rate, seed=seed)
        elif method == "juniward":
            spatial = jpeglib.read_spatial(str(source), jpeglib.JCS_GRAYSCALE).spatial[..., 0]
            jpeg.Y = cl.juniward.simulate_single_channel(spatial, jpeg.Y, jpeg.qt[0], rate, seed=seed)
        else:
            raise ValueError(f"unknown JPEG method {method}")
        jpeg.write_dct(str(target))
        return target.read_bytes()
