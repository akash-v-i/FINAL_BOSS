"""Module 3b: data hidden in the frequency (DCT) domain.

LSB analysis looks at pixels; this looks at the 8x8-block DCT coefficients, in
two ways depending on the file.

Lossless pictures: hiding in the frequency domain snaps chosen coefficients onto
a grid (multiples of a step), which survives saving as pixels only if the step
is coarse. So the sign of hiding is a coarse grid at a few frequencies. Other
things leave grids too, and each is ruled out:
  - a past JPEG compression also leaves the differences between neighbouring
    block averages on a grid, or fine grids at many other frequencies;
  - sharpened or noisy former JPEGs keep a grid only at high frequencies, so two
    low ones are required;
  - repeated patterns (stripes, pixel art) give identical blocks, counted once;
  - sharp edges cluster values in a few blocks only, so a grid needs support.

JPEG files: every coefficient is on a grid already, so the trained Aletheia
detectors for F5/nsF5, steghide and OutGuess are used, with the pass marks in
aletheia_calibration.json.

Either way this is an estimate: it says data is probably there, not what it is.
The pair-counting chi-square test used here before found none of the test
images: parity hiding barely changes the counts it compared.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, JpegImagePlugin
from scipy.fft import dctn

from app.detectors import AnalysisContext
from app.schemas import ModuleResult, ModuleStatus

VERSION = "1.0.0"

# The first 27 AC frequencies in JPEG's zigzag order, where hiding normally goes.
_FREQUENCIES = [
    (0, 1), (1, 0), (2, 0), (1, 1), (0, 2), (0, 3), (1, 2), (2, 1), (3, 0), (4, 0), (3, 1), (2, 2), (1, 3),
    (0, 4), (0, 5), (1, 4), (2, 3), (3, 2), (4, 1), (5, 0), (6, 0), (5, 1), (4, 2), (3, 3), (2, 4), (1, 5), (0, 6),
]  # fmt: skip
_STEPS = np.arange(2, 65, dtype=np.float64)
_DC_STEPS = np.arange(2, 64.25, 0.25)  # finer: a brightness or contrast change rescales the grid
COARSE_STEP = 8  # smaller grids do not survive the rounding to whole pixel values
ON_COARSE_GRID, ON_FINE_GRID = 0.15, 0.1  # mean cosine: 0 = no grid, 1 = exactly on it
DC_GRID = 0.2  # block averages' differences this close to a grid mean a past JPEG compression
MIN_SUPPORT = 0.08  # share of blocks whose value must take part in a grid
MIN_BLOCKS, MAX_BLOCKS = 200, 20000
MIN_LOW_FREQUENCIES, MAX_FREQUENCIES = 2, 12  # fewer is chance; more is JPEG compression
MAX_OTHER_FINE = 3
DETECTED_SCORE = 0.8  # enough to flag; a statistical estimate should not block on its own

# The standard JPEG luminance table (quality 50), used by the reference hider in app.embedding.
DEFAULT_LUMA_QUANT_TABLE = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float64,
)


def _block_dct_coefficients(gray: np.ndarray) -> np.ndarray:
    """The 8x8 DCT of each block (also used by the sanitizer's test)."""
    height, width = gray.shape[0] // 8 * 8, gray.shape[1] // 8 * 8
    blocks = gray[:height, :width].astype(np.float32).reshape(height // 8, 8, width // 8, 8).swapaxes(1, 2)
    return dctn(blocks.reshape(-1, 8, 8) - 128.0, axes=(1, 2), norm="ortho")


def _average_grid(luma: np.ndarray) -> float:
    """Do neighbouring block averages differ by multiples of one step? Differences,
    not the averages themselves: in a dark or flat photo the averages sit so
    close together that they look like a grid."""
    height, width = luma.shape[0] // 8 * 8, luma.shape[1] // 8 * 8
    averages = luma[:height, :width].reshape(height // 8, 8, width // 8, 8).mean(axis=(1, 3)) * 8
    steps = np.concatenate([np.diff(averages, axis=0).ravel(), np.diff(averages, axis=1).ravel()])
    steps = np.abs(steps[:: len(steps) // MAX_BLOCKS + 1])[:, None]
    far = steps >= _DC_STEPS / 2
    count = far.sum(axis=0)
    mean = (np.cos(2 * np.pi * steps / _DC_STEPS) * far).sum(axis=0) / np.maximum(count, 1)
    mean[count < 64] = 0
    return float(mean.max())


def grid_features(luma: np.ndarray) -> dict:
    """How close each frequency's coefficients, and the block averages, sit to a grid."""
    coefficients = _block_dct_coefficients(luma).reshape(-1, 64)
    coefficients = coefficients[:: len(coefficients) // MAX_BLOCKS + 1]
    coefficients = coefficients[np.abs(coefficients[:, 1:]).max(axis=1) >= 1]  # flat blocks say nothing
    coefficients = np.unique(np.round(coefficients, 1), axis=0)
    blocks = len(coefficients)
    coarse, fine, support = (np.zeros(len(_FREQUENCIES)) for _ in range(3))
    if blocks < MIN_BLOCKS:
        return {"blocks": blocks, "dc": 0.0, "coarse": coarse, "fine": fine, "support": support}
    dc = _average_grid(luma)
    for index, (row, column) in enumerate(_FREQUENCIES):
        values = np.abs(coefficients[:, row * 8 + column])[:, None]
        far = values >= _STEPS / 2  # values near zero fit every grid
        count = far.sum(axis=0)
        mean = (np.cos(2 * np.pi * values / _STEPS) * far).sum(axis=0) / np.maximum(count, 1)
        mean[count < 64] = 0
        is_coarse = _STEPS >= COARSE_STEP
        best = int(np.argmax(np.where(is_coarse, mean, -1)))
        coarse[index], support[index] = max(mean[best], 0), count[best] / blocks
        fine[index] = max(mean[~is_coarse].max(), 0)
    return {"blocks": blocks, "dc": dc, "coarse": coarse, "fine": fine, "support": support}


def selective_grid(luma: np.ndarray, features: dict | None = None) -> dict:
    features = features or grid_features(luma)
    on_coarse = (features["coarse"] >= ON_COARSE_GRID) & (features["support"] >= MIN_SUPPORT)
    low = sum(bool(on) for (row, column), on in zip(_FREQUENCIES, on_coarse) if row + column <= 4)
    other_fine = int(((features["fine"] >= ON_FINE_GRID) & ~on_coarse).sum())
    was_jpeg = features["dc"] >= DC_GRID
    hidden = (
        not was_jpeg
        and low >= MIN_LOW_FREQUENCIES
        and int(on_coarse.sum()) <= MAX_FREQUENCIES
        and other_fine <= MAX_OTHER_FINE
    )
    return {
        "hidden_data_likely": hidden,
        "frequencies_on_coarse_grid": [f"({row},{column})" for (row, column), on in zip(_FREQUENCIES, on_coarse) if on],
        "other_frequencies_on_fine_grid": other_fine,
        "past_jpeg_compression": bool(was_jpeg),
        "distinct_blocks": int(features["blocks"]),
        "strongest": round(float(features["coarse"].max()), 4),
    }


def _jpeg_detectors(path: Path, rgb: np.ndarray) -> dict:
    """Aletheia's detectors for hiding in JPEG coefficients, where installed."""
    from app import aletheia
    from app.extract import CALIBRATION

    if min(rgb.shape[:2]) < 256 or not CALIBRATION.exists():
        return {"hidden_data_likely": False, "detectors": "need a JPEG of at least 256x256 pixels"}
    with Image.open(path) as jpeg:
        family = "jpg444" if JpegImagePlugin.get_sampling(jpeg) == 0 else "jpg420"
    table = json.loads(CALIBRATION.read_text(encoding="utf-8"))["families"][family]
    usable = [method for method, entry in table.items() if entry["usable"] and aletheia.available(method)]
    if not usable:
        return {"hidden_data_likely": False, "detectors": "not installed (scripts/get_aletheia_models.py)"}
    scores = aletheia.probabilities(rgb, usable)
    hits = [aletheia.JPEG.get(m, m) for m, p in scores.items() if p >= table[m]["threshold"]]
    return {
        "hidden_data_likely": bool(hits),
        "looks_like": hits,
        "detector_scores": {aletheia.JPEG.get(m, m): round(p, 4) for m, p in scores.items()},
    }


class DctAnalysisDetector:
    name = "dct_analysis"
    version = VERSION

    def analyse(self, context: AnalysisContext) -> ModuleResult:
        with Image.open(context.source_path) as image:
            is_jpeg = image.format == "JPEG"
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            luma = None if is_jpeg else np.asarray(image.convert("RGB").convert("YCbCr"))[:, :, 0]

        blocks = (rgb.shape[0] // 8) * (rgb.shape[1] // 8)
        if blocks == 0:
            return ModuleResult(
                module=self.name,
                status=ModuleStatus.SKIPPED,
                version=self.version,
                warnings=["Image too small for an 8x8 DCT block grid"],
            )

        if is_jpeg:
            findings = {"method": "trained JPEG detectors", **_jpeg_detectors(context.source_path, rgb)}
        else:
            findings = {"method": "grid at selected frequencies", **selective_grid(luma.astype(np.float64))}
        findings["block_count"] = blocks

        return ModuleResult(
            module=self.name,
            status=ModuleStatus.COMPLETED,
            version=self.version,
            score=DETECTED_SCORE if findings["hidden_data_likely"] else 0.0,
            findings=findings,
        )
