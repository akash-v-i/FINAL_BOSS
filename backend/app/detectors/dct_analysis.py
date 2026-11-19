"""Module 3b: frequency-domain (DCT) anomaly detection.

LSB analysis looks at pixels; this looks at the same image's 8x8-block DCT
coefficients -- the domain JPEG-based steganography (F5, JSteg-style
embedding) actually operates in.

Implementation note (important): the classic "pairs of values" chi-square
test (same idea as statistical_stego.py) is only statistically meaningful on
*already-quantized* integer data with a small number of discrete levels. A
naive first version of this module ran it on raw, continuously-valued DCT
floats rounded to the nearest integer -- which produced high false-positive
rates, because a smooth continuous histogram looks "paired" by construction,
independent of any embedding. Verified against synthetic clean/stego images
during development; see PRD.md milestone notes.

The fix: recover the real (or, for PNG, a standard default) JPEG luminance
quantization table and quantize our own recomputed block-DCT coefficients
against it, the same way a real JPEG encoder would. That collapses each
coefficient to a small set of discrete integer levels, which is the regime
this test is actually valid in.

Known remaining limitation, documented rather than hidden: for coefficients
whose natural (non-embedded) distribution is already close to symmetric
around zero, the parity/pair-histogram is naturally close to 50/50 even
without embedding, so this specific classical technique has lower true-positive
sensitivity there than on spatial-domain LSBs. It is one signal among five in
the risk engine, not the sole DCT-domain detector -- Module 4's trained CNN
is expected to be the stronger detector for this once trained on our dataset
(PRD section 5/7).
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from scipy.stats import chi2 as chi2_dist

from app.detectors import AnalysisContext
from app.schemas import ModuleResult, ModuleStatus

VERSION = "0.2.0"

# Low/mid-frequency AC positions within each 8x8 block: DC (0,0) is excluded
# since it carries the block's average brightness, not embeddable detail.
_COEFFICIENT_POSITIONS = [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0)]

# Standard IJG baseline luminance quantization table (quality ~50), natural
# (row-major) order, used as a documented approximation when the source has
# no real JPEG quantization table to read (e.g. a PNG).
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

_ZIGZAG = [
    0, 1, 8, 16, 9, 2, 3, 10,
    17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
]  # fmt: skip


def _dezigzag_table(flat_table: list[int]) -> np.ndarray:
    table = np.zeros(64, dtype=np.float64)
    for zigzag_index, natural_index in enumerate(flat_table):
        table[_ZIGZAG[zigzag_index]] = natural_index
    return table.reshape(8, 8)


def _real_or_default_quant_table(source_path) -> tuple[np.ndarray, bool]:
    """Returns (quant_table, is_real). is_real is False when we fell back to
    the default table because the source had no JPEG quantization info."""
    try:
        with Image.open(source_path) as image:
            quantization = getattr(image, "quantization", None)
            if quantization and 0 in quantization:
                return _dezigzag_table(quantization[0]), True
    except Exception:
        pass
    return DEFAULT_LUMA_QUANT_TABLE.copy(), False


def _block_dct_coefficients(gray: np.ndarray) -> np.ndarray:
    height, width = gray.shape
    height8, width8 = height - height % 8, width - width % 8
    if height8 == 0 or width8 == 0:
        return np.empty((0, 8, 8), dtype=np.float32)
    cropped = gray[:height8, :width8].astype(np.float32) - 128.0

    blocks = cropped.reshape(height8 // 8, 8, width8 // 8, 8).swapaxes(1, 2)
    blocks = blocks.reshape(-1, 8, 8)
    return np.stack([cv2.dct(block) for block in blocks])


def _quantized_pairs_chi_square(levels: np.ndarray) -> float:
    """Pairs-of-values chi-square test on already-quantized integer levels.
    Valid here because `levels` has a small, discrete range (see module
    docstring) -- unlike running this directly on raw float coefficients."""
    low, high = int(levels.min()), int(levels.max())
    span = high - low + 1
    if span < 4:
        return 0.0
    n_bins = span if span % 2 == 0 else span + 1
    histogram = np.bincount(levels - low, minlength=n_bins).astype(np.float64)
    pairs = histogram.reshape(-1, 2)
    expected = pairs.mean(axis=1)
    observed = pairs[:, 0]
    usable = expected >= 4
    if usable.sum() < 2:
        return 0.0
    chi2_stat = float(np.sum(((observed[usable] - expected[usable]) ** 2) / expected[usable]))
    degrees_of_freedom = int(usable.sum()) - 1
    return float(1 - chi2_dist.cdf(chi2_stat, degrees_of_freedom))


class DctAnalysisDetector:
    name = "dct_analysis"
    version = VERSION

    def analyse(self, context: AnalysisContext) -> ModuleResult:
        with Image.open(context.source_path) as image:
            gray = np.asarray(image.convert("L"), dtype=np.uint8)

        blocks = _block_dct_coefficients(gray)
        if blocks.shape[0] == 0:
            return ModuleResult(
                module=self.name,
                status=ModuleStatus.SKIPPED,
                version=self.version,
                warnings=["Image too small for an 8x8 DCT block grid"],
            )

        quant_table, table_is_real = _real_or_default_quant_table(context.source_path)

        per_coefficient = {}
        for row, col in _COEFFICIENT_POSITIONS:
            step = max(1.0, quant_table[row, col])
            levels = np.round(blocks[:, row, col] / step).astype(np.int64)
            per_coefficient[f"({row},{col})"] = round(_quantized_pairs_chi_square(levels), 4)

        # Median rather than max: a single coefficient position spiking (a
        # known false-positive mode with strongly periodic content) shouldn't
        # alone decide the score -- a real embedding tends to disturb several
        # coefficient positions at once.
        score = float(np.median(list(per_coefficient.values())))

        findings = {
            "block_count": int(blocks.shape[0]),
            "coefficient_chi_square": per_coefficient,
            "used_real_jpeg_quant_table": table_is_real,
            "interpretation": (
                "Score is the median pairs-of-values chi-square p-value across several "
                "low/mid-frequency coefficient positions, quantized against the image's "
                "real JPEG quantization table (or a standard default table for PNG input). "
                "High values indicate an artificially equalised coefficient distribution, "
                "consistent with frequency-domain steganography. Known limitation: this "
                "classical technique has lower sensitivity for coefficients whose natural "
                "distribution is already near-symmetric around zero; it is one signal among "
                "five, not the sole DCT-domain detector."
            ),
        }

        return ModuleResult(
            module=self.name,
            status=ModuleStatus.COMPLETED,
            version=self.version,
            score=round(score, 4),
            findings=findings,
        )
