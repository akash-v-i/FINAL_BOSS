"""Module 3a: statistical LSB steganalysis.

Two classical, well-documented techniques (Westfeld & Pfitzmann's chi-square
attack, and Fridrich/Goljan/Du's RS analysis) that detect LSB embedding from
pixel statistics alone -- no OCR, no ML model, just the fact that hiding data
in the least-significant bits makes the pixel-value histogram look more
"equalised" than any natural photograph.

Both are implemented directly here (not imported from a third-party library)
since they are standard published algorithms, not proprietary code.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.stats import chi2 as chi2_dist

from app.detectors import AnalysisContext
from app.detectors.payload_extraction import extract_lsb_payload
from app.schemas import ModuleResult, ModuleStatus

VERSION = "0.8.0"

# Below this many pixels per channel, both tests run on too few samples to
# mean anything. Found via manual testing: a 4x4 image (16 pixels, 4 RS
# groups) produced RS divergence=1.5 -- structurally possible but pure
# sampling noise -- and was reported as a confident 1.0 "malicious" score.
# 4096 px (a 64x64 image) is a conservative floor above which the pair-count
# and group-count statistics have enough samples to be worth reporting.
MIN_PIXELS_PER_CHANNEL = 4096

# Fractions of the flattened pixel stream to test, catching embedding that
# only fills part of the image (the classic chi-square attack samples
# cumulatively and watches the p-value fall off a cliff at the payload's end;
# testing several window sizes is a cheap approximation of that).
_WINDOW_FRACTIONS = (0.1, 0.25, 0.5, 1.0)

# Weighted-stego estimate that maps to a score of 0 and of 1 (see ws_score).
WS_FLOOR = 0.2
WS_FULL = 0.5
# Reliability limits for the WS predictor, chosen on clean evaluation crops.
WS_SMOOTH_VARIANCE = 16.0
WS_MEDIAN_VARIANCE_LIMIT = 20.0
WS_MIN_SMOOTH_FRACTION = 0.1

# Above this share of constant-colour blocks the image is graphics, not a photograph.
FLAT_PAGE_FRACTION = 0.6
SMOOTH_FRACTION = 0.9  # a noiseless, computer-made gradient

# RS needs this many usable groups before its divergence is worth trusting.
MIN_INFORMATIVE_GROUPS = 1500

# RS analysis: 1x4 pixel groups, mask pattern taken from Fridrich et al.
_RS_MASK = np.array([0, 1, 1, 0], dtype=np.int8)


def _chi_square_pairs(channel_flat: np.ndarray) -> float:
    """Return the p-value that this byte stream's value-pair histogram
    matches the "equalised pairs" pattern LSB embedding produces. Close to
    1.0 => strong indicator of LSB embedding; close to 0.0 => looks natural.
    """
    histogram = np.bincount(channel_flat, minlength=256).astype(np.float64)
    pairs = histogram.reshape(128, 2)
    expected = pairs.mean(axis=1)
    observed = pairs[:, 0]
    usable = expected >= 4  # drop near-empty bins; they blow up the statistic
    if usable.sum() < 2:
        return 0.0
    chi2_stat = float(np.sum(((observed[usable] - expected[usable]) ** 2) / expected[usable]))
    degrees_of_freedom = int(usable.sum()) - 1
    return float(1 - chi2_dist.cdf(chi2_stat, degrees_of_freedom))


def weighted_stego_estimate(channel: np.ndarray) -> float | None:
    """Weighted-stego (WS) estimate of the share of the LSB plane that was overwritten.

    Fridrich and Goljan's idea: in a natural image a pixel is close to the
    average of its four neighbours, and flipping its low bit moves it a little
    toward or away from that prediction. If the low bits were overwritten with
    random data, the flipped version is, on average, *closer* to the prediction
    than the stored pixel. The correlation between (pixel - flipped pixel) and
    (pixel - prediction) estimates how much was overwritten: about 0 for a clean
    image and about 1 for a fully overwritten plane.

    Unlike a trained classifier it needs no photographs to learn from, so it
    does not suffer from cover-source mismatch, and at the same false-positive
    rate it detects lower embedding rates than chi-square or RS.

    The prediction is only trustworthy where the picture is smooth, so the sum
    runs over smooth pixels only, and the estimator abstains (returns None) when
    the channel is noise- or texture-dominated: measured on clean images, the
    estimate was biased upward exactly there (a white-noise image scored 0.49).
    """
    x = channel.astype(np.float64)
    flipped = (channel ^ 1).astype(np.float64)
    pad = np.pad(x, 1, mode="edge")
    neighbours = np.stack([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]])
    variance = neighbours.var(axis=0)
    if float(np.median(variance)) > WS_MEDIAN_VARIANCE_LIMIT:
        return None
    smooth = variance <= WS_SMOOTH_VARIANCE
    if float(smooth.mean()) < WS_MIN_SMOOTH_FRACTION:
        return None
    prediction = neighbours.mean(axis=0)
    weight = np.where(smooth, 1.0 / (5.0 + variance), 0.0)
    return float(2.0 * np.sum(weight * (x - flipped) * (x - prediction)) / np.sum(weight))


def ws_score(rgb: np.ndarray) -> tuple[float | None, float]:
    """(mean WS estimate over the usable channels or None, a 0-1 score).

    Scale: on 1,120 clean evaluation crops the 95th percentile of the estimate
    was 0.14 and the 99th 0.26, so 0.2 maps to zero and 0.5 (half the plane
    overwritten) maps to one."""
    values = [v for v in (weighted_stego_estimate(rgb[:, :, i]) for i in range(3)) if v is not None]
    if not values:
        return None, 0.0
    estimate = float(np.mean(values))
    return round(estimate, 4), round(float(np.clip((estimate - WS_FLOOR) / (WS_FULL - WS_FLOOR), 0.0, 1.0)), 4)


def flat_fraction(rgb: np.ndarray) -> float:
    """Share of 8x8 blocks whose pixels are (almost) all the same value. A
    scanned page, slide or screenshot is mostly such blocks; a photograph, or a
    flat image with a payload written into its low bits, is not (embedding adds
    +-1 noise to every block)."""
    gray = rgb.mean(axis=2)
    h, w = gray.shape
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    if h8 == 0 or w8 == 0:
        return 0.0
    blocks = gray[:h8, :w8].reshape(h8 // 8, 8, w8 // 8, 8)
    return float((blocks.std(axis=(1, 3)) < 0.25).mean())


def smooth_fraction(rgb: np.ndarray) -> float:
    """Share of pixels that continue their neighbours' trend almost exactly, as
    in a computer-made gradient. Camera noise breaks this in a photograph, and
    so does data written into the low bits."""
    values = rgb.astype(np.int16)
    if values.shape[0] < 3 or values.shape[1] < 3:
        return 0.0
    across = np.abs(np.diff(values, n=2, axis=1))[1:-1] <= 1
    down = np.abs(np.diff(values, n=2, axis=0))[:, 1:-1] <= 1
    return float((across & down).mean())


def chi_square_score(channel: np.ndarray) -> dict:
    flat = channel.reshape(-1)
    n = flat.size
    per_window = {}
    best_p = 0.0
    for fraction in _WINDOW_FRACTIONS:
        count = max(8, int(n * fraction))
        p_value = _chi_square_pairs(flat[:count])
        per_window[f"{int(fraction * 100)}pct"] = round(p_value, 4)
        best_p = max(best_p, p_value)
    return {"max_p_value": round(best_p, 4), "by_window": per_window}


def _flip_f1(values: np.ndarray) -> np.ndarray:
    """F1: swap each LSB pair (2k, 2k+1) -- toggling the least significant bit."""
    return values ^ 1


def _flip_f_neg1(values: np.ndarray) -> np.ndarray:
    """F-1: swap each shifted pair (2k-1, 2k), clamped at the boundary."""
    shifted = np.where(values % 2 == 0, values.astype(np.int16) - 1, values.astype(np.int16) + 1)
    return np.clip(shifted, 0, 255).astype(np.uint8)


def _discrimination(groups: np.ndarray) -> np.ndarray:
    """Fridrich's discrimination function, per group: sum of absolute
    differences between consecutive pixels. Noisier group => larger value."""
    return np.abs(np.diff(groups.astype(np.int16), axis=1)).sum(axis=1)


def rs_analysis(channel: np.ndarray) -> dict:
    flat = channel.reshape(-1)
    usable_len = (flat.size // 4) * 4
    groups = flat[:usable_len].reshape(-1, 4)

    # RS analysis is only meaningful where flipping a low bit can change the
    # local noise level. A group containing a saturated value (0 or 255 cannot
    # move one way) or a constant group (a flat region) reacts to the flips
    # for reasons that have nothing to do with embedding. Documents, slides
    # and screenshots are mostly such groups, and without this filter a
    # perfectly clean white page scored a confident 1.0.
    informative = (groups.min(axis=1) > 0) & (groups.max(axis=1) < 255) & (groups.max(axis=1) != groups.min(axis=1))
    if int(informative.sum()) < MIN_INFORMATIVE_GROUPS:
        return {
            "regular_pct": 0.0,
            "singular_pct": 0.0,
            "regular_pct_negmask": 0.0,
            "singular_pct_negmask": 0.0,
            "divergence": 0.0,
            "normalized_score": 0.0,
            "informative_groups": int(informative.sum()),
            "note": "Too little textured, unsaturated content for RS analysis to mean anything.",
        }
    groups = groups[informative]

    apply_at = _RS_MASK == 1
    flipped_pos = groups.copy()
    flipped_neg = groups.copy()
    flipped_pos[:, apply_at] = _flip_f1(groups[:, apply_at])
    flipped_neg[:, apply_at] = _flip_f_neg1(groups[:, apply_at])

    f_original = _discrimination(groups)
    f_pos = _discrimination(flipped_pos)
    f_neg = _discrimination(flipped_neg)

    r_mask = int(np.sum(f_pos > f_original))
    s_mask = int(np.sum(f_pos < f_original))
    r_neg = int(np.sum(f_neg > f_original))
    s_neg = int(np.sum(f_neg < f_original))

    total = max(1, len(groups))
    r_pct, s_pct = r_mask / total, s_mask / total
    r_neg_pct, s_neg_pct = r_neg / total, s_neg / total

    # In a clean image R_M ~ R_-M and S_M ~ S_-M, with R > S. Embedding pulls
    # R_M and R_-M (and S_M and S_-M) apart. This gap is a monotonic proxy
    # for embedding rate; we report it directly rather than solving Fridrich's
    # full quadratic for an exact rate estimate (documented simplification --
    # a good next step, not required for a working risk signal).
    divergence = abs((r_pct - s_pct) - (r_neg_pct - s_neg_pct))
    # Empirically, clean natural images sit under ~0.05; scale so 0.05 -> 0
    # and 0.30+ -> 1, clipped.
    normalized = float(np.clip((divergence - 0.05) / 0.25, 0.0, 1.0))

    return {
        "regular_pct": round(r_pct, 4),
        "singular_pct": round(s_pct, 4),
        "regular_pct_negmask": round(r_neg_pct, 4),
        "singular_pct_negmask": round(s_neg_pct, 4),
        "divergence": round(divergence, 4),
        "normalized_score": round(normalized, 4),
        "informative_groups": int(len(groups)),
    }


class StatisticalStegoDetector:
    name = "statistical_stego"
    version = VERSION

    def analyse(self, context: AnalysisContext) -> ModuleResult:
        with Image.open(context.source_path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)

        # Extraction is independent of image size and of how much of the LSB
        # plane a payload occupies, so it always runs -- it's the only
        # component that can see a short hidden prompt.
        payload = extract_lsb_payload(rgb)

        if rgb[:, :, 0].size < MIN_PIXELS_PER_CHANNEL:
            if payload["found"]:
                return ModuleResult(
                    module=self.name,
                    status=ModuleStatus.COMPLETED,
                    version=self.version,
                    score=payload["score"],
                    findings={
                        "payload": payload,
                        "interpretation": (
                            "Chi-square/RS were skipped (image too small) but readable text "
                            "was extracted from the LSB plane."
                        ),
                    },
                )
            return ModuleResult(
                module=self.name,
                status=ModuleStatus.SKIPPED,
                version=self.version,
                warnings=[
                    f"Image has only {rgb[:, :, 0].size} pixels per channel; "
                    f"chi-square/RS steganalysis needs at least {MIN_PIXELS_PER_CHANNEL} "
                    "to produce a statistically meaningful score."
                ],
            )

        # Both tests model the noise of a natural photograph. On a page that is
        # mostly constant colour (documents, slides, screenshots) the pair
        # histogram and the RS groups reflect typography, not embedding, and
        # measured false positives on clean rendered pages. Abstain there;
        # the payload check above still runs on every image.
        flat = flat_fraction(rgb)
        smooth = smooth_fraction(rgb)
        if flat >= FLAT_PAGE_FRACTION or smooth >= SMOOTH_FRACTION:
            return ModuleResult(
                module=self.name,
                status=ModuleStatus.COMPLETED,
                version=self.version,
                score=round(payload["score"], 4),
                findings={
                    "payload": payload,
                    "payload_component": payload["score"],
                    "chi_square_component": 0.0,
                    "rs_component": 0.0,
                    "flat_fraction": round(flat, 3),
                    "interpretation": (
                        (
                            f"{flat:.0%} of this image is flat colour, like a document or screenshot. "
                            if flat >= FLAT_PAGE_FRACTION
                            else "This is a noiseless, computer-made gradient. "
                        )
                        + "The chi-square and RS tests assume photographic noise and were skipped; only the readable-payload check applies."
                    ),
                },
            )

        channel_names = ("red", "green", "blue")
        chi_results = {}
        rs_results = {}
        for index, channel_name in enumerate(channel_names):
            channel = rgb[:, :, index]
            chi_results[channel_name] = chi_square_score(channel)
            rs_results[channel_name] = rs_analysis(channel)

        # Chi-square: require *every* channel to look equalised, and judge the
        # whole image, not the best of twelve (3 channels x 4 windows) tries.
        # The earlier version took the maximum of those twelve p-values, which
        # is a multiple-comparisons error: even on clean photos some p-value is
        # usually high, and it measured 55% false positives (32% at the 0.95
        # block bar) across eight held-out photographs. Min-over-channels of
        # the full-image p-value measures 9% / 1%. LSB embedders write all
        # three channels, so this costs detection only at low embedding rates,
        # which the classical test cannot separate from natural pair structure
        # anyway. (Short prompts are covered by payload extraction instead.)
        chi_score = min(result["by_window"]["100pct"] for result in chi_results.values())
        rs_score = max(result["normalized_score"] for result in rs_results.values())
        ws_estimate, ws_component = ws_score(rgb)
        combined = round(max(chi_score, rs_score, ws_component, payload["score"]), 4)

        findings = {
            "chi_square": chi_results,
            "rs_analysis": rs_results,
            "chi_square_component": chi_score,
            "rs_component": rs_score,
            "ws_estimate": ws_estimate,
            "ws_component": ws_component,
            "payload_component": payload["score"],
            "payload": payload,
            "interpretation": (
                "chi_square / rs close to 1.0 indicate the pixel LSBs look artificially "
                "equalised (needs a sizeable fraction of the plane overwritten). The payload "
                "component instead tries to read text straight out of the LSB plane, which "
                "is the only check that can see a short hidden prompt. Natural photographs "
                "score low on all three."
            ),
        }

        return ModuleResult(
            module=self.name,
            status=ModuleStatus.COMPLETED,
            version=self.version,
            score=combined,
            findings=findings,
        )
