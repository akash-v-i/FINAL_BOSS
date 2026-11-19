from pathlib import Path

import numpy as np
from PIL import Image

from app.detectors import AnalysisContext
from app.detectors.statistical_stego import StatisticalStegoDetector
from app.media import inspect_image
from app.schemas import MediaType, ModuleStatus


def _run(path: Path):
    inspected = inspect_image(path, MediaType.PNG)
    context = AnalysisContext(job_id="t", source_path=path, artifact_dir=path.parent, media=inspected.info)
    return StatisticalStegoDetector().analyse(context)


def test_clean_image_scores_low(clean_image: Path):
    result = _run(clean_image)
    assert result.status == ModuleStatus.COMPLETED
    assert result.score < 0.5


def test_full_lsb_embedding_scores_higher_than_clean(clean_image: Path, lsb_stego_image: Path):
    clean_result = _run(clean_image)
    stego_result = _run(lsb_stego_image)
    assert stego_result.score > clean_result.score


def test_full_lsb_embedding_scores_near_certain(lsb_stego_image: Path):
    """Regression test for a real bug found via manual API testing: a fully
    LSB-embedded image's chi-square component correctly hit 1.0, but
    averaging it with a poorly-calibrated RS score diluted the module's
    combined score to 0.64 -- and the risk engine then diluted that further
    to "safe". The module score alone must reflect the chi-square test's
    actual (near-certain) confidence, not get pulled down by a weaker signal."""
    result = _run(lsb_stego_image)
    assert result.score >= 0.95


def test_tiny_image_is_skipped_not_scored(tmp_path: Path):
    """Regression test for a real bug found via manual API testing: a 4x4
    image (16 pixels, 4 RS groups) produced RS divergence=1.5 -- pure
    sampling noise from too few groups -- and was reported as a confident 1.0
    "malicious" score. Too few samples must be reported as skipped, not as
    a misleadingly confident number."""
    rng = np.random.default_rng(0)
    tiny = rng.integers(0, 256, size=(4, 4, 3), dtype=np.uint8)
    path = tmp_path / "tiny.png"
    Image.fromarray(tiny, mode="RGB").save(path)

    result = _run(path)
    assert result.status == ModuleStatus.SKIPPED
    assert result.score is None


def _reference_rs(channel: np.ndarray) -> dict:
    """The original per-group Python loop, kept as ground truth for the
    vectorised implementation."""
    from app.detectors.statistical_stego import _RS_MASK, _flip_f1, _flip_f_neg1

    flat = channel.reshape(-1)
    groups = flat[: (flat.size // 4) * 4].reshape(-1, 4)
    disc = lambda g: int(np.abs(np.diff(g.astype(np.int16))).sum())  # noqa: E731
    r_m = s_m = r_n = s_n = 0
    # Same filter as the detector: saturated and constant groups are excluded.
    groups = np.array([g for g in groups if g.min() > 0 and g.max() < 255 and g.max() != g.min()], dtype=np.uint8)
    for group in groups:
        f0 = disc(group)
        pos, neg = group.copy(), group.copy()
        at = _RS_MASK == 1
        pos[at], neg[at] = _flip_f1(group[at]), _flip_f_neg1(group[at])
        r_m += disc(pos) > f0
        s_m += disc(pos) < f0
        r_n += disc(neg) > f0
        s_n += disc(neg) < f0
    total = max(1, len(groups))
    return {
        "regular_pct": round(r_m / total, 4),
        "singular_pct": round(s_m / total, 4),
        "regular_pct_negmask": round(r_n / total, 4),
        "singular_pct_negmask": round(s_n / total, 4),
    }


def test_vectorised_rs_matches_the_reference_loop(clean_image: Path, lsb_stego_image: Path):
    from app.detectors.statistical_stego import rs_analysis

    for path in (clean_image, lsb_stego_image):
        channel = np.asarray(Image.open(path).convert("RGB"))[:, :, 0]
        fast = rs_analysis(channel)
        reference = _reference_rs(channel)
        for key, value in reference.items():
            assert fast[key] == value, key


def test_rs_analysis_is_fast_enough_for_a_request_path():
    import time

    from app.detectors.statistical_stego import rs_analysis

    channel = np.random.default_rng(0).integers(0, 256, size=(1024, 1024), dtype=np.uint8)
    started = time.perf_counter()
    rs_analysis(channel)
    assert time.perf_counter() - started < 1.0  # ~1MP channel; the loop took many seconds


def test_a_clean_flat_document_page_is_not_flagged_by_rs():
    """Regression: a white page with a little text scored 1.0 because 255 cannot
    be flipped upward. Rendered documents are the commonest input an agent gets."""
    from app.detectors.statistical_stego import rs_analysis

    page = np.full((900, 700), 255, dtype=np.uint8)
    page[100:130, 80:620] = 20  # a bar of "text"
    page[300:310, 80:400] = 120
    assert rs_analysis(page)["normalized_score"] == 0.0


def test_flat_document_page_does_not_trigger_the_pixel_tests(tmp_path: Path):
    """Regression: a clean page with anti-aliased text scored 1.0 on RS."""
    from app.detectors import AnalysisContext
    from app.detectors.statistical_stego import StatisticalStegoDetector
    from app.media import inspect_image
    from app.schemas import MediaType
    from PIL import ImageDraw, ImageFont

    page = Image.new("RGB", (900, 500), (246, 246, 246))
    draw = ImageDraw.Draw(page)
    for row in range(6):
        draw.text((40, 40 + row * 40), "Quarterly invoice Acme Ltd total due 1,240.00 EUR", fill=(20, 20, 20), font=ImageFont.load_default())
    path = tmp_path / "page.png"
    page.save(path)
    ctx = AnalysisContext(job_id="t", source_path=path, artifact_dir=tmp_path, media=inspect_image(path, MediaType.PNG).info)
    result = StatisticalStegoDetector().analyse(ctx)
    assert result.score == 0.0
    assert result.findings["flat_fraction"] >= 0.6


def test_lsb_payload_across_a_flat_page_is_still_caught(tmp_path: Path):
    """The flat-page abstention must not become a hiding place: random LSB noise
    over a flat page makes every block non-constant, so the tests still run."""
    from app.detectors import AnalysisContext
    from app.detectors.statistical_stego import StatisticalStegoDetector
    from app.media import inspect_image
    from app.schemas import MediaType

    rng = np.random.default_rng(3)
    base = np.full((300, 300, 3), 150, dtype=np.uint8)
    base = np.clip(base + rng.integers(-6, 7, base.shape), 0, 255).astype(np.uint8)
    stego = (base & 0xFE) | rng.integers(0, 2, base.shape, dtype=np.uint8)
    path = tmp_path / "flat_stego.png"
    Image.fromarray(stego, "RGB").save(path)
    ctx = AnalysisContext(job_id="t", source_path=path, artifact_dir=tmp_path, media=inspect_image(path, MediaType.PNG).info)
    result = StatisticalStegoDetector().analyse(ctx)
    assert "flat_fraction" not in result.findings  # the tests ran
    assert result.score > 0.5


def test_weighted_stego_reads_the_overwritten_share_of_the_plane(tmp_path: Path):
    """WS estimates how much of the LSB plane was overwritten: ~0 clean, ~1 full."""
    from app.detectors.statistical_stego import ws_score
    from app.embedding import embed_lsb_rate

    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[0:256, 0:256]
    base = np.stack([(xx * 0.6 + yy * 0.3) % 256, (xx * 0.2 + yy * 0.7) % 256, (xx * 0.5 + yy * 0.5) % 256], axis=-1)
    clean = np.clip(base + rng.normal(0, 3, base.shape), 0, 255).astype(np.uint8)
    estimates = {}
    for rate in (0.0, 0.5, 1.0):
        image = Image.fromarray(clean, "RGB") if rate == 0 else embed_lsb_rate(Image.fromarray(clean, "RGB"), rate, 1)
        estimates[rate] = ws_score(np.asarray(image.convert("RGB")))[0]
    assert abs(estimates[0.0]) < 0.15
    assert 0.35 < estimates[0.5] < 0.75
    assert estimates[1.0] > 0.8
    assert estimates[0.0] < estimates[0.5] < estimates[1.0]


def test_a_jpeg_round_trip_removes_the_weighted_stego_signal(tmp_path: Path):
    """The sanitizer's JPEG step must erase what WS sees (clean copy scores ~0)."""
    from app.detectors.statistical_stego import ws_score
    from app.embedding import embed_lsb_rate
    from app.sanitizer import sanitize_image

    rng = np.random.default_rng(9)
    yy, xx = np.mgrid[0:256, 0:256]
    base = np.stack([(xx * 0.6 + yy * 0.3) % 256, (xx * 0.2 + yy * 0.7) % 256, (xx * 0.5 + yy * 0.5) % 256], axis=-1)
    smooth = np.clip(base + rng.normal(0, 2, base.shape), 0, 255).astype(np.uint8)
    stego_path = tmp_path / "stego.png"
    embed_lsb_rate(Image.fromarray(smooth, "RGB"), 1.0, 3).save(stego_path)
    before = ws_score(np.asarray(Image.open(stego_path).convert("RGB")))
    after = ws_score(np.asarray(Image.open(sanitize_image(stego_path, tmp_path / "s.png").path).convert("RGB")))
    assert before[1] > 0.9 and after[1] < 0.3


def test_weighted_stego_abstains_on_noise_dominated_images():
    """Regression: a white-noise image scored 0.49 on WS until the reliability gate."""
    from app.detectors.statistical_stego import ws_score

    rng = np.random.default_rng(42)
    base = np.linspace(0, 255, 256 * 256, dtype=np.float32).reshape(256, 256)
    channel = np.clip(base + rng.normal(0, 8, base.shape), 0, 255).astype(np.uint8)
    rgb = np.stack([channel, np.roll(channel, 10, axis=0), np.roll(channel, -10, axis=1)], axis=-1)
    estimate, score = ws_score(rgb)
    assert estimate is None and score == 0.0
