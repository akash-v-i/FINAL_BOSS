import io
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import Settings
from app.detectors import AnalysisContext
from app.detectors.dct_analysis import DctAnalysisDetector
from app.embedding import embed_dct_rate
from app.media import inspect_image
from app.risk_engine import assess_risk
from app.schemas import Decision, MediaType, ModuleStatus


def _photo(seed: int = 0) -> Image.Image:
    """Smooth random shapes plus camera-like noise."""
    rng = np.random.default_rng(seed)
    base = Image.fromarray(rng.integers(50, 200, (24, 32, 3), dtype=np.uint8)).resize((640, 480), Image.BICUBIC)
    noisy = np.asarray(base, dtype=float) + rng.normal(0, 3, (480, 640, 3))
    return Image.fromarray(np.clip(np.round(noisy), 0, 255).astype(np.uint8))


def _analyse(image: Image.Image, tmp_path: Path, fmt: str = "PNG", **save):
    path = tmp_path / f"case.{fmt.lower()}"
    image.save(path, fmt, **save)
    media_type = MediaType.JPEG if fmt == "JPEG" else MediaType.PNG
    context = AnalysisContext(job_id="t", source_path=path, artifact_dir=tmp_path, media=inspect_image(path, media_type).info)
    result = DctAnalysisDetector().analyse(context)
    assert result.status == ModuleStatus.COMPLETED
    return result


def test_clean_photo_is_not_flagged(tmp_path):
    assert _analyse(_photo(), tmp_path).score == 0.0


def test_dct_hiding_is_caught_and_flags_the_file(tmp_path):
    for rate in (0.25, 1.0):
        result = _analyse(embed_dct_rate(_photo(), rate, seed=1), tmp_path)
        assert result.findings["hidden_data_likely"], rate
        risk = assess_risk([result], Settings(data_dir=tmp_path))
        assert risk.decision in (Decision.FLAG, Decision.BLOCK)


def test_hit_flags_even_when_other_detectors_dilute_it(tmp_path):
    from app.schemas import ModuleResult

    quiet = [ModuleResult(module=name, status=ModuleStatus.COMPLETED, version="t", score=0.0)
             for name in ("ocr_injection", "metadata", "statistical_stego")]
    risk = assess_risk([*quiet, _analyse(embed_dct_rate(_photo(), 1.0, seed=2), tmp_path)], Settings(data_dir=tmp_path))
    assert risk.decision == Decision.FLAG
    assert "frequency" in risk.reasons[0]


def test_past_jpeg_compression_is_not_mistaken_for_hiding(tmp_path):
    for quality in (30, 75, 95):
        buffer = io.BytesIO()
        _photo().save(buffer, "JPEG", quality=quality)
        assert _analyse(Image.open(buffer).convert("RGB"), tmp_path).score == 0.0, quality


def test_repeated_patterns_are_not_mistaken_for_hiding(tmp_path):
    yy, xx = np.mgrid[:480, :640]
    for pixels in ((xx % 8 < 4) * 255, ((xx // 12 + yy // 12) % 2) * 255, (xx % 3 == 0) * 200):
        assert _analyse(Image.fromarray(pixels.astype(np.uint8)).convert("RGB"), tmp_path).score == 0.0


def test_jpeg_files_use_the_trained_detectors(tmp_path, monkeypatch):
    from app import aletheia

    monkeypatch.setattr(aletheia, "available", lambda method: True)
    monkeypatch.setattr(aletheia, "probabilities", lambda rgb, methods: {m: 0.999 if m == "nsf5" else 0.0 for m in methods})
    result = _analyse(_photo(), tmp_path, "JPEG", quality=90)
    assert result.findings["looks_like"] == ["F5 / nsF5"]
    assert result.score == 0.8

    monkeypatch.setattr(aletheia, "probabilities", lambda rgb, methods: {m: 0.1 for m in methods})
    assert _analyse(_photo(), tmp_path, "JPEG", quality=90).score == 0.0
