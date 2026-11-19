from __future__ import annotations

from pathlib import Path

import torch

from app.detectors import AnalysisContext, UnavailableDetector
from app.detectors.cnn_stego import INPUT_SIZE, StegoCNN, build_cnn_detector
from app.media import inspect_image
from app.schemas import MediaType, ModuleStatus


def test_build_cnn_detector_is_unavailable_without_checkpoint(tmp_path: Path):
    detector = build_cnn_detector(tmp_path / "does-not-exist.pt")
    assert isinstance(detector, UnavailableDetector)
    result = detector.analyse(None)  # type: ignore[arg-type]
    assert result.status == ModuleStatus.SKIPPED
    assert "scripts/generate_dataset.py" in result.warnings[0]


def test_stego_cnn_forward_pass_shape():
    model = StegoCNN()
    model.eval()
    batch = torch.zeros(2, 3, INPUT_SIZE, INPUT_SIZE)
    with torch.no_grad():
        output = model(batch)
    assert output.shape == (2, 1)


def test_cnn_detector_with_untrained_checkpoint_produces_a_score(tmp_path: Path, clean_image: Path):
    """Doesn't assert accuracy (the model is untrained/random) -- just that
    the inference plumbing (load checkpoint -> preprocess -> sigmoid) works
    end to end, since this path has no other test coverage."""
    from app.detectors.cnn_stego import CnnStegoDetector

    model = StegoCNN()
    checkpoint_path = tmp_path / "stego_cnn.pt"
    torch.save(model.state_dict(), checkpoint_path)

    detector = CnnStegoDetector(checkpoint_path)
    inspected = inspect_image(clean_image, MediaType.PNG)
    context = AnalysisContext(
        job_id="t", source_path=clean_image, artifact_dir=tmp_path, media=inspected.info
    )
    result = detector.analyse(context)
    assert result.status == ModuleStatus.COMPLETED
    assert 0.0 <= result.score <= 1.0


def _checkpoint(tmp_path: Path) -> Path:
    path = tmp_path / "stego_cnn.pt"
    torch.save(StegoCNN().state_dict(), path)
    return path


def test_checkpoint_without_calibration_is_advisory(tmp_path: Path, clean_image: Path):
    """An unvalidated model must not be able to influence a decision."""
    from app.detectors.cnn_stego import CnnStegoDetector

    detector = CnnStegoDetector(_checkpoint(tmp_path))
    info = inspect_image(clean_image, MediaType.PNG).info
    result = detector.analyse(AnalysisContext(job_id="t", source_path=clean_image, artifact_dir=tmp_path, media=info))
    assert result.advisory is True
    assert result.findings["advisory_reason"]


def test_calibration_must_clear_both_bars_to_drive_decisions(tmp_path: Path):
    import json

    from app.detectors.cnn_stego import CnnStegoDetector

    path = _checkpoint(tmp_path)
    calibration = path.with_suffix(".calibration.json")
    for val_fpr, val_tpr, expected_advisory in [
        (0.04, 0.93, False),  # clears both
        (0.60, 0.99, True),   # detects everything but flags clean photos
        (0.02, 0.40, True),   # clean, but misses most embeddings
    ]:
        calibration.write_text(json.dumps({"val_fpr": val_fpr, "val_tpr": val_tpr}))
        assert CnnStegoDetector(path).advisory is expected_advisory, (val_fpr, val_tpr)
