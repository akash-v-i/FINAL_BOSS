from pathlib import Path

from app.detectors import AnalysisContext
from app.detectors.dct_analysis import DctAnalysisDetector
from app.media import inspect_image
from app.schemas import MediaType, ModuleStatus


def test_dct_analysis_runs_on_clean_image(clean_image: Path):
    inspected = inspect_image(clean_image, MediaType.PNG)
    context = AnalysisContext(
        job_id="t", source_path=clean_image, artifact_dir=clean_image.parent, media=inspected.info
    )
    result = DctAnalysisDetector().analyse(context)
    assert result.status == ModuleStatus.COMPLETED
    assert 0.0 <= result.score <= 1.0
    assert result.findings["block_count"] > 0
