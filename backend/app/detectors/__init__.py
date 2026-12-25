from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from app.schemas import MediaInfo, ModuleResult, ModuleStatus


@dataclass(frozen=True)
class AnalysisContext:
    job_id: str
    source_path: Path
    artifact_dir: Path
    media: MediaInfo


class Detector(Protocol):
    name: str

    def analyse(self, context: AnalysisContext) -> ModuleResult:
        """Analyse the image and return one self-contained module result
        whose `score` field is the module's contribution to the risk engine,
        in [0, 1], or None if the module could not run."""
        ...


@dataclass(frozen=True)
class UnavailableDetector:
    """Placeholder for a detector whose prerequisites (e.g. a trained model
    file, or Tesseract on PATH) are not present. Keeps the pipeline running
    end-to-end instead of failing the whole job."""

    name: str
    reason: str

    def analyse(self, context: AnalysisContext) -> ModuleResult:
        return ModuleResult(
            module=self.name,
            status=ModuleStatus.SKIPPED,
            version="unavailable",
            warnings=[self.reason],
        )


def default_detectors(settings) -> list[Detector]:  # noqa: ANN001 - Settings, avoids import cycle
    from app.detectors.cnn_stego import build_cnn_detector
    from app.detectors.dct_analysis import DctAnalysisDetector
    from app.detectors.hidden_content import HiddenContentDetector
    from app.detectors.deep_stego import build_deep_detector
    from app.detectors.metadata_detector import MetadataDetector
    from app.detectors.ocr_injection import build_ocr_detector
    from app.detectors.statistical_stego import StatisticalStegoDetector

    detectors = [
        build_ocr_detector(settings.enable_ocr),
        MetadataDetector(),
        StatisticalStegoDetector(),
        DctAnalysisDetector(),
        build_cnn_detector(settings.cnn_model_path),
        HiddenContentDetector(),
    ]
    deep = build_deep_detector(settings.stego_model_path)
    return detectors + ([deep] if deep else [])
