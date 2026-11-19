from __future__ import annotations

import time
from pathlib import Path

from app.config import Settings
from app.detectors import AnalysisContext
from app.orchestrator import _run_detectors
from app.schemas import ModuleResult, ModuleStatus


class _FastDetector:
    name = "fast"

    def analyse(self, context: AnalysisContext) -> ModuleResult:
        return ModuleResult(module=self.name, status=ModuleStatus.COMPLETED, version="v", score=0.1)


class _SlowDetector:
    """Simulates a hung detector (e.g. a tesseract subprocess that never
    returns) to prove the per-detector timeout actually bounds job latency."""

    name = "slow"

    def __init__(self, delay_seconds: float) -> None:
        self.delay_seconds = delay_seconds

    def analyse(self, context: AnalysisContext) -> ModuleResult:
        time.sleep(self.delay_seconds)
        return ModuleResult(module=self.name, status=ModuleStatus.COMPLETED, version="v", score=0.9)


class _FailingDetector:
    name = "broken"

    def analyse(self, context: AnalysisContext) -> ModuleResult:
        raise RuntimeError("boom")


def _context(tmp_path: Path) -> AnalysisContext:
    from app.schemas import MediaInfo, MediaType

    return AnalysisContext(
        job_id="t",
        source_path=tmp_path / "does-not-need-to-exist.png",
        artifact_dir=tmp_path,
        media=MediaInfo(media_type=MediaType.PNG, width=1, height=1),
    )


def test_detectors_run_concurrently_not_sequentially(tmp_path: Path):
    detectors = [_SlowDetector(0.5), _SlowDetector(0.5), _SlowDetector(0.5)]
    started = time.perf_counter()
    results = _run_detectors(detectors, _context(tmp_path), timeout_seconds=5.0)
    elapsed = time.perf_counter() - started

    assert len(results) == 3
    assert all(r.status == ModuleStatus.COMPLETED for r in results)
    # Sequential would take ~1.5s; concurrent should take close to ~0.5s.
    assert elapsed < 1.2, f"detectors do not appear to run concurrently (took {elapsed:.2f}s)"


def test_hung_detector_is_bounded_by_timeout(tmp_path: Path):
    detectors = [_FastDetector(), _SlowDetector(5.0)]
    started = time.perf_counter()
    results = _run_detectors(detectors, _context(tmp_path), timeout_seconds=0.3)
    elapsed = time.perf_counter() - started

    by_name = {r.module: r for r in results}
    assert by_name["fast"].status == ModuleStatus.COMPLETED
    assert by_name["slow"].status == ModuleStatus.FAILED
    assert "time budget" in by_name["slow"].warnings[0]
    assert elapsed < 1.0, "job should not wait for the full 5s hung detector"


def test_failing_detector_does_not_break_the_others(tmp_path: Path):
    detectors = [_FastDetector(), _FailingDetector()]
    results = _run_detectors(detectors, _context(tmp_path), timeout_seconds=5.0)
    by_name = {r.module: r for r in results}
    assert by_name["fast"].status == ModuleStatus.COMPLETED
    assert by_name["broken"].status == ModuleStatus.FAILED
    assert "boom" in by_name["broken"].warnings[0]
