from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, TimeoutError as FutureTimeoutError, wait
from pathlib import Path
from time import perf_counter

from app import alerts
from app.config import Settings
from app.detectors import AnalysisContext, Detector
from app.logging_config import get_logger
from app.media import ImageTooLargeError, inspect_image, inspect_media
from app.risk_engine import assess_risk
from app.schemas import (
    AnalysisResult,
    JobStatus,
    MediaInfo,
    MediaType,
    ModuleResult,
    ModuleStatus,
    RiskAssessment,
)
from app.storage import JobRepository

logger = get_logger(__name__)


def _run_detectors(
    detectors: list[Detector],
    context: AnalysisContext,
    timeout_seconds: float,
) -> list[ModuleResult]:
    """Run every detector concurrently rather than one after another --
    they're independent (each only reads the image), so there's no reason a
    slow OCR subprocess should hold up the statistical detectors. Each
    detector also gets its own time budget: one hung detector (e.g. a
    tesseract subprocess that never returns) fails just that module instead
    of stalling the whole job forever.
    """
    modules: list[ModuleResult] = []
    # Deliberately not a `with` block: ThreadPoolExecutor.__exit__ calls
    # shutdown(wait=True), which blocks until every submitted thread finishes
    # -- including ones we've already given up on below. That silently
    # defeated the timeout entirely (caught by test_hung_detector_is_bounded_
    # by_timeout: elapsed was ~5s, not ~0.3s, because the context manager sat
    # there waiting for the "timed out" thread anyway). shutdown(wait=False)
    # lets this function return promptly; the stray thread finishes in the
    # background and its result is simply discarded when its future resolves.
    pool = ThreadPoolExecutor(max_workers=max(1, len(detectors)))
    try:
        started_at = {}
        future_to_detector = {}
        for detector in detectors:
            started_at[detector.name] = perf_counter()
            future_to_detector[pool.submit(detector.analyse, context)] = detector

        pending = set(future_to_detector)
        while pending:
            done, pending = wait(pending, timeout=timeout_seconds, return_when=FIRST_COMPLETED)
            if not done:
                # Nothing finished within the budget: every still-pending
                # detector is over budget: report FAILED and stop waiting on it.
                for future in list(pending):
                    detector = future_to_detector[future]
                    elapsed_ms = round((perf_counter() - started_at[detector.name]) * 1000)
                    modules.append(
                        ModuleResult(
                            module=detector.name,
                            status=ModuleStatus.FAILED,
                            version="unknown",
                            warnings=[f"Exceeded the {timeout_seconds:.0f}s detector time budget"],
                            duration_ms=elapsed_ms,
                        )
                    )
                    logger.warning("detector %s timed out after %.1fs", detector.name, timeout_seconds)
                break
            for future in done:
                detector = future_to_detector[future]
                elapsed_ms = round((perf_counter() - started_at[detector.name]) * 1000)
                try:
                    result = future.result()
                    if result.module != detector.name:
                        raise ValueError(
                            f"Detector {detector.name} returned module name {result.module}"
                        )
                    result.duration_ms = elapsed_ms
                    modules.append(result)
                except FutureTimeoutError:  # pragma: no cover - guarded by wait() above
                    continue
                except Exception as exc:
                    modules.append(
                        ModuleResult(
                            module=detector.name,
                            status=ModuleStatus.FAILED,
                            version="unknown",
                            warnings=[f"{type(exc).__name__}: {exc}"],
                            duration_ms=elapsed_ms,
                        )
                    )
                    logger.exception("detector %s raised", detector.name)
    finally:
        pool.shutdown(wait=False)
    return modules


def _merge_pages(per_page: list[list[ModuleResult]]) -> list[ModuleResult]:
    """Combine per-page detector results into one result per detector: the page
    that scored highest speaks for the document, and every page's score is kept."""
    names: list[str] = []
    for modules in per_page:
        for module in modules:
            if module.module not in names:
                names.append(module.module)
    merged: list[ModuleResult] = []
    for name in names:
        rows = [(page, m) for page, modules in enumerate(per_page, start=1) for m in modules if m.module == name]
        completed = [(page, m) for page, m in rows if m.status == ModuleStatus.COMPLETED and m.score is not None]
        if not completed:
            merged.append(rows[0][1])
            continue
        page, best = max(completed, key=lambda row: row[1].score)
        findings = dict(best.findings)
        findings["page"] = page
        findings["pages"] = [{"page": p, "score": m.score} for p, m in completed]
        merged.append(best.model_copy(update={"findings": findings, "duration_ms": sum(m.duration_ms for _, m in rows)}))
    return merged


def _process_pdf(job, repository: JobRepository, settings: Settings, detectors: list[Detector]) -> None:
    """A PDF is scanned two ways: every page is rendered and run through the
    image detectors, and the file's own structure (text layer, metadata,
    scripts) is checked. The pages' verdicts are merged into one result."""
    from app import pdf_tools

    job_id = job.id
    source_path = repository.source_path(job_id)
    artifact_dir = settings.artifact_dir / job_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    inspected = inspect_media(source_path, job.media_type, max_pixels=settings.max_image_pixels)

    pages = pdf_tools.render_pages(source_path, artifact_dir / "pages")
    per_page: list[list[ModuleResult]] = []
    for index, page_path in enumerate(pages, start=1):
        page_media = inspect_image(page_path, MediaType.PNG, max_pixels=settings.max_image_pixels).info
        context = AnalysisContext(job_id=f"{job_id}:p{index}", source_path=page_path, artifact_dir=artifact_dir, media=page_media)
        per_page.append(_run_detectors(detectors, context, settings.detector_timeout_seconds))

    modules = _merge_pages(per_page)
    try:
        modules.append(pdf_tools.structure_module_result(source_path))
    except Exception as exc:  # a malformed PDF must not sink the whole scan
        modules.append(
            ModuleResult(module="pdf_structure", status=ModuleStatus.FAILED, version=pdf_tools.PDF_STRUCTURE_VERSION, warnings=[f"{type(exc).__name__}: {exc}"])
        )
    risk = assess_risk(modules, settings)
    result = AnalysisResult(
        job_id=job_id,
        source_sha256=job.sha256,
        code_version=settings.code_version,
        media=inspected.info,
        modules=modules,
        risk=risk,
        warnings=inspected.warnings,
    )
    repository.complete(job_id, result, partial=any(m.status == ModuleStatus.FAILED for m in modules))
    alerts.notify_if_blocked(settings.alert_webhook_url, job_id, job.source_name, risk.decision.value, risk.risk_score, risk.reasons)


def analyse_file(
    source_path: Path,
    media_type: MediaType,
    settings: Settings,
    detectors: list[Detector],
) -> tuple[MediaInfo, list[ModuleResult], RiskAssessment]:
    """Run the exact production pipeline (validate -> detectors in parallel ->
    risk engine) on a file, synchronously and without touching the database.
    Used by the evaluation harness so its numbers describe the real system."""
    inspected = inspect_image(source_path, media_type, max_pixels=settings.max_image_pixels)
    context = AnalysisContext(
        job_id="adhoc", source_path=source_path, artifact_dir=source_path.parent, media=inspected.info
    )
    modules = _run_detectors(detectors, context, settings.detector_timeout_seconds)
    return inspected.info, modules, assess_risk(modules, settings)


def process_job(
    job_id: str,
    repository: JobRepository,
    settings: Settings,
    detectors: list[Detector],
) -> None:
    repository.set_status(job_id, JobStatus.PROCESSING)
    started = perf_counter()
    try:
        job = repository.get(job_id)
        if job.media_type == MediaType.PDF:
            _process_pdf(job, repository, settings, detectors)
            return
        source_path = repository.source_path(job_id)
        artifact_dir = settings.artifact_dir / job_id
        artifact_dir.mkdir(parents=True, exist_ok=True)

        try:
            inspected = inspect_image(source_path, job.media_type, max_pixels=settings.max_image_pixels)
        except ImageTooLargeError as exc:
            repository.fail(job_id, str(exc))
            logger.warning("job %s rejected: %s", job_id, exc)
            return

        context = AnalysisContext(
            job_id=job_id,
            source_path=source_path,
            artifact_dir=artifact_dir,
            media=inspected.info,
        )

        modules = _run_detectors(detectors, context, settings.detector_timeout_seconds)
        risk = assess_risk(modules, settings)

        result = AnalysisResult(
            job_id=job_id,
            source_sha256=job.sha256,
            code_version=settings.code_version,
            media=inspected.info,
            modules=modules,
            risk=risk,
            warnings=inspected.warnings,
        )
        partial = any(module.status == ModuleStatus.FAILED for module in modules)
        repository.complete(job_id, result, partial=partial)
        alerts.notify_if_blocked(settings.alert_webhook_url, job_id, job.source_name, risk.decision.value, risk.risk_score, risk.reasons)
        logger.info(
            "job %s completed in %.0fms: risk=%.2f level=%s decision=%s",
            job_id,
            (perf_counter() - started) * 1000,
            risk.risk_score,
            risk.risk_level,
            risk.decision,
        )
    except Exception as exc:
        repository.fail(job_id, f"{type(exc).__name__}: {exc}")
        logger.exception("job %s failed", job_id)
