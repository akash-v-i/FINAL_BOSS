from __future__ import annotations

import json
import shutil
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response

from app import auth, chat, extract, reveal, risk_engine, text_classifier, url_fetch, vlm as vlm_module
from app.patterns import scan_text
from app.text_sanitizer import sanitize_text
from app.config import LOCAL_HOSTS, Settings
from app.detectors import Detector, UnavailableDetector, default_detectors
from app.gateway import build_sanitize_response, run_gateway_demo
from app.ingestion import InvalidMediaError, UploadTooLargeError, save_bytes, save_upload
from app.logging_config import get_logger
from app.media import ImageTooLargeError, MediaDecodeError
from app.orchestrator import process_job
from app.reporting import build_ledger, ledger_to_csv, write_json_report
from app.schemas import (
    Analytics,
    DetectorStatus,
    FeedbackEntry,
    FeedbackRequest,
    FeedbackVerdict,
    GatewayDemoResponse,
    HealthResponse,
    JobList,
    JobStatus,
    JobView,
    Decision,
    LedgerEntry,
    LedgerVerification,
    MediaType,
    PolicyView,
    RiskAssessment,
    SanitizeResponse,
    TextHit,
    TextScanRequest,
    TextScanResponse,
    UrlRequest,
    VlmStatus,
)
from app.storage import JobNotFoundError, JobRepository
from app.thumbnails import ensure_thumbnail

logger = get_logger(__name__)

EVALUATION_REPORT_PATH = Path(__file__).resolve().parents[1] / "models" / "eval_report.json"


def _repository(request: Request) -> JobRepository:
    return request.app.state.repository


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _detectors(request: Request) -> list[Detector]:
    return request.app.state.detectors


async def _store_upload(request: Request, file: UploadFile) -> JobView:
    """Persist an upload and register a queued job for it."""
    job_id = str(uuid4())
    try:
        media = await save_upload(
            file,
            job_id=job_id,
            upload_dir=_settings(request).upload_dir,
            max_bytes=_settings(request).max_upload_bytes,
        )
    except UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except InvalidMediaError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc

    return _repository(request).create(
        job_id=job_id,
        source_name=media.source_name,
        source_path=media.path,
        media_type=media.media_type,
        sha256=media.sha256,
        size_bytes=media.size_bytes,
    )



def _scan_chain(repository) -> dict[str, dict]:
    """The most recent 'scanned' ledger entry for each job, to show beside it."""
    latest: dict[str, dict] = {}
    for event in reversed(repository.ledger_chain(1000)):  # oldest first, so later ones win
        if event["event"] == "scanned":
            latest[event["job_id"]] = event
    return latest


def _preview_path(job, repository, settings) -> Path:
    """The file to show for a job: the image, or the first rendered page of a PDF."""
    source = repository.source_path(job.id)
    if job.media_type != MediaType.PDF:
        return source
    from app import pdf_tools

    return pdf_tools.render_pages(source, settings.artifact_dir / job.id / "pages", max_pages=1)[0]


def _cache_is_current(result, detectors) -> bool:
    """A cached verdict is only valid if every detector that produced it is the
    same version that is running now. After a detector or pattern update the
    old verdict may be wrong, so the file is scanned again."""
    current = {d.name: getattr(d, "version", "unavailable") for d in detectors}
    stored = {m.module: m.version for m in result.modules}
    return stored == current

def _warm_up() -> None:
    """Load the text judge ahead of the first request, which would otherwise
    wait many seconds for it."""
    try:
        scan_text("Please summarise this picture for me.", user_prompt=True)
    except Exception:
        logger.warning("warm-up failed", exc_info=True)


def create_app(
    settings: Settings | None = None,
    detectors: list[Detector] | None = None,
    warm_up: bool = False,
) -> FastAPI:
    resolved_settings = settings or Settings.from_env()
    resolved_settings.create_directories()
    repository = JobRepository(resolved_settings.database_path)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if warm_up:
            threading.Thread(target=_warm_up, daemon=True).start()
        yield

    app = FastAPI(
        lifespan=lifespan,
        title="Steganographic Prompt Injection Detection Gateway",
        version="0.2.0",
        description=(
            "Security gateway that scans images for steganographically hidden "
            "or visually embedded prompt injection before they reach a VLM/agent."
        ),
        dependencies=[Depends(auth.require_user)],
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.cors_origins),
        allow_credentials="*" not in resolved_settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    hosts = resolved_settings.allowed_hosts or (() if resolved_settings.auth_jwks_url else LOCAL_HOSTS)
    if hosts:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(hosts))
    app.state.settings = resolved_settings
    app.state.url_resolver = url_fetch._default_resolver
    app.state.url_transport = None  # tests inject an httpx mock transport
    app.state.vlm = vlm_module.provider_from_env()
    app.state.auth_verifier = (
        auth.ClerkVerifier(
            resolved_settings.auth_jwks_url,
            issuer=resolved_settings.auth_issuer,
            authorized_parties=resolved_settings.auth_authorized_parties,
        )
        if resolved_settings.auth_jwks_url
        else None
    )
    app.state.repository = repository
    app.state.detectors = list(detectors) if detectors is not None else default_detectors(resolved_settings)
    app.include_router(chat.router)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(version=resolved_settings.code_version)

    # ------------------------------------------------------------------ scans

    @app.post("/api/v1/analyses", response_model=JobView, status_code=202)
    async def create_analysis(
        background_tasks: BackgroundTasks,
        request: Request,
        file: Annotated[UploadFile, File()],
    ) -> JobView:
        job = await _store_upload(request, file)
        repository = _repository(request)

        cached = (
            repository.find_latest_completed_by_sha256(job.sha256)
            if _settings(request).enable_result_cache
            else None
        )
        if cached is not None and cached.result is not None and _cache_is_current(cached.result, _detectors(request)):
            # Byte-identical content already analysed: reuse that result
            # instead of re-running every detector. The new job row still
            # records this upload event distinctly (its own id/timestamps);
            # only the expensive detection work is skipped.
            reused_result = cached.result.model_copy(update={"job_id": job.id})
            repository.complete(job.id, reused_result)
            logger.info("job %s served from cache (sha256 matches job %s)", job.id, cached.id)
            return repository.get(job.id)

        background_tasks.add_task(process_job, job.id, repository, _settings(request), _detectors(request))
        return job

    @app.post("/api/v1/analyses/url", response_model=JobView, status_code=202)
    async def create_analysis_from_url(
        payload: UrlRequest,
        background_tasks: BackgroundTasks,
        request: Request,
    ) -> JobView:
        """Fetch an image or PDF from a public URL and scan it like an upload."""
        settings = _settings(request)
        resolver = request.app.state.url_resolver
        try:
            body, name = await run_in_threadpool(
                lambda: url_fetch.fetch(
                    payload.url, max_bytes=settings.max_upload_bytes, resolver=resolver, transport=request.app.state.url_transport
                )
            )
        except url_fetch.UnsafeUrlError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except url_fetch.FetchError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        job_id = str(uuid4())
        try:
            media = save_bytes(body, filename=name, job_id=job_id, upload_dir=settings.upload_dir, max_bytes=settings.max_upload_bytes)
        except UploadTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except InvalidMediaError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        job = _repository(request).create(
            job_id=job_id,
            source_name=media.source_name,
            source_path=media.path,
            media_type=media.media_type,
            sha256=media.sha256,
            size_bytes=media.size_bytes,
        )
        background_tasks.add_task(process_job, job.id, _repository(request), settings, _detectors(request))
        return job

    @app.post("/api/v1/text/scan", response_model=TextScanResponse)
    def scan_prompt_text(payload: TextScanRequest) -> TextScanResponse:
        """Scan plain text (a user prompt, a pasted document) with the same
        phrase patterns and learned classifier the image text goes through."""
        hits = scan_text(payload.text)
        score = round(max((severity for _, severity, _ in hits), default=0.0), 4)
        decision = Decision.BLOCK if score >= 0.75 else Decision.FLAG if score >= 0.3 else Decision.ALLOW
        cleaned = sanitize_text(payload.text) if hits else None
        return TextScanResponse(
            score=score,
            decision=decision,
            hits=[TextHit(title=t, severity=s, matched_text=m[:300]) for t, s, m in hits],
            classifier_probability=text_classifier.injection_probability(payload.text),
            classifier_available=text_classifier.available(),
            sanitized_text=cleaned.text if cleaned else None,
            removed=cleaned.removed if cleaned else [],
            score_after=cleaned.score_after if cleaned else None,
        )

    @app.get("/api/v1/analyses", response_model=JobList)
    def list_analyses(request: Request, limit: int = Query(default=50, ge=1, le=200)) -> JobList:
        return JobList(jobs=_repository(request).list(limit))

    @app.get("/api/v1/analyses/{job_id}", response_model=JobView)
    def get_analysis(job_id: str, request: Request) -> JobView:
        return _get_job(_repository(request), job_id)

    @app.get("/api/v1/analyses/{job_id}/what-if", response_model=dict[str, RiskAssessment])
    def what_if(job_id: str, request: Request) -> dict[str, RiskAssessment]:
        """The stored detector scores re-read under each sensitivity preset,
        so a reviewer sees what a stricter or looser policy would have decided
        without scanning the file again."""
        job = _get_job(_repository(request), job_id)
        if job.result is None:
            raise HTTPException(status_code=409, detail="This scan has no result yet.")
        return {mode: risk_engine.assess_risk(job.result.modules, _settings(request), mode) for mode in risk_engine.MODES}

    @app.delete("/api/v1/analyses/{job_id}", status_code=204)
    def delete_analysis(job_id: str, request: Request) -> Response:
        repository = _repository(request)
        settings = _settings(request)
        _get_job(repository, job_id)
        source = repository.source_path(job_id)
        repository.delete(job_id)
        source.unlink(missing_ok=True)
        (settings.report_dir / f"{job_id}.json").unlink(missing_ok=True)
        shutil.rmtree(settings.artifact_dir / job_id, ignore_errors=True)
        return Response(status_code=204)

    @app.get("/api/v1/analyses/{job_id}/report.json")
    def json_report(job_id: str, request: Request):
        job = _get_completed_job(_repository(request), job_id)
        destination = _settings(request).report_dir / f"{job_id}.json"
        write_json_report(job, destination)
        return FileResponse(destination, media_type="application/json", filename=destination.name)

    @app.get("/api/v1/analyses/{job_id}/image")
    def get_image(job_id: str, request: Request):
        """What a person sees: the image itself, or page 1 of a PDF."""
        repository = _repository(request)
        job = _get_job(repository, job_id)
        preview = _preview_path(job, repository, _settings(request))
        media_type = "image/png" if job.media_type == MediaType.PDF else job.media_type.value
        return FileResponse(preview, media_type=media_type, filename=job.source_name)

    @app.get("/api/v1/analyses/{job_id}/reveal/{view}.png")
    def get_reveal_view(job_id: str, view: str, request: Request):
        """The image rendered the way a hidden instruction could be made
        visible: contrast boosted, colour channels differenced, low-bit plane."""
        if view not in reveal.VIEW_NAMES:
            raise HTTPException(status_code=404, detail=f"Unknown view. Choose one of: {', '.join(reveal.VIEW_NAMES)}")
        repository = _repository(request)
        job = _get_job(repository, job_id)
        settings = _settings(request)
        cache_path = settings.artifact_dir / job_id / "reveal" / f"{view}.png"
        if not cache_path.exists():
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            reveal.render_view(_preview_path(job, repository, settings), view).save(cache_path)
        return FileResponse(cache_path, media_type="image/png")

    @app.get("/api/v1/analyses/{job_id}/original")
    def get_original(job_id: str, request: Request):
        """The uploaded file exactly as received."""
        repository = _repository(request)
        job = _get_job(repository, job_id)
        return FileResponse(repository.source_path(job_id), media_type=job.media_type.value, filename=job.source_name)

    @app.get("/api/v1/analyses/{job_id}/thumbnail")
    def get_thumbnail(job_id: str, request: Request):
        repository = _repository(request)
        job = _get_job(repository, job_id)
        cache_path = _settings(request).artifact_dir / job_id / "thumbnail.jpg"
        ensure_thumbnail(_preview_path(job, repository, _settings(request)), cache_path)
        return FileResponse(cache_path, media_type="image/jpeg")

    @app.post("/api/v1/analyses/{job_id}/sanitize", response_model=SanitizeResponse)
    async def sanitize_analysis(job_id: str, request: Request) -> SanitizeResponse:
        repository = _repository(request)
        job = _get_completed_job(repository, job_id)
        if job.status == JobStatus.FAILED:
            raise HTTPException(status_code=409, detail="Cannot sanitize an image that failed to decode")
        return await run_in_threadpool(
            build_sanitize_response, job_id, repository, _settings(request), _detectors(request)
        )

    # ---------------------------------------------------------- hidden data

    def _extract(path: Path, settings: Settings) -> dict:
        try:
            return extract.extract(path, settings.max_image_pixels)
        except (ImageTooLargeError, MediaDecodeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/extract")
    async def extract_upload(request: Request, file: Annotated[UploadFile, File()]) -> dict:
        """Recover whatever is hidden in a file and say how. Nothing is stored."""
        chat.check_rate(request)
        settings = _settings(request)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            try:
                media = await save_upload(file, job_id="extract", upload_dir=Path(folder), max_bytes=settings.max_upload_bytes)
            except UploadTooLargeError as exc:
                raise HTTPException(status_code=413, detail=str(exc)) from exc
            except InvalidMediaError as exc:
                raise HTTPException(status_code=415, detail=str(exc)) from exc
            return await run_in_threadpool(_extract, media.path, settings)

    @app.get("/api/v1/analyses/{job_id}/extract")
    async def extract_scan(job_id: str, request: Request) -> dict:
        repository = _repository(request)
        _get_job(repository, job_id)
        return await run_in_threadpool(_extract, repository.source_path(job_id), _settings(request))

    # ------------------------------------------------------ gateway / demo

    @app.get("/api/v1/vlm/status", response_model=VlmStatus)
    def vlm_status(request: Request) -> VlmStatus:
        provider = request.app.state.vlm
        return VlmStatus(configured=provider is not None, provider=provider.name if provider else None)

    @app.post("/api/v1/gateway/demo", response_model=GatewayDemoResponse)
    async def gateway_demo(
        request: Request,
        file: Annotated[UploadFile, File()],
        prompt: Annotated[str, Form()] = "Summarise this image for me.",
    ) -> GatewayDemoResponse:
        """Scan an image, then run a *simulated* naive agent on it twice:
        once directly, once behind the gateway's allow/sanitize/block policy."""
        job = await _store_upload(request, file)
        repository, settings, detectors = _repository(request), _settings(request), _detectors(request)
        await run_in_threadpool(process_job, job.id, repository, settings, detectors)
        scanned = repository.get(job.id)
        if scanned.result is None:
            raise HTTPException(status_code=422, detail=scanned.error or "Image could not be analysed")
        return await run_in_threadpool(run_gateway_demo, job.id, prompt[:500], repository, settings, detectors, request.app.state.vlm)

    # ------------------------------------------- provenance / policy / eval

    @app.get("/api/v1/ledger", response_model=list[LedgerEntry])
    def ledger(request: Request, limit: int = Query(default=200, ge=1, le=1000)) -> list[LedgerEntry]:
        return build_ledger(_repository(request).list(limit), _scan_chain(_repository(request)))

    @app.post("/api/v1/analyses/{job_id}/feedback", response_model=FeedbackEntry, status_code=201)
    def add_feedback(job_id: str, payload: FeedbackRequest, request: Request) -> FeedbackEntry:
        """A person says the verdict was wrong (or right). Recorded in the ledger
        and kept, with the text the OCR read, for retraining the text classifier."""
        repository = _repository(request)
        job = _get_completed_job(repository, job_id)
        findings = {m.module: m.findings for m in job.result.modules} if job.result else {}
        ocr = findings.get("ocr_injection", {})
        sample = "\n".join(str(ocr.get(key, "")) for key in ("ocr_text_normal", "ocr_text_contrast_boosted") if ocr.get(key))
        decision = job.result.risk.decision.value if job.result else None
        feedback_id = repository.add_feedback(job_id, payload.verdict.value, payload.note.strip(), sample, decision)
        stored = next(row for row in repository.list_feedback() if row["id"] == feedback_id)
        return FeedbackEntry(
            id=stored["id"],
            job_id=job_id,
            verdict=FeedbackVerdict(stored["verdict"]),
            note=stored["note"],
            created_at=stored["created_at"],
            gateway_decision=decision,
        )

    @app.get("/api/v1/feedback", response_model=list[FeedbackEntry])
    def list_feedback(request: Request, limit: int = Query(default=100, ge=1, le=500)) -> list[FeedbackEntry]:
        return [
            FeedbackEntry(
                id=row["id"], job_id=row["job_id"], verdict=FeedbackVerdict(row["verdict"]), note=row["note"],
                created_at=row["created_at"], gateway_decision=row["gateway_decision"],
            )
            for row in _repository(request).list_feedback(limit)
        ]

    @app.get("/api/v1/analytics", response_model=Analytics)
    def analytics(request: Request) -> Analytics:
        """Counts for the monitoring view, computed from the stored scans."""
        from collections import Counter
        from datetime import timedelta

        repository = _repository(request)
        jobs = repository.list(1000)
        decisions: Counter[str] = Counter()
        types: Counter[str] = Counter()
        flags: Counter[str] = Counter()
        per_day: dict[str, Counter[str]] = {}
        for job in jobs:
            types[job.media_type.value.split("/")[-1]] += 1
            if not job.result:
                continue
            decision = job.result.risk.decision.value
            decisions[decision] += 1
            day = job.created_at.date().isoformat()
            per_day.setdefault(day, Counter())[decision] += 1
            for name, score in job.result.risk.module_scores.items():
                if score >= 0.5:
                    flags[name] += 1
        today = max((j.created_at.date() for j in jobs), default=None)
        daily = []
        if today is not None:
            for offset in range(13, -1, -1):
                day = (today - timedelta(days=offset)).isoformat()
                counts = per_day.get(day, Counter())
                daily.append({"day": day, "allow": counts["allow"], "flag": counts["flag"], "block": counts["block"]})
        feedback = Counter(row["verdict"] for row in repository.list_feedback(1000))
        return Analytics(
            total=len(jobs),
            by_decision=dict(decisions),
            by_type=dict(types),
            detector_flags=dict(flags),
            daily=daily,
            feedback=dict(feedback),
            sanitized_copies=sum(1 for j in jobs if j.parent_job_id),
        )

    @app.get("/api/v1/ledger/verify", response_model=LedgerVerification)
    def ledger_verify(request: Request) -> LedgerVerification:
        """Recompute the hash chain and say whether any entry was altered or removed."""
        return LedgerVerification(**_repository(request).verify_ledger())

    @app.get("/api/v1/ledger/chain")
    def ledger_chain(request: Request, limit: int = Query(default=200, ge=1, le=1000)) -> list[dict]:
        """The raw append-only events, newest first, with their hashes."""
        return _repository(request).ledger_chain(limit)

    @app.get("/api/v1/ledger.csv")
    def ledger_csv(request: Request, limit: int = Query(default=1000, ge=1, le=5000)) -> PlainTextResponse:
        body = ledger_to_csv(build_ledger(_repository(request).list(limit), _scan_chain(_repository(request))))
        return PlainTextResponse(
            body, media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="aegis-ledger.csv"'}
        )

    @app.get("/api/v1/policy", response_model=PolicyView)
    def policy(request: Request) -> PolicyView:
        settings = _settings(request)
        statuses = []
        for detector in _detectors(request):
            if isinstance(detector, UnavailableDetector):
                statuses.append(DetectorStatus(name=detector.name, available=False, detail=detector.reason))
            else:
                backend = getattr(getattr(detector, "backend", None), "name", None)
                statuses.append(
                    DetectorStatus(
                        name=detector.name,
                        available=True,
                        detail=backend,
                        advisory=bool(getattr(detector, "advisory", False)),
                        calibration=getattr(detector, "calibration", None),
                    )
                )
        statuses.append(DetectorStatus(name="pdf_structure", available=True, detail="PDF files only"))
        return PolicyView(
            weights=settings.weights,
            safe_max=settings.safe_max,
            suspicious_max=settings.suspicious_max,
            content_match_override=risk_engine.CONTENT_MATCH_THRESHOLD,
            statistical_override=risk_engine.STATISTICAL_OVERRIDE_THRESHOLD,
            content_match_detectors=list(risk_engine.CONTENT_MATCH_DETECTORS),
            statistical_detectors=list(risk_engine.STATISTICAL_DETECTORS),
            max_upload_bytes=settings.max_upload_bytes,
            max_image_pixels=settings.max_image_pixels,
            detector_timeout_seconds=settings.detector_timeout_seconds,
            result_cache_enabled=settings.enable_result_cache,
            detectors=statuses,
        )

    @app.get("/api/v1/evaluation/text")
    def evaluation_text() -> dict:
        path = EVALUATION_REPORT_PATH.with_name("text_eval_report.json")
        if not path.exists():
            raise HTTPException(
                status_code=404,
                detail="No text-attack evaluation yet. Run `python scripts/run_text_experiments.py` in the backend.",
            )
        return json.loads(path.read_text())

    @app.get("/api/v1/evaluation")
    def evaluation() -> dict:
        if not EVALUATION_REPORT_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail="No evaluation report yet. Run `python scripts/run_experiments.py` in the backend.",
            )
        return json.loads(EVALUATION_REPORT_PATH.read_text())

    return app


def _get_job(repository: JobRepository, job_id: str) -> JobView:
    try:
        return repository.get(job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Analysis job not found") from exc


def _get_completed_job(repository: JobRepository, job_id: str) -> JobView:
    job = _get_job(repository, job_id)
    if job.result is None:
        raise HTTPException(status_code=409, detail="Analysis report is not ready")
    return job


app = create_app(warm_up=True)
