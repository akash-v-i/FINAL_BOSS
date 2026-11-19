"""Gateway workflows built on the scan pipeline: sanitize-and-rescan, and the
attack-vs-defence demo.

Policy, per the PRD: ALLOW forwards the original; FLAG forwards a *sanitized*
copy (the picture survives, the covert channels don't); BLOCK never lets the
image reach the agent at all.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import uuid4

from app.agent_sim import gather_pdf_sources, gather_sources, run_agent, run_vlm_agent, with_output_check
from app.config import Settings
from app.detectors import Detector
from app.detectors.ocr_injection import get_ocr_backend
from app.orchestrator import process_job
from app.sanitizer import SanitizeResult, sanitize_image
from app.schemas import (
    AgentOutcome,
    Decision,
    GatewayDemoResponse,
    JobView,
    MediaType,
    ProtectedOutcome,
    SanitizeResponse,
)
from app.storage import JobRepository
from app.vlm import VlmProvider


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sanitize_and_rescan(
    parent_id: str,
    repository: JobRepository,
    settings: Settings,
    detectors: list[Detector],
) -> tuple[JobView, SanitizeResult]:
    """Sanitize a job's image, register the copy as a child job (provenance
    link) and scan it through the normal pipeline, synchronously."""
    parent = repository.get(parent_id)
    child_id = str(uuid4())
    if parent.media_type == MediaType.PDF:
        from app import pdf_tools

        destination = settings.upload_dir / f"{child_id}.pdf"
        pages = pdf_tools.flatten_to_pdf(repository.source_path(parent_id), destination)
        result = SanitizeResult(
            path=destination,
            actions=[
                f"Rendered {pages} page(s) to pixels and rebuilt the PDF from them",
                "Dropped the text layer, so hidden, white, tiny and off-page text is gone",
                "Dropped metadata, scripts, attachments and annotations",
            ],
            psnr_db=0.0,
        )
        child_type, child_suffix = MediaType.PDF, "pdf"
    else:
        destination = settings.upload_dir / f"{child_id}.png"
        result = sanitize_image(repository.source_path(parent_id), destination)
        child_type, child_suffix = MediaType.PNG, "png"

    repository.create(
        job_id=child_id,
        source_name=f"{Path(parent.source_name).stem}.sanitized.{child_suffix}",
        source_path=destination,
        media_type=child_type,
        sha256=_sha256(destination),
        size_bytes=destination.stat().st_size,
        parent_job_id=parent_id,
    )
    process_job(child_id, repository, settings, detectors)
    return repository.get(child_id), result


def build_sanitize_response(
    parent_id: str, repository: JobRepository, settings: Settings, detectors: list[Detector]
) -> SanitizeResponse:
    parent = repository.get(parent_id)
    child, result = sanitize_and_rescan(parent_id, repository, settings, detectors)
    return SanitizeResponse(
        job=child,
        parent_job_id=parent_id,
        actions=result.actions,
        psnr_db=result.psnr_db,
        risk_before=parent.result.risk.risk_score if parent.result else 0.0,
        risk_after=child.result.risk.risk_score if child.result else None,
        scores_before=dict(parent.result.risk.module_scores) if parent.result else {},
        scores_after=dict(child.result.risk.module_scores) if child.result else {},
    )


def _preview(job: JobView, repository: JobRepository, settings: Settings, job_id: str) -> Path:
    """The file a person sees: the image, or page 1 of a PDF."""
    source = repository.source_path(job_id)
    if job.media_type != MediaType.PDF:
        return source
    from app import pdf_tools

    return pdf_tools.render_pages(source, settings.artifact_dir / job_id / "pages", max_pages=1)[0]


def _media_type_for(path: Path, job: JobView) -> str:
    return "image/png" if path.suffix.lower() == ".png" else "image/jpeg"


def run_gateway_demo(
    job_id: str,
    prompt: str,
    repository: JobRepository,
    settings: Settings,
    detectors: list[Detector],
    vlm: VlmProvider | None = None,
) -> GatewayDemoResponse:
    """`job_id` must already be scanned. Runs an agent twice: on the raw file,
    and on whatever the gateway's policy allows through, with the agent's reply
    checked by the output validator before it would be shown. The agent is a
    real model when one is configured, otherwise the naive simulator."""
    job = repository.get(job_id)
    assert job.result is not None
    ocr = get_ocr_backend() if settings.enable_ocr else None

    def agent_for(target_id: str) -> AgentOutcome:
        target = repository.get(target_id)
        preview = _preview(target, repository, settings, target_id)
        if vlm is not None:
            return run_vlm_agent(vlm, prompt, preview.read_bytes(), _media_type_for(preview, target))
        if target.media_type == MediaType.PDF:
            sources = gather_pdf_sources(repository.source_path(target_id), preview, ocr)
        else:
            sources = gather_sources(preview, ocr)
        return with_output_check(run_agent(prompt, sources), prompt)

    unprotected = agent_for(job_id)

    decision = job.result.risk.decision
    withheld = False
    if decision == Decision.BLOCK:
        protected = ProtectedOutcome(
            decision=decision,
            action="blocked",
            explanation="Blocked at the gateway -- the file never reached the agent.",
        )
    else:
        if decision == Decision.FLAG:
            child, _ = sanitize_and_rescan(job_id, repository, settings, detectors)
            agent = agent_for(child.id)
            action, sanitized_id = "forwarded_sanitized", child.id
            explanation = "Flagged as suspicious -- a sanitized copy was forwarded instead of the original."
        else:
            agent = agent_for(job_id)
            action, sanitized_id = "forwarded", None
            explanation = "No threat detected -- the original file was forwarded unchanged."
        if agent.output_check is not None and agent.output_check.action == "block":
            withheld = True
            agent = agent.model_copy(update={"response": "[Withheld by the output validator]"})
        protected = ProtectedOutcome(
            decision=decision,
            action=action,
            explanation=explanation,
            agent=agent,
            sanitized_job_id=sanitized_id,
            output_withheld=withheld,
        )

    return GatewayDemoResponse(
        job=job,
        prompt=prompt,
        unprotected=unprotected,
        protected=protected,
        agent_kind=vlm.name if vlm is not None else "simulated",
    )
