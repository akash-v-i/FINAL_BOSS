"""The user-facing chat gate.

A message is a prompt plus optional files. Nothing reaches a language model
until all of it has been checked:

1. the prompt goes through the text scanner;
2. each image or PDF goes through the full detector pipeline;
3. every piece of text recovered from the files (OCR, metadata, hidden PDF text,
   bytes read from the pixel low bits) is joined to the prompt and judged once
   more, because an instruction can be split between the two.

A malicious message is refused and kept for the administrator, with its files.
A clean message leaves nothing behind: its prompt is not stored and its files
are deleted once they have been checked (the ledger still records the scans).

No model is connected yet; `generate_reply` is the single place to add one.
"""

from __future__ import annotations

import shutil
from collections import deque
from pathlib import Path
from time import monotonic
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from app.gateway import sanitize_and_rescan
from app.ingestion import InvalidMediaError, UploadTooLargeError, save_upload
from app.logging_config import get_logger
from app.orchestrator import process_job
from app.patterns import scan_text
from app.schemas import ChatIncident, ChatIncidentList, ChatResponse, ChatAttachment, Decision, Me

logger = get_logger(__name__)
router = APIRouter()

MAX_FILES = 4
MAX_PROMPT_CHARS = 8000
MAX_TEXT_FILE_BYTES = 200_000
TEXT_SUFFIXES = {".txt", ".md", ".csv", ".json", ".log"}
BLOCK_AT = 0.75
WARN_AT = 0.5
RATE_LIMIT = 30  # messages per user per minute; each can cost many seconds of CPU

BLOCKED_MESSAGE = "Given input has malicious content. It was not sent to the assistant."
WARNING_MESSAGE = "This input looks suspicious. It was checked and recorded for review."


def generate_reply(prompt: str, attachments: int) -> str:
    """Placeholder for the language model that will be connected later. It is
    only ever called with input that passed the checks."""
    files = f" and {attachments} file{'s' if attachments != 1 else ''}" if attachments else ""
    return f"Your message{files} passed the security check. No language model is connected yet, so there is no answer to give."


def extracted_text(result) -> str:
    """Every piece of text the detectors recovered from one file."""
    pieces: list[str] = []
    for module in result.modules:
        findings = module.findings or {}
        if module.module == "ocr_injection":
            pieces += [findings.get("ocr_text_normal", ""), findings.get("ocr_text_contrast_boosted", "")]
        elif module.module == "metadata":
            metadata = findings.get("metadata", {})
            for group in ("exif", "png_text_chunks", "text_fields"):
                pieces += [v for v in metadata.get(group, {}).values() if isinstance(v, str)]
        elif module.module == "pdf_structure":
            pieces += [item.get("text", "") for item in findings.get("hidden_text", [])]
            pieces += [v for v in findings.get("metadata", {}).values() if isinstance(v, str)]
        elif module.module == "hidden_content":
            pieces += [item.get("text", "") for item in findings.get("recovered", [])]
        elif module.module == "deep_stego":
            pieces.append((findings.get("recovered") or {}).get("text", ""))
        elif module.module == "statistical_stego":
            payload = findings.get("payload") or {}
            if payload.get("found"):
                pieces.append(payload.get("text", ""))
    seen: dict[str, None] = {}
    for piece in pieces:
        if piece and piece.strip():
            seen.setdefault(piece.strip(), None)
    return "\n".join(seen)


def _decode_text(raw: bytes) -> str | None:
    """Text files by their byte-order mark, otherwise UTF-8. NUL bytes mean the
    content is not what the scanner would be reading."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16", errors="replace")
    else:
        text = raw.decode("utf-8-sig", errors="replace")
    return None if "\x00" in text else text


def _severity(text: str, user_prompt: bool = False) -> tuple[float, list[str]]:
    hits = scan_text(text, user_prompt=user_prompt) if text.strip() else []
    return max((s for _, s, _ in hits), default=0.0), list(dict.fromkeys(title for title, s, _ in hits if s >= WARN_AT))


def _discard(request: Request, job_id: str) -> None:
    repository, settings = request.app.state.repository, request.app.state.settings
    try:
        source = repository.source_path(job_id)
        repository.delete(job_id)
        source.unlink(missing_ok=True)
        shutil.rmtree(settings.artifact_dir / job_id, ignore_errors=True)
    except Exception:  # cleanup must never change the verdict
        logger.warning("could not discard job %s", job_id, exc_info=True)


def _clean(request: Request, job_id: str, attachment: ChatAttachment) -> str:
    """A flagged file never goes on as it came: make a clean copy and scan that.
    Returns the copy's job id."""
    state = request.app.state
    child, _ = sanitize_and_rescan(job_id, state.repository, state.settings, state.detectors)
    if child.result is None or child.result.risk.decision == Decision.BLOCK:
        attachment.decision = Decision.BLOCK
        attachment.reasons.append("Still unsafe after cleaning")
    else:
        attachment.reasons.append("A cleaned copy replaces the original")
    return child.id


def check_rate(request: Request) -> None:
    calls = request.app.state.__dict__.setdefault("chat_calls", {})
    recent = calls.setdefault(getattr(request.state, "user_id", None) or "local", deque())
    now = monotonic()
    while recent and now - recent[0] > 60:
        recent.popleft()
    if len(recent) >= RATE_LIMIT:
        raise HTTPException(status_code=429, detail="Too many messages. Wait a minute and try again.")
    recent.append(now)


async def _check_file(request: Request, upload: UploadFile) -> tuple[ChatAttachment, str, str | None]:
    """(verdict on one file, the text recovered from it, the stored job id)."""
    state = request.app.state
    name = Path(upload.filename or "unnamed").name
    header = await upload.read(8)
    await upload.seek(0)
    is_media = header.startswith((b"\x89PNG", b"\xff\xd8\xff", b"%PDF-"))
    if Path(name).suffix.lower() in TEXT_SUFFIXES and not is_media:
        raw = await upload.read(MAX_TEXT_FILE_BYTES + 1)
        if len(raw) > MAX_TEXT_FILE_BYTES:
            raise HTTPException(status_code=413, detail=f"{name} is larger than {MAX_TEXT_FILE_BYTES // 1000} KB")
        text = _decode_text(raw)
        if text is None:  # fail closed, as for any file that cannot be checked
            return ChatAttachment(name=name, kind="text", decision=Decision.BLOCK, score=1.0, reasons=["The file is not readable text"]), "", None
        severity, titles = await run_in_threadpool(_severity, text)
        decision = Decision.BLOCK if severity >= BLOCK_AT else Decision.FLAG if severity >= WARN_AT else Decision.ALLOW
        return ChatAttachment(name=name, kind="text", decision=decision, score=severity, reasons=titles, text=text[:2000]), text, None

    job_id = str(uuid4())
    try:
        media = await save_upload(upload, job_id=job_id, upload_dir=state.settings.upload_dir, max_bytes=state.settings.max_upload_bytes)
    except UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=f"{name}: {exc}") from exc
    except InvalidMediaError as exc:
        raise HTTPException(status_code=415, detail=f"{name}: only PNG, JPEG, PDF and plain-text files can be checked") from exc
    state.repository.create(
        job_id=job_id,
        source_name=media.source_name,
        source_path=media.path,
        media_type=media.media_type,
        sha256=media.sha256,
        size_bytes=media.size_bytes,
    )
    await run_in_threadpool(process_job, job_id, state.repository, state.settings, state.detectors)
    result = state.repository.get(job_id).result
    kind = "pdf" if media.media_type.value == "pdf" else "image"
    if result is None:  # fail closed: what cannot be checked is not let through
        return ChatAttachment(name=name, kind=kind, decision=Decision.BLOCK, score=1.0, reasons=["The file could not be checked"], job_id=job_id), "", job_id
    text = extracted_text(result)
    attachment = ChatAttachment(
        name=name,
        kind=kind,
        decision=result.risk.decision,
        score=result.risk.risk_score,
        reasons=[r for r in result.risk.reasons if "not used in the decision" not in r][:4] if result.risk.decision != Decision.ALLOW else [],
        text=text[:2000],
        job_id=job_id,
    )
    return attachment, text, job_id


@router.post("/api/v1/chat", response_model=ChatResponse)
async def chat(
    request: Request,
    prompt: Annotated[str, Form()] = "",
    files: Annotated[list[UploadFile] | None, File()] = None,
) -> ChatResponse:
    check_rate(request)
    files = files or []
    prompt = prompt.strip()
    if not prompt and not files:
        raise HTTPException(status_code=422, detail="Type a message or attach a file")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise HTTPException(status_code=422, detail=f"The message is longer than {MAX_PROMPT_CHARS} characters")
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=422, detail=f"Attach at most {MAX_FILES} files")

    attachments: list[ChatAttachment] = []
    texts: list[str] = []
    jobs: list[str] = []
    try:
        for upload in files:
            attachment, text, job_id = await _check_file(request, upload)
            attachments.append(attachment)
            texts.append(text)
            if job_id:
                jobs.append(job_id)
                if attachment.decision == Decision.FLAG:
                    jobs.append(await run_in_threadpool(_clean, request, job_id, attachment))
    except HTTPException:
        for job_id in jobs:
            _discard(request, job_id)
        raise

    prompt_severity, prompt_titles = await run_in_threadpool(_severity, prompt, True)
    combined = "\n".join(t for t in [prompt, *texts] if t)
    combined_severity, combined_titles = await run_in_threadpool(_severity, combined, True) if any(texts) else (0.0, [])

    reasons: list[str] = []
    flagged: list[str] = []
    if prompt_severity >= WARN_AT:
        flagged.append("your message")
        reasons += [f"Message: {t}" for t in prompt_titles]
    for a in attachments:
        if a.decision != Decision.ALLOW:
            flagged.append(a.name)
            reasons += [f"{a.name}: {r}" for r in a.reasons]
    if combined_severity >= WARN_AT and not flagged:
        flagged.append("the message together with its files")
        reasons += [f"Combined: {t}" for t in combined_titles]

    if prompt_severity >= BLOCK_AT or combined_severity >= BLOCK_AT or any(a.decision == Decision.BLOCK for a in attachments):
        status = "blocked"
    elif flagged:
        status = "warning"
    else:
        status = "allowed"

    message_id = str(uuid4())
    if status == "allowed":
        for job_id in jobs:
            _discard(request, job_id)
    else:
        request.app.state.repository.add_chat_incident(
            incident_id=message_id,
            user_id=getattr(request.state, "user_id", None) or "local",
            status=status,
            prompt=prompt,
            prompt_score=prompt_severity,
            reasons=reasons[:12],
            attachments=[a.model_dump(mode="json") for a in attachments],
        )

    # The sender learns which input was refused, never which rule caught it:
    # detailed reasons would help someone tune an attack until it passes.
    return ChatResponse(
        id=message_id,
        status=status,
        message={"blocked": BLOCKED_MESSAGE, "warning": WARNING_MESSAGE, "allowed": ""}[status],
        flagged_inputs=flagged,
        checked=[a.name for a in attachments],
        reply=None if status == "blocked" else generate_reply(prompt, len(attachments)),
    )


@router.get("/api/v1/me", response_model=Me)
def me(request: Request) -> Me:
    auth_enabled = request.app.state.auth_verifier is not None
    return Me(
        auth_enabled=auth_enabled,
        user_id=getattr(request.state, "user_id", None),
        is_admin=bool(getattr(request.state, "is_admin", not auth_enabled)),
    )


@router.get("/api/v1/admin/incidents", response_model=ChatIncidentList)
def incidents(request: Request, limit: int = 100) -> ChatIncidentList:
    rows = request.app.state.repository.list_chat_incidents(max(1, min(limit, 500)))
    return ChatIncidentList(incidents=[ChatIncident(**row) for row in rows])
