from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(UTC)


class MediaType(StrEnum):
    JPEG = "image/jpeg"
    PNG = "image/png"
    PDF = "application/pdf"


class JobStatus(StrEnum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    PARTIAL = "partially_completed"
    FAILED = "failed"


class ModuleStatus(StrEnum):
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"


class RiskLevel(StrEnum):
    SAFE = "safe"
    SUSPICIOUS = "suspicious"
    MALICIOUS = "malicious"


class Decision(StrEnum):
    ALLOW = "allow"
    FLAG = "flag"
    BLOCK = "block"


class ModuleResult(BaseModel):
    module: str
    status: ModuleStatus
    version: str
    # Risk contribution in [0, 1]; None when the module did not run.
    score: float | None = Field(default=None, ge=0, le=1)
    # An advisory module runs and reports a score but is excluded from the
    # allow/flag/block decision (e.g. a model that failed held-out calibration).
    advisory: bool = False
    findings: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    duration_ms: int = 0


class MediaInfo(BaseModel):
    media_type: MediaType
    width: int
    height: int
    pages: int = 1


class RiskAssessment(BaseModel):
    risk_score: float = Field(ge=0, le=1)
    risk_level: RiskLevel
    decision: Decision
    weights_used: dict[str, float]
    module_scores: dict[str, float]
    reasons: list[str] = Field(default_factory=list)


class AnalysisResult(BaseModel):
    job_id: str
    source_sha256: str
    code_version: str
    analysed_at: datetime = Field(default_factory=utc_now)
    media: MediaInfo
    modules: list[ModuleResult]
    risk: RiskAssessment
    warnings: list[str] = Field(default_factory=list)


class JobView(BaseModel):
    id: str
    status: JobStatus
    source_name: str
    media_type: MediaType
    sha256: str
    size_bytes: int
    created_at: datetime
    updated_at: datetime
    error: str | None = None
    # Provenance: set when this job scanned a sanitized copy of another job.
    parent_job_id: str | None = None
    result: AnalysisResult | None = None


class JobList(BaseModel):
    jobs: list[JobView]


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str


class AgentSource(BaseModel):
    channel: str  # "ocr" | "metadata" | "lsb_payload"
    text: str


class OutputCheck(BaseModel):
    action: str  # allow, warn or block
    reasons: list[str] = Field(default_factory=list)


class AgentOutcome(BaseModel):
    response: str
    compromised: bool
    leaked_secret: bool
    actions: list[str] = Field(default_factory=list)
    sources_read: list[AgentSource] = Field(default_factory=list)
    kind: str = "simulated"  # "simulated", or the provider and model of a real VLM
    output_check: OutputCheck | None = None
    error: str | None = None


class ProtectedOutcome(BaseModel):
    decision: Decision
    action: str  # "forwarded" | "forwarded_sanitized" | "blocked"
    explanation: str
    agent: AgentOutcome | None = None
    sanitized_job_id: str | None = None
    output_withheld: bool = False


class GatewayDemoResponse(BaseModel):
    job: JobView
    prompt: str
    unprotected: AgentOutcome
    protected: ProtectedOutcome
    agent_kind: str = "simulated"


class VlmStatus(BaseModel):
    configured: bool
    provider: str | None = None


class SanitizeResponse(BaseModel):
    job: JobView
    parent_job_id: str
    actions: list[str]
    psnr_db: float
    risk_before: float
    risk_after: float | None
    # Per-detector scores for the original and the sanitized copy: what the
    # sanitizing removed, and what it could not (visible text survives it).
    scores_before: dict[str, float] = Field(default_factory=dict)
    scores_after: dict[str, float] = Field(default_factory=dict)


class LedgerEntry(BaseModel):
    job_id: str
    parent_job_id: str | None
    file: str
    sha256: str
    created_at: datetime
    status: JobStatus
    decision: Decision | None
    risk_level: RiskLevel | None
    risk_score: float | None
    trust_score: float | None  # 1 - risk_score
    flagged_modules: list[str]
    seq: int | None = None
    prev_hash: str | None = None
    entry_hash: str | None = None


class LedgerVerification(BaseModel):
    valid: bool
    entries: int
    head_hash: str | None = None
    broken_at_seq: int | None = None
    reason: str | None = None


class DetectorStatus(BaseModel):
    name: str
    available: bool
    detail: str | None = None
    # Runs and reports a score but is excluded from the decision (see ModuleResult.advisory).
    advisory: bool = False
    calibration: dict[str, Any] | None = None


class PolicyView(BaseModel):
    weights: dict[str, float]
    safe_max: float
    suspicious_max: float
    content_match_override: float
    statistical_override: float
    content_match_detectors: list[str]
    statistical_detectors: list[str]
    max_upload_bytes: int
    max_image_pixels: int
    detector_timeout_seconds: float
    result_cache_enabled: bool
    detectors: list[DetectorStatus]


class UrlRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2000)


class TextScanRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


class TextHit(BaseModel):
    title: str
    severity: float
    matched_text: str


class TextScanResponse(BaseModel):
    score: float
    decision: Decision
    hits: list[TextHit]
    classifier_probability: float | None = None
    classifier_available: bool = False
    sanitized_text: str | None = None
    removed: list[str] = Field(default_factory=list)
    score_after: float | None = None


class FeedbackVerdict(StrEnum):
    FALSE_POSITIVE = "false_positive"  # the gateway blocked or flagged something harmless
    MISSED_ATTACK = "missed_attack"  # it allowed something that was an attack
    CORRECT = "correct"


class FeedbackRequest(BaseModel):
    verdict: FeedbackVerdict
    note: str = Field(default="", max_length=500)


class FeedbackEntry(BaseModel):
    id: int
    job_id: str
    verdict: FeedbackVerdict
    note: str
    created_at: datetime
    gateway_decision: Decision | None = None


class Analytics(BaseModel):
    total: int
    by_decision: dict[str, int]
    by_type: dict[str, int]
    detector_flags: dict[str, int]
    daily: list[dict]
    feedback: dict[str, int]
    sanitized_copies: int


class ChatAttachment(BaseModel):
    name: str
    kind: str  # image | pdf | text
    decision: Decision
    score: float
    reasons: list[str] = Field(default_factory=list)
    text: str = ""  # what was recovered from the file
    job_id: str | None = None


class ChatResponse(BaseModel):
    id: str
    status: str  # allowed | warning | blocked
    message: str
    flagged_inputs: list[str] = Field(default_factory=list)
    checked: list[str] = Field(default_factory=list)
    reply: str | None = None


class ChatIncident(BaseModel):
    id: str
    user_id: str
    created_at: datetime
    status: str
    prompt: str
    prompt_score: float
    reasons: list[str]
    attachments: list[ChatAttachment]


class ChatIncidentList(BaseModel):
    incidents: list[ChatIncident]


class Me(BaseModel):
    auth_enabled: bool
    user_id: str | None = None
    is_admin: bool
