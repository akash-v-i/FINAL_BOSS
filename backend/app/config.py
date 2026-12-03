from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Risk-engine weights, per PRD section 10. Renormalised at run time over
# whichever modules actually completed (see risk_engine.py).
DEFAULT_WEIGHTS: dict[str, float] = {
    "ocr_injection": 0.22,
    "metadata": 0.12,
    "statistical_stego": 0.18,
    "dct_analysis": 0.16,
    "cnn_stego": 0.16,
    # Only present on PDF scans, where it is the text-layer check.
    "pdf_structure": 0.16,
}

# Decision thresholds, per PRD section 10.
SAFE_MAX = 0.30
SUSPICIOUS_MAX = 0.60


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    max_upload_bytes: int = 25 * 1024 * 1024
    code_version: str = "dev"
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    safe_max: float = SAFE_MAX
    suspicious_max: float = SUSPICIOUS_MAX
    cnn_model_path: Path | None = None
    # Efficiency/robustness knobs (see orchestrator.py and media.py):
    max_image_pixels: int = 64_000_000  # reject rather than downscale -- see media.py
    detector_timeout_seconds: float = 120.0  # per-detector watchdog
    enable_result_cache: bool = True  # skip reprocessing an identical upload
    enable_ocr: bool = True  # tests turn this off: OCR model load is seconds of CPU
    # Clerk session verification. Off (None) until a JWKS URL is configured.
    auth_jwks_url: str | None = None
    auth_issuer: str | None = None
    auth_authorized_parties: tuple[str, ...] = ()
    # Clerk user ids allowed into the console. Empty means nobody, once auth is on.
    admin_user_ids: tuple[str, ...] = ()
    cors_origins: tuple[str, ...] = ("*",)
    alert_webhook_url: str | None = None

    @classmethod
    def from_env(cls) -> Settings:
        data_dir = Path(os.getenv("APP_DATA_DIR", "runtime")).resolve()
        model_path = os.getenv("APP_CNN_MODEL_PATH")
        return cls(
            data_dir=data_dir,
            max_upload_bytes=int(os.getenv("APP_MAX_UPLOAD_BYTES", 25 * 1024 * 1024)),
            code_version=os.getenv("APP_CODE_VERSION", "dev"),
            cnn_model_path=Path(model_path).resolve() if model_path else None,
            max_image_pixels=int(os.getenv("APP_MAX_IMAGE_PIXELS", 64_000_000)),
            detector_timeout_seconds=float(os.getenv("APP_DETECTOR_TIMEOUT_SECONDS", "120.0")),
            enable_result_cache=os.getenv("APP_ENABLE_RESULT_CACHE", "1") not in {"0", "false", "False"},
            enable_ocr=os.getenv("APP_ENABLE_OCR", "1") not in {"0", "false", "False"},
            auth_jwks_url=os.getenv("CLERK_JWKS_URL") or None,
            auth_issuer=os.getenv("CLERK_ISSUER") or None,
            auth_authorized_parties=tuple(p.strip() for p in os.getenv("CLERK_AUTHORIZED_PARTIES", "").split(",") if p.strip()),
            admin_user_ids=tuple(i.strip() for i in os.getenv("APP_ADMIN_USER_IDS", "").split(",") if i.strip()),
            alert_webhook_url=os.getenv("APP_ALERT_WEBHOOK_URL") or None,
            cors_origins=tuple(o.strip() for o in os.getenv("APP_CORS_ORIGINS", "*").split(",") if o.strip()) or ("*",),
        )

    @property
    def database_path(self) -> Path:
        return self.data_dir / "gateway.sqlite3"

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def artifact_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @property
    def report_dir(self) -> Path:
        return self.data_dir / "reports"

    def create_directories(self) -> None:
        for directory in (self.data_dir, self.upload_dir, self.artifact_dir, self.report_dir):
            directory.mkdir(parents=True, exist_ok=True)
