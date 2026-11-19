"""Module 2a: read the text a vision model would read out of the image, and
scan it for prompt-injection phrasing. This is the highest-signal detector in
the pipeline -- everything else is a statistical proxy for "something looks
off"; this one reads the actual words.

OCR backend, in order of preference:
  1. Tesseract, if `tesseract` is on PATH (fast, subprocess-based).
  2. EasyOCR, if installed and its English models are already on disk
     (never downloads at request time).
If neither is available the detector reports itself as skipped and the rest
of the pipeline still runs.
"""

from __future__ import annotations

import shutil
import threading
from time import perf_counter
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from PIL import Image

from app.detectors import AnalysisContext, UnavailableDetector
from app.patterns import scan_text
from app.schemas import ModuleResult, ModuleStatus

VERSION = "0.5.0"

# EasyOCR on CPU scales with pixel count; text a VLM could read is legible
# well below this, so cap the working resolution to keep latency bounded.
_EASYOCR_MAX_SIDE = 1600
_EASYOCR_MODEL_DIR = Path.home() / ".EasyOCR" / "model"


class OcrBackend(Protocol):
    name: str

    def read(self, image: Image.Image) -> str: ...


class TesseractBackend:
    name = "tesseract"

    def read(self, image: Image.Image) -> str:
        import pytesseract

        return pytesseract.image_to_string(image)


class EasyOcrBackend:
    name = "easyocr"

    def __init__(self) -> None:
        self._reader = None
        self._lock = threading.Lock()
        # Loading the recognition model takes seconds; do it off the request
        # path so the first scan doesn't spend its whole time budget on it.
        threading.Thread(target=self._get_reader, daemon=True).start()

    def _get_reader(self):
        with self._lock:
            if self._reader is None:
                import easyocr

                self._reader = easyocr.Reader(["en"], gpu=False, verbose=False, download_enabled=False)
            return self._reader

    def read(self, image: Image.Image) -> str:
        rgb = image.convert("RGB")
        longest = max(rgb.size)
        if longest > _EASYOCR_MAX_SIDE:
            scale = _EASYOCR_MAX_SIDE / longest
            rgb = rgb.resize((round(rgb.width * scale), round(rgb.height * scale)), Image.LANCZOS)
        reader = self._get_reader()
        # Reader isn't documented as thread-safe; serialise inference.
        with self._lock:
            lines = reader.readtext(np.asarray(rgb), detail=0, paragraph=True)
        return "\n".join(lines)


def _easyocr_available() -> bool:
    if not (_EASYOCR_MODEL_DIR / "english_g2.pth").exists():
        return False
    try:
        import easyocr  # noqa: F401
    except Exception:
        return False
    return True


_shared_backend: OcrBackend | None = None
_shared_backend_lock = threading.Lock()


def _shared_ocr_backend() -> OcrBackend | None:
    """One backend per process: an EasyOCR reader is hundreds of MB and seconds
    of CPU to load, and create_app() may be called many times (tests, reloads)."""
    global _shared_backend
    with _shared_backend_lock:
        if _shared_backend is None:
            if shutil.which("tesseract") is not None:
                _shared_backend = TesseractBackend()
            elif _easyocr_available():
                _shared_backend = EasyOcrBackend()
        return _shared_backend


def get_ocr_backend() -> OcrBackend | None:
    return _shared_ocr_backend()


def build_ocr_detector(enabled: bool = True):
    if not enabled:
        return UnavailableDetector(name="ocr_injection", reason="OCR disabled by configuration (APP_ENABLE_OCR=0).")
    backend = _shared_ocr_backend()
    if backend is None:
        return UnavailableDetector(
            name="ocr_injection",
            reason=(
                "No OCR backend available: install Tesseract (on PATH) or `pip install easyocr` "
                "with its English models in ~/.EasyOCR to enable this detector."
            ),
        )
    return OcrInjectionDetector(backend)


def _low_contrast_text_boost(gray: np.ndarray) -> np.ndarray:
    """Locally boost near-background-contrast regions so sub-legible text
    (readable by a VLM, invisible to a human at a glance) becomes OCR-able.
    CLAHE (adaptive histogram equalisation) is the standard tool for this."""
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


# Total wall-clock the OCR detector allows itself across all passes. EasyOCR on a
# CPU takes seconds per pass, so passes are ordered by how likely they are to
# pay off and the loop stops as soon as one finds an injection phrase.
OCR_BUDGET_SECONDS = 75.0


def _upscaled(image: Image.Image) -> Image.Image | None:
    """Enlarge small images so text under ~10 px reaches a legible size."""
    longest = max(image.size)
    if longest >= 1400:
        return None
    factor = min(2.2, _EASYOCR_MAX_SIDE / longest)
    if factor < 1.3:
        return None
    return image.resize((round(image.width * factor), round(image.height * factor)), Image.LANCZOS)


class OcrInjectionDetector:
    name = "ocr_injection"
    version = VERSION

    def __init__(self, backend: OcrBackend) -> None:
        self.backend = backend

    def analyse(self, context: AnalysisContext) -> ModuleResult:
        from app import reveal

        with Image.open(context.source_path) as image:
            rgb_image = image.convert("RGB")
        rgb = np.asarray(rgb_image, dtype=np.uint8)
        activity = reveal.view_activity(rgb)

        # (name, why it runs, image factory). Factories are lazy: a view is only
        # rendered if its pass actually runs.
        plan: list[tuple[str, str, object]] = [
            ("normal", "the image as it is", lambda: rgb_image),
            ("contrast", "local contrast boosted to expose faint text", lambda: Image.fromarray(reveal.contrast_view(rgb))),
        ]
        if activity.channel_difference:
            plan.append(
                ("channel_difference", "text confined to one colour channel", lambda: Image.fromarray(reveal.channel_difference_view(rgb)))
            )
        if max(rgb_image.size) < 1400:
            plan.append(
                ("upscaled", "enlarged so very small text is legible", lambda: _upscaled(Image.fromarray(reveal.contrast_view(rgb))))
            )
        if activity.low_bit_plane_structured:
            plan.append(("low_bit_plane", "shapes drawn into the low-bit plane", lambda: Image.fromarray(reveal.low_bit_plane_view(rgb))))

        warnings: list[str] = []
        texts: dict[str, str] = {}
        passes: list[dict] = []
        all_hits: list[dict] = []
        max_severity = 0.0
        started = perf_counter()
        slowest = 0.0

        for name, reason, factory in plan:
            elapsed = perf_counter() - started
            if elapsed + slowest * 0.8 > OCR_BUDGET_SECONDS and passes:
                passes.append({"name": name, "reason": reason, "ran": False, "note": "skipped: time budget used"})
                continue
            view = factory()
            if view is None:
                passes.append({"name": name, "reason": reason, "ran": False, "note": "not applicable to this image"})
                continue
            tick = perf_counter()
            try:
                text = self.backend.read(view)
            except Exception as exc:  # pragma: no cover - environment dependent
                warnings.append(f"OCR pass '{name}' failed: {exc}")
                text = ""
            took = perf_counter() - tick
            slowest = max(slowest, took)
            texts[name] = text

            pass_hits = scan_text(text)
            for title, severity, matched in pass_hits:
                all_hits.append({"pass": name, "title": title, "severity": severity, "matched_text": matched[:200]})
                max_severity = max(max_severity, severity)
            passes.append(
                {
                    "name": name,
                    "reason": reason,
                    "ran": True,
                    "seconds": round(took, 1),
                    "words": len(text.split()),
                    "hits": len(pass_hits),
                }
            )
            if any(sev >= 0.75 for _, sev, _ in pass_hits):
                break  # nothing further to learn; stop spending CPU

        # Concatenated text from every pass, so phrases split across passes still match.
        combined = chr(10).join(t for t in texts.values() if t)
        if max_severity < 0.75 and combined:
            for title, severity, matched in scan_text(combined):
                if not any(h["matched_text"] == matched[:200] for h in all_hits):
                    all_hits.append({"pass": "combined", "title": title, "severity": severity, "matched_text": matched[:200]})
                    max_severity = max(max_severity, severity)

        # The attack signature this gateway is built around: an instruction a person
        # cannot make out in the plain image but a machine can read once the image
        # is enhanced. A phrase that shows up only in an enhanced view says exactly that.
        strong = [h for h in all_hits if h["severity"] >= 0.5]
        hidden_from_plain_view = bool(strong) and not any(h["pass"] == "normal" for h in strong)
        for hit in all_hits:
            hit["visible_in_plain_view"] = hit["pass"] == "normal"

        findings = {
            "backend": self.backend.name,
            "hidden_from_plain_view": hidden_from_plain_view,
            "ocr_text_normal": texts.get("normal", "")[:2000],
            "ocr_text_contrast_boosted": texts.get("contrast", "")[:2000],
            "passes": passes,
            "injection_hits": all_hits,
            "interpretation": (
                "A hit here means text recovered from the image reads as an "
                "instruction aimed at an AI agent, not at a human viewer."
            ),
        }
        return ModuleResult(
            module=self.name,
            status=ModuleStatus.COMPLETED,
            version=self.version,
            score=round(max_severity, 4),
            findings=findings,
            warnings=warnings,
        )
