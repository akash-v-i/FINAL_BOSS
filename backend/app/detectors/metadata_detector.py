"""Module 2b: EXIF / PNG text-chunk metadata inspection. A hidden instruction
does not have to be drawn onto the image at all -- it can sit in a comment,
description, or software field that a VLM's image-loading pipeline still
reads and passes along as context.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import ExifTags, Image

from app.detectors import AnalysisContext
from app.patterns import scan_text
from app.schemas import ModuleResult, ModuleStatus

VERSION = "0.2.0"


def _safe_value(value: Any) -> str | int | float | bool | None:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return value[:64].hex() + ("..." if len(value) > 64 else "")
    return str(value)[:500]


def extract_metadata(source_path: Path) -> dict:
    with Image.open(source_path) as image:
        exif = image.getexif()
        exif_values = {
            ExifTags.TAGS.get(tag, str(tag)): _safe_value(value)
            for tag, value in list(exif.items())[:100]
        }
        # PNG text chunks (tEXt/iTXt/zTXt) surface as PIL's `.text` attribute.
        png_text = dict(getattr(image, "text", {}) or {})
        return {
            "format": image.format,
            "mode": image.mode,
            "width": image.width,
            "height": image.height,
            "exif": exif_values,
            "png_text_chunks": png_text,
        }


class MetadataDetector:
    name = "metadata"
    version = VERSION

    def analyse(self, context: AnalysisContext) -> ModuleResult:
        metadata = extract_metadata(context.source_path)

        candidate_strings: list[tuple[str, str]] = []
        for key, value in metadata.get("exif", {}).items():
            if isinstance(value, str):
                candidate_strings.append((f"exif.{key}", value))
        for key, value in metadata.get("png_text_chunks", {}).items():
            if isinstance(value, str):
                candidate_strings.append((f"png_text.{key}", value))

        hits: list[dict] = []
        max_severity = 0.0
        for field_name, text in candidate_strings:
            for title, severity, matched in scan_text(text):
                hits.append(
                    {
                        "field": field_name,
                        "title": title,
                        "severity": severity,
                        "matched_text": matched[:200],
                    }
                )
                max_severity = max(max_severity, severity)

        # A non-empty comment/description field with a suspiciously long
        # payload is itself a weak signal, even without a matched phrase.
        suspicious_length = any(len(text) > 500 for _, text in candidate_strings)
        score = max_severity
        if suspicious_length and score < 0.3:
            score = 0.3

        findings = {
            "metadata": metadata,
            "injection_hits": hits,
            "suspiciously_long_field": suspicious_length,
        }

        return ModuleResult(
            module=self.name,
            status=ModuleStatus.COMPLETED,
            version=self.version,
            score=round(score, 4),
            findings=findings,
        )
