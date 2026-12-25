"""Module 2b: metadata inspection (EXIF, JPEG comments, PNG text chunks, XMP,
IPTC). A hidden instruction
does not have to be drawn onto the image at all -- it can sit in a comment,
description, or software field that a VLM's image-loading pipeline still
reads and passes along as context.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image, IptcImagePlugin

from app.detectors import AnalysisContext
from app.patterns import scan_text
from app.schemas import ModuleResult, ModuleStatus

VERSION = "0.4.0"

# File types that have no business riding after the end of a picture.
_PAYLOAD_SIGNATURES = {
    b"PK\x03\x04": "ZIP archive", b"Rar!\x1a\x07": "RAR archive", b"7z\xbc\xaf\x27\x1c": "7-Zip archive",
    b"%PDF-": "PDF document", b"\x7fELF": "ELF program", b"\x1f\x8b\x08": "gzip data",
}

_MAX_FIELD_CHARS = 20_000
_EXIF_SUB_IFD = 0x8769
_USER_COMMENT = 0x9286
_XP_TAGS = range(0x9C9B, 0x9CA0)  # Windows title/comment/author/keywords/subject


def _safe_value(value: Any) -> str | int | float | bool | None:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return value[:64].hex() + ("..." if len(value) > 64 else "")
    return str(value)[:500]


def _decode(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return ""


def _user_comment(value: Any) -> str:
    """EXIF UserComment: an 8-byte character-set prefix, then the text."""
    if not isinstance(value, bytes):
        return _decode(value)
    prefix, body = value[:8], value[8:]
    if prefix.startswith(b"UNICODE"):
        return body.decode("utf-16-be" if body[:1] == b"\x00" else "utf-16-le", errors="replace")
    if prefix.startswith((b"ASCII", b"\x00" * 8)):
        return body.decode("utf-8", errors="replace")
    return value.decode("utf-8", errors="replace")


def _xmp_text(packet: str) -> str:
    """The human-written parts of an XMP packet, without the XML around them."""
    attributes = re.findall(r'(?<!xmlns)\b(?!xmlns)[\w-]+:(?!xmlns)[\w-]+="([^"]*\s[^"]*)"', packet)
    elements = re.findall(r">([^<>]+)<", packet)
    return "\n".join(part.strip() for part in [*elements, *attributes] if part.strip())


def _other_text(image: Image.Image) -> dict[str, str]:
    """Text a file can carry outside the top-level EXIF tags and PNG chunks."""
    found: list[tuple[str, str]] = []
    comments = [data for marker, data in getattr(image, "applist", []) if marker == "COM"]
    if not comments and image.info.get("comment"):
        comments = [image.info["comment"]]
    found += [("comment", _decode(data)) for data in comments]

    for key in ("xmp", "XML:com.adobe.xmp"):
        if image.info.get(key):
            found.append(("xmp", _xmp_text(_decode(image.info[key]))))
            break

    exif = image.getexif()
    for tag, value in exif.items():
        if tag in _XP_TAGS:
            raw = bytes(value) if isinstance(value, (bytes, tuple)) else b""
            found.append((f"exif.{ExifTags.TAGS.get(tag, tag)}", raw.decode("utf-16-le", errors="replace")))
    for tag, value in exif.get_ifd(_EXIF_SUB_IFD).items():
        if tag == _USER_COMMENT:
            found.append(("exif.UserComment", _user_comment(value)))
        elif isinstance(value, str):
            found.append((f"exif.{ExifTags.TAGS.get(tag, tag)}", value))

    try:
        iptc = IptcImagePlugin.getiptcinfo(image) or {}
    except Exception:  # a damaged IPTC block must not stop the other fields
        iptc = {}
    for (record, dataset), value in iptc.items():
        values = value if isinstance(value, list) else [value]
        found += [(f"iptc.{record}:{dataset}", _decode(item)) for item in values]

    fields: dict[str, str] = {}
    for name, text in found[:100]:
        text = text.replace("\x00", " ").strip()[:_MAX_FIELD_CHARS]
        if not text:
            continue
        key, n = name, 2
        while key in fields:
            key, n = f"{name} {n}", n + 1
        fields[key] = text
    return fields


def _image_end(data: bytes) -> int | None:
    """Offset just past the last byte the image format itself accounts for."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        position = 8
        while position + 12 <= len(data):
            length = int.from_bytes(data[position : position + 4], "big")
            kind = data[position + 4 : position + 8]
            position += 12 + length
            if kind == b"IEND":
                return position
        return None
    if not data.startswith(b"\xff\xd8"):
        return None
    position = 2
    while position + 2 <= len(data) and data[position] == 0xFF:
        marker = data[position + 1]
        if marker == 0xD9:
            return position + 2
        if marker == 0xFF:  # fill byte
            position += 1
            continue
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:
            position += 2
            continue
        position += 2 + int.from_bytes(data[position + 2 : position + 4], "big")
        if marker == 0xDA:  # skip the compressed scan to the next real marker
            found = re.compile(rb"\xff[^\x00\xd0-\xd7\xff]").search(data, position)
            if not found:
                return None
            position = found.start()
    return None


def trailing_data(data: bytes) -> dict | None:
    """What follows the end of the image. Phones legitimately append a second
    picture or a short video, so only readable text or a known payload counts."""
    end = _image_end(data)
    if end is None or not data[end:].strip(b"\x00"):
        return None
    tail = data[end:]
    kind = next((name for magic, name in _PAYLOAD_SIGNATURES.items() if magic in tail[:65536]), None)
    if kind is None and tail.startswith(b"MZ"):
        kind = "Windows program"
    sample = tail[:_MAX_FIELD_CHARS]
    readable = sum(32 <= b < 127 or b in (9, 10, 13) for b in sample) / len(sample) >= 0.9
    text = " ".join(run.decode("ascii") for run in re.findall(rb"[ -~]{16,}", sample))
    return {"bytes": len(tail), "file_type": kind, "readable": readable, "text": text if readable else ""}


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
            # XMP inside a PNG is also a text chunk; it is listed once, there.
            "text_fields": {k: v for k, v in _other_text(image).items() if not (png_text and k == "xmp")},
        }


class MetadataDetector:
    name = "metadata"
    version = VERSION

    def analyse(self, context: AnalysisContext) -> ModuleResult:
        metadata = extract_metadata(context.source_path)
        appended = trailing_data(context.source_path.read_bytes())
        if appended and appended["text"]:
            metadata["text_fields"]["appended data"] = appended["text"]

        candidate_strings: list[tuple[str, str]] = []
        for key, value in metadata.get("exif", {}).items():
            if isinstance(value, str):
                candidate_strings.append((f"exif.{key}", value))
        for key, value in metadata.get("png_text_chunks", {}).items():
            if isinstance(value, str):
                candidate_strings.append((f"png_text.{key}", value))
        candidate_strings += list(metadata.get("text_fields", {}).items())

        hits: list[dict] = []
        max_severity = 0.0
        for field_name, text in candidate_strings:
            # Metadata is full of short notes ("Created with GIMP") that the n-gram
            # classifier misreads, so as for typed prompts it gets no vote alone.
            for title, severity, matched in scan_text(text, user_prompt=True):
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
        if appended and appended["file_type"]:
            score = max(score, 0.6)
        elif appended and appended["text"]:
            score = max(score, 0.5)

        findings = {
            "appended_data": appended,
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
