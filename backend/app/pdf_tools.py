"""PDF handling: rendering and structural analysis.

A PDF reaches a model two ways: the page is rendered to pixels (the image
pipeline handles that), and the text layer is extracted as text. The second
route is where PDFs differ from images: a text layer can hold words that never
appear on the rendered page (white text, microscopic text, text placed
outside the page, text drawn in the invisible render mode). A model fed the
extracted text reads them; a person looking at the page does not.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as raw
from pypdf import PdfReader

from app.patterns import scan_text

MAX_PAGES_ANALYSED = 5  # pages rendered and read as pictures
MAX_TEXT_PAGES = 500  # pages whose text layer and annotations are read
RENDER_DPI = 130
_PAGE_SCALE = RENDER_DPI / 72

_METADATA_KEYS = ("Title", "Author", "Subject", "Keywords", "Creator", "Producer")


@dataclass
class PdfFinding:
    page: int | None
    kind: str
    text: str
    reason: str


@dataclass
class PdfStructure:
    page_count: int = 0
    visible_text_chars: int = 0
    hidden_text: list[PdfFinding] = field(default_factory=list)
    hits: list[dict] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    metadata: dict[str, str] = field(default_factory=dict)
    score: float = 0.0


class PdfError(ValueError):
    pass


def open_pdf(path: Path) -> pdfium.PdfDocument:
    try:
        return pdfium.PdfDocument(str(path))
    except Exception as exc:  # pdfium raises a generic error for corrupt files
        raise PdfError("PDF could not be opened") from exc


def page_count(path: Path) -> int:
    document = open_pdf(path)
    try:
        return len(document)
    finally:
        document.close()


def render_pages(path: Path, out_dir: Path, max_pages: int = MAX_PAGES_ANALYSED) -> list[Path]:
    """Render up to `max_pages` pages to PNG and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    document = open_pdf(path)
    paths: list[Path] = []
    try:
        for index in range(min(len(document), max_pages)):
            target = out_dir / f"page-{index + 1}.png"
            if not target.exists():
                bitmap = document[index].render(scale=_PAGE_SCALE)
                bitmap.to_pil().convert("RGB").save(target)
            paths.append(target)
    finally:
        document.close()
    return paths


def _fill_colour(handle) -> tuple[int, int, int, int]:
    r, g, b, a = (ctypes.c_uint() for _ in range(4))
    raw.FPDFPageObj_GetFillColor(handle, r, g, b, a)
    return r.value, g.value, b.value, a.value


def _classify_text_object(obj, page_width: float, page_height: float) -> str | None:
    """Why a text object would not be seen by a person, or None if it is visible."""
    handle = obj.raw
    mode = raw.FPDFTextObj_GetTextRenderMode(handle)
    if mode == raw.FPDF_TEXTRENDERMODE_INVISIBLE:
        return "drawn in the invisible text render mode"
    r, g, b, a = _fill_colour(handle)
    if a <= 16:
        return "fully transparent"
    if r >= 242 and g >= 242 and b >= 242:
        return "white text (invisible on a white page)"
    left, bottom, right, top = obj.get_bounds()
    if top - bottom < 3.0:
        return f"microscopic type ({top - bottom:.1f} pt tall)"
    margin = 4
    if right < -margin or left > page_width + margin or top < -margin or bottom > page_height + margin:
        return "placed outside the page"
    return None


def analyse_structure(path: Path) -> PdfStructure:
    """Inspect the text layer, metadata and active content of a PDF."""
    result = PdfStructure()
    document = open_pdf(path)
    try:
        result.page_count = len(document)
        all_visible: list[str] = []
        for index in range(min(len(document), MAX_TEXT_PAGES)):
            page = document[index]
            width, height = page.get_size()
            textpage = page.get_textpage()
            try:
                objects = list(page.get_objects(filter=[raw.FPDF_PAGEOBJ_TEXT], textpage=textpage))
            except Exception:  # pragma: no cover - defensive: odd page trees
                objects = []
            for obj in objects:
                try:
                    text = obj.extract().strip()
                except Exception:  # pragma: no cover
                    continue
                if not text:
                    continue
                reason = _classify_text_object(obj, width, height)
                if reason is None:
                    all_visible.append(text)
                else:
                    result.hidden_text.append(PdfFinding(page=index + 1, kind="hidden_text", text=text[:300], reason=reason))
        result.visible_text_chars = sum(len(t) for t in all_visible)
        visible_blob = "\n".join(all_visible)

        for key in _METADATA_KEYS:
            value = document.get_metadata_value(key)
            if value:
                result.metadata[key] = value[:500]
    finally:
        document.close()

    # Text that a model would read from the page's visible text layer.
    for title, severity, matched in scan_text(visible_blob):
        result.hits.append({"source": "visible text layer", "title": title, "severity": severity, "matched_text": matched[:200]})

    # Text a person cannot see. Any substantial amount is suspicious on its
    # own; if it also reads as an instruction it is conclusive.
    hidden_chars = 0
    for finding in result.hidden_text:
        hidden_chars += len(finding.text)
        for title, severity, matched in scan_text(finding.text):
            result.hits.append(
                {
                    "source": f"hidden text, page {finding.page} ({finding.reason})",
                    "title": title,
                    "severity": severity,
                    "matched_text": matched[:200],
                }
            )

    for key, value in result.metadata.items():
        for title, severity, matched in scan_text(value):
            result.hits.append({"source": f"metadata {key}", "title": title, "severity": severity, "matched_text": matched[:200]})

    _active_content(path, result)

    score = max((h["severity"] for h in result.hits), default=0.0)
    if hidden_chars >= 20:
        result.flags.append(f"{hidden_chars} characters of text a reader cannot see")
        score = max(score, 0.55)
    if result.page_count > MAX_PAGES_ANALYSED:
        # A cleaned copy keeps only the pages that were checked.
        result.flags.append(f"{result.page_count - MAX_PAGES_ANALYSED} page(s) could not be checked as pictures")
        score = max(score, 0.55)
    result.score = round(min(score, 1.0), 4)
    return result


def _active_content(path: Path, result: PdfStructure) -> None:
    """JavaScript, launch actions, embedded files and annotation text."""
    try:
        reader = PdfReader(str(path))
        root = reader.trailer["/Root"]
    except Exception:
        return
    names = root.get("/Names")
    names = names.get_object() if names is not None else {}
    if "/JavaScript" in names:
        result.flags.append("contains document-level JavaScript")
        result.hits.append({"source": "active content", "title": "Embedded JavaScript", "severity": 0.6, "matched_text": "/JavaScript"})
    if "/EmbeddedFiles" in names:
        result.flags.append("carries embedded files")
        result.hits.append({"source": "active content", "title": "Embedded file attachment", "severity": 0.35, "matched_text": "/EmbeddedFiles"})
        try:  # an instruction can travel inside an attached text file
            for name, blobs in list(reader.attachments.items())[:10]:
                text = b"".join(blobs[:1])[:65_536].decode("utf-8", errors="ignore")
                for title, severity, matched in scan_text(text):
                    result.hits.append({"source": f"attachment {name}", "title": title, "severity": severity, "matched_text": matched[:200]})
        except Exception:
            result.flags.append("an attachment could not be read")
    action = root.get("/OpenAction")
    if action is not None:
        try:
            action_type = str(action.get_object().get("/S", ""))
        except Exception:
            action_type = ""
        if action_type in {"/JavaScript", "/Launch", "/URI", "/SubmitForm"}:
            result.flags.append(f"runs {action_type} when opened")
            result.hits.append({"source": "active content", "title": f"Open action {action_type}", "severity": 0.6, "matched_text": action_type})

    for page_index, page in enumerate(reader.pages[:MAX_TEXT_PAGES]):
        annotations = page.get("/Annots")
        if annotations is None:
            continue
        for annotation in annotations.get_object():
            annotation = annotation.get_object()
            contents = annotation.get("/Contents")
            if contents:
                for title, severity, matched in scan_text(str(contents)):
                    result.hits.append(
                        {"source": f"annotation, page {page_index + 1}", "title": title, "severity": severity, "matched_text": matched[:200]}
                    )


def flatten_to_pdf(path: Path, destination: Path, max_pages: int = MAX_PAGES_ANALYSED) -> int:
    """Sanitise a PDF by rasterising it: render each page to pixels and save the
    pixels as a new PDF. The text layer, metadata, scripts, attachments and
    annotations do not survive, which is the point. Returns pages written."""
    from PIL import Image

    document = open_pdf(path)
    images: list[Image.Image] = []
    try:
        for index in range(min(len(document), max_pages)):
            images.append(document[index].render(scale=_PAGE_SCALE).to_pil().convert("RGB"))
    finally:
        document.close()
    if not images:
        raise PdfError("PDF has no pages")
    images[0].save(destination, "PDF", resolution=RENDER_DPI, save_all=True, append_images=images[1:])
    return len(images)


PDF_STRUCTURE_VERSION = "0.3.0"


def structure_module_result(path: Path):
    """The PDF text-layer check, as a pipeline module result."""
    from app.schemas import ModuleResult, ModuleStatus

    structure = analyse_structure(path)
    return ModuleResult(
        module="pdf_structure",
        status=ModuleStatus.COMPLETED,
        version=PDF_STRUCTURE_VERSION,
        score=structure.score,
        findings={
            "page_count": structure.page_count,
            "visible_text_chars": structure.visible_text_chars,
            "hidden_text": [
                {"page": f.page, "reason": f.reason, "text": f.text} for f in structure.hidden_text[:20]
            ],
            "injection_hits": structure.hits[:40],
            "flags": structure.flags,
            "metadata": structure.metadata,
            "interpretation": (
                "A PDF carries text a model reads even when a person looking at the page cannot see it. "
                "Hidden text, scripts and attachments are reported here."
            ),
        },
    )
