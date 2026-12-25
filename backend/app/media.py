from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from app.schemas import MediaInfo, MediaType


class MediaDecodeError(RuntimeError):
    pass


class ImageTooLargeError(ValueError):
    pass


@dataclass(frozen=True)
class InspectedMedia:
    info: MediaInfo
    warnings: list[str]


def inspect_media(path: Path, media_type: MediaType, *, max_pixels: int = 64_000_000) -> InspectedMedia:
    """Validate an upload of any supported type. Images are decoded and
    size-checked; a PDF is opened and its first page measured."""
    if media_type != MediaType.PDF:
        return inspect_image(path, media_type, max_pixels=max_pixels)

    from app import pdf_tools

    try:
        document = pdf_tools.open_pdf(path)
    except pdf_tools.PdfError as exc:
        raise MediaDecodeError(str(exc)) from exc
    try:
        count = len(document)
        if count == 0:
            raise MediaDecodeError("PDF has no pages")
        width_pt, height_pt = document[0].get_size()
    finally:
        document.close()
    scale = pdf_tools.RENDER_DPI / 72
    warnings: list[str] = []
    if count > pdf_tools.MAX_PAGES_ANALYSED:
        warnings.append(f"Only the first {pdf_tools.MAX_PAGES_ANALYSED} of {count} pages were scanned.")
    return InspectedMedia(
        info=MediaInfo(media_type=media_type, width=round(width_pt * scale), height=round(height_pt * scale), pages=count),
        warnings=warnings,
    )


def inspect_image(
    path: Path,
    media_type: MediaType,
    *,
    max_pixels: int = 64_000_000,
) -> InspectedMedia:
    """Decode and validate the image. Deliberately rejects (rather than
    downscales) anything past max_pixels: LSB and DCT steganalysis operate on
    exact pixel values, and resizing destroys that signal completely (the
    same reason a stego image survives PNG but not a JPEG re-save). A gateway
    that silently analysed a resized copy and reported a score would be
    reporting on an image that isn't the one the VLM will actually see.
    Rejecting an oversized upload is the correct trade-off, not resizing it.
    """
    original_bomb_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
                if getattr(image, "n_frames", 1) > 1:
                    raise MediaDecodeError("Animated images are not accepted: only one frame could be checked")
        except Image.DecompressionBombError as exc:
            raise ImageTooLargeError(
                f"Image exceeds the {max_pixels}-pixel analysis limit"
            ) from exc
        except (UnidentifiedImageError, OSError) as exc:
            raise MediaDecodeError("Image content could not be decoded") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = original_bomb_limit

    if width * height > max_pixels:
        raise ImageTooLargeError(f"Image exceeds the {max_pixels}-pixel analysis limit")

    return InspectedMedia(
        info=MediaInfo(media_type=media_type, width=width, height=height),
        warnings=[],
    )
