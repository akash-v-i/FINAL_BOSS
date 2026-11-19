"""Cached thumbnails for the history/overview lists.

Shipping the full original next to every row in a scan history would be
wasteful -- a 20MB upload has no business being re-fetched every time the
list renders. Generate a small JPEG once, cache it next to the job's other
artifacts, and serve that cached file on every subsequent request.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

THUMBNAIL_SIZE = (160, 160)


def ensure_thumbnail(source_path: Path, cache_path: Path) -> Path:
    if cache_path.exists():
        return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source_path) as image:
        rgb = image.convert("RGB")
        thumbnail = ImageOps.fit(rgb, THUMBNAIL_SIZE, Image.LANCZOS)
        thumbnail.save(cache_path, format="JPEG", quality=82)
    return cache_path
