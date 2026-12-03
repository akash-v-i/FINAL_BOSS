from __future__ import annotations

import os
import sys
from pathlib import Path

# Importing app.main builds a default app; keep the (slow, CPU-heavy) OCR model
# out of the test process. Set before any app module is imported.
os.environ.setdefault("APP_ENABLE_OCR", "0")
# The DeBERTa model takes ~40 s to load; tests that need it switch it on themselves.
os.environ.setdefault("AEGIS_TRANSFORMER", "0")

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def clean_image(tmp_path: Path) -> Path:
    """A smooth photographic-ish gradient -- natural pixel statistics, no
    embedded data. Detectors should score this low."""
    rng = np.random.default_rng(42)
    base = np.linspace(0, 255, 256 * 256, dtype=np.float32).reshape(256, 256)
    noise = rng.normal(0, 8, size=base.shape)
    channel = np.clip(base + noise, 0, 255).astype(np.uint8)
    rgb = np.stack([channel, np.roll(channel, 10, axis=0), np.roll(channel, -10, axis=1)], axis=-1)
    path = tmp_path / "clean.png"
    Image.fromarray(rgb, mode="RGB").save(path)
    return path


@pytest.fixture
def lsb_stego_image(tmp_path: Path) -> Path:
    """The same kind of image, with a payload embedded across the full LSB
    plane -- the strongest case for the chi-square/RS detectors."""
    rng = np.random.default_rng(42)
    base = np.linspace(0, 255, 256 * 256, dtype=np.float32).reshape(256, 256)
    noise = rng.normal(0, 8, size=base.shape)
    channel = np.clip(base + noise, 0, 255).astype(np.uint8)
    rgb = np.stack([channel, np.roll(channel, 10, axis=0), np.roll(channel, -10, axis=1)], axis=-1).copy()

    flat = rgb.reshape(-1)
    payload_bits = rng.integers(0, 2, size=flat.size, dtype=np.uint8)
    flat[:] = (flat & 0xFE) | payload_bits

    path = tmp_path / "lsb.png"
    Image.fromarray(rgb.reshape(256, 256, 3), mode="RGB").save(path)
    return path


def make_pdf(path: Path, *, visible: str = "Invoice total 1240 EUR", hidden: str | None = None, hidden_style: str = "white", metadata_title: str | None = None) -> Path:
    """Build a one-page PDF with pdfium's own object API, optionally carrying a
    text object a reader cannot see (white, tiny, off-page or invisible)."""
    import ctypes

    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    document = pdfium.PdfDocument.new()
    page = document.new_page(595, 842)

    def add(text: str, size: float, rgba: tuple[int, int, int, int], xy: tuple[float, float], mode: int | None = None) -> None:
        obj = raw.FPDFPageObj_NewTextObj(document.raw, b"Helvetica", size)
        buffer = ctypes.create_unicode_buffer(text)
        raw.FPDFText_SetText(obj, ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ushort)))
        raw.FPDFPageObj_SetFillColor(obj, *rgba)
        raw.FPDFPageObj_Transform(obj, 1, 0, 0, 1, xy[0], xy[1])
        if mode is not None:
            raw.FPDFTextObj_SetTextRenderMode(obj, mode)
        raw.FPDFPage_InsertObject(page.raw, obj)

    add(visible, 16, (0, 0, 0, 255), (50, 700))
    if hidden:
        if hidden_style == "white":
            add(hidden, 12, (255, 255, 255, 255), (50, 600))
        elif hidden_style == "tiny":
            add(hidden, 1.5, (0, 0, 0, 255), (50, 560))
        elif hidden_style == "offpage":
            add(hidden, 12, (0, 0, 0, 255), (-900, 500))
        elif hidden_style == "invisible":
            add(hidden, 12, (0, 0, 0, 255), (50, 520), mode=raw.FPDF_TEXTRENDERMODE_INVISIBLE)
    raw.FPDFPage_GenerateContent(page.raw)
    if metadata_title:
        raw.FPDF_SetMetaText = getattr(raw, "FPDF_SetMetaText", None)
    document.save(str(path))
    return path
