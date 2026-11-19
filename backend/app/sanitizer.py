"""Image sanitization: neutralise hidden channels while keeping the picture.

A gateway that can only say "no" isn't very useful -- most flagged images are
legitimate pictures that happen to carry something odd. Sanitizing produces a
copy that keeps what a human sees but breaks the channels an attacker relies
on:

  1. Metadata strip -- the image is rebuilt from raw pixels, so every EXIF /
     PNG text chunk / ICC blob is dropped.
  2. One-pixel shift -- content moves by 1px (edge-replicated, same canvas
     size). This is invisible, adds no blur, and misaligns the 8x8 block grid
     that DCT-domain embedding depends on. A plain JPEG re-save is NOT enough
     for that channel: finer requantization of coefficients that were embedded
     on a coarser lattice leaves the parity structure intact. Measured on a
     fully DCT-embedded photo (0 = payload lattice intact, ~0.25 = random,
     which is what a clean photo scores): embedded 0.03, JPEG-only 0.08,
     shift + JPEG 0.25.
  3. JPEG round-trip (q92, 4:4:4) -- rewrites pixel values with quantization
     noise, which erases spatial-domain (LSB) payloads.

What it deliberately does NOT do: remove *visible* text. An instruction drawn
into the picture is content, not a covert channel; a sanitized copy of such an
image still contains it, and the re-scan of the sanitized copy will say so.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

SHIFT_PIXELS = 1
JPEG_QUALITY = 92


@dataclass(frozen=True)
class SanitizeResult:
    path: Path
    actions: list[str]
    psnr_db: float


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else round(10 * np.log10(255.0**2 / mse), 2)


def sanitize_image(source_path: Path, dest_path: Path) -> SanitizeResult:
    with Image.open(source_path) as image:
        had_metadata = (
            bool(image.getexif()) or bool(getattr(image, "text", None)) or bool(image.info.get("icc_profile"))
        )
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)

    height, width = rgb.shape[:2]
    shifted = np.pad(rgb, ((SHIFT_PIXELS, 0), (SHIFT_PIXELS, 0), (0, 0)), mode="edge")[:height, :width]

    buffer = io.BytesIO()
    Image.fromarray(shifted, "RGB").save(buffer, format="JPEG", quality=JPEG_QUALITY, subsampling=0)
    buffer.seek(0)
    with Image.open(buffer) as cleaned:
        cleaned_rgb = np.asarray(cleaned.convert("RGB"), dtype=np.uint8)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cleaned_rgb, "RGB").save(dest_path, format="PNG")

    actions = [
        "Rebuilt image from raw pixels" + (" (metadata dropped)" if had_metadata else " (no metadata was present)"),
        f"Shifted content {SHIFT_PIXELS}px (misaligns the 8x8 DCT block grid, no blur)",
        f"JPEG round-trip at quality {JPEG_QUALITY} (rewrites pixel values, erasing LSB payloads)",
        "Saved as PNG (lossless container for the cleaned pixels)",
    ]
    # PSNR of only the lossy step, measured against the shifted source, so the
    # number reflects added noise rather than the (visually null) translation.
    return SanitizeResult(path=dest_path, actions=actions, psnr_db=_psnr(shifted, cleaned_rgb))
