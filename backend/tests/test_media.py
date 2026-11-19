from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.media import ImageTooLargeError, inspect_image
from app.schemas import MediaType


def test_oversized_image_is_rejected_not_downscaled(tmp_path: Path):
    """LSB/DCT analysis needs exact pixel values; silently downscaling an
    oversized upload would make every detector score a different image than
    the one that was actually submitted. It must be rejected instead."""
    rng = np.random.default_rng(0)
    big = rng.integers(0, 256, size=(4000, 4000, 3), dtype=np.uint8)
    path = tmp_path / "big.png"
    Image.fromarray(big, mode="RGB").save(path)

    with pytest.raises(ImageTooLargeError):
        inspect_image(path, MediaType.PNG, max_pixels=1_000_000)


def test_image_within_limit_is_accepted(clean_image: Path):
    inspected = inspect_image(clean_image, MediaType.PNG, max_pixels=64_000_000)
    assert inspected.info.width == 256
    assert inspected.info.height == 256
