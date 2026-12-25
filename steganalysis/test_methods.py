"""Check that every method embeds, is repeatable and costs how long.

    python test_methods.py
"""

from __future__ import annotations

import io
import time

import numpy as np
from PIL import Image

import methods


def textured(shape, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 215, (32, 32) + shape[2:]).astype(np.uint8)
    smooth = np.asarray(Image.fromarray(base).resize(shape[1::-1], Image.BICUBIC), dtype=float)
    return np.clip(smooth + rng.normal(0, 4, shape), 0, 255).astype(np.uint8)


def main() -> None:
    gray = textured((256, 256))
    for method in methods.SPATIAL:
        if method in methods.COLOUR_ONLY:
            continue
        methods.embed_spatial(gray, method, 0.4, 1)  # warm up numba
        start = time.time()
        stego = methods.embed_spatial(gray, method, 0.4, 1)
        seconds = time.time() - start
        changed = float((stego != gray).mean())
        assert stego.shape == gray.shape and 0 < changed < 0.6, (method, changed)
        if method != "pvd":  # PVD moves pixels by more than one level by design
            assert np.abs(stego.astype(int) - gray.astype(int)).max() <= 1, method
        assert np.array_equal(stego, methods.embed_spatial(gray, method, 0.4, 1)), f"{method} not repeatable"
        print(f"{method:9s} changed {changed:6.2%}  {seconds:.3f}s")

    colour = textured((256, 256, 3))
    assert methods.embed_spatial(colour, "hill", 0.4, 1).shape == colour.shape

    for method in methods.COLOUR_ONLY:
        stego = methods.embed_spatial(colour, method, 0.4, 1)
        assert stego.shape == colour.shape and np.array_equal(stego, methods.embed_spatial(colour, method, 0.4, 1))
        print(f"{method:9s} changed {float((stego != colour).mean()):6.2%}")

    cover = methods.to_jpeg(colour, 90)
    clean = np.asarray(Image.open(io.BytesIO(cover)).convert("RGB"), dtype=int)
    for method in methods.JPEG:
        methods.embed_jpeg(cover, method, 0.4, 1)
        start = time.time()
        stego = methods.embed_jpeg(cover, method, 0.4, 1)
        seconds = time.time() - start
        pixels = np.asarray(Image.open(io.BytesIO(stego)).convert("RGB"), dtype=int)
        changed = float((pixels != clean).mean())
        assert changed > 0, method
        assert stego == methods.embed_jpeg(cover, method, 0.4, 1), f"{method} not repeatable"
        print(f"{method:9s} changed {changed:6.2%}  {seconds:.3f}s")
    print("all methods ok")


if __name__ == "__main__":
    main()
