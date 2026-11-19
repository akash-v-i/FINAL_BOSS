"""Build a labelled clean-vs-stego dataset of native-resolution crops.

    python scripts/generate_dataset.py --out dataset/

Every clean crop yields a triplet: the clean crop, an LSB-embedded copy and a
DCT-embedded copy of *the same pixels*, so a classifier has to learn the
embedding noise, not the picture. Embedding rates vary per image.

Splits are by whole photograph (see photo_sources.py): train / val / test never
share a source picture. Before embedding, each base crop gets a random
processing history (none, a JPEG round-trip, or a small resize), applied
identically to the whole triplet. Without it the clean class is "uncompressed
photo crops", and a model learns that instead of embedding noise.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.embedding import embed_dct_rate, embed_lsb_rate  # noqa: E402
from photo_sources import TEST, TRAIN, VAL, load_split  # noqa: E402

CROP = 128
LSB_RATES = (0.1, 0.25, 0.5, 1.0)
DCT_RATES = (0.25, 0.5, 1.0)


def random_crop(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    w, h = image.size
    x, y = int(rng.integers(0, w - CROP + 1)), int(rng.integers(0, h - CROP + 1))
    crop = image.crop((x, y, x + CROP, y + CROP))
    return crop.transpose(Image.FLIP_LEFT_RIGHT) if rng.random() < 0.5 else crop


def random_history(crop: Image.Image, rng: np.random.Generator) -> tuple[Image.Image, str]:
    roll = rng.random()
    if roll < 0.4:
        return crop, "none"
    if roll < 0.75:
        quality = int(rng.integers(78, 98))
        buffer = io.BytesIO()
        crop.save(buffer, "JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB"), f"jpeg{quality}"
    factor = float(rng.uniform(0.9, 0.97))
    small = crop.resize((round(CROP * factor), round(CROP * factor)), Image.BICUBIC)
    return small.resize((CROP, CROP), Image.BICUBIC), f"resize{factor:.2f}"


def build_split(name: str, sources, count: int, out: Path, rng: np.random.Generator) -> list[dict]:
    manifest: list[dict] = []
    for kind in ("clean", "lsb", "dct"):
        (out / name / kind).mkdir(parents=True, exist_ok=True)
    for index in range(count):
        source_name, source = sources[index % len(sources)]
        base, history = random_history(random_crop(source, rng), rng)
        seed = int(rng.integers(0, 2**31))
        lsb_rate, dct_rate = float(rng.choice(LSB_RATES)), float(rng.choice(DCT_RATES))
        variants = {
            "clean": (base, 0.0),
            "lsb": (embed_lsb_rate(base, lsb_rate, seed), lsb_rate),
            "dct": (embed_dct_rate(base, dct_rate, seed), dct_rate),
        }
        for kind, (image, rate) in variants.items():
            path = out / name / kind / f"{index:05d}.png"
            image.save(path)
            manifest.append(
                {"path": str(path), "label": 0 if kind == "clean" else 1, "kind": kind, "rate": rate,
                 "split": name, "source": source_name, "history": history}
            )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=1000, help="train triplets")
    parser.add_argument("--val", type=int, default=150, help="val triplets")
    parser.add_argument("--test", type=int, default=200, help="test triplets")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    manifest: list[dict] = []
    for name, names, count in (("train", TRAIN, args.train), ("val", VAL, args.val), ("test", TEST, args.test)):
        print(f"{name}: {names} x {count} triplets", flush=True)
        manifest += build_split(name, load_split(names), count, args.out, rng)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {len(manifest)} images -> {args.out / 'manifest.json'}")


if __name__ == "__main__":
    main()
