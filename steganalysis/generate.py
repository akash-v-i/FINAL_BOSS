"""Build the steganalysis dataset from BOSSbase and DIV2K.

    python generate.py --raw data/raw --out data/dataset --workers 4
    python generate.py ... --part 2/4        # one quarter, for parallel sessions

Each source photograph is cut into 256x256 tiles without resizing (resizing
would change the pixel statistics the detector relies on). Every tile yields a
clean image, stego images from two different advanced (content-adaptive) methods
and one from a basic method, all from the same pixels, either in the pixel domain
(PNG) or the JPEG domain (JPEG). The split is by source
photograph, so no photograph appears in two splits.

Images are stored in uncompressed zip shards (*.pack) (few files, easy to upload), each
with a CSV beside it. Finished shards are skipped, so an interrupted run can be
restarted.
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import time
import zipfile
import zlib
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np
from PIL import Image

import methods

TILE = 256
SOURCES_PER_SHARD = 200
ADVANCED_PER_TILE = 2  # the adaptive methods are the hardest to learn, so they get more examples
FIELDS = ("path", "shard", "split", "source", "tile", "domain", "method", "rate", "quality")


def list_sources(raw: Path) -> list[tuple[str, str]]:
    """(zip path, member name) for every source photograph, in a fixed order."""
    found = []
    for archive in sorted(raw.rglob("*.zip")):
        with zipfile.ZipFile(archive) as zf:
            found += [
                (str(archive), name)
                for name in sorted(zf.namelist())
                if name.lower().endswith((".pgm", ".png"))
            ]
    return found


def split_of(name: str) -> str:
    """Stable 80/10/10 split that depends only on the photograph's file name."""
    bucket = zlib.crc32(Path(name).name.encode()) % 10
    return "val" if bucket == 8 else "test" if bucket == 9 else "train"


def tiles_of(image: Image.Image, limit: int, rng: np.random.Generator) -> list[np.ndarray]:
    pixels = np.asarray(image.convert("L" if image.mode == "L" else "RGB"))
    boxes = [
        (y, x)
        for y in range(0, pixels.shape[0] - TILE + 1, TILE)
        for x in range(0, pixels.shape[1] - TILE + 1, TILE)
    ]
    keep = rng.permutation(len(boxes))[:limit]
    return [pixels[y : y + TILE, x : x + TILE] for y, x in (boxes[i] for i in sorted(keep))]


def png(pixels: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "PNG", compress_level=6)
    return buffer.getvalue()


def picks(rng: np.random.Generator, advanced, basic, colour: bool = True) -> list[str]:
    """Which methods hide data in this tile: different advanced ones, one basic."""
    if not colour:
        basic = [m for m in basic if m not in methods.COLOUR_ONLY]
    chosen = rng.choice(advanced, size=ADVANCED_PER_TILE, replace=False)
    return [str(m) for m in chosen] + [str(rng.choice(basic))]


def samples_for_tile(pixels: np.ndarray, seed: int):
    """Yield (suffix, bytes, domain, method, rate, quality) for one tile."""
    rng = np.random.default_rng(seed)
    if rng.random() < 0.5:
        yield "clean.png", png(pixels), "spatial", "clean", 0.0, 0
        for method in picks(rng, methods.ADVANCED_SPATIAL, methods.BASIC_SPATIAL, pixels.ndim == 3):
            rate = float(rng.choice(methods.RATES[method]))
            stego = methods.embed_spatial(pixels, method, rate, int(rng.integers(2**31)))
            yield f"{method}.png", png(stego), "spatial", method, rate, 0
    else:
        quality = int(rng.choice(methods.QUALITIES))
        cover = methods.to_jpeg(pixels, quality)
        yield "clean.jpg", cover, "jpeg", "clean", 0.0, quality
        for method in picks(rng, methods.ADVANCED_JPEG, methods.BASIC_JPEG):
            rate = float(rng.choice(methods.RATES[method]))
            stego = methods.embed_jpeg(cover, method, rate, int(rng.integers(2**31)))
            yield f"{method}.jpg", stego, "jpeg", method, rate, quality


def build_shard(job) -> tuple[str, int, int]:
    shard, sources, out, max_tiles, deadline = job
    target = out / f"{shard}.pack"  # a zip; Kaggle would unpack a .zip
    index = out / f"{shard}.csv"
    if target.exists() and index.exists():
        with index.open() as handle:
            return shard, sum(1 for _ in handle) - 1, 0

    rows, failures, archives = [], 0, {}
    with zipfile.ZipFile(f"{target}.tmp", "w", zipfile.ZIP_STORED) as sink:
        for done, (archive, member) in enumerate(sources):
            if deadline and time.time() > deadline:
                break  # keep what is built: a run cut off by a session limit loses everything
            if done and done % 50 == 0:
                print(f"  {shard}: {done}/{len(sources)} photographs, {len(rows)} images", flush=True)
            if archive not in archives:
                archives[archive] = zipfile.ZipFile(archive)
            image = Image.open(io.BytesIO(archives[archive].read(member)))
            source = Path(member).stem
            if archive.lower().endswith("bossbase_1.01.zip"):
                source = f"boss{source}"
            seed = zlib.crc32(source.encode())
            for number, pixels in enumerate(tiles_of(image, max_tiles, np.random.default_rng(seed))):
                try:
                    # Build the whole group first so a failure never leaves a stego without its cover.
                    group = list(samples_for_tile(pixels, seed + number * 7919))
                except Exception as error:  # flat tiles can have too little capacity
                    failures += 1
                    if failures <= 3:
                        print(f"  skipped {source} tile {number}: {error}", flush=True)
                    continue
                for suffix, data, domain, method, rate, quality in group:
                    name = f"{source}_{number:02d}_{suffix}"
                    sink.writestr(name, data)
                    rows.append((name, shard, split_of(member), source, f"{source}_{number:02d}",
                                 domain, method, rate, quality))
    if not rows:
        os.remove(f"{target}.tmp")
        return shard, 0, failures
    with index.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    os.replace(f"{target}.tmp", target)
    return shard, len(rows), failures


def lower_priority() -> None:
    """Keep the computer usable during a long build (the workers inherit this)."""
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x4000)  # below normal
    else:
        os.nice(10)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/dataset"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--max-tiles", type=int, default=32, help="tiles per source photograph")
    parser.add_argument("--limit-sources", type=int, default=0, help="small run for testing")
    parser.add_argument("--part", default="1/1", help="build only part i of n (run parts side by side)")
    parser.add_argument("--background", action="store_true", help="run at low priority")
    parser.add_argument("--max-hours", type=float, default=0, help="stop and keep what is built by then")
    args = parser.parse_args()
    if args.background:
        lower_priority()

    sources = list_sources(args.raw)
    if not sources:
        raise SystemExit(f"no source zips found under {args.raw}")
    # Shuffle so every shard mixes BOSSbase and DIV2K.
    order = np.random.default_rng(0).permutation(len(sources))
    sources = [sources[i] for i in order]
    if args.limit_sources:
        sources = sources[: args.limit_sources]
    args.out.mkdir(parents=True, exist_ok=True)

    deadline = time.time() + args.max_hours * 3600 if args.max_hours else 0
    jobs = [
        (f"shard{i // SOURCES_PER_SHARD:03d}", sources[i : i + SOURCES_PER_SHARD], args.out, args.max_tiles, deadline)
        for i in range(0, len(sources), SOURCES_PER_SHARD)
    ]
    part, parts = (int(v) for v in args.part.split("/"))
    jobs = jobs[part - 1 :: parts]
    print(f"{len(sources)} source photographs, {len(jobs)} shards, {args.workers} workers", flush=True)
    started, total, failed = time.time(), 0, 0
    with Pool(args.workers) as pool:
        for done, (shard, count, failures) in enumerate(pool.imap_unordered(build_shard, jobs), 1):
            total += count
            failed += failures
            print(f"{shard}: {count} images ({done}/{len(jobs)}, total {total}, "
                  f"{(time.time() - started) / 60:.1f} min)", flush=True)
    print(f"done: {total} images, {failed} tiles skipped")


if __name__ == "__main__":
    main()
