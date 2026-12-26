"""Analyse one image: is data hidden, by which method, and what is it?

    python analyse.py picture.png --model runs/best.pt --hider runs/hider.pt

Content is recovered only where that is possible: plain (unencrypted, unkeyed)
LSB text, and messages written by our own neural hider. Adaptive methods scatter
data using a secret key, so for those the report says what was detected and
nothing more.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.detectors.payload_extraction import extract_lsb_payload  # noqa: E402

from hider import Revealer, bits_to_text  # noqa: E402
from methods import CLASSES, JPEG, SPATIAL  # noqa: E402
from model import StegoNet, to_tensor  # noqa: E402

TILE = 256
MAX_TILES = 64  # evenly sampled from very large images, to bound the run time


def more_than_chance(flagged: int, total: int, rate: float = 0.05) -> bool:
    """The threshold lets 5% of clean tiles through, so a large clean image has a
    few flagged tiles by luck. Ask for more than luck explains."""
    tail = sum(math.comb(total, k) * rate**k * (1 - rate) ** (total - k) for k in range(flagged, total + 1))
    return flagged > 0 and tail <= rate + 1e-9


def tile_boxes(height: int, width: int) -> list[tuple[int, int]]:
    """Cover the whole image; the last row and column are aligned to the edge."""
    def starts(length: int) -> list[int]:
        return sorted({*range(0, max(length - TILE, 0) + 1, TILE), max(length - TILE, 0)})

    return [(y, x) for y in starts(height) for x in starts(width)]


class Analyser:
    def __init__(self, model: Path, hider: Path | None = None):
        state = torch.load(model, map_location="cpu", weights_only=True)
        self.net = StegoNet().eval()
        self.net.load_state_dict(state["model"])
        self.threshold = float(state["threshold"])
        self.strong = float(state.get("strong_threshold", 0.995))
        self.revealer = None
        if hider and hider.exists():
            self.revealer = Revealer().eval()
            self.revealer.load_state_dict(
                torch.load(hider, map_location="cpu", weights_only=True)["revealer"])

    @torch.no_grad()
    def analyse(self, image: Image.Image) -> dict:
        rgb = np.asarray(image.convert("RGB"))
        height, width = rgb.shape[:2]
        if min(height, width) < TILE:
            # Mirror-pad small images; resizing would destroy the hidden signal.
            rgb_padded = np.pad(rgb, ((0, max(TILE - height, 0)), (0, max(TILE - width, 0)), (0, 0)), "symmetric")
        else:
            rgb_padded = rgb
        boxes = tile_boxes(*rgb_padded.shape[:2])
        if len(boxes) > MAX_TILES:
            boxes = [boxes[i] for i in np.linspace(0, len(boxes) - 1, MAX_TILES).astype(int)]
        tiles = torch.stack([to_tensor(rgb_padded[y : y + TILE, x : x + TILE]) for y, x in boxes])

        probabilities, rates = [], []
        for batch in tiles.split(8):
            logits, rate = self.net(batch)
            probabilities.append(logits.softmax(1))
            rates.append(rate)
        probability, rate = torch.cat(probabilities), torch.cat(rates)
        suspicion = 1 - probability[:, 0]
        worst = int(suspicion.argmax())
        flagged = suspicion > self.threshold

        hidden = more_than_chance(int(flagged.sum()), len(boxes)) or float(suspicion[worst]) > self.strong
        result = {
            "hidden_data_likely": hidden,
            "highest_tile_score": round(float(suspicion[worst]), 4),
            "threshold": round(self.threshold, 4),
            "tiles_flagged": f"{int(flagged.sum())}/{len(boxes)}",
            "regions": [{"x": x, "y": y, "size": TILE, "score": round(float(s), 4)}
                        for (y, x), s, f in zip(boxes, suspicion, flagged) if f],
        }
        if hidden:
            # A JPEG file can only carry methods that change its coefficients, and a
            # lossless file only pixel methods, so name one that fits the file.
            fits = {*(JPEG if image.format == "JPEG" else SPATIAL), "neural"}
            chosen = probability[flagged, 1:].mean(0) * torch.tensor([name in fits for name in CLASSES[1:]])
            result["likely_method"] = CLASSES[1 + int(chosen.argmax())]
            result["method_confidence"] = round(float(chosen.max() / chosen.sum()), 4)
            result["estimated_rate"] = round(float(rate[flagged].clamp(0, 1).mean()), 3)

        result["recovered"] = self.recover(rgb, tiles, boxes)
        return result

    def recover(self, rgb: np.ndarray, tiles: torch.Tensor, boxes) -> dict | None:
        lsb = extract_lsb_payload(rgb)
        if lsb["found"]:
            return {"how": f"LSB ({lsb['layout']})", "text": lsb["text"], "injection_hits": lsb["injection_hits"]}
        if self.revealer is not None:
            for start in range(0, len(boxes), 8):
                for logits in self.revealer(tiles[start : start + 8]).numpy():
                    text = bits_to_text(logits)
                    if text is not None:
                        return {"how": "neural hider", "text": text, "injection_hits": []}
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=Path("runs/best.pt"))
    parser.add_argument("--hider", type=Path, default=Path("runs/hider.pt"))
    args = parser.parse_args()
    analyser = Analyser(args.model, args.hider)
    print(json.dumps(analyser.analyse(Image.open(args.image)), indent=2))


if __name__ == "__main__":
    main()
