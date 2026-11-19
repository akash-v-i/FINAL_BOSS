"""Train the Module 4 CNN on the crops from generate_dataset.py.

    python scripts/train_cnn.py --manifest dataset/manifest.json --out models/stego_cnn.pt

Fits on the "train" split, picks the checkpoint by balanced accuracy on the
"val" split (a photograph the model never trains on), then reports the "test"
split (two more unseen photographs) once, at the end. It also writes
`<out>.calibration.json`: the detector reads that file at start-up and refuses
to let a checkpoint influence allow/flag/block unless its held-out false
positive rate and detection rate clear the bar in app/detectors/cnn_stego.py.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.detectors.cnn_stego import (  # noqa: E402
    MAX_CALIBRATION_FPR,
    MIN_CALIBRATION_TPR,
    StegoCNN,
)


class CropDataset(Dataset):
    def __init__(self, entries: list[dict], augment: bool) -> None:
        self.entries, self.augment = entries, augment

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int):
        entry = self.entries[index]
        with Image.open(entry["path"]) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.float32)
        if self.augment:
            # Flips and 90-degree turns only move pixels; they never change a
            # value, so the embedding noise is untouched (unlike colour jitter).
            if random.random() < 0.5:
                array = array[:, ::-1]
            array = np.rot90(array, random.randint(0, 3))
        tensor = torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1)
        return tensor, torch.tensor([float(entry["label"])])


def rates(model: nn.Module, loader: DataLoader) -> dict:
    model.eval()
    tp = fp = tn = fn = 0
    with torch.no_grad():
        for images, labels in loader:
            predicted = torch.sigmoid(model(images)) >= 0.5
            truth = labels >= 0.5
            tp += int((predicted & truth).sum())
            fp += int((predicted & ~truth).sum())
            tn += int((~predicted & ~truth).sum())
            fn += int((~predicted & truth).sum())
    tpr = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    return {"tpr": round(tpr, 4), "fpr": round(fpr, 4), "balanced_accuracy": round((tpr + 1 - fpr) / 2, 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    manifest = json.loads(args.manifest.read_text())
    split = {name: [e for e in manifest if e["split"] == name] for name in ("train", "val", "test")}
    loaders = {
        "train": DataLoader(CropDataset(split["train"], True), batch_size=args.batch_size, shuffle=True),
        "val": DataLoader(CropDataset(split["val"], False), batch_size=64),
        "test": DataLoader(CropDataset(split["test"], False), batch_size=64),
    }
    print({k: len(v) for k, v in split.items()}, flush=True)

    # The data is 1 clean : 2 stego per triplet; without correcting for that,
    # "call it stego" is the cheap answer and the false-positive rate pays for it.
    n_clean = sum(e["label"] == 0 for e in split["train"])
    pos_weight = torch.tensor([n_clean / max(1, len(split["train"]) - n_clean)])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = StegoCNN()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best, best_val, log = -1.0, None, []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        model.train()
        total = 0.0
        for images, labels in loaders["train"]:
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            total += loss.item() * images.size(0)
        scheduler.step()
        val = rates(model, loaders["val"])
        log.append({"epoch": epoch, "train_loss": round(total / len(split["train"]), 4), **{f"val_{k}": v for k, v in val.items()}})
        if val["balanced_accuracy"] > best:
            best, best_val = val["balanced_accuracy"], val
            torch.save(model.state_dict(), args.out)
        print(f"epoch {epoch:2d} loss={log[-1]['train_loss']:.4f} val tpr={val['tpr']:.2f} fpr={val['fpr']:.2f} "
              f"bal={val['balanced_accuracy']:.3f} ({time.time() - started:.0f}s)", flush=True)

    model.load_state_dict(torch.load(args.out, weights_only=True))
    test = rates(model, loaders["test"])
    calibration = {
        "val_tpr": best_val["tpr"], "val_fpr": best_val["fpr"],
        "test_tpr": test["tpr"], "test_fpr": test["fpr"],
        "passed": bool(best_val["fpr"] <= MAX_CALIBRATION_FPR and best_val["tpr"] >= MIN_CALIBRATION_TPR),
        "bar": {"max_fpr": MAX_CALIBRATION_FPR, "min_tpr": MIN_CALIBRATION_TPR},
    }
    args.out.with_suffix(".calibration.json").write_text(json.dumps(calibration, indent=1))
    args.out.with_suffix(".log.json").write_text(json.dumps({"best_val_balanced_accuracy": best, "test": test, "epochs": log}, indent=1))
    print(f"\nheld-out test photos: tpr={test['tpr']:.2f} fpr={test['fpr']:.2f}  calibration passed: {calibration['passed']}")


if __name__ == "__main__":
    main()
