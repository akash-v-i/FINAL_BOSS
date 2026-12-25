"""Train and evaluate the detector.

    python train.py --data data/dataset --weights weights/efficientnet_b0_imagenet.pth \
                    --hider runs/hider.pt --epochs 30

A batch is made of tile groups (a clean image and the stego images made from the
same pixels), which is what lets the network learn the embedding noise rather
than the picture. Training writes runs/last.pt every epoch (resume with
--resume) and runs/best.pt on the best validation score; the test split is
scored once at the end, per method and per embedding rate.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from hider import BITS, Hider
from methods import CLASSES, JPEG
from model import StegoNet, to_tensor


class Groups(Dataset):
    """One item = the images made from one tile, clean first."""

    def __init__(self, root: Path, split: str, augment: bool = False, covers_only: bool = False,
                 limit: int = 0):
        groups: dict[str, list[dict]] = {}
        for index in sorted(Path(root).rglob("shard*.csv")):
            with index.open() as handle:
                for row in csv.DictReader(handle):
                    if row["split"] == split:
                        row["archive"] = str(index.with_suffix(".pack"))
                        groups.setdefault(row["tile"], []).append(row)
        self.groups = [sorted(g, key=lambda r: r["method"] != "clean") for g in groups.values()]
        if covers_only:
            self.groups = [g[:1] for g in self.groups if g[0]["domain"] == "spatial"]
        if limit:
            self.groups = self.groups[:limit]
        if not self.groups:
            raise SystemExit(f"no {split} samples under {root}")
        self.augment = augment
        self.archives: dict[str, zipfile.ZipFile] = {}

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, item: int):
        rows = self.groups[item]
        flip, turns = (torch.rand(1).item() < 0.5, int(torch.randint(4, (1,)))) if self.augment else (False, 0)
        images, labels, rates = [], [], []
        for row in rows:
            archive = row["archive"]
            if archive not in self.archives:  # opened lazily, once per worker
                self.archives[archive] = zipfile.ZipFile(archive)
            image = Image.open(io.BytesIO(self.archives[archive].read(row["path"])))
            tensor = to_tensor(np.asarray(image))
            tensor = torch.rot90(tensor.flip(-1) if flip else tensor, turns, (-2, -1))
            images.append(tensor)
            labels.append(CLASSES.index(row["method"]))
            rates.append(float(row["rate"]))
        return torch.stack(images), torch.tensor(labels), torch.tensor(rates)


def is_jpeg(labels) -> torch.Tensor:
    """One flag per group, from its first stego image."""
    return torch.tensor([CLASSES[int(row[1])] in JPEG for row in labels])


def add_neural(images, labels, rates, hider, device):
    """Append one neural stego per spatial group, made from its clean image."""
    covers, spatial = images[:, 0], ~is_jpeg(labels)
    flat = images.flatten(0, 1).to(device)
    flat_labels, flat_rates = labels.flatten().to(device), rates.flatten().to(device)
    if hider is None or not spatial.any():
        return flat, flat_labels, flat_rates
    chosen = covers[spatial].to(device)
    with torch.no_grad():
        bits = torch.randint(0, 2, (len(chosen), BITS), device=device).float()
        stego = hider(chosen, bits).round()
    size = chosen.shape[-1] * chosen.shape[-2]
    return (
        torch.cat([flat, stego]),
        torch.cat([flat_labels, torch.full((len(chosen),), CLASSES.index("neural"), device=device)]),
        torch.cat([flat_rates, torch.full((len(chosen),), BITS / size, device=device)]),
    )


def auc(negative: np.ndarray, positive: np.ndarray) -> float:
    """Probability that a stego image scores above a clean one (ties count half)."""
    ordered = np.sort(negative)
    below = np.searchsorted(ordered, positive, "left")
    upto = np.searchsorted(ordered, positive, "right")
    return float((below + upto).mean() / 2 / len(ordered))


@torch.no_grad()
def score(net, loader, hider, device):
    net.eval()
    outputs = []
    # Same neural-hider bits every time, without disturbing the training shuffle.
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
      torch.manual_seed(0)
      for images, labels, rates in loader:
          # The detection domain of a whole group decides which cleans it is compared with.
          jpeg_group = is_jpeg(labels)
          for domain, mask in (("spatial", ~jpeg_group), ("jpeg", jpeg_group)):
              if not mask.any():
                  continue
              x, y, r = add_neural(images[mask], labels[mask], rates[mask],
                                   hider if domain == "spatial" else None, device)
              with torch.autocast(device, enabled=device == "cuda"):
                  logits, rate = net(x)
              probability = 1 - logits.float().softmax(1)[:, 0]
              for i in range(len(y)):
                  outputs.append((domain, int(y[i]), float(r[i]), float(probability[i]),
                                  int(logits[i].argmax()), float(rate[i])))
    return outputs


def report(outputs, threshold: float | None = None) -> dict:
    """Per method and rate AUC; threshold = 5% false alarms on validation cleans."""
    clean = {d: np.array([o[3] for o in outputs if o[0] == d and o[1] == 0]) for d in ("spatial", "jpeg")}
    all_clean = np.concatenate([v for v in clean.values() if len(v)])
    if threshold is None:
        threshold = float(np.quantile(all_clean, 0.95))
    rows = {}
    for domain, label, rate in sorted({(o[0], o[1], round(o[2], 3)) for o in outputs if o[1]}):
        chosen = [o for o in outputs if (o[0], o[1], round(o[2], 3)) == (domain, label, rate)]
        probability = np.array([o[3] for o in chosen])
        rows[f"{CLASSES[label]}@{rate}"] = {
            "n": len(chosen),
            "auc": round(auc(clean[domain], probability), 4),
            "detected": round(float((probability > threshold).mean()), 4),
            "method_correct": round(float(np.mean([o[4] == label for o in chosen])), 4),
            "rate_error": round(float(np.mean([abs(o[5] - o[2]) for o in chosen])), 4),
        }
    return {
        "mean_auc": round(float(np.mean([r["auc"] for r in rows.values()])), 4),
        "threshold": threshold,
        # one tile this suspicious is enough on its own in a large image
        "strong_threshold": float(np.quantile(all_clean, 0.999)),
        "false_alarm_rate": round(float((all_clean > threshold).mean()), 4),
        "per_method": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/dataset"))
    parser.add_argument("--weights", type=Path, help="ImageNet EfficientNet-B0 weights")
    parser.add_argument("--hider", type=Path, help="adds the neural-hiding class")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--groups", type=int, default=12, help="tile groups per batch")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup", type=int, default=3, help="epochs without the hardest rates")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="groups per split, for a smoke test")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-hours", type=float, default=0, help="stop cleanly before a session limit")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    hider = None
    if args.hider:
        hider = Hider().to(device).eval()
        hider.load_state_dict(torch.load(args.hider, map_location=device, weights_only=True)["hider"])

    def loader(split, augment):
        data = Groups(args.data, split, augment=augment, limit=args.limit)
        return DataLoader(data, args.groups, shuffle=augment, num_workers=args.workers,
                          collate_fn=collate, drop_last=augment and len(data) >= args.groups,
                          persistent_workers=args.workers > 0)

    train_loader, val_loader = loader("train", True), loader("val", False)
    net = StegoNet(args.weights).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), args.lr, weight_decay=0.01)
    def one_cycle(epochs: int):
        return torch.optim.lr_scheduler.OneCycleLR(
            optimiser, args.lr, total_steps=epochs * len(train_loader), pct_start=0.1)

    epochs = args.epochs
    schedule = one_cycle(epochs)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    start, best = 0, 0.0
    if args.resume and (args.out / "last.pt").exists():
        state = torch.load(args.out / "last.pt", map_location=device, weights_only=True)
        net.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        start, best = state["epoch"] + 1, state["best"]
        if state.get("epochs", epochs) != epochs:
            epochs = state["epochs"]
            schedule = one_cycle(epochs)
        schedule.load_state_dict(state["schedule"])

    session, longest = time.time(), 0.0
    for epoch in range(start, args.epochs):
        if epoch >= epochs:
            break
        if args.max_hours and time.time() - session + longest > args.max_hours * 3600:
            print(f"time budget reached after epoch {epoch - 1}; rerun with --resume", flush=True)
            break
        net.train()
        began, total = time.time(), 0.0
        for images, labels, rates in train_loader:
            x, y, r = add_neural(images, labels, rates, hider, device)
            keep = torch.ones_like(r)
            if epoch < args.warmup:
                keep[(y != 0) & (r > 0.05) & (r < 0.15)] = 0
            with torch.autocast(device, enabled=device == "cuda"):
                logits, rate = net(x)
                loss = (F.cross_entropy(logits, y, reduction="none") + 0.5 * (rate - r).abs())
                loss = (loss * keep).sum() / keep.sum()
            optimiser.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            total += loss.item()
        metrics = report(score(net, val_loader, hider, device))
        print(f"epoch {epoch}: loss {total / len(train_loader):.4f}  val AUC {metrics['mean_auc']:.4f}  "
              f"({(time.time() - began) / 60:.1f} min)", flush=True)
        improved = metrics["mean_auc"] > best
        best = max(best, metrics["mean_auc"])
        state = {"model": net.state_dict(), "optimiser": optimiser.state_dict(),
                 "schedule": schedule.state_dict(), "epoch": epoch, "epochs": epochs, "best": best,
                 "threshold": metrics["threshold"], "strong_threshold": metrics["strong_threshold"]}
        torch.save(state, args.out / "last.pt")
        if improved:
            torch.save({k: state[k] for k in ("model", "threshold", "strong_threshold")}, args.out / "best.pt")
        longest = max(longest, time.time() - began)
        # A schedule cut off halfway leaves a worse model than a shorter one that
        # finishes, so after the first epoch fit it into the time allowed.
        if epoch == 0 and args.max_hours:
            fits = max(2, int(args.max_hours * 3600 / longest))
            if fits < epochs:
                epochs = fits
                schedule = one_cycle(epochs)
                for _ in range(len(train_loader)):
                    schedule.step()
                torch.save({**state, "epochs": epochs, "schedule": schedule.state_dict()}, args.out / "last.pt")
                print(f"{epochs} epochs fit in {args.max_hours:g} hours; the schedule now ends there", flush=True)

    best_state = torch.load(args.out / "best.pt", map_location=device, weights_only=True)
    net.load_state_dict(best_state["model"])
    result = report(score(net, loader("test", False), hider, device), best_state["threshold"])
    (args.out / "test_report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def collate(batch):
    images, labels, rates = zip(*batch)
    return torch.stack(images), torch.stack(labels), torch.stack(rates)


if __name__ == "__main__":
    main()
