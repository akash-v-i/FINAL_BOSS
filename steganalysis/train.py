"""Train and evaluate the detector.

    python train.py --data data/dataset --weights weights/efficientnet_b0_imagenet.pth \
                    --hider runs/hider.pt --epochs 30

Training draws single images from all over the data. Batches made of whole tile
groups (a clean image plus its stego copies) let batch normalisation lean on the
few pictures in the batch, and the model then fails on a new image (Wu et al.,
arXiv:1711.07306). With pretrained weights that pairing is not needed (Butora et
al., "How to pretrain for steganalysis", 2021). Writes runs/last.pt every epoch
(resume with --resume) and runs/best.pt on the best validation score; the test
split is scored at the end, per method and per embedding rate, and also when a
run is resumed.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from hider import BITS, Hider
from methods import ADVANCED_JPEG, ADVANCED_SPATIAL, CLASSES, JPEG
from model import StegoNet

NEURAL = CLASSES.index("neural")
ADAPTIVE = ADVANCED_SPATIAL + ADVANCED_JPEG


def random_turn() -> tuple[bool, int]:
    return torch.rand(1).item() < 0.5, int(torch.randint(4, (1,)))


def turn(image: torch.Tensor, flip: bool, turns: int) -> torch.Tensor:
    return torch.rot90(image.flip(-1) if flip else image, turns, (-2, -1))


def read_image(opened: dict, archive: str, path: str) -> torch.Tensor:
    """One stored image as 3xHxW bytes: it becomes float only on the GPU, which
    takes a quarter of the memory on the way there."""
    if archive not in opened:  # opened lazily, once per worker
        opened[archive] = zipfile.ZipFile(archive)
    pixels = np.asarray(Image.open(io.BytesIO(opened[archive].read(path))))
    if pixels.ndim == 2:
        pixels = np.repeat(pixels[..., None], 3, axis=2)
    return torch.from_numpy(np.array(pixels)).permute(2, 0, 1)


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
        self.opened: dict[str, zipfile.ZipFile] = {}

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, item: int):
        rows = self.groups[item]
        flip, turns = random_turn() if self.augment else (False, 0)
        images = [turn(read_image(self.opened, row["archive"], row["path"]), flip, turns) for row in rows]
        labels = [CLASSES.index(row["method"]) for row in rows]
        rates = [float(row["rate"]) for row in rows]
        return torch.stack(images), torch.tensor(labels), torch.tensor(rates)


class Images(Dataset):
    """One item = one image, randomly flipped and rotated, for training.

    Held in flat arrays, not a list of dicts: every worker process ends up with
    its own copy of each Python object it touches, and a quarter of a million
    rows add up."""

    def __init__(self, groups: Groups, neural: bool):
        items = [(row, False) for rows in groups.groups for row in rows]
        if neural:  # each spatial cover is drawn once more, for the network to hide in
            items += [(rows[0], True) for rows in groups.groups if rows[0]["domain"] == "spatial"]
        self.archives = sorted({row["archive"] for row, _ in items})
        number = {name: i for i, name in enumerate(self.archives)}
        self.archive = np.array([number[row["archive"]] for row, _ in items], np.int32)
        self.path = np.array([row["path"] for row, _ in items], np.bytes_)
        self.label = np.array([CLASSES.index(row["method"]) for row, _ in items], np.int64)
        self.rate = np.array([float(row["rate"]) for row, _ in items], np.float32)
        self.neural = np.array([marked for _, marked in items])
        self.opened: dict[str, zipfile.ZipFile] = {}

    def __len__(self) -> int:
        return len(self.label)

    def __getitem__(self, item: int):
        image = read_image(self.opened, self.archives[self.archive[item]], self.path[item].decode())
        return (turn(image, *random_turn()), int(self.label[item]), float(self.rate[item]),
                bool(self.neural[item]))


def prepare(batch, hider, device):
    """Move a training batch to the device and let the network hide in the marked covers."""
    x, y, r, neural = (t.to(device, non_blocking=True) for t in batch)
    x, r = x.float(), r.float()
    marked = neural.nonzero().squeeze(1)
    if len(marked):
        with torch.no_grad():
            bits = torch.randint(0, 2, (len(marked), BITS), device=device).float()
            x[marked] = hider(x[marked], bits).round()
        y[marked] = NEURAL
        r[marked] = BITS / (x.shape[-1] * x.shape[-2])
    return x, y, r


class Mixed(nn.Module):
    """Mixed precision inside forward, so it also holds in DataParallel's threads."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor):
        with torch.autocast(x.device.type, enabled=x.is_cuda):
            logits, rate = self.net(x)
        return logits.float(), rate.float()


@torch.no_grad()
def recalibrate(net, loader, hider, device) -> None:
    """Measure the batch-norm statistics again over many mixed batches ("precise BN")."""
    norms = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
    momenta = [m.momentum for m in norms]
    net.eval()
    for m in norms:
        m.reset_running_stats()
        m.momentum = None  # a plain average over every batch below
        m.train()
    for batch in loader:
        net(prepare(batch, hider, device)[0])
    for m, momentum in zip(norms, momenta):
        m.momentum = momentum
    net.eval()


def is_jpeg(labels) -> torch.Tensor:
    """One flag per group, from its first stego image."""
    return torch.tensor([CLASSES[int(row[1])] in JPEG for row in labels])


def add_neural(images, labels, rates, hider, device):
    """Append one neural stego per spatial group, made from its clean image (for scoring)."""
    covers, spatial = images[:, 0], ~is_jpeg(labels)
    flat = images.flatten(0, 1).to(device).float()
    flat_labels, flat_rates = labels.flatten().to(device), rates.flatten().to(device)
    if hider is None or not spatial.any():
        return flat, flat_labels, flat_rates
    chosen = covers[spatial].to(device).float()
    with torch.no_grad():
        bits = torch.randint(0, 2, (len(chosen), BITS), device=device).float()
        stego = hider(chosen, bits).round()
    size = chosen.shape[-1] * chosen.shape[-2]
    return (
        torch.cat([flat, stego]),
        torch.cat([flat_labels, torch.full((len(chosen),), NEURAL, device=device)]),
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


def summary(metrics: dict) -> str:
    """Mean AUC, also per family of methods, for the log."""
    families: dict[str, list[float]] = {"basic": [], "adaptive": [], "neural": []}
    for name, row in metrics["per_method"].items():
        method = name.split("@")[0]
        family = "neural" if method == "neural" else "adaptive" if method in ADAPTIVE else "basic"
        families[family].append(row["auc"])
    parts = "  ".join(f"{k} {np.mean(v):.3f}" for k, v in families.items() if v)
    return f"val AUC {metrics['mean_auc']:.4f} ({parts})"


def memory() -> str:
    """Free memory for the log: a process killed for running out leaves no other clue."""
    info = Path("/proc/meminfo")
    if not info.exists():
        return ""
    values = dict(line.split(":", 1) for line in info.read_text().splitlines())
    free, shared = (int(values[name].split()[0]) / 1e6 for name in ("MemAvailable", "Shmem"))
    return f"  [memory: {free:.1f} GB free, {shared:.1f} GB shared]"


def save(state: dict, path: Path) -> None:
    """Never leave half a file behind if the process is killed while writing."""
    partial = path.with_suffix(".part")
    torch.save(state, partial)
    partial.replace(path)


def copy_local(source: Path, target: Path) -> Path:
    """Copy the shards to this machine's disk: reading single images from mounted
    inputs is slow enough to leave the GPUs waiting."""
    files = [p for index in source.rglob("shard*.csv") for p in (index, index.with_suffix(".pack"))]
    if len({p.name for p in files}) != len(files):
        raise SystemExit("two shards share a name; cannot copy them into one folder")
    target.mkdir(parents=True, exist_ok=True)
    began = time.time()
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda p: shutil.copyfile(p, target / p.name), files))
    size = sum((target / p.name).stat().st_size for p in files) / 1e9
    print(f"copied {len(files)} shard files, {size:.1f} GB, in {time.time() - began:.0f} s", flush=True)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/dataset"))
    parser.add_argument("--cache", type=Path, help="copy the shards here first and read them from there")
    parser.add_argument("--weights", type=Path, help="ImageNet EfficientNet-B0 weights")
    parser.add_argument("--hider", type=Path, help="adds the neural-hiding class")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=40, help="images per GPU in a training step")
    parser.add_argument("--groups", type=int, default=12, help="tile groups per scoring batch")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--warmup", type=int, default=3, help="epochs without the hardest rates")
    parser.add_argument("--check", default="500,1500,3000", help="steps of epoch 0 to score early")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="groups per split, for a smoke test")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-hours", type=float, default=0, help="stop cleanly before a session limit")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpus = max(1, torch.cuda.device_count())
    torch.manual_seed(0)
    # cudnn.benchmark stays off: scoring batches vary in size, and it would tune every new size
    hider = None
    if args.hider:
        hider = Hider().to(device).eval()
        hider.load_state_dict(torch.load(args.hider, map_location=device, weights_only=True)["hider"])
    if args.cache:
        args.data = copy_local(args.data, args.cache)

    def loader(data):
        return DataLoader(data, args.groups, num_workers=args.workers, collate_fn=collate)

    images = Images(Groups(args.data, "train", limit=args.limit), neural=hider is not None)
    size = args.batch * gpus
    # the workers are started afresh each epoch, so nothing they hold can pile up
    train_loader = DataLoader(images, size, shuffle=True, num_workers=args.workers,
                              drop_last=len(images) >= size, pin_memory=device == "cuda")
    sample = torch.randperm(len(images))[:8000].tolist()
    calibration = DataLoader(Subset(images, sample), size, num_workers=args.workers)
    validation = Groups(args.data, "val", limit=args.limit)
    val_loader = loader(validation)
    early = loader(Subset(validation, range(0, len(validation), max(1, len(validation) // 500))))
    test_loader = loader(Groups(args.data, "test", limit=args.limit))

    net = StegoNet(args.weights).to(device)
    mixed = Mixed(net)
    model = nn.DataParallel(mixed) if gpus > 1 else mixed
    print(f"{len(images)} training images, {len(validation)} validation groups, "
          f"{gpus} device(s), batch {size}", flush=True)
    optimiser = torch.optim.AdamW(net.parameters(), args.lr, weight_decay=0.01)
    def one_cycle(epochs: int):
        return torch.optim.lr_scheduler.OneCycleLR(
            optimiser, args.lr, total_steps=epochs * len(train_loader), pct_start=0.1)

    epochs = args.epochs
    schedule = one_cycle(epochs)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    def write_test_report(threshold: float) -> None:
        """Score the test split with the weights now in the network."""
        result = report(score(model, test_loader, hider, device), threshold)
        (args.out / "test_report.json").write_text(json.dumps(result, indent=2))
        print(f"test {summary(result)[4:]}, false alarms {result['false_alarm_rate']:.3f}{memory()}", flush=True)
        print("TEST_REPORT " + json.dumps(result, separators=(",", ":")), flush=True)

    start, best = 0, 0.0
    if args.resume and (args.out / "last.pt").exists():
        state = torch.load(args.out / "last.pt", map_location=device, weights_only=True)
        net.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        start, best = state["epoch"] + 1, state["best"]
        planned = state.get("epochs", epochs)
        if epochs < planned:  # asked to finish sooner: let the learning rate wind down by then
            schedule = one_cycle(epochs)
            for _ in range(min(start, epochs) * len(train_loader)):
                schedule.step()
        else:
            if planned != epochs:
                epochs = planned
                schedule = one_cycle(epochs)
            schedule.load_state_dict(state["schedule"])
        torch.manual_seed(start)  # a new shuffle, not the first epoch's again
        print(f"resuming after epoch {start - 1}, best val AUC {best:.4f}, {epochs} epochs in all", flush=True)
        if (args.out / "best.pt").exists():  # report the best model so far straight away
            current = {name: value.clone() for name, value in net.state_dict().items()}
            best_state = torch.load(args.out / "best.pt", map_location=device, weights_only=True)
            net.load_state_dict(best_state["model"])
            write_test_report(best_state["threshold"])
            net.load_state_dict(current)

    session, longest = time.time(), 0.0
    for epoch in range(start, args.epochs):
        if epoch >= epochs:
            break
        if args.max_hours and time.time() - session + longest > args.max_hours * 3600:
            print(f"time budget reached after epoch {epoch - 1}; rerun with --resume", flush=True)
            break
        model.train()
        began, total, paused = time.time(), 0.0, 0.0  # paused: time spent on early checks
        checks = {int(v) for v in args.check.split(",") if v} if epoch == 0 else set()
        for step, batch in enumerate(train_loader, 1):
            x, y, r = prepare(batch, hider, device)
            keep = torch.ones_like(r)
            if epoch < args.warmup:
                keep[(y != 0) & (y != NEURAL) & (r > 0.05) & (r < 0.15)] = 0
            logits, rate = model(x)
            loss = F.cross_entropy(logits, y, reduction="none") + 0.5 * (rate - r).abs()
            loss = (loss * keep).sum() / keep.sum()
            optimiser.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            total += loss.item()
            if step == 100 or step % 500 == 0:
                print(f"  step {step}: {step * size / (time.time() - began - paused):.0f} img/s{memory()}",
                      flush=True)
            if step in checks:
                speed, checking = step * size / (time.time() - began - paused), time.time()
                metrics = report(score(model, early, hider, device))
                paused += time.time() - checking
                print(f"  step {step}/{len(train_loader)}: loss {total / step:.4f}  {summary(metrics)}  "
                      f"{speed:.0f} img/s, check took {time.time() - checking:.0f} s", flush=True)
                model.train()
        recalibrate(mixed, calibration, hider, device)
        metrics = report(score(model, val_loader, hider, device))
        print(f"epoch {epoch}: loss {total / len(train_loader):.4f}  {summary(metrics)}  "
              f"({(time.time() - began) / 60:.1f} min){memory()}", flush=True)
        improved = metrics["mean_auc"] > best
        best = max(best, metrics["mean_auc"])
        state = {"model": net.state_dict(), "optimiser": optimiser.state_dict(),
                 "schedule": schedule.state_dict(), "epoch": epoch, "epochs": epochs, "best": best,
                 "threshold": metrics["threshold"], "strong_threshold": metrics["strong_threshold"]}
        if improved:  # best first: a run resumed from last.pt must find its best model
            save({k: state[k] for k in ("model", "threshold", "strong_threshold")}, args.out / "best.pt")
        save(state, args.out / "last.pt")
        longest = max(longest, time.time() - began - paused)  # the checks happen only once
        # A schedule cut off halfway leaves a worse model than a shorter one that
        # finishes, so after the first epoch fit it into the time allowed.
        if epoch == 0 and args.max_hours:
            fits = max(2, int((args.max_hours * 3600 - 600) / longest))
            if fits < epochs:
                epochs = fits
                schedule = one_cycle(epochs)
                for _ in range(len(train_loader)):
                    schedule.step()
                save({**state, "epochs": epochs, "schedule": schedule.state_dict()}, args.out / "last.pt")
                print(f"{epochs} epochs fit in {args.max_hours:g} hours; the schedule now ends there", flush=True)

    best_state = torch.load(args.out / "best.pt", map_location=device, weights_only=True)
    net.load_state_dict(best_state["model"])
    write_test_report(best_state["threshold"])


def collate(batch):
    images, labels, rates = zip(*batch)
    return torch.stack(images), torch.stack(labels), torch.stack(rates)


if __name__ == "__main__":
    main()
