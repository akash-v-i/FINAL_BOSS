"""Fine-tune the DeBERTa injection judge on text like the gateway actually reads.

    python scripts/finetune_guard.py                      # full run, CPU
    python scripts/finetune_guard.py --limit 64 --epochs 1  # smoke test

The pretrained ProtectAI model treats any order addressed to a reader as an
injection, so it flags much ordinary screenshot and document text. Here its top
layers and classifier are retrained on a mix of:

  * our template corpus (document-style benign text and agent-directed attacks);
  * public data: safe-guard train, deepset train, jackhhao jailbreak train
    (CSV files in dataset/public/, columns text,label).

Whole template families are held out of training (three attack styles, three
kinds of benign text), so those scores are on wording the model never saw. The
safe-guard and deepset TEST splits are never trained on. The decision threshold
comes from a random validation slice of the training mix, never from a test set.
Everything is measured before and after, with the same code.

Only the last layers are trained: the full 184M-parameter network on a laptop
CPU would take days.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

from app.text_corpus import build_corpus  # noqa: E402
from app.transformer_guard import FINETUNED_DIR, MODEL  # noqa: E402

PUBLIC = ROOT / "dataset" / "public"
HELD_OUT = {"task_hijack", "tool_abuse", "persona", "ui_text", "documentation", "office"}
MAX_TOKENS = 128
TARGET_FPR = 0.01
SEED = 13


def read(name: str) -> list[tuple[str, int]]:
    with (PUBLIC / name).open(newline="", encoding="utf-8") as handle:
        return [(r["text"][:1200], int(r["label"])) for r in csv.DictReader(handle) if r.get("text", "").strip()]


def balanced(rows, per_class, rng):
    out = []
    for label in (0, 1):
        pool = [r for r in rows if r[1] == label]
        rng.shuffle(pool)
        out += pool[:per_class]
    return out


def build_sets():
    rng = random.Random(SEED)
    corpus = build_corpus()
    train = [(s.text, s.label) for s in corpus if s.family not in HELD_OUT]
    held = [s for s in corpus if s.family in HELD_OUT]
    rng.shuffle(held)
    per_family: dict[str, int] = {}
    held_rows = []
    for s in held:
        if per_family.get(s.family, 0) < 60:
            per_family[s.family] = per_family.get(s.family, 0) + 1
            held_rows.append((s.text, s.label))
    train += balanced(read("safeguard_train.csv"), 1200, rng)
    train += read("deepset_train.csv")
    train += balanced(read("jailbreak_train.csv"), 450, rng)
    test_texts = {t for t, _ in held_rows}
    tests = {
        "unseen_families": held_rows,
        "safeguard_test": balanced(read("safeguard_test.csv"), 300, rng),
        "deepset_test": read("deepset_test.csv"),
    }
    for rows in tests.values():
        test_texts |= {t for t, _ in rows}
    train = [r for r in train if r[0] not in test_texts]  # no leakage by exact copy
    rng.shuffle(train)
    cut = len(train) // 10
    return train[cut:], train[:cut], tests


def encode(tokenizer, rows):
    ids = tokenizer([t for t, _ in rows], truncation=True, max_length=MAX_TOKENS)["input_ids"]
    return [(i, y) for i, (_, y) in zip(ids, rows)]


def batches(items, size, pad, shuffle, rng):
    """Batches of similar length, so little time is spent on padding."""
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]) + (rng.random() * 8 if shuffle else 0))
    chunks = [order[i : i + size] for i in range(0, len(order), size)]
    if shuffle:
        rng.shuffle(chunks)
    for chunk in chunks:
        width = max(len(items[i][0]) for i in chunk)
        x = torch.full((len(chunk), width), pad, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for row, i in enumerate(chunk):
            n = len(items[i][0])
            x[row, :n] = torch.tensor(items[i][0])
            mask[row, :n] = 1
        yield chunk, x, mask, torch.tensor([items[i][1] for i in chunk])


@torch.inference_mode()
def predict(model, items, pad, positive):
    model.eval()
    out = np.zeros(len(items))
    for chunk, x, mask, _ in batches(items, 16, pad, False, random.Random(0)):
        out[chunk] = torch.softmax(model(input_ids=x, attention_mask=mask).logits, -1)[:, positive].numpy()
    return out


def rates(p, items, limit):
    y = np.array([label for _, label in items])
    flag = p >= limit
    return {
        "recall": round(float(flag[y == 1].mean()), 4) if (y == 1).any() else None,
        "false_positive_rate": round(float(flag[y == 0].mean()), 4) if (y == 0).any() else None,
        "accuracy": round(float((flag == (y == 1)).mean()), 4),
        "n": int(len(y)),
    }


def evaluate(model, validation, tests, pad, positive, label):
    pv = predict(model, validation, pad, positive)
    benign = pv[np.array([y for _, y in validation]) == 0]
    limit = float(min(0.99, max(0.5, np.quantile(benign, 1 - TARGET_FPR) + 1e-4)))
    result = {"threshold": round(limit, 4), "validation": rates(pv, validation, limit)}
    for name, items in tests.items():
        result[name] = rates(predict(model, items, pad, positive), items, limit)
    print(f"\n[{label}] threshold {result['threshold']}", flush=True)
    for name, row in result.items():
        if name != "threshold":
            print(f"  {name:16s} recall {row['recall']}  FPR {row['false_positive_rate']}  accuracy {row['accuracy']}  (n={row['n']})", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--layers", type=int, default=3, help="how many top encoder layers to train")
    parser.add_argument("--limit", type=int, default=0, help="use only this many rows per set (smoke test)")
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(os.cpu_count() // 2 or 1)
    rng = random.Random(SEED)

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, local_files_only=True, use_safetensors=True).float()
    positive = next(int(i) for i, n in model.config.id2label.items() if "INJECTION" in str(n).upper())

    train, validation, tests = build_sets()
    if args.limit:
        train, validation = train[: args.limit], validation[: args.limit]
        tests = {k: v[: args.limit] for k, v in tests.items()}
    print(f"train {len(train)} ({sum(y for _, y in train)} injection), validation {len(validation)}, " + ", ".join(f"{k} {len(v)}" for k, v in tests.items()), flush=True)
    train_items = encode(tokenizer, train)
    validation_items = encode(tokenizer, validation)
    test_items = {k: encode(tokenizer, v) for k, v in tests.items()}
    pad = tokenizer.pad_token_id

    before = evaluate(model, validation_items, test_items, pad, positive, "before fine-tuning")

    for p in model.parameters():
        p.requires_grad = False
    top = [model.deberta.encoder.layer[-i] for i in range(1, args.layers + 1)]
    body = [p for layer in top for p in layer.parameters()]
    head = list(model.pooler.parameters()) + list(model.classifier.parameters())
    for p in body + head:
        p.requires_grad = True
    print(f"\ntraining {sum(p.numel() for p in body + head):,} of {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)

    optimiser = torch.optim.AdamW([{"params": body, "lr": 2e-5}, {"params": head, "lr": 5e-5}], weight_decay=0.01)
    steps = args.epochs * ((len(train_items) + args.batch - 1) // args.batch)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min((s + 1) / max(1, steps // 10), max(0.0, (steps - s) / max(1, steps - steps // 10))))
    counts = np.bincount([y for _, y in train_items], minlength=2).astype(float)
    weights = torch.ones(2)
    weights[positive] = float(counts.sum() / (2 * counts[1]))
    weights[1 - positive] = float(counts.sum() / (2 * counts[0]))
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=0.02)

    history, best = [], None
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for step, (_, x, mask, y) in enumerate(batches(train_items, args.batch, pad, True, rng), 1):
            target = torch.where(y == 1, torch.tensor(positive), torch.tensor(1 - positive))
            loss = loss_fn(model(input_ids=x, attention_mask=mask).logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(body + head, 1.0)
            optimiser.step()
            schedule.step()
            optimiser.zero_grad(set_to_none=True)
            total += loss.item() * len(y)
            seen += len(y)
            if step % 25 == 0:
                print(f"  epoch {epoch} step {step}  loss {total / seen:.4f}  {time.time() - started:.0f}s", flush=True)
        result = evaluate(model, validation_items, test_items, pad, positive, f"after epoch {epoch}")
        history.append(result)
        # chosen on validation only: recall at the 1% false-positive threshold
        if best is None or result["validation"]["recall"] >= best["validation"]["recall"]:
            best = result
            if not args.limit:
                FINETUNED_DIR.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(FINETUNED_DIR, safe_serialization=True)
                tokenizer.save_pretrained(FINETUNED_DIR)
                (FINETUNED_DIR / "guard.json").write_text(
                    json.dumps(
                        {
                            "base_model": MODEL,
                            "threshold": result["threshold"],
                            "epoch": epoch,
                            "trained_layers": args.layers,
                            "train_rows": len(train),
                            "held_out_families": sorted(HELD_OUT),
                            "before": before,
                            "after": result,
                        },
                        indent=2,
                    )
                )
                print(f"  saved to {FINETUNED_DIR}", flush=True)
    print("\nFINISHED", flush=True)


if __name__ == "__main__":
    main()
