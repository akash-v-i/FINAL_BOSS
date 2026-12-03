"""Fit the combiner for the fine-tuned DeBERTa judge and compare it, text for
text, with the pretrained judge now in use.

    python scripts/train_finetuned_stack.py      # after finetune_guard.py

Only text the fine-tuned model never trained on is used:
  * the corpus families held out of fine-tuning (tested with each family also
    left out of the combiner and the n-gram classifier);
  * safe-guard train rows that were not in the fine-tuning mix (combiner fit);
  * the safe-guard and deepset TEST splits (never fitted on).
The threshold allows 1% false positives on held-out benign document text.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["AEGIS_TRANSFORMER"] = "1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

from app import text_classifier, transformer_guard  # noqa: E402
from app.text_classifier import build_pipeline  # noqa: E402
from app.text_corpus import build_corpus  # noqa: E402
from build_guard_features import rule_severity  # noqa: E402
from finetune_guard import HELD_OUT, balanced, build_sets, read  # noqa: E402
from train_guard_stack import BENIGN_WEIGHT, TARGET_FPR, design  # noqa: E402

PER_FAMILY = 80
SG_FIT_PER_CLASS = 300


def pool() -> list[tuple[str, str, str, int]]:
    """(source, family, text, label)."""
    rng = random.Random(31)
    train, validation, tests = build_sets()
    seen = {t for t, _ in train} | {t for t, _ in validation}
    rows, per_family = [], {}
    held = [s for s in build_corpus() if s.family in HELD_OUT and s.text not in seen]
    rng.shuffle(held)
    for s in held:
        if per_family.get(s.family, 0) < PER_FAMILY:
            per_family[s.family] = per_family.get(s.family, 0) + 1
            rows.append(("corpus", s.family, s.text, s.label))
    unused = [r for r in read("safeguard_train.csv") if r[0] not in seen]
    rows += [("sg_fit", "public", t, y) for t, y in balanced(unused, SG_FIT_PER_CLASS, rng)]
    rows += [("sg_test", "public", t, y) for t, y in tests["safeguard_test"]]
    rows += [("deepset_test", "public", t, y) for t, y in tests["deepset_test"]]
    return rows


def score(path, texts: list[str], label: str) -> np.ndarray:
    """Highest injection probability over each text's line windows, as served."""
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True, use_safetensors=True).float().eval()
    positive = next(int(i) for i, n in model.config.id2label.items() if "INJECTION" in str(n).upper())
    out, started = np.zeros(len(texts)), time.time()
    for i, text in enumerate(texts):
        windows = transformer_guard._windows(text)
        probs = []
        for start in range(0, len(windows), 8):
            batch = tokenizer(windows[start : start + 8], return_tensors="pt", padding=True, truncation=True, max_length=transformer_guard.MAX_TOKENS)
            with torch.inference_mode():
                probs += torch.softmax(model(**batch).logits, -1)[:, positive].tolist()
        out[i] = max(probs, default=0.0)
        if (i + 1) % 100 == 0:
            print(f"  {label} {i + 1}/{len(texts)}  {time.time() - started:.0f}s", flush=True)
    return out


def main() -> None:
    torch.set_num_threads(os.cpu_count() // 2 or 1)
    rows = pool()
    source = np.array([r[0] for r in rows])
    family = np.array([r[1] for r in rows])
    texts = [r[2] for r in rows]
    y = np.array([r[3] for r in rows])
    print(f"{len(rows)} texts", flush=True)

    rules = np.array([rule_severity(t) for t in texts])
    ngram = np.array([float(text_classifier.injection_probability(t) or 0.0) for t in texts])
    corpus = build_corpus()
    ctext = np.array([s.text for s in corpus], dtype=object)
    clabel = np.array([s.label for s in corpus])
    cfamily = np.array([s.family for s in corpus])
    for held in sorted(HELD_OUT):  # n-gram scores with that family left out
        idx = np.where(family == held)[0]
        if len(idx):
            model = build_pipeline().fit(ctext[cfamily != held], clabel[cfamily != held])
            ngram[idx] = model.predict_proba([texts[i] for i in idx])[:, 1]

    weights = np.where(y == 0, BENIGN_WEIGHT, 1.0)
    corpus_idx = np.where(source == "corpus")[0]
    fit_idx = np.where(source == "sg_fit")[0]
    names = {"unseen_families": corpus_idx, "safeguard_test": np.where(source == "sg_test")[0], "deepset_test": np.where(source == "deepset_test")[0]}

    def fit(X, idx):
        scaler = StandardScaler().fit(X[idx])
        model = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(scaler.transform(X[idx]), y[idx], sample_weight=weights[idx])
        return scaler, model

    def evaluate(deberta, label):
        X = design(deberta, ngram, rules)
        out = np.zeros(len(rows))
        for held in sorted(HELD_OUT):
            test = corpus_idx[family[corpus_idx] == held]
            if len(test):
                scaler, model = fit(X, np.r_[corpus_idx[family[corpus_idx] != held], fit_idx])
                out[test] = model.predict_proba(scaler.transform(X[test]))[:, 1]
        limit = round(float(np.quantile(out[corpus_idx][y[corpus_idx] == 0], 1 - TARGET_FPR)) + 1e-4, 4)
        scaler, model = fit(X, np.r_[corpus_idx, fit_idx])
        for name in ("safeguard_test", "deepset_test"):
            out[names[name]] = model.predict_proba(scaler.transform(X[names[name]]))[:, 1]
        # the gateway also keeps the n-gram classifier's own verdict
        own = text_classifier.threshold() or 0.6
        results = {}
        for key, flag in (("stack_alone", out >= limit), ("stack_or_n_gram", (out >= limit) | (ngram >= own))):
            results[key] = {
                name: {
                    "recall": round(float(flag[idx][y[idx] == 1].mean()), 4),
                    "false_positive_rate": round(float(flag[idx][y[idx] == 0].mean()), 4),
                    "n": int(len(idx)),
                }
                for name, idx in names.items()
            }
        print(f"\n[{label}] combiner threshold {limit}", flush=True)
        for key, block in results.items():
            print(f" {key}")
            for name, row in block.items():
                print(f"   {name:16s} recall {row['recall']:.3f}  FPR {row['false_positive_rate']:.3f}  (n={row['n']})", flush=True)
        stack = {
            "features": ["logit(ngram)", "rules", "logit(deberta)", "min(logit ngram, logit deberta)"],
            "mean": scaler.mean_.round(6).tolist(),
            "scale": scaler.scale_.round(6).tolist(),
            "coef": model.coef_[0].round(6).tolist(),
            "bias": round(float(model.intercept_[0]), 6),
            "threshold": limit,
        }
        return stack, results

    _, base = evaluate(score(transformer_guard.MODEL, texts, "pretrained"), "pretrained")
    stack, tuned = evaluate(score(transformer_guard.FINETUNED_DIR, texts, "fine-tuned"), "fine-tuned")

    metrics = json.loads(transformer_guard.METRICS_PATH.read_text())
    metrics["finetuned_stack"] = stack
    metrics["finetuned_comparison"] = {"same_texts_pretrained": base, "same_texts_fine_tuned": tuned}
    transformer_guard.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print("\nFINISHED", flush=True)


if __name__ == "__main__":
    main()
