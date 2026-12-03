"""Fit the combiner that decides when the DeBERTa model and the n-gram classifier
together call a text an injection, and measure it on data it never saw.

    python scripts/build_guard_features.py --data <public CSV folder>   # once, ~20 min
    python scripts/train_guard_stack.py

The inputs are three numbers per text (cached by build_guard_features.py): the
DeBERTa probability, the n-gram classifier probability, and the strongest phrase
or cue rule severity. The combiner is a four-feature logistic regression
(logit(deberta), logit(ngram), rules, min of the two logits), so it is small
enough to read and to defend.

Honesty rules this script enforces:
* the n-gram probability for our own template corpus is recomputed leave-one-
  family-out, because that model was trained on those templates and its raw
  score on them is meaningless as a feature;
* the corpus is scored with each attack style or kind of benign text held out;
* the public sets (safe-guard test, deepset test) are never used to fit;
* the decision threshold comes from the corpus's held-out benign document text
  (1% false positives), the case that matters for an image gateway.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import text_classifier, transformer_guard  # noqa: E402
from app.text_classifier import build_pipeline  # noqa: E402
from app.text_corpus import build_corpus  # noqa: E402

FEATURES = Path(__file__).resolve().parent.parent / "models" / "guard_features.json"
TARGET_FPR = 0.01
BENIGN_WEIGHT = 2.0  # benign document text matters most to an image gateway


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def design(deberta, ngram, rules) -> np.ndarray:
    d, n = logit(deberta), logit(ngram)
    return np.c_[n, np.asarray(rules, float), d, np.minimum(n, d)]


def main() -> None:
    records = json.loads(FEATURES.read_text())
    src = np.array([r["source"] for r in records])
    y = np.array([r["label"] for r in records])
    family = np.array([r["family"] for r in records])
    deberta = np.array([r["deberta"] for r in records])
    rules = np.array([r["rules"] for r in records])
    ngram = np.array([r["ngram"] for r in records])

    # n-gram probabilities for corpus rows, with that row's family held out
    corpus = build_corpus()
    texts = np.array([s.text for s in corpus], dtype=object)
    labels = np.array([s.label for s in corpus])
    groups = np.array([s.family for s in corpus])
    models = {f: build_pipeline().fit(texts[groups != f], labels[groups != f]) for f in sorted(set(groups))}
    for i, r in enumerate(records):
        if r["source"] == "corpus":
            ngram[i] = models[r["family"]].predict_proba([r["text"]])[0, 1]

    X = design(deberta, ngram, rules)
    weights = np.where(y == 0, BENIGN_WEIGHT, 1.0)
    ic, itr, ite, ids = (np.where(src == s)[0] for s in ("corpus", "sg_train", "sg_test", "deepset_test"))

    def fit(rows: np.ndarray):
        scaler = StandardScaler().fit(X[rows])
        model = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(scaler.transform(X[rows]), y[rows], sample_weight=weights[rows])
        return scaler, model

    oof = np.zeros(len(ic))
    for train, test in GroupKFold(n_splits=6).split(ic, y[ic], family[ic]):
        scaler, model = fit(np.r_[ic[train], itr])
        oof[test] = model.predict_proba(scaler.transform(X[ic[test]]))[:, 1]
    threshold = round(float(np.quantile(oof[y[ic] == 0], 1 - TARGET_FPR)) + 1e-4, 4)

    scaler, model = fit(np.r_[ic, itr])
    score = np.zeros(len(records))
    score[ic] = oof
    for idx in (ite, ids):
        score[idx] = model.predict_proba(scaler.transform(X[idx]))[:, 1]

    own_limit = text_classifier.threshold() or 0.6
    names = {"corpus": ic, "safeguard_test": ite, "deepset_test": ids}

    def rate(flag: np.ndarray, idx: np.ndarray) -> dict:
        positives, negatives = y[idx] == 1, y[idx] == 0
        return {"recall": round(float(flag[idx][positives].mean()), 4), "false_positive_rate": round(float(flag[idx][negatives].mean()), 4), "n": int(len(idx))}

    report = {
        "n_gram_alone": {k: rate(ngram >= own_limit, i) for k, i in names.items()},
        "deberta_alone_at_0.9": {k: rate(deberta >= 0.9, i) for k, i in names.items()},
        "stack_alone": {k: rate(score >= threshold, i) for k, i in names.items()},
        "stack_or_n_gram": {k: rate((score >= threshold) | (ngram >= own_limit), i) for k, i in names.items()},
    }
    print(f"threshold {threshold} (1% false positives on held-out benign document text)")
    for name, block in report.items():
        print(f"\n{name}")
        for k, v in block.items():
            print(f"  {k:15s} recall {v['recall']:.3f}  FPR {v['false_positive_rate']:.3f}  (n={v['n']})")

    stack = {
        "features": ["logit(ngram)", "rules", "logit(deberta)", "min(logit ngram, logit deberta)"],
        "mean": scaler.mean_.round(6).tolist(),
        "scale": scaler.scale_.round(6).tolist(),
        "coef": model.coef_[0].round(6).tolist(),
        "bias": round(float(model.intercept_[0]), 6),
        "threshold": threshold,
    }
    transformer_guard.METRICS_PATH.write_text(
        json.dumps(
            {
                "model": transformer_guard.MODEL,
                "stack": stack,
                "target_fpr_on_held_out_document_text": TARGET_FPR,
                "validation": {
                    "corpus": "each attack style / kind of benign text held out (6-fold by family); n-gram scores also leave-one-family-out",
                    "safeguard_test, deepset_test": "never used to fit the combiner",
                },
                "results": report,
                "caveats": [
                    "ProtectAI's model may have been trained on the public datasets or near copies, so its public-benchmark numbers are optimistic.",
                    "Corpus attacks and benign document text were written by this project's authors.",
                    "Public benign prompts are task instructions, not OCR text; the n-gram classifier still flags many of them.",
                ],
            },
            indent=2,
        )
    )
    print(f"\nwritten {transformer_guard.METRICS_PATH}")


if __name__ == "__main__":
    main()
