"""Train the learned text-intent classifier and report how it generalises.

Evaluation is leave-one-family-out: each template family (an attack style such
as "task hijack", or a kind of benign text such as "UI strings") is held out in
turn and the model is trained on all the others. The score for an attack
family is therefore recall on a style the model has never seen, and the score
for a benign family is the false-positive rate on a kind of text it has never
seen. The decision threshold is chosen from those pooled out-of-fold
probabilities, never from training data.

Run from the backend folder:  python scripts/train_text_classifier.py
Add reviewers' corrections from a gateway database:
    python scripts/train_text_classifier.py --feedback-db runtime/gateway.sqlite3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
from sklearn.model_selection import LeaveOneGroupOut  # noqa: E402

from app.text_classifier import METRICS_PATH, MODEL_PATH, build_pipeline  # noqa: E402
from app.text_corpus import build_corpus, feedback_samples  # noqa: E402

TARGET_FPR = 0.01


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--feedback-db', help='gateway.sqlite3 whose feedback table is added to the corpus')
    args = parser.parse_args()
    samples = build_corpus()
    if args.feedback_db:
        extra = feedback_samples(args.feedback_db)
        print(f'feedback: {len(extra)} samples added from {args.feedback_db}')
        samples += extra
    texts = np.array([s.text for s in samples], dtype=object)
    labels = np.array([s.label for s in samples])
    groups = np.array([s.family for s in samples])
    print(f"corpus: {len(samples)} samples, {int(labels.sum())} injection, {int((1 - labels).sum())} benign, {len(set(groups))} families")

    oof = np.zeros(len(samples))
    for train_idx, test_idx in LeaveOneGroupOut().split(texts, labels, groups):
        model = build_pipeline()
        model.fit(texts[train_idx], labels[train_idx])
        oof[test_idx] = model.predict_proba(texts[test_idx])[:, 1]

    benign_scores = oof[labels == 0]
    threshold = float(np.quantile(benign_scores, 1 - TARGET_FPR)) if len(benign_scores) else 0.9
    threshold = max(0.5, min(0.97, round(threshold + 1e-4, 4)))

    per_family = {}
    for family in sorted(set(groups)):
        mask = groups == family
        flagged = float((oof[mask] >= threshold).mean())
        per_family[family] = {
            "kind": "injection" if labels[mask][0] == 1 else "benign",
            "n": int(mask.sum()),
            "flagged_rate": round(flagged, 4),
        }
    attack_recall = float((oof[labels == 1] >= threshold).mean())
    fpr = float((oof[labels == 0] >= threshold).mean())

    final = build_pipeline()
    final.fit(texts, labels)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, MODEL_PATH, compress=3)

    metrics = {
        "samples": len(samples),
        "validation": "leave-one-family-out",
        "threshold": threshold,
        "target_fpr": TARGET_FPR,
        "pooled": {"recall_on_unseen_attack_families": round(attack_recall, 4), "false_positive_rate_on_unseen_benign_families": round(fpr, 4)},
        "per_family": per_family,
        "note": "Template-generated corpus; real attackers will phrase things this corpus never anticipated.",
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"threshold {threshold}  recall(unseen attack families) {attack_recall:.3f}  FPR(unseen benign families) {fpr:.3f}")
    for family, row in per_family.items():
        print(f"  {row['kind']:9s} {family:24s} n={row['n']:4d} flagged={row['flagged_rate']:.2f}")


if __name__ == "__main__":
    main()
