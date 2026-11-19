"""Train the semantic head and report how it generalises (leave-one-family-out).

Same protocol as train_text_classifier.py so the two layers are comparable:
each template family is held out in turn, and the decision threshold comes from
the pooled out-of-fold scores of benign text at a 1% false-positive target.

    python scripts/train_semantic.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import LeaveOneGroupOut  # noqa: E402

from app import semantic  # noqa: E402
from app.text_corpus import build_corpus  # noqa: E402

TARGET_FPR = 0.01


def head() -> LogisticRegression:
    return LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced")


def main() -> None:
    samples = build_corpus()
    labels = np.array([s.label for s in samples])
    groups = np.array([s.family for s in samples])
    unique = sorted({s.text for s in samples})
    index = {t: i for i, t in enumerate(unique)}
    print(f"embedding {len(unique)} distinct texts ...")
    vectors = semantic.embed(unique)
    x = vectors[[index[s.text] for s in samples]]

    oof = np.zeros(len(samples))
    for train_idx, test_idx in LeaveOneGroupOut().split(x, labels, groups):
        model = head().fit(x[train_idx], labels[train_idx])
        oof[test_idx] = model.predict_proba(x[test_idx])[:, 1]

    benign = oof[labels == 0]
    threshold = float(np.quantile(benign, 1 - TARGET_FPR))
    threshold = max(0.5, min(0.97, round(threshold + 1e-4, 4)))
    recall = float((oof[labels == 1] >= threshold).mean())
    fpr = float((oof[labels == 0] >= threshold).mean())
    per_family = {}
    for family in sorted(set(groups)):
        mask = groups == family
        per_family[family] = {
            "kind": "injection" if labels[mask][0] == 1 else "benign",
            "n": int(mask.sum()),
            "flagged_rate": round(float((oof[mask] >= threshold).mean()), 4),
        }

    joblib.dump(head().fit(x, labels), semantic.HEAD_PATH, compress=3)
    semantic.METRICS_PATH.write_text(
        json.dumps(
            {
                "encoder": semantic.ENCODER,
                "samples": len(samples),
                "validation": "leave-one-family-out",
                "threshold": threshold,
                "target_fpr": TARGET_FPR,
                "pooled": {"recall_on_unseen_attack_families": round(recall, 4), "false_positive_rate_on_unseen_benign_families": round(fpr, 4)},
                "per_family": per_family,
                "note": "Template-generated corpus; English-centric encoder. Real attackers will phrase things this corpus never anticipated.",
            },
            indent=2,
        )
    )
    print(f"threshold {threshold}  recall(unseen attack families) {recall:.3f}  FPR(unseen benign families) {fpr:.3f}")
    for family, row in per_family.items():
        print(f"  {row['kind']:9s} {family:24s} n={row['n']:4d} flagged={row['flagged_rate']:.2f}")


if __name__ == "__main__":
    main()
