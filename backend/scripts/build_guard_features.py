"""Score a mixed evaluation pool once with every text layer and cache the scores.

    python scripts/build_guard_features.py --data <folder with the public CSVs>

For each text the cache holds the DeBERTa probability, the n-gram classifier
probability and the strongest rule severity (phrase patterns and order-free
cues, no classifier). `train_guard_stack.py` then fits and tests a combiner on
these numbers without re-running the slow model.

Sources (the `source` field keeps them apart so a combiner is always tested on a
source it was not fitted on):
  corpus_*      our own template corpus (benign document text, author attacks)
  sg_train      public safe-guard train split (a balanced sample)
  sg_test       public safe-guard test split (a balanced sample)
  deepset_test  public deepset prompt-injections test split (human-written)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["AEGIS_TRANSFORMER"] = "1"

from app import patterns, text_classifier, transformer_guard  # noqa: E402
from app.text_corpus import build_corpus  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "models" / "guard_features.json"


def read_csv(path: Path, column: str) -> list[tuple[str, int]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [(r[column], int(r["label"])) for r in csv.DictReader(handle) if r.get(column)]


def balanced(rows: list[tuple[str, int]], per_class: int, rng: random.Random) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for label in (0, 1):
        pool = [r for r in rows if r[1] == label]
        rng.shuffle(pool)
        out += pool[:per_class]
    return out


def rule_severity(text: str) -> float:
    text = patterns.normalize(text)
    hits = [sev for regex, _, sev in patterns.PATTERNS for _ in regex.finditer(text)]
    hits += [sev for _, sev, _ in patterns._intent_hits(text)]
    return max(hits, default=0.0)


def build_pool(data: Path, corpus_per_family: int, public_per_class: int) -> list[tuple[str, str, str, int]]:
    """(source, family, text, label) for every text in the evaluation pool.
    Deterministic, so the embedding cache lines up with the feature cache."""
    rng = random.Random(21)
    pool: list[tuple[str, str, str, int]] = []  # source, family, text, label
    by_family: dict[str, list] = defaultdict(list)
    for sample in build_corpus():
        by_family[sample.family].append(sample)
    for family, samples in sorted(by_family.items()):
        rng.shuffle(samples)
        for s in samples[:corpus_per_family]:
            pool.append(("corpus", family, s.text, s.label))
    for source, name, column in (("sg_train", "safe-guard-prompt-injection-train.csv", "text"), ("sg_test", "safe-guard-prompt-injection-test.csv", "text")):
        for text, label in balanced(read_csv(data / name, column), public_per_class, rng):
            pool.append((source, "public", text[:1500], label))
    for text, label in read_csv(data / "deepset_prompt-injections_test.csv", "prompts"):
        pool.append(("deepset_test", "public", text[:1500], label))
    return pool


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--corpus-per-family", type=int, default=35)
    parser.add_argument("--public-per-class", type=int, default=450)
    args = parser.parse_args()
    data = Path(args.data)
    pool = build_pool(data, args.corpus_per_family, args.public_per_class)
    print(f"{len(pool)} texts to score", flush=True)
    records, started = [], time.time()
    for i, (source, family, text, label) in enumerate(pool):
        deberta = transformer_guard.injection_probability(text)
        records.append(
            {
                "source": source,
                "family": family,
                "label": label,
                "deberta": round(deberta[0], 5) if deberta else None,
                "ngram": round(float(text_classifier.injection_probability(text) or 0.0), 5),
                "rules": rule_severity(text),
                "text": text[:300],
            }
        )
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(pool)}  {time.time() - started:.0f}s", flush=True)
    OUT.write_text(json.dumps(records))
    print(f"written {OUT}", flush=True)


if __name__ == "__main__":
    main()
