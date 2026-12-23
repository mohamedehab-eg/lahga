"""Look at the data before modelling: size, balance, and the words that
separate one dialect from the others.

    python -m src.explore
"""

import argparse
import csv
import math
import os
from collections import Counter

from .normalize import tokenize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    rows = []
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append((row["text"], row["dialect"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Dataset summary and distinctive words")
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    parser.add_argument("--top", type=int, default=12)
    args = parser.parse_args()

    splits = {name: load(os.path.join(args.data_dir, f"{name}.csv")) for name in ("train", "val", "test")}
    for name, rows in splits.items():
        counts = Counter(label for _, label in rows)
        lengths = [len(tokenize(text)) for text, _ in rows]
        print(f"{name:>5}: {len(rows):>6} rows  {dict(sorted(counts.items()))}")
        print(f"       average words per text: {sum(lengths) / max(1, len(lengths)):.1f}")

    rows = splits["train"]
    per_class = Counter(label for _, label in rows)
    words_per_class = {label: Counter() for label in per_class}
    for text, label in rows:
        words_per_class[label].update(tokenize(text))

    print("\nwords that are unusually common in each dialect")
    print("(log-odds against the rest of the corpus, words used 20+ times)\n")
    for label in sorted(per_class):
        inside = words_per_class[label]
        outside = Counter()
        for other, counter in words_per_class.items():
            if other != label:
                outside.update(counter)
        n_in, n_out = sum(inside.values()), sum(outside.values())
        scored = []
        for word, count in inside.items():
            if count < 20:
                continue
            p_in = count / n_in
            p_out = (outside[word] + 1) / n_out
            scored.append((math.log(p_in / p_out), word, count))
        scored.sort(reverse=True)
        top = ", ".join(f"{word} ({count})" for _, word, count in scored[: args.top])
        print(f"{label}: {top}")


if __name__ == "__main__":
    main()
