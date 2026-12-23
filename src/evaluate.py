"""Score the saved model on the held-out test set.

    python -m src.evaluate

The test set is used once, for the number written in the README.
"""

import argparse
import json
import os

from .metrics import print_report
from .predict import DEFAULT_MODEL, Predictor
from .train import read_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(description="Evaluate the saved model on data/test.csv")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data", default=os.path.join(ROOT, "data", "test.csv"))
    args = parser.parse_args()

    predictor = Predictor(args.model)
    texts, labels = read_dataset(args.data)
    index = {name: i for i, name in enumerate(predictor.classes)}
    y_true = [index[name] for name in labels]
    y_pred = list(predictor.model.predict(predictor.vectorizer.transform(texts)))

    print(f"test rows: {len(texts)}\n")
    summary = print_report(y_true, y_pred, predictor.classes)
    summary["n_test"] = len(texts)

    path = os.path.join(ROOT, "models", "test_metrics.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
