"""Train the dialect classifier and write models/lahga.npz + models/metrics.json.

    python -m src.train
    python -m src.train --epochs 15 --min-df 3
"""

import argparse
import csv
import json
import os
import time

from .features import TfidfVectorizer
from .metrics import accuracy, macro_f1, per_class_report
from .model import SoftmaxRegression
from .predict import DEFAULT_MODEL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")


def read_dataset(path):
    texts, labels = [], []
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            text = (row.get("text") or "").strip()
            label = (row.get("dialect") or "").strip()
            if text and label:
                texts.append(text)
                labels.append(label)
    return texts, labels


def main():
    parser = argparse.ArgumentParser(description="Train the Lahga dialect classifier.")
    parser.add_argument("--data-dir", default=DATA_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2.0)
    parser.add_argument("--l2", type=float, default=1e-5)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    started = time.time()
    train_texts, train_labels = read_dataset(os.path.join(args.data_dir, "train.csv"))
    val_texts, val_labels = read_dataset(os.path.join(args.data_dir, "val.csv"))
    print(f"train rows: {len(train_texts)}   validation rows: {len(val_texts)}")

    classes = sorted(set(train_labels))
    label_to_index = {name: i for i, name in enumerate(classes)}
    y_train = [label_to_index[name] for name in train_labels]
    y_val = [label_to_index[name] for name in val_labels]

    print("building TF-IDF features ...")
    vectorizer = TfidfVectorizer(min_df=args.min_df)
    x_train = vectorizer.fit_transform(train_texts)
    x_val = vectorizer.transform(val_texts)
    print(f"vocabulary: {vectorizer.n_features} features")

    print("training softmax regression ...")
    model = SoftmaxRegression(
        n_features=vectorizer.n_features,
        n_classes=len(classes),
        l2=args.l2,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    model.fit(x_train, y_train, epochs=args.epochs, batch_size=args.batch_size, verbose=True)

    val_pred = model.predict(x_val)
    val_accuracy = accuracy(y_val, val_pred)
    print(f"\nvalidation accuracy: {val_accuracy:.4f}   macro F1: {macro_f1(y_val, val_pred, classes):.4f}")

    os.makedirs(os.path.dirname(args.model), exist_ok=True)
    model.save(args.model, vectorizer, classes)

    metrics = {
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train_seconds": round(time.time() - started, 1),
        "model_path": os.path.relpath(args.model, ROOT),
        "classes": classes,
        "n_train": len(train_texts),
        "n_val": len(val_texts),
        "n_features": vectorizer.n_features,
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "l2": args.l2,
            "min_df": args.min_df,
            "word_ngram_range": [1, 2],
            "char_ngram_range": [3, 5],
            "seed": args.seed,
        },
        "validation": {
            "accuracy": round(val_accuracy, 4),
            "macro_f1": macro_f1(y_val, val_pred, classes),
            "per_class": per_class_report(y_val, val_pred, classes),
        },
    }
    with open(os.path.join(ROOT, "models", "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)

    print(f"\nsaved model to {args.model}")
    print("next: python -m src.evaluate   (accuracy on the held-out test set)")


if __name__ == "__main__":
    main()
