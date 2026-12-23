"""Accuracy, macro F1 and a confusion matrix, without scikit-learn."""

import numpy as np


def accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) == 0:
        return 0.0
    return float((y_true == y_pred).mean())


def per_class_report(y_true, y_pred, classes):
    """Precision / recall / F1 for every class, computed from the confusion matrix."""
    matrix = confusion_matrix(y_true, y_pred, len(classes))
    report = {}
    for i, name in enumerate(classes):
        tp = matrix[i, i]
        fp = matrix[:, i].sum() - tp
        fn = matrix[i, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        report[name] = {
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "support": int(matrix[i, :].sum()),
        }
    return report


def macro_f1(y_true, y_pred, classes) -> float:
    report = per_class_report(y_true, y_pred, classes)
    return round(float(np.mean([v["f1"] for v in report.values()])), 4)


def confusion_matrix(y_true, y_pred, n_classes) -> np.ndarray:
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(np.asarray(y_true), np.asarray(y_pred)):
        matrix[int(t), int(p)] += 1
    return matrix


def print_report(y_true, y_pred, classes) -> dict:
    matrix = confusion_matrix(y_true, y_pred, len(classes))
    report = per_class_report(y_true, y_pred, classes)
    print(f"accuracy : {accuracy(y_true, y_pred):.4f}")
    print(f"macro F1 : {macro_f1(y_true, y_pred, classes):.4f}")
    print()
    print(f"{'class':>8} {'precision':>10} {'recall':>8} {'f1':>8} {'support':>8}")
    for name in classes:
        row = report[name]
        print(f"{name:>8} {row['precision']:>10.3f} {row['recall']:>8.3f} {row['f1']:>8.3f} {row['support']:>8}")
    print()
    header = "".join(f"{name:>7}" for name in classes)
    title = "true \\ pred"
    print(f"{title:>11}{header}")
    for i, name in enumerate(classes):
        cells = "".join(f"{matrix[i, j]:>7}" for j in range(len(classes)))
        print(f"{name:>11}{cells}")
    return {
        "accuracy": round(accuracy(y_true, y_pred), 4),
        "macro_f1": macro_f1(y_true, y_pred, classes),
        "per_class": report,
        "confusion_matrix": matrix.tolist(),
        "classes": list(classes),
    }
