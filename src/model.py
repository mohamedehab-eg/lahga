"""Softmax regression trained with mini-batch gradient descent.

This is the same model as scikit-learn's LogisticRegression(multi_class="multinomial")
on TF-IDF features. It is written out here so the maths is not a black box:
scores = X.W + b  ->  softmax  ->  cross-entropy  ->  gradient descent.
"""

import json

import numpy as np

from .features import TfidfVectorizer


class SoftmaxRegression:
    def __init__(self, n_features, n_classes, l2=1e-4, learning_rate=0.5, seed=0):
        self.n_features = n_features
        self.n_classes = n_classes
        self.l2 = l2
        self.learning_rate = learning_rate
        self.seed = seed
        rng = np.random.default_rng(seed)
        # Small random start: a matrix of zeros would never break symmetry.
        self.W = (rng.standard_normal((n_features, n_classes)) * 0.01).astype(np.float32)
        self.b = np.zeros(n_classes, dtype=np.float32)
        self.history_ = []

    # ------------------------------------------------------------------ #
    def _batch_arrays(self, rows, y):
        """Flatten a batch of sparse rows into three arrays (row, column, value)."""
        row_idx, col_idx, values = [], [], []
        for i, row in enumerate(rows):
            for column, value in row.items():
                row_idx.append(i)
                col_idx.append(column)
                values.append(value)
        return (
            np.asarray(row_idx, dtype=np.int64),
            np.asarray(col_idx, dtype=np.int64),
            np.asarray(values, dtype=np.float32),
        )

    def decision_function(self, rows):
        """X.W + b for a list of sparse rows -> array of shape (n_rows, n_classes)."""
        row_idx, col_idx, values = self._batch_arrays(rows, None)
        scores = np.tile(self.b, (len(rows), 1)).astype(np.float32)
        if len(col_idx):
            contributions = self.W[col_idx] * values[:, None]
            np.add.at(scores, row_idx, contributions)
        return scores

    @staticmethod
    def _softmax(scores):
        shifted = scores - scores.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict_proba(self, rows):
        if not rows:
            return np.zeros((0, self.n_classes), dtype=np.float32)
        return self._softmax(self.decision_function(rows))

    def predict(self, rows):
        proba = self.predict_proba(rows)
        if len(proba) == 0:
            return np.zeros(0, dtype=np.int64)
        return proba.argmax(axis=1)

    # ------------------------------------------------------------------ #
    def fit(self, rows, y, epochs=12, batch_size=64, verbose=False):
        y = np.asarray(y, dtype=np.int64)
        n_samples = len(rows)
        rng = np.random.default_rng(self.seed)
        self.history_ = []

        for epoch in range(epochs):
            order = rng.permutation(n_samples)
            total_loss = 0.0
            for start in range(0, n_samples, batch_size):
                batch = order[start : start + batch_size]
                batch_rows = [rows[i] for i in batch]
                row_idx, col_idx, values = self._batch_arrays(batch_rows, y[batch])

                scores = np.tile(self.b, (len(batch), 1)).astype(np.float32)
                if len(col_idx):
                    np.add.at(scores, row_idx, self.W[col_idx] * values[:, None])

                proba = self._softmax(scores)
                # cross-entropy of this batch (for the log only)
                total_loss -= float(np.log(proba[np.arange(len(batch)), y[batch]] + 1e-9).mean())

                # gradient of cross-entropy w.r.t. scores
                diff = proba.copy()
                diff[np.arange(len(batch)), y[batch]] -= 1.0
                diff /= len(batch)

                grad_W = np.zeros_like(self.W)
                grad_b = diff.sum(axis=0)
                if len(col_idx):
                    np.add.at(grad_W, col_idx, values[:, None] * diff[row_idx])

                self.W -= self.learning_rate * (grad_W + self.l2 * self.W)
                self.b -= self.learning_rate * grad_b

            mean_loss = total_loss / max(1, (n_samples + batch_size - 1) // batch_size)
            self.history_.append(mean_loss)
            if verbose:
                print(f"epoch {epoch + 1:2d}/{epochs}  loss {mean_loss:.4f}")
        return self

    # ------------------------------------------------------------------ #
    def save(self, path, vectorizer: TfidfVectorizer, classes):
        tokens, idf = vectorizer.to_arrays()
        np.savez_compressed(
            path,
            W=self.W.astype(np.float32),
            b=self.b.astype(np.float32),
            idf=idf.astype(np.float32),
            vocab=tokens,
            classes=np.array(list(classes), dtype=str),
            settings=np.array(json.dumps(vectorizer.settings())),
            l2=np.float32(self.l2),
            learning_rate=np.float32(self.learning_rate),
        )

    @classmethod
    def load(cls, path):
        data = np.load(path, allow_pickle=False)
        model = cls(
            n_features=len(data["vocab"]),
            n_classes=len(data["classes"]),
            l2=float(data["l2"]),
            learning_rate=float(data["learning_rate"]),
        )
        model.W = data["W"].astype(np.float32)
        model.b = data["b"].astype(np.float32)
        settings = json.loads(str(data["settings"])) if "settings" in data else {}
        vectorizer = TfidfVectorizer.from_arrays(list(data["vocab"]), data["idf"], settings)
        classes = [str(c) for c in data["classes"]]
        return model, vectorizer, classes
