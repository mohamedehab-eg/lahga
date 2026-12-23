"""Turn text into numbers: TF-IDF over word n-grams and character n-grams.

Written with numpy only so every step is visible. A word n-gram captures
phrases ("مش عارف"), a character n-gram captures spelling: it still sees
"مش_عارف" as close to "مش_عرف" and to "مشعارف".
"""

from collections import Counter

import numpy as np

from .normalize import tokenize


class TfidfVectorizer:
    """A small TF-IDF vectoriser with a sparse (dict) output.

    fit()          learns the vocabulary and the IDF weights from the training text
    transform()    turns each text into {feature_index: weight}
    fit_transform() does both in one call
    """

    def __init__(
        self,
        word_ngram_range=(1, 2),
        char_ngram_range=(3, 5),
        min_df=2,
        sublinear_tf=True,
        max_word_length=20,
    ):
        self.word_ngram_range = word_ngram_range
        self.char_ngram_range = char_ngram_range
        self.min_df = min_df
        self.sublinear_tf = sublinear_tf
        self.max_word_length = max_word_length
        self.vocabulary_ = {}
        self.idf_ = np.zeros(0, dtype=np.float32)
        self.n_documents_ = 0

    # ------------------------------------------------------------------ #
    # feature extraction
    # ------------------------------------------------------------------ #
    def _tokens(self, text: str):
        """All features of one document, with repeats (so they can be counted)."""
        words = tokenize(text)
        n_min, n_max = self.word_ngram_range
        for n in range(n_min, n_max + 1):
            for i in range(len(words) - n + 1):
                yield " ".join(words[i : i + n])

        c_min, c_max = self.char_ngram_range
        for word in words:
            if len(word) > self.max_word_length:
                continue
            padded = "_" + word + "_"
            for n in range(c_min, c_max + 1):
                for i in range(len(padded) - n + 1):
                    yield padded[i : i + n]

    # ------------------------------------------------------------------ #
    # fit / transform
    # ------------------------------------------------------------------ #
    def fit(self, texts):
        document_frequency = Counter()
        for text in texts:
            document_frequency.update(set(self._tokens(text)))

        self.n_documents_ = len(texts)
        kept = {t: df for t, df in document_frequency.items() if df >= self.min_df}
        # Sorted so the same corpus always gives the same feature indices.
        self.vocabulary_ = {token: i for i, token in enumerate(sorted(kept))}
        df = np.array([kept[token] for token in sorted(kept)], dtype=np.float32)
        # Smoothed IDF: a word in every document still gets a small weight.
        # float32 keeps the saved model small, and loading it back gives
        # exactly the same numbers.
        self.idf_ = (np.log((1.0 + self.n_documents_) / (1.0 + df)) + 1.0).astype(np.float32)
        return self

    def transform(self, texts):
        rows = []
        for text in texts:
            counts = Counter(self._tokens(text))
            row = {}
            for token, count in counts.items():
                index = self.vocabulary_.get(token)
                if index is None:
                    continue
                weight = 1.0 + np.log(count) if self.sublinear_tf else float(count)
                row[index] = weight * float(self.idf_[index])
            # L2 normalise so long and short texts are comparable.
            norm = float(np.sqrt(sum(v * v for v in row.values())))
            if norm > 0:
                row = {k: v / norm for k, v in row.items()}
            rows.append(row)
        return rows

    def fit_transform(self, texts):
        return self.fit(texts).transform(texts)

    @property
    def n_features(self) -> int:
        return len(self.vocabulary_)

    # ------------------------------------------------------------------ #
    # saving / loading
    # ------------------------------------------------------------------ #
    def settings(self) -> dict:
        """The options this vectoriser was built with, so a saved model can be
        loaded with exactly the same feature extraction."""
        return {
            "word_ngram_range": list(self.word_ngram_range),
            "char_ngram_range": list(self.char_ngram_range),
            "min_df": self.min_df,
            "sublinear_tf": self.sublinear_tf,
            "max_word_length": self.max_word_length,
        }

    def to_arrays(self):
        tokens = sorted(self.vocabulary_, key=self.vocabulary_.get)
        return np.array(tokens, dtype=str), self.idf_

    @classmethod
    def from_arrays(cls, tokens, idf, settings=None):
        options = dict(settings or {})
        for key in ("word_ngram_range", "char_ngram_range"):
            if key in options:
                options[key] = tuple(options[key])
        vectorizer = cls(**options)
        vectorizer.vocabulary_ = {token: i for i, token in enumerate(tokens)}
        vectorizer.idf_ = np.asarray(idf, dtype=np.float32)
        vectorizer.n_documents_ = int(len(tokens))
        return vectorizer
