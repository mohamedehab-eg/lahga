"""Load a trained model and explain its prediction."""

import os

from .model import SoftmaxRegression
from .normalize import tokenize

DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "lahga.npz")

# Human readable names for the five labels in the dataset.
LABELS = {
    "EG": {"ar": "مصري", "en": "Egyptian"},
    "LY": {"ar": "ليبي", "en": "Libyan"},
    "LB": {"ar": "لبناني", "en": "Lebanese"},
    "SD": {"ar": "سوداني", "en": "Sudanese"},
    "MA": {"ar": "مغربي", "en": "Moroccan"},
}


class Predictor:
    """Wraps the model + vectoriser and returns plain dictionaries for the API."""

    def __init__(self, model_path=None):
        self.model, self.vectorizer, self.classes = SoftmaxRegression.load(model_path or DEFAULT_MODEL)
        # index -> token, so explaining a prediction does not scan the vocabulary.
        self.index_to_token = {i: t for t, i in self.vectorizer.vocabulary_.items()}

    def predict(self, text: str, top_cues: int = 6) -> dict:
        text = (text or "").strip()
        if not text:
            raise ValueError("empty text")

        row = self.vectorizer.transform([text])[0]
        if not row:
            # Every token is unknown to the model (for example a text in Latin letters).
            return {
                "text": text,
                "dialect": None,
                "dialect_ar": None,
                "dialect_en": None,
                "confidence": 0.0,
                "scores": {name: 0.0 for name in self.classes},
                "cue_words": [],
                "known_tokens": 0,
                "note": "no known Arabic tokens in this text",
            }

        proba = self.model.predict_proba([row])[0]
        best = int(proba.argmax())
        label = self.classes[best]

        return {
            "text": text,
            "dialect": label,
            "dialect_ar": LABELS.get(label, {}).get("ar", label),
            "dialect_en": LABELS.get(label, {}).get("en", label),
            "confidence": round(float(proba[best]), 4),
            "scores": {name: round(float(p), 4) for name, p in zip(self.classes, proba)},
            "cue_words": self._cue_words(row, best, set(tokenize(text)), top_cues),
            "known_tokens": len(row),
        }

    def _cue_words(self, row, class_index, words, top_n):
        """Which words pushed the decision towards the winning class.

        For one word: contribution = weight * (W[word, class] - mean(W[word, :]))
        So a word only counts if it is more typical of the winning dialect
        than of the others on average.
        """
        candidates = []
        for index, weight in row.items():
            token = self._token(index)
            # Only show whole words that are really in the sentence: the same
            # row also holds character n-grams and two-word phrases.
            if token is None or token not in words:
                continue
            contribution = float(weight) * float(
                self.model.W[index, class_index] - self.model.W[index].mean()
            )
            if contribution > 0:
                candidates.append((contribution, token))
        candidates.sort(reverse=True)
        return [{"word": word, "score": round(score, 4)} for score, word in candidates[:top_n]]

    def _token(self, index):
        return self.index_to_token.get(index)
