"""Lahga - Arabic dialect detector (web demo + JSON API).

    python app.py            -> http://127.0.0.1:5000

The page is one textarea and one button; the API is POST /api/predict.
"""

import json
import os

from flask import Flask, jsonify, render_template, request

from src.predict import DEFAULT_MODEL, LABELS, Predictor

MAX_TEXT_LENGTH = 1000
ROOT = os.path.dirname(os.path.abspath(__file__))

# Five short examples, one per dialect, taken from the test split of the dataset.
EXAMPLES = [
    {"dialect": "EG", "text": "مفيش أحقر من إن حد شبعان يقول لحد جعان اصبر شوية"},
    {"dialect": "LY", "text": "يوم الاحد ضروري يديروله حل"},
    {"dialect": "LB", "text": "هلأ عنجد في ناس عتويتر قابضين حالهن جد و انو هن القصة كلها و هيك"},
    {"dialect": "SD", "text": "في البلد دي لو عايز تمشي في داهية ما حتلقى مواصلات"},
    {"dialect": "MA", "text": "الناس كتنعس وتحلم الأحلام الجميلة وأنا حلمت بلي المغرب ولاو فيه البراكين"},
]


def load_json(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def model_card():
    """Numbers shown under the box, read from the files train.py and evaluate.py write."""
    metrics = load_json(os.path.join(ROOT, "models", "metrics.json"))
    test_metrics = load_json(os.path.join(ROOT, "models", "test_metrics.json"))
    return {
        "n_train": metrics.get("n_train"),
        "n_features": metrics.get("n_features"),
        "trained_at": metrics.get("trained_at"),
        "validation_accuracy": (metrics.get("validation") or {}).get("accuracy"),
        "test_accuracy": test_metrics.get("accuracy"),
        "test_macro_f1": test_metrics.get("macro_f1"),
        "classes": metrics.get("classes") or sorted(LABELS),
    }


def create_app(model_path=None):
    app = Flask(__name__)
    predictor = Predictor(model_path or os.environ.get("LAHGA_MODEL") or DEFAULT_MODEL)
    card = model_card()

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            examples=EXAMPLES,
            labels=LABELS,
            card=card,
            max_length=MAX_TEXT_LENGTH,
        )

    @app.post("/api/predict")
    def predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "bad_request", "message": "send JSON like {\"text\": \"...\"}"}), 400

        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            return jsonify({"error": "empty_text", "message": "write an Arabic sentence first"}), 400
        if len(text) > MAX_TEXT_LENGTH:
            return jsonify({
                "error": "text_too_long",
                "message": f"keep the text under {MAX_TEXT_LENGTH} characters",
            }), 400

        result = predictor.predict(text)
        result["labels"] = LABELS
        return jsonify(result)

    @app.get("/api/info")
    def info():
        return jsonify({
            "name": "Lahga",
            "version": "1.0.0",
            "classes": card["classes"],
            "labels": LABELS,
            "model": card,
        })

    @app.get("/healthz")
    def healthz():
        return jsonify({"status": "ok"})

    @app.errorhandler(404)
    def not_found(error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "not_found", "message": "no such endpoint"}), 404
        return render_template("index.html", examples=EXAMPLES, labels=LABELS, card=card,
                               max_length=MAX_TEXT_LENGTH), 404

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
