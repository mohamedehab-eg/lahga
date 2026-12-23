import numpy as np

from src.features import TfidfVectorizer
from src.model import SoftmaxRegression


def separable_data():
    """Two classes that a straight line can separate."""
    rows = [{0: 1.0}, {0: 0.9}, {0: 1.0}, {1: 1.0}, {1: 0.9}, {1: 1.0}]
    labels = [0, 0, 0, 1, 1, 1]
    return rows, labels


def test_it_learns_a_separable_problem():
    rows, labels = separable_data()
    model = SoftmaxRegression(n_features=2, n_classes=2, learning_rate=0.5, seed=0)
    model.fit(rows, labels, epochs=60, batch_size=6)
    assert list(model.predict(rows)) == labels


def test_probabilities_sum_to_one():
    rows, labels = separable_data()
    model = SoftmaxRegression(n_features=2, n_classes=2, seed=0).fit(rows, labels, epochs=5, batch_size=6)
    proba = model.predict_proba(rows)
    assert proba.shape == (len(rows), 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)


def test_predict_proba_of_nothing_is_empty():
    model = SoftmaxRegression(n_features=2, n_classes=2)
    assert model.predict_proba([]).shape == (0, 2)


def test_loss_goes_down():
    rows, labels = separable_data()
    model = SoftmaxRegression(n_features=2, n_classes=2, seed=0)
    model.fit(rows, labels, epochs=6, batch_size=6)
    assert model.history_[-1] < model.history_[0]


def test_save_and_load_gives_the_same_predictions(tmp_path):
    texts = ["انا رايح الشغل", "هلا شو اخبارك", "شنو الاخبار اليوم", "انا في البيت"]
    labels = ["EG", "LB", "SD", "EG"]
    vectorizer = TfidfVectorizer(min_df=1, char_ngram_range=(3, 3))
    rows = vectorizer.fit_transform(texts)
    index = {"EG": 0, "LB": 1, "SD": 2}
    model = SoftmaxRegression(n_features=vectorizer.n_features, n_classes=3, seed=0)
    model.fit(rows, [index[label] for label in labels], epochs=20, batch_size=4)

    path = tmp_path / "model.npz"
    model.save(path, vectorizer, list(index))
    loaded, loaded_vectorizer, classes = SoftmaxRegression.load(path)

    assert classes == list(index)
    assert loaded_vectorizer.vocabulary_ == vectorizer.vocabulary_
    assert np.allclose(loaded.predict_proba(rows), model.predict_proba(rows), atol=1e-6)
