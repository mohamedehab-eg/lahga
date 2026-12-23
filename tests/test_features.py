import pytest

from src.features import TfidfVectorizer

CORPUS = [
    "انا رايح الشغل دلوقتي",
    "انا رايح البيت دلوقتي",
    "هلا شو اخبارك اليوم",
    "شو هاد الحكي اليوم",
]


def small_vectorizer(**kwargs):
    settings = dict(min_df=1, char_ngram_range=(3, 3), word_ngram_range=(1, 2))
    settings.update(kwargs)
    return TfidfVectorizer(**settings)


def test_transform_returns_one_row_per_text():
    vectorizer = small_vectorizer()
    rows = vectorizer.fit_transform(CORPUS)
    assert len(rows) == len(CORPUS)
    assert all(isinstance(row, dict) and row for row in rows)


def test_every_row_is_l2_normalised():
    vectorizer = small_vectorizer()
    rows = vectorizer.fit_transform(CORPUS)
    for row in rows:
        norm = sum(value * value for value in row.values()) ** 0.5
        assert norm == pytest.approx(1.0, abs=1e-5)


def test_word_bigrams_are_learned():
    vectorizer = small_vectorizer()
    vectorizer.fit(CORPUS)
    assert "انا رايح" in vectorizer.vocabulary_


def test_character_ngrams_are_learned():
    vectorizer = small_vectorizer()
    vectorizer.fit(CORPUS)
    assert any(token.startswith("_") for token in vectorizer.vocabulary_)


def test_min_df_drops_rare_features():
    vectorizer = small_vectorizer(min_df=2)
    vectorizer.fit(CORPUS)
    # "البيت" appears once, so it should not be in the vocabulary
    assert "البيت" not in vectorizer.vocabulary_
    assert "دلوقتي" in vectorizer.vocabulary_


def test_unseen_text_gives_an_empty_row():
    vectorizer = small_vectorizer()
    vectorizer.fit(CORPUS)
    assert vectorizer.transform(["zzz qqq"])[0] == {}


def test_fit_is_deterministic():
    first = small_vectorizer().fit(CORPUS)
    second = small_vectorizer().fit(CORPUS)
    assert first.vocabulary_ == second.vocabulary_


def test_roundtrip_through_arrays():
    vectorizer = small_vectorizer()
    rows = vectorizer.fit_transform(CORPUS)
    tokens, idf = vectorizer.to_arrays()
    restored = TfidfVectorizer.from_arrays(list(tokens), idf, vectorizer.settings())
    assert restored.vocabulary_ == vectorizer.vocabulary_
    assert restored.transform(CORPUS) == rows
