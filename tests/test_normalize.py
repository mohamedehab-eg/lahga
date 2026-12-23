from src.normalize import collapse_elongation, normalize, strip_diacritics, tokenize


def test_alef_forms_are_folded():
    assert normalize("أحمد إبراهيم آدم") == "احمد ابراهيم ادم"


def test_taa_marbuta_becomes_haa():
    assert normalize("مدرسة") == "مدرسه"


def test_alef_maqsura_becomes_yaa():
    assert normalize("على") == "علي"


def test_diacritics_are_removed():
    assert strip_diacritics("كَتَبَ") == "كتب"
    assert normalize("مَدْرَسَة") == "مدرسه"


def test_tatweel_is_removed():
    assert normalize("جمـــيل") == "جميل"


def test_elongation_is_collapsed():
    assert collapse_elongation("جميييييل") == "جميل"
    assert normalize("حلووووو") == "حلو"


def test_links_mentions_and_punctuation_are_removed():
    cleaned = normalize("شوف https://example.com @ahmed !!! ازيك")
    assert "https" not in cleaned
    assert "ahmed" not in cleaned
    assert cleaned == "شوف ازيك"


def test_hashtag_keeps_its_word():
    assert normalize("#مصر_ام_الدنيا") == "مصر ام الدنيا"


def test_numbers_are_removed():
    assert normalize("عندي 3 اخوات") == "عندي اخوات"


def test_latin_letters_are_lowercased():
    assert normalize("Hello CAIRO") == "hello cairo"


def test_tokenize_returns_words():
    assert tokenize("انا رايح الشغل دلوقتي") == ["انا", "رايح", "الشغل", "دلوقتي"]


def test_tokenize_of_empty_text_is_empty():
    assert tokenize("") == []
    assert tokenize("   !!!  ") == []
