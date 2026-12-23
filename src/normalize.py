"""Arabic text cleaning and tokenising.

The rules here are small on purpose: each one is a decision you can explain.
They are also the reason the model is not confused by the different ways
people spell the same word in Arabic.
"""

import re

# Harakat (short vowels), tanween, shadda, sukoon and the Quranic marks.
DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")

# Tatweel is the "stretch" character people use for decoration: جميييييل
TATWEEL = "\u0640"

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
MENTION_RE = re.compile(r"@[\w_]+")
HASHTAG_RE = re.compile(r"#([\w_]+)")
EMOJI_OR_PUNCT_RE = re.compile(r"[^\w\s]|_")
NUMBER_RE = re.compile(r"\d+")
SPACE_RE = re.compile(r"\s+")

# Letters that people write in different shapes but read the same.
LETTER_MAP = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ئ": "ي",
        "ؤ": "و",
        "ة": "ه",
        "گ": "ك",
        "ڤ": "ف",
        "پ": "ب",
        "چ": "ج",
    }
)

# A letter repeated three times or more is almost always decoration,
# not a different word: "جميييييل" -> "جميل".
ELONGATION_RE = re.compile(r"(.)\1{2,}")


def strip_diacritics(text: str) -> str:
    return DIACRITICS.sub("", text)


def normalize_letters(text: str) -> str:
    return text.translate(LETTER_MAP)


def collapse_elongation(text: str) -> str:
    return ELONGATION_RE.sub(r"\1", text)


def remove_noise(text: str) -> str:
    """Drop links, @mentions and punctuation; keep the words inside hashtags."""
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(r"\1", text)
    text = EMOJI_OR_PUNCT_RE.sub(" ", text)
    text = NUMBER_RE.sub(" ", text)
    return text


def normalize(text: str) -> str:
    """Full cleaning pipeline, in the order the steps are explained in the README."""
    text = text.lower()
    text = strip_diacritics(text)
    text = text.replace(TATWEEL, "")
    text = normalize_letters(text)
    text = collapse_elongation(text)
    text = remove_noise(text)
    return SPACE_RE.sub(" ", text).strip()


def tokenize(text: str) -> list:
    """Return the cleaned words of a text. Single-letter words are kept:
    in Arabic they are often real words ("و" = and, "ب" = in)."""
    cleaned = normalize(text)
    if not cleaned:
        return []
    return cleaned.split()
