"""A five-line demo in the terminal, for when you do not want to open a browser.

    python demo.py
"""

from src.predict import Predictor

SENTENCES = [
    "انا رايح الشغل دلوقتي وهتأخر شوية",
    "شنو الاخبار عندكم اليوم",
    "شو هاد الحكي اليوم",
    "الليلة الجو حلو شديد",
    "واش كاين شي حاجة جديدة",
    "هذا نص مكتوب بالفصحى وليس فيه كلام عامي",
]


def main():
    predictor = Predictor()
    for sentence in SENTENCES:
        result = predictor.predict(sentence)
        name = result["dialect_ar"] or "-"
        cues = "، ".join(word["word"] for word in result["cue_words"][:3])
        print(f"{sentence}")
        print(f"   -> {name} ({result['dialect']})  {result['confidence'] * 100:.1f}%   words that gave it away: {cues or '-'}")


if __name__ == "__main__":
    main()
