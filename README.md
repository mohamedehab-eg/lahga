# Lahga · لهجة — Arabic dialect detector

A small machine-learning web app that reads an Arabic sentence and says which dialect it looks like: Egyptian (EG), Libyan (LY), Lebanese (LB), Sudanese (SD) or Moroccan (MA), with a confidence score and the words that pushed the decision.

![The demo page](docs/screenshot.png)

Everything runs locally: no API keys, no paid services, no GPU. Training the model from scratch takes about 15 seconds on a laptop.

## Results

Trained on 10,000 tweets (2,000 per dialect), checked on a validation set while tuning, then scored once on a held-out test set of 1,250 tweets:

| split | rows | accuracy | macro F1 |
|---|---|---|---|
| validation | 1,250 | 0.755 | 0.753 |
| test (used once) | 1,250 | **0.730** | **0.728** |

Per dialect on the test set:

| dialect | precision | recall | F1 |
|---|---|---|---|
| EG Egyptian | 0.695 | 0.784 | 0.737 |
| LB Lebanese | 0.796 | 0.844 | 0.819 |
| LY Libyan | 0.748 | 0.616 | 0.675 |
| MA Moroccan | 0.663 | 0.764 | 0.710 |
| SD Sudanese | 0.766 | 0.640 | 0.697 |

Confusion matrix (rows = the label in the data, columns = what the model said):

```
true \ pred     EG     LB     LY     MA     SD
         EG    196      7     14     15     18
         LB     14    211     10     11      4
         LY     25     16    154     44     11
         MA     16     13     14    191     16
         SD     31     18     14     27    160
```

Random guessing would be 20%. The mistakes are the interesting part: Libyan and Moroccan tweets borrow each other's words, and Egyptian is the class the model is most willing to guess, so it "steals" some Sudanese and Libyan examples. That is a property of the data (see *Limits* below), not a bug in the code.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python app.py                      # then open http://127.0.0.1:5000
```

The trained model (`models/lahga.npz`, 1.8 MB) is committed, so the app works on a fresh checkout without training anything. Retraining from `data/train.csv` reproduces that file exactly: same vocabulary (79,925 features), same weights, same 0.7552 validation accuracy, because the vocabulary order, the initialisation and the shuffle are all seeded.

Other entry points:

```bash
python demo.py                     # six sentences in the terminal
python -m src.explore              # dataset size, balance and distinctive words per dialect
python -m src.train                # retrain from data/train.csv (~15 s)
python -m src.evaluate             # score the model on data/test.csv
python -m pytest -q                # 35 tests
```

## How it works

```
text
  -> src/normalize.py    clean it: drop links, mentions, punctuation, diacritics;
                         fold أ إ آ -> ا, ة -> ه, ى -> ي; collapse جمييييل -> جميل
  -> src/features.py     TF-IDF over word unigrams + bigrams and over character
                         3-5 grams, L2 normalised   (79,925 features)
  -> src/model.py        softmax regression, trained with mini-batch gradient
                         descent, written in numpy
  -> src/predict.py      label + confidence + the words that pushed the decision
  -> app.py              Flask page and JSON API
```

Each stage is a separate module with its own tests. The numbers the page shows (accuracy, macro F1, feature count, class list) are read from `models/metrics.json` and `models/test_metrics.json`, which the training and evaluation scripts write, not from constants in the template.

## What was hard

**Arabic spelling, not just Arabic words.** The same word is written several ways in tweets ("مش عارف", "مشعارف", "مش عرف"), and word features alone treat those as three unrelated words. So the vectoriser carries character 3-5 grams next to word unigrams and bigrams: they still see the overlap, which is the main reason the model generalises instead of memorising a word list. The cleaning rules in `src/normalize.py` exist for the same reason: fold the alef forms to ا, ة to ه and ى to ي, drop diacritics and tatweel, and collapse `جمييييل` to `جميل`. Each rule is one test in `tests/test_normalize.py`.

**Writing the vectoriser and the classifier instead of importing them.** With scikit-learn this is about three lines. Written in numpy, the work is in the parts the library hides: IDF smoothing, L2 normalisation, a numerically stable softmax (subtract the row maximum before `exp`), and a vocabulary whose order is fixed. The order matters more than it sounds: the vocabulary is sorted before it is indexed and every array is `float32`, so training twice gives the same model, and a model loaded back from `models/lahga.npz` predicts exactly what the training run predicted. `test_fit_is_deterministic` and `test_save_and_load_gives_the_same_predictions` check both, because a model that drifts between runs makes every later comparison meaningless.

**Explaining the prediction.** A softmax over 79,925 features returns five numbers and nothing else. To show why, each word in the sentence is scored by `w * (W[word, c] - mean(W[word, :]))` for the winning class `c`, where `w` is the word's TF-IDF weight, so a word only surfaces if it is more typical of the winning dialect than of the others on average. Only whole words that appear in the sentence are shown: the same vector holds character n-grams and two-word phrases, and showing those as "words" would be noise.

**Why softmax regression and not a neural network.** With 10,000 short texts the simpler model scores about the same, trains in seconds and can explain itself: one weight per word per dialect, which is what makes the cue words possible. A transformer would score higher and I could not account for a single weight.

## API

| method | path | what it does |
|---|---|---|
| `POST` | `/api/predict` | body `{"text": "..."}` -> dialect, confidence, scores, cue words |
| `GET` | `/api/info` | classes, labels and the numbers from `models/metrics.json` |
| `GET` | `/healthz` | `{"status": "ok"}` |

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "انا رايح الشغل دلوقتي وهتأخر شوية"}'
```

```json
{
  "dialect": "EG",
  "dialect_ar": "مصري",
  "confidence": 0.8693,
  "scores": {"EG": 0.8693, "LB": 0.0543, "LY": 0.0154, "MA": 0.0439, "SD": 0.017},
  "cue_words": [{"word": "شويه", "score": 0.171}, {"word": "دلوقتي", "score": 0.1121}]
}
```

Texts longer than 1,000 characters and empty texts get a `400` with a JSON error body.

## Project structure

```
lahga/
├── app.py                 Flask app: the page and the JSON API
├── demo.py                a terminal demo
├── data/
│   ├── train.csv          10,000 rows (2,000 per dialect)
│   ├── val.csv            1,250 rows
│   ├── test.csv           1,250 rows
│   └── DATA.md            where the data came from and what it cannot do
├── models/
│   ├── lahga.npz          vocabulary, IDF weights, model weights
│   ├── metrics.json       written by src/train.py
│   └── test_metrics.json  written by src/evaluate.py
├── src/
│   ├── normalize.py       Arabic cleaning and tokenising
│   ├── features.py        TF-IDF vectoriser
│   ├── model.py           softmax regression
│   ├── metrics.py         accuracy, macro F1, confusion matrix
│   ├── train.py           training script
│   ├── evaluate.py        test-set script
│   ├── explore.py         dataset summary
│   └── predict.py         prediction + explanation
├── static/                style.css, app.js
├── templates/index.html   the page
├── tests/                 35 tests
└── tools/build_dataset.py rebuilds data/*.csv from the public source
```

## Data and credits

The tweets come from the public **Arabic Dialectical Tweets** dataset on Hugging Face (MIT licence), published by `amgadhasan`: <https://huggingface.co/datasets/amgadhasan/arabic_tweets_dialects>.

`tools/build_dataset.py` documents exactly how the three CSV files were made: keep the five dialects, drop duplicates and very short texts, take 2,500 tweets per dialect, split 80/10/10 per dialect with seed 42. Running it again gives the same rows in the same order; only the CSV quoting may differ. It is the only script that needs pandas, which is why pandas is not in `requirements.txt`: the app and the tests do not import it. `data/DATA.md` has the details and the licence text.

The code is mine; the data is not. No part of the dataset was copied from another project's code.

## Limits

- The label is the country of the person who tweeted, not a linguist's decision, so some labels are simply wrong. That noise is the main reason accuracy stops around 73%.
- Five dialects only. Gulf dialects (Saudi, Emirati, Kuwaiti) are not in the data, so a Gulf sentence is forced into one of the five.
- Modern Standard Arabic has no class of its own; the model picks whichever dialect looks closest, often with low confidence.
- Short texts (under five words) are the hardest: there is not enough evidence in them.

## What I would improve next

1. Add the Gulf dialects and a `MSA` class, and clean the labels with a small manually-checked sample.
2. Try a linear SVM and a character-level CNN and compare macro F1 on the same split (a baseline table beats a single number).
3. Group the split by author instead of by tweet: the same person's tweets may appear in both train and test right now, which flatters the score.
4. Serve it with gunicorn behind a small Docker image, and cache predictions.

## Licence

Code: MIT (see `LICENSE`). Data: MIT, credited above.
