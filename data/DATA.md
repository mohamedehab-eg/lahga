# The data

## Where it comes from

**Arabic Dialectical Tweets** by `amgadhasan` on Hugging Face:
<https://huggingface.co/datasets/amgadhasan/arabic_tweets_dialects>

- 147,725 tweets in one parquet file, each with a `text` and a two-letter `dialect` label.
- Licence: **MIT** (declared on the dataset page).
- The label is the country the tweet was collected from. It is not a linguist's judgement, so a share of the labels are wrong: an Egyptian writing in formal Arabic still carries the `EG` label.

## What is in this repo

| file | rows | columns |
|---|---|---|
| `train.csv` | 10,000 | `text`, `dialect` |
| `val.csv` | 1,250 | `text`, `dialect` |
| `test.csv` | 1,250 | `text`, `dialect` |

2,000 training rows, 250 validation rows and 250 test rows for each of the five dialects (EG, LY, LB, SD, MA). Balanced on purpose: the raw file is 39% Egyptian, and an unbalanced split makes a lazy model look good.

## How the files were built

`tools/build_dataset.py`:

1. download the parquet file (the only step that needs the internet)
2. keep the five dialects that have enough tweets: EG, LY, LB, SD, MA
3. drop duplicate texts and texts shorter than 4 words
4. take 2,500 tweets per dialect (`random_state=42`)
5. split each dialect 80 / 10 / 10 into train / val / test
6. shuffle and write the three CSV files

Because every step uses a fixed seed, running the script again gives the same files. Rebuilding needs `pip install pandas pyarrow`; the app itself does not.

## Things to say out loud about this data

- It is real text written by real people, collected by someone else. The tweets were not written for this project, so the language is messy: typos, Latin letters, emoji, links.
- `test.csv` is only used by `src/evaluate.py`. The number in the README (0.730 accuracy) comes from that one run.
- The dataset is a snapshot from the time it was published. It is not a live feed.
- If you publish this repo, keep this file. It is the difference between "I trained a model" and "I know what my numbers mean".
