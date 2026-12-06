# Sampling and coresets on the Nasdaq closing auction

CSE558 Data Science, Monsoon 2026, end-term project.

Can a model of the Nasdaq closing auction be trained on a small, well-chosen part of its training data, score
almost as well on the test days as the model trained on all of it, and take a fraction of the time?

## Problem

Regression. At each snapshot of the closing auction, predict `target`: the stock's move over the next 60 seconds
against the Nasdaq index, in basis points, from the auction and order-book state at that snapshot.

## Data

Optiver, *Trading at the Close* (Kaggle, 2023): 5.2 million snapshots of 200 Nasdaq stocks over 481 trading days,
one every 10 seconds from 15:50 to 16:00. The data cannot be redistributed and is not in this repository.

1. Accept the competition rules at https://www.kaggle.com/competitions/optiver-trading-at-the-close
2. Download `train.csv` and place it at `data/raw/train.csv`.

## Split

Made once, by trading day, before anything else: days 0 to 384 (the earlier 80%) train and days 385 to 480 test.
Settings are tuned on days 325 to 384, inside the training period, so the test days are only ever scored. Every
quantity estimated from the data (the target clip bounds and the far-price outlier fence) comes from the training
days and is then applied to the test days unchanged.

## Run

Tested with Python 3.13.

```bash
pip install -r requirements.txt
python run_all.py
```

`run_all.py` writes the model-ready data to `data/processed/frame.parquet` and the preparation record (row counts
after every step, split sizes, encoded shape, clip bounds) to `results/prep.json`.

## Features

The 19 features of the mid-term model. Each uses only the current and earlier snapshots of the same stock and day.

| Group | Features |
|---|---|
| Imbalance | signed imbalance (side times size over matched size), its absolute value, buy and sell indicators, change over 10 s and 60 s |
| Book | log matched size, spread, depth imbalance between bid and ask sizes, reference price against the WAP |
| Indicative prices | near and far price against the reference price, and indicators for when they are not yet published |
| Time | seconds into the auction, after-15:55 indicator |
| Price path | the stock's return over the last 10, 30 and 60 s |

## Repository

| Path | Contents |
|---|---|
| `run_all.py` | the pipeline, raw file to results |
| `src/config.py` | paths, the split and every setting |
| `src/data.py` | loading, cleaning, features |
| `src/plotting.py` | figure style |
| `results/` | every result as JSON |
| `figures/` | figures |

## Origin

The data preparation, the 19 features and the LightGBM settings are adapted from our mid-term project,
[nasdaq-closing-cross](https://github.com/ArushGumber/nasdaq-closing-cross).
