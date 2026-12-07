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

## Model

LightGBM with the mid-term settings (`src/config.py`). The number of boosting rounds, 401, is chosen once by early
stopping: trained on days 0 to 324 and validated on days 325 to 384. The full training set and every summary are
then trained with exactly these settings. The loss F is the mean squared error on the clipped target.

| Model (test days) | RMSE (bps) | R² | MAE | Train time |
|---|---|---|---|---|
| LightGBM, full training set | 8.516 | 0.033 | 5.915 | about 38 s |
| Ridge regression | 8.614 | 0.011 | 5.983 | 3 s |
| Training mean | 8.662 | 0.000 | 6.021 | 0 s |

## Summaries

Rows of the training set are summarised; the 19 columns are kept. Eight sizes m from 5,000 to 1,000,000 rows,
each repeated five times with new seeds (sampling, rough approximations and training); every figure shows the
median with min–max bars. The train/test split never changes.

| Method | How rows are chosen | Weights |
|---|---|---|
| Uniform sampling (baseline) | m rows at random, without replacement | none |
| Leverage-score sampling | m draws with p_i = ½ ℓ_i / d + ½ / n, ℓ_i the leverage of row i in the standardised feature matrix with an intercept | 1 / (n p_i) per draw |
| Sensitivity coreset | five rough models (LightGBM, 100 rounds, on 20,000 uniform rows), s_i = max_t [ f_i(x̃_t) / F(P, x̃_t) + 1/n ], m draws with p_i = s_i / S | 1 / (n p_i) per draw |

Importance samples draw with replacement, so m counts draws; repeated draws are merged into one row with the summed
weight (at m = 1,000,000 the coreset holds about 790,000 distinct rows).

## Results

At m = 250,000 rows (6% of the training set), the smallest size at which the coreset's median test RMSE is
within 0.5% of the full model's:

| Method | Test RMSE | ΔRMSE | ΔR² | Training gap F(P, y*)/opt − 1 |
|---|---|---|---|---|
| Sensitivity coreset | 8.535 | +0.019 | −0.004 | 0.0085 |
| Leverage-score sampling | 8.543 | +0.027 | −0.006 | 0.0138 |
| Uniform sampling | 8.561 | +0.045 | −0.010 | 0.0200 |

- Rough approximations: largest α = 1.056 over all repetitions; total sensitivity S ≈ 2.26.
- Training gap against m on log-log axes: slope −0.77 for the coreset, −0.59 for uniform sampling. The relative
  L2 difference of the test predictions falls with slope about −0.35, half as steep.
- The coreset's build (five rough models scored on all 4.2 million training rows) costs more than one full
  training, so its end-to-end speed-up is below 1; uniform and leverage sampling are faster than the full model.
  Speed-ups at every size are in `results/speedup.csv`.

Timings come from a separate pass (`src/timing.py`) that rebuilds every summary on the same rows and interleaves
the methods at each size, so they share the machine's conditions. They depend on the machine: run that stage on
an idle machine.

## Run

Tested with Python 3.13.

```bash
pip install -r requirements.txt
python run_all.py            # every stage that has not run yet
python run_all.py prep       # raw file to data/processed/frame.parquet and results/prep.json
python run_all.py full       # tune the rounds, train the full model and the other models
python run_all.py runs       # every method, size and repetition; resumes if stopped
python run_all.py timing     # the interleaved timing pass for plot 2 and the speed-ups
python run_all.py figures    # every figure, results/speedup.csv and results/summary.json
```

The `runs` stage takes about an hour and a half on 16 cores, most of it scoring each summary's model on all
training rows for the training gap.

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
| `run_all.py` | the pipeline, raw file to results, in stages |
| `src/config.py` | paths, the split and every setting |
| `src/data.py` | loading, cleaning, features |
| `src/models.py` | the model, its loss, tuning and the other models |
| `src/sampling.py` | uniform, leverage-score and sensitivity-coreset sampling |
| `src/experiments.py` | the full model and every method, size and repetition |
| `src/timing.py` | the interleaved timing pass |
| `src/figures.py` | plots 1 to 5, the sensitivity histogram, the speed-up table and the summary |
| `src/plotting.py` | figure style |
| `results/` | `prep.json`, `tune.json`, `full.json`, `runs.jsonl` (one line per run), `timing.jsonl`, `coreset_meta.json` (α, S and sensitivity quantiles per repetition), `speedup.csv`, `summary.json` |
| `figures/` | figures as PDF, and as PNG in `figures/png/` |

## Origin

The data preparation, the 19 features and the LightGBM settings are adapted from our mid-term project,
[nasdaq-closing-cross](https://github.com/ArushGumber/nasdaq-closing-cross).
