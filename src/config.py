"""Paths and every setting, fixed before any experiment is run."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "train.csv"
PROCESSED = ROOT / "data" / "processed" / "frame.parquet"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# The split is made once, by trading day, before anything else: the earlier 80% of days train, the later 20% test.
TRAIN_DAYS = (0, 384)
TEST_DAYS = (385, 480)
# Model settings are chosen on the last days of the training period, so the test days are only ever scored.
TUNE_DAYS = (325, 384)

SECONDS = tuple(range(0, 541, 10))  # one snapshot every 10 s, 15:50:00 to 15:59:00
BOUNDARY = 300                      # 15:55: near and far prices start, new market-on-close orders stop
WINSOR = (0.001, 0.999)             # target clip quantiles, estimated on the training days
FAR_PRICE_SD = 10                   # far price set missing beyond this many sd from the reference price

SEEDS = (0, 1, 2, 3, 4)             # one seed per repetition

# The mid-term LightGBM settings.
LGBM_PARAMS = {
    "objective": "regression", "learning_rate": 0.05, "num_leaves": 63, "feature_fraction": 0.8,
    "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1, "num_threads": os.cpu_count() or 4,
}
LGBM_MAX_ROUNDS = 2000
LGBM_EARLY_STOPPING = 100

# Scaling experiments. Row counts kept by every summary (the x-axis of plots 1 to 5).
SIZES = (5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000)
# Coreset rough approximations: LightGBM, same settings, fitted on a small uniform sample with fewer rounds.
ROUGH_SIZE = 20_000
ROUGH_ROUNDS = 100
N_ROUGH = 5
LEVERAGE_MIX = 0.5   # p_i = mix * leverage_i / d + (1 - mix) / n, so no row has a vanishing probability
TARGET = "target_w"
