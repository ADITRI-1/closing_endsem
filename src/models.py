"""The model, its loss and its test metrics. One set of settings for the full training set and every summary."""
import json
import time

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from .config import LGBM_EARLY_STOPPING, LGBM_MAX_ROUNDS, LGBM_PARAMS, RESULTS, TARGET, TUNE_DAYS
from .data import FEATURES


def arrays(df):
    return np.ascontiguousarray(df[FEATURES].to_numpy("float32")), df[TARGET].to_numpy("float64")


def fit(X, y, rounds, weight=None, seed=0):
    """Train LightGBM with the fixed settings. Returns the booster and the training time in seconds."""
    t0 = time.perf_counter()
    ds = lgb.Dataset(X, y, weight=weight, free_raw_data=True)
    booster = lgb.train({**LGBM_PARAMS, "seed": seed}, ds, num_boost_round=rounds)
    return booster, time.perf_counter() - t0


def predict(model, X):
    return model.predict(X, num_threads=LGBM_PARAMS["num_threads"]) if isinstance(model, lgb.Booster) \
        else model.predict(X)


def loss(y, pred):
    """F: mean squared error. Per-point loss f_i = (y_i - pred_i)^2."""
    return float(np.mean((y - pred) ** 2))


def metrics(y, pred):
    mse = loss(y, pred)
    return {"rmse": mse ** 0.5, "r2": 1 - mse / float(np.var(y)), "mae": float(np.mean(np.abs(y - pred)))}


def tune(train):
    """Number of boosting rounds, by early stopping on the last training days (never the test days)."""
    inner = train[train["date_id"] < TUNE_DAYS[0]]
    val = train[train["date_id"] >= TUNE_DAYS[0]]
    Xa, ya = arrays(inner)
    Xv, yv = arrays(val)
    da = lgb.Dataset(Xa, ya)
    dv = lgb.Dataset(Xv, yv, reference=da)
    t0 = time.perf_counter()
    b = lgb.train({**LGBM_PARAMS, "seed": 0, "metric": "l2"}, da, num_boost_round=LGBM_MAX_ROUNDS,
                  valid_sets=[dv], callbacks=[lgb.early_stopping(LGBM_EARLY_STOPPING, verbose=False)])
    out = {"rounds": int(b.best_iteration), "val_rmse": float(b.best_score["valid_0"]["l2"]) ** 0.5,
           "inner_days": [0, TUNE_DAYS[0] - 1], "val_days": list(TUNE_DAYS),
           "seconds": time.perf_counter() - t0}
    _dump(out, "tune.json")
    return out


def baselines(Xtr, ytr, Xte, yte):
    """Other models beside the full LightGBM, for slide 2."""
    out = {}
    t0 = time.perf_counter()
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xtr, ytr)
    out["ridge"] = {"train_seconds": time.perf_counter() - t0, **metrics(yte, ridge.predict(Xte))}
    out["train_mean"] = {"train_seconds": 0.0, **metrics(yte, np.full_like(yte, ytr.mean()))}
    return out


def _dump(obj, name):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / name, "w") as fh:
        json.dump(obj, fh, indent=2)
