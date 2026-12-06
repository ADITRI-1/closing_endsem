"""From the raw Optiver file to one model-ready frame.

Adapted from the mid-term project's loading, cleaning and model features. One change for the end-term rules: the
two quantities estimated from the data, the target clip bounds and the far-price outlier fence, are estimated on
the training days only and then applied to every row.
"""
import json

import numpy as np
import pandas as pd

from .config import BOUNDARY, FAR_PRICE_SD, PROCESSED, RAW, RESULTS, SECONDS, TEST_DAYS, TRAIN_DAYS, WINSOR

KEYS = ["stock_id", "date_id", "seconds_in_bucket"]
BOOK = ["imbalance_size", "reference_price", "matched_size", "bid_price", "ask_price", "wap"]

SNAPSHOT = ["signed_imbalance", "abs_ratio", "side_buy", "side_sell", "log_matched", "spread_bps", "near_gap",
            "far_gap", "near_missing", "far_missing", "ref_gap_bps", "depth_imbalance", "seconds", "post"]
PATH = ["ret_10", "ret_30", "ret_60", "d_imb_10", "d_imb_60"]
FEATURES = SNAPSHOT + PATH


def load_raw(path=RAW):
    return pd.read_csv(path)


def summary(df):
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "stocks": int(df["stock_id"].nunique()),
        "days": int(df["date_id"].nunique()),
        "stock_days": int(df.groupby(["stock_id", "date_id"]).ngroups),
        "missing_by_column": {c: int(n) for c, n in df.isna().sum().items() if n},
    }


def in_days(date_id, days):
    return date_id.between(*days)


def check_panel(df):
    """The lag features compare snapshots 10, 30 and 60 s apart, so every stock-day needs all 55."""
    counts = df.groupby(["stock_id", "date_id"]).size()
    incomplete = int((counts != len(SECONDS)).sum())
    if set(df["seconds_in_bucket"].unique().tolist()) != set(SECONDS) or incomplete:
        raise ValueError(f"{incomplete} stock-days do not have all {len(SECONDS)} snapshots")


def clean(raw):
    df = raw
    log = []

    def record(step, rows, action):
        log.append({"step": step, "rows_affected": int(rows), "action": action, "rows_after": int(len(df))})

    dup = df.duplicated(KEYS)
    df = df[~dup]
    record("repeated (stock, day, second) key", dup.sum(), "dropped")

    empty = df[BOOK].isna().all(axis=1)
    df = df[~empty]
    record("no order book", empty.sum(), "dropped")

    no_target = df["target"].isna()
    df = df[~no_target]
    record("missing target", no_target.sum(), "dropped")

    check_panel(df)
    train = in_days(df["date_id"], TRAIN_DAYS)

    dev = np.log(df["far_price"] / df["reference_price"])
    fit = dev[train & np.isfinite(dev)]
    mean, sd = float(fit.mean()), float(fit.std())
    far_out = df["far_price"].notna() & ~((dev - mean).abs() <= FAR_PRICE_SD * sd)
    df.loc[far_out, "far_price"] = np.nan
    record(f"far price more than {FAR_PRICE_SD} sd from the reference price (log scale, fence from training days)",
           far_out.sum(), "set to missing")

    lo, hi = (float(q) for q in df.loc[train, "target"].quantile(list(WINSOR)))
    clipped = (df["target"] < lo) | (df["target"] > hi)
    df["target_w"] = df["target"].clip(lo, hi)
    record(f"target outside [{lo:.2f}, {hi:.2f}] bps (bounds from training days)", clipped.sum(),
           "clipped copy target_w, raw target kept")

    meta = {
        "far_price_fence": {"mean": mean, "sd": sd, "k": FAR_PRICE_SD},
        "winsor_quantiles": list(WINSOR),
        "winsor_bounds": [lo, hi],
        "clipped_rows": {"train": int((clipped & train).sum()), "test": int((clipped & ~train).sum())},
    }
    return df.reset_index(drop=True), log, meta


def build_features(df):
    """The mid-term model's 19 features, each from the current and earlier snapshots of the same stock-day only."""
    f = df.sort_values(KEYS).reset_index(drop=True)
    keys = [f["stock_id"], f["date_id"]]
    wap = f["wap"].astype("float64")
    flag = f["imbalance_buy_sell_flag"]
    imb = flag.astype("float64") * f["imbalance_size"].astype("float64") / f["matched_size"].astype("float64")
    spread = (f["ask_price"] - f["bid_price"]) / f["wap"] * 1e4
    out = pd.DataFrame({
        "stock_id": f["stock_id"].astype("int16"),
        "date_id": f["date_id"].astype("int16"),
        "seconds_in_bucket": f["seconds_in_bucket"].astype("int16"),
        "target": f["target"].astype("float32"),
        "target_w": f["target_w"].astype("float32"),
        "signed_imbalance": imb,
        "abs_ratio": imb.abs(),
        "side_buy": (flag == 1).astype(float),
        "side_sell": (flag == -1).astype(float),
        "log_matched": np.log1p(f["matched_size"].astype("float64")),
        "spread_bps": spread,
        "near_gap": ((f["near_price"] / f["reference_price"] - 1) * 1e4).fillna(0).clip(-500, 500),
        "far_gap": ((f["far_price"] / f["reference_price"] - 1) * 1e4).fillna(0).clip(-500, 500),
        "near_missing": f["near_price"].isna().astype(float),
        "far_missing": f["far_price"].isna().astype(float),
        "ref_gap_bps": (f["reference_price"] / f["wap"] - 1) * 1e4,
        "depth_imbalance": (f["bid_size"] - f["ask_size"]) / (f["bid_size"] + f["ask_size"]).replace(0, np.nan),
        "seconds": f["seconds_in_bucket"].astype(float) / 540,
        "post": (f["seconds_in_bucket"] >= BOUNDARY).astype(float),
    })
    for steps, name in [(1, "ret_10"), (3, "ret_30"), (6, "ret_60")]:
        out[name] = (wap / wap.groupby(keys).shift(steps) - 1) * 1e4
    for steps, name in [(1, "d_imb_10"), (6, "d_imb_60")]:
        out[name] = imb - imb.groupby(keys).shift(steps)
    out[FEATURES] = out[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0).clip(-1e4, 1e4).astype("float32")
    return out


def split(frame):
    return frame[in_days(frame["date_id"], TRAIN_DAYS)], frame[in_days(frame["date_id"], TEST_DAYS)]


def describe(x):
    x = pd.Series(x, dtype="float64")
    return {"n": int(len(x)), "mean": float(x.mean()), "sd": float(x.std()), "skew": float(x.skew()),
            "excess_kurtosis": float(x.kurt()),
            "quantiles": {str(q): float(x.quantile(q)) for q in (0.001, 0.01, 0.5, 0.99, 0.999)}}


def prepare(raw_path=RAW, out_path=PROCESSED, results_dir=RESULTS):
    raw = load_raw(raw_path)
    before = summary(raw)
    df, log, meta = clean(raw)
    del raw
    after = summary(df)
    frame = build_features(df)
    del df

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out_path, index=False)

    train, test = split(frame)
    prep = {
        "raw": before,
        "clean": after,
        "steps": log,
        "meta": meta,
        "split": {"train_days": list(TRAIN_DAYS), "test_days": list(TEST_DAYS),
                  "train_rows": int(len(train)), "test_rows": int(len(test)),
                  "train_day_count": int(train["date_id"].nunique()),
                  "test_day_count": int(test["date_id"].nunique())},
        "encoded": {"features": FEATURES, "n_features": len(FEATURES),
                    "train_shape": [int(len(train)), len(FEATURES)], "test_shape": [int(len(test)), len(FEATURES)]},
        "target_train": describe(train["target"]),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "prep.json", "w") as fh:
        json.dump(prep, fh, indent=2)
    return prep


def load_frame(path=PROCESSED):
    return pd.read_parquet(path)
