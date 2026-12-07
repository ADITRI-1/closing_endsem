"""Plots 1 to 5, the sensitivity histogram, the speed-up table and the numbers for the conclusion slide."""
import json

import numpy as np
import pandas as pd

from . import plotting as P
from .config import RESULTS, SIZES
from .plotting import plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter


def human(v, _=None):
    if v >= 1e6:
        return f"{v / 1e6:g}M"
    if v >= 1e3:
        return f"{v / 1e3:g}k"
    return f"{v:g}"


def sci(v, _=None):
    return f"{v:.0e}".replace("e-0", "e-").replace("e+0", "e") if v < 1e-2 or v >= 1e4 else f"{v:g}"


def log_ticks(axis, fmt=sci):
    axis.set_major_formatter(FuncFormatter(fmt))
    axis.set_minor_formatter(NullFormatter())

STYLE = {"coreset": (P.POST, "o", "Sensitivity coreset"),
         "leverage": (P.PRE, "s", "Leverage-score sampling"),
         "uniform": (P.MUTED, "^", "Uniform sampling (baseline)")}


def load_runs():
    rows = [json.loads(line) for line in (RESULTS / "runs.jsonl").read_text().splitlines() if line.strip()]
    df = pd.json_normalize(rows)
    timing = RESULTS / "timing.jsonl"
    if timing.exists():
        # Plot 2 and the speed-ups use the interleaved timing pass (src/timing.py), run on the same rows.
        t = pd.DataFrame([json.loads(x) for x in timing.read_text().splitlines() if x.strip()])
        tt = t[t["method"] != "full"].set_index(["method", "m", "rep"])[["t_build", "t_train"]]
        df = df.drop(columns=["t_build", "t_train"]).join(tt, on=["method", "m", "rep"])
    df["t_total"] = df["t_build"] + df["t_train"]
    return df


def full_seconds(full):
    timing = RESULTS / "timing.jsonl"
    if timing.exists():
        t = pd.DataFrame([json.loads(x) for x in timing.read_text().splitlines() if x.strip()])
        f = t.loc[t["method"] == "full", "t_train"]
        # A repetition that spans a laptop sleep is not a training time: drop anything 10x the median.
        return float(f[f < 10 * f.median()].median())
    return full["train_seconds"]


def agg(df, col):
    g = df.groupby(["method", "m"])[col]
    return pd.DataFrame({"med": g.median(), "lo": g.min(), "hi": g.max(), "reps": g.size()}).reset_index()


def curve(ax, df, col, methods, label_suffix=""):
    a = agg(df, col)
    for meth in methods:
        d = a[a["method"] == meth].sort_values("m")
        if d.empty:
            continue
        c, mk, lab = STYLE[meth]
        ax.errorbar(d["m"], d["med"], yerr=[d["med"] - d["lo"], d["hi"] - d["med"]], color=c, marker=mk,
                    capsize=2, label=lab + label_suffix)


def finish(ax, ylabel, logy=False):
    ax.set_xscale("log")
    ax.set_xticks(SIZES)
    log_ticks(ax.xaxis, human)
    if logy:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        log_ticks(ax.yaxis)
    ax.set_xlabel("rows kept, m")
    ax.set_ylabel(ylabel)
    ax.grid(True, color=P.GRID, lw=0.5)


def plot1(df, full):
    fig, axes = plt.subplots(1, 2, figsize=(P.FULL, 2.6))
    for ax, key, lab in [(axes[0], "test.rmse", "test RMSE (bps)"), (axes[1], "test.r2", "test R²")]:
        curve(ax, df, key, ["coreset", "leverage", "uniform"])
        ax.axhline(full["test"][key.split(".")[1]], color=P.INK, ls="--", lw=0.9, label="full model")
        finish(ax, lab)
    axes[0].legend()
    fig.suptitle("Plot 1 · test accuracy vs summary size (median, min–max over 5 repetitions)", fontsize=9)
    P.save(fig, "plot1_accuracy")


def plot2(df, full):
    fig, ax = plt.subplots(figsize=(P.FULL * 0.62, 2.8))
    a_tr, a_tot = agg(df, "t_train"), agg(df, "t_total")
    # T_train is nearly the same for every method (same number of rows), so the dotted T_train lines are drawn
    # last, with open markers, so none hides behind the uniform line.
    c, mk, lab = STYLE["uniform"]
    d = a_tot[a_tot["method"] == "uniform"].sort_values("m")
    ax.plot(d["m"], d["med"], color=c, marker=mk, lw=2.2, ms=5, label="Uniform: T_build + T_train", zorder=2)
    for meth in ("coreset", "leverage"):
        c, mk, lab = STYLE[meth]
        d = a_tot[a_tot["method"] == meth].sort_values("m")
        ax.plot(d["m"], d["med"], color=c, marker=mk, label=f"{lab}: T_build + T_train", zorder=3)
    for meth, size in (("leverage", 6), ("coreset", 4)):
        c, mk, lab = STYLE[meth]
        d = a_tr[a_tr["method"] == meth].sort_values("m")
        ax.plot(d["m"], d["med"], color=c, marker=mk, ls=":", lw=1.4, ms=size, mfc="white", mew=1.1,
                label=f"{lab}: T_train", zorder=4)
    ax.axhline(full["train_seconds"], color=P.INK, ls="--", lw=0.9, label="T_full")
    finish(ax, "seconds (median)", logy=True)
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title("Plot 2 · time vs summary size", fontsize=9)
    P.save(fig, "plot2_time")

    rows = []
    for m in sorted(df["m"].unique()):
        row = {"m": int(m)}
        for meth in ("coreset", "leverage", "uniform"):
            d = df[(df["method"] == meth) & (df["m"] == m)]
            if len(d):
                row[f"{meth}_speedup"] = full["train_seconds"] / d["t_total"].median()
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS / "speedup.csv", index=False)
    return tab


def gap_plot(df, col, name, title, ylabel, ref=None):
    fig, ax = plt.subplots(figsize=(P.COL * 1.25, 2.5))
    curve(ax, df, col, ["coreset", "uniform"])
    if ref is not None:
        ax.axhline(ref, color=P.INK, ls="--", lw=0.9, label="full model")
    finish(ax, ylabel, logy=True)
    ax.legend()
    ax.set_title(title, fontsize=9)
    P.save(fig, name)


def plot4(df, full):
    opt_test = full["test"]["rmse"] ** 2
    df = df.copy()
    df["gap_vs_full_test"] = ((df["test.rmse"] ** 2) / opt_test - 1).abs()
    fig, axes = plt.subplots(1, 2, figsize=(P.FULL, 2.6))
    curve(axes[0], df, "gap_test", ["coreset", "uniform"])
    axes[0].axhline(df["gap_test_full_model"].iloc[0], color=P.INK, ls="--", lw=0.9,
                    label="full model x* itself")
    finish(axes[0], "gap (median)", logy=True)
    axes[0].set_title("|F(P_test, y*) / F(P, x*) − 1|  (as defined)", fontsize=8.5)
    axes[0].legend()
    curve(axes[1], df, "gap_vs_full_test", ["coreset", "uniform"])
    finish(axes[1], "gap (median)", logy=True)
    axes[1].set_title("supplementary: |F(P_test, y*) / F(P_test, x*) − 1|", fontsize=8.5)
    fig.suptitle("Plot 4 · gap vs coreset size on the test set", fontsize=9, y=1.05)
    P.save(fig, "plot4_gap_test")


def slopes(df, col):
    a = agg(df, col)
    out = {}
    for meth in ("coreset", "uniform", "leverage"):
        d = a[(a["method"] == meth) & (a["med"] > 0)]
        if len(d) >= 2:
            out[meth] = float(np.polyfit(np.log10(d["m"]), np.log10(d["med"]), 1)[0])
    return out


def hist_plot():
    h = json.loads((RESULTS / "score_hist.json").read_text())
    meta = json.loads((RESULTS / "coreset_meta.json").read_text())
    fig, ax = plt.subplots(figsize=(P.COL * 1.25, 2.4))
    d = h["coreset"]
    e = np.array(d["edges"])
    ax.stairs(d["counts"], e, fill=True, color=P.POST, alpha=0.8)
    ax.axvline(d["uniform_value"], color=P.INK, ls="--", lw=0.9, label="1/n (uniform)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_ticks(ax.xaxis)
    log_ticks(ax.yaxis, human)
    ax.set_xlabel("s_i / S")
    ax.set_ylabel("training rows")
    m0 = meta[sorted(meta)[0]]
    alpha = max(v["max_alpha"] for v in meta.values())
    ax.set_title(f"Sensitivity scores (repetition 1) · S = {m0['S']:.2f}\n"
                 f"largest α over all 5 repetitions × 5 rough models = {alpha:.3f}", fontsize=9)
    ax.legend()
    ax.grid(True, color=P.GRID, lw=0.5)
    P.save(fig, "sensitivity_hist")


def conclusion(df, full, tab, tol=0.005):
    """Smallest size where the coreset's median test RMSE is within tol of the full model's."""
    med = df.groupby(["method", "m"])[["test.rmse", "test.r2", "test.mae", "t_total", "gap_train"]].median()
    sizes = sorted(df["m"].unique())
    target = full["test"]["rmse"] * (1 + tol)
    ok = [m for m in sizes if ("coreset", m) in med.index and med.loc[("coreset", m), "test.rmse"] <= target]
    pick = int(ok[0]) if ok else int(sizes[-1])
    out = {"tolerance_rmse": tol, "chosen_m": pick, "full": full["test"], "full_seconds": full["train_seconds"]}
    for meth in ("coreset", "leverage", "uniform"):
        if (meth, pick) in med.index:
            r = med.loc[(meth, pick)]
            out[meth] = {"rmse": r["test.rmse"], "r2": r["test.r2"], "mae": r["test.mae"],
                         "d_rmse": r["test.rmse"] - full["test"]["rmse"], "d_r2": r["test.r2"] - full["test"]["r2"],
                         "d_mae": r["test.mae"] - full["test"]["mae"], "seconds": r["t_total"],
                         "seconds_saved": full["train_seconds"] - r["t_total"],
                         "speedup": full["train_seconds"] / r["t_total"], "gap_train": r["gap_train"]}
    return out


def make_all():
    P.setup()
    df = load_runs()
    full = json.loads((RESULTS / "full.json").read_text())
    full["train_seconds"] = full_seconds(full)
    plot1(df, full)
    tab = plot2(df, full)
    gap_plot(df, "gap_train", "plot3_gap_train", "Plot 3 · training gap F(P,y*)/opt − 1",
             "gap (median)")
    plot4(df, full)
    gap_plot(df, "rel_l2_pred", "plot5_model_diff", "Plot 5 · ‖ŷ(y*) − ŷ(x*)‖ / ‖ŷ(x*)‖ on test",
             "relative L2 (median)")
    hist_plot()
    summary = {"slopes_loglog": {"plot3_gap_train": slopes(df, "gap_train"),
                                 "plot5_rel_l2": slopes(df, "rel_l2_pred")},
               "speedup": tab.to_dict("records"),
               "conclusion": conclusion(df, full, tab),
               "medians": df.groupby(["method", "m"])[["test.rmse", "test.r2", "gap_train", "gap_test",
                                                        "rel_l2_pred", "t_build", "t_train", "t_total"]]
                            .median().reset_index().to_dict("records")}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(tab.to_string(index=False))
    print(json.dumps(summary["conclusion"], indent=1, default=float))
    print(json.dumps(summary["slopes_loglog"], indent=1))
