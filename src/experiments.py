"""Tuning, the full model, and the five repetitions of every summary at every size."""
import json
import time

import numpy as np

from . import models, sampling
from .config import PROCESSED, RESULTS, SEEDS, SIZES
from .data import load_frame, split

CACHE = PROCESSED.parent


def load():
    train, test = split(load_frame())
    Xtr, ytr = models.arrays(train)
    Xte, yte = models.arrays(test)
    return train, Xtr, ytr, Xte, yte


def full(train, Xtr, ytr, Xte, yte):
    tuned = models.tune(train)
    R = tuned["rounds"]
    model, t_full = models.fit(Xtr, ytr, R, seed=0)
    ptr, pte = models.predict(model, Xtr), models.predict(model, Xte)
    np.save(CACHE / "full_test_pred.npy", pte)
    out = {
        "rounds": R, "train_seconds": t_full,
        "opt_train_mse": models.loss(ytr, ptr),
        "train": models.metrics(ytr, ptr),
        "test": models.metrics(yte, pte),
        "others": models.baselines(Xtr, ytr, Xte, yte),
    }
    models._dump(out, "full.json")
    return out


def _done(path):
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {(r["method"], r["m"], r["rep"]): r for r in rows}


def run(Xtr, ytr, Xte, yte, full_res):
    """Appends one JSON line per (method, size, repetition) to results/runs.jsonl; finished runs are skipped."""
    path = RESULTS / "runs.jsonl"
    done = _done(path)
    R, opt = full_res["rounds"], full_res["opt_train_mse"]
    opt_test = full_res["test"]["rmse"] ** 2
    full_pred = np.load(CACHE / "full_test_pred.npy")
    n = len(ytr)

    lev_p, lev_build, lev = sampling.leverage_probs(Xtr)
    _hist("leverage", lev / lev.sum())

    def evaluate(method, m, rep, idx, w, t_build):
        model, t_train = models.fit(Xtr[idx], ytr[idx], R, weight=w, seed=rep)
        ptr, pte = models.predict(model, Xtr), models.predict(model, Xte)
        rec = {
            "method": method, "m": m, "rep": rep, "unique_rows": int(len(idx)),
            "t_build": t_build, "t_train": t_train,
            "test": models.metrics(yte, pte),
            "gap_train": models.loss(ytr, ptr) / opt - 1,                     # plot 3
            "gap_test": abs(models.loss(yte, pte) / opt - 1),                 # plot 4
            "gap_test_full_model": abs(opt_test / opt - 1),
            "rel_l2_pred": float(np.linalg.norm(pte - full_pred) / np.linalg.norm(full_pred)),  # plot 5
        }
        with open(path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"{method:9s} m={m:>9,} rep={rep} rmse={rec['test']['rmse']:.4f} gap={rec['gap_train']:.4f} "
              f"build={t_build:.1f}s train={t_train:.1f}s", flush=True)

    for rep in SEEDS:
        if any(("coreset", m, rep) not in done for m in SIZES):
            s, alphas, cs_build = sampling.sensitivities(Xtr, ytr, opt, seed=rep)
            meta = {"alphas": alphas, "max_alpha": max(alphas), "S": float(s.sum()), "build_seconds": cs_build,
                    "quantiles_of_s_over_S": {str(q): float(np.quantile(s / s.sum(), q))
                                              for q in (0, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999, 1)}}
            if rep == SEEDS[0]:
                _hist("coreset", s / s.sum())
            cs_p = s / s.sum()
            _merge("coreset_meta.json", {str(rep): meta})
        for m in SIZES:
            for method in ("uniform", "leverage", "coreset"):
                if (method, m, rep) in done:
                    continue
                rng = np.random.default_rng(10_000 * rep + m)
                t0 = time.perf_counter()
                if method == "uniform":
                    idx, w = sampling.uniform(n, m, rng)
                    t_build = time.perf_counter() - t0
                elif method == "leverage":
                    idx, w = sampling.draw(lev_p, m, rng)
                    t_build = lev_build + time.perf_counter() - t0
                else:
                    idx, w = sampling.draw(cs_p, m, rng)
                    t_build = cs_build + time.perf_counter() - t0
                evaluate(method, m, rep, idx, w, t_build)


def _hist(name, q):
    """Histogram of normalised scores on log-spaced bins, saved for the figure."""
    q = q[q > 0]
    bins = np.logspace(np.log10(q.min()), np.log10(q.max()), 80)
    counts, edges = np.histogram(q, bins=bins)
    _merge("score_hist.json", {name: {"edges": edges.tolist(), "counts": counts.tolist(),
                                      "n": int(len(q)), "uniform_value": 1 / len(q)}})


def _merge(name, obj):
    p = RESULTS / name
    cur = json.loads(p.read_text()) if p.exists() else {}
    cur.update(obj)
    p.write_text(json.dumps(cur, indent=2))
