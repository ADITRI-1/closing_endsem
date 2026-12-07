"""A clean timing pass for plot 2 and the speed-up table.

The accuracy runs time each method in a different stretch of the run, so a slowdown of the machine (another
program taking cores) lands on some methods and not others. Here every method is rebuilt and retrained with the
same seeds as the accuracy runs, so it trains on the same rows, and the methods are interleaved at every size,
so they share the machine's conditions. The full model is timed five times as well. Nothing is scored here.
"""
import json
import time

import numpy as np

from . import models, sampling
from .config import RESULTS, SEEDS, SIZES

METHODS = ("uniform", "leverage", "coreset")


def run(Xtr, ytr, full_res):
    R, opt = full_res["rounds"], full_res["opt_train_mse"]
    n = len(ytr)
    path = RESULTS / "timing.jsonl"
    path.unlink(missing_ok=True)

    def log(rec):
        with open(path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(rec, flush=True)

    for rep in SEEDS:
        _, t_full = models.fit(Xtr, ytr, R, seed=0)
        log({"method": "full", "rep": rep, "t_train": t_full})

        lev_p, lev_build, _ = sampling.leverage_probs(Xtr)
        s, _, cs_build = sampling.sensitivities(Xtr, ytr, opt, seed=rep)
        probs = {"leverage": (lev_p, lev_build), "coreset": (s / s.sum(), cs_build)}
        for m in SIZES:
            for method in METHODS:
                rng = np.random.default_rng(10_000 * rep + m)   # the accuracy runs' seed: the same rows
                t0 = time.perf_counter()
                if method == "uniform":
                    idx, w = sampling.uniform(n, m, rng)
                    t_build = time.perf_counter() - t0
                else:
                    p, build = probs[method]
                    idx, w = sampling.draw(p, m, rng)
                    t_build = build + time.perf_counter() - t0
                _, t_train = models.fit(Xtr[idx], ytr[idx], R, weight=w, seed=rep)
                log({"method": method, "m": m, "rep": rep, "t_build": t_build, "t_train": t_train})
