"""Row summaries: uniform sampling (baseline), leverage-score sampling and the sensitivity coreset.

Every importance sample draws m rows with replacement from p and gives each draw weight 1 / (n p_i), so the
weighted loss is an unbiased estimate of the full loss, scaled to the summary size. Repeated draws are merged
into one row with the summed weight.
"""
import time

import numpy as np

from . import models
from .config import LEVERAGE_MIX, N_ROUGH, ROUGH_ROUNDS, ROUGH_SIZE


def uniform(n, m, rng):
    return np.sort(rng.choice(n, m, replace=False)), None


def draw(p, m, rng):
    n = len(p)
    picks = rng.choice(n, m, replace=True, p=p)
    idx, counts = np.unique(picks, return_counts=True)
    return idx, counts / (n * p[idx])


def leverage_scores(X, chunk=500_000):
    """Statistical leverage of each row of the standardized feature matrix with an intercept: x_i' (X'X)^-1 x_i."""
    mu = X.mean(axis=0, dtype="float64")
    sd = X.std(axis=0, dtype="float64")
    sd[sd == 0] = 1

    def block(a, b):
        Z = (X[a:b].astype("float64") - mu) / sd
        return np.hstack([np.ones((len(Z), 1)), Z])

    n = len(X)
    G = sum(block(a, a + chunk).T @ block(a, a + chunk) for a in range(0, n, chunk))
    Ginv = np.linalg.pinv(G)
    lev = np.empty(n)
    for a in range(0, n, chunk):
        Z = block(a, a + chunk)
        lev[a:a + chunk] = ((Z @ Ginv) * Z).sum(axis=1)
    return lev


def leverage_probs(X):
    """Hybrid leverage sampling. Returns p and the build time."""
    t0 = time.perf_counter()
    lev = leverage_scores(X)
    n = len(lev)
    p = LEVERAGE_MIX * lev / lev.sum() + (1 - LEVERAGE_MIX) / n
    p /= p.sum()
    return p, time.perf_counter() - t0, lev


def sensitivities(X, y, opt, seed):
    """s_i = max_t [ f_i(x~_t) / F(P, x~_t) + 1/n ], with x~_t fitted on a small uniform sample (no clusters).

    Returns s, the roughness alpha_t = F(P, x~_t) / opt of each rough model, and the build time.
    """
    t0 = time.perf_counter()
    n = len(y)
    s = np.zeros(n)
    alphas = []
    for t in range(N_ROUGH):
        rng = np.random.default_rng(1000 * seed + t)
        idx = rng.choice(n, ROUGH_SIZE, replace=False)
        rough, _ = models.fit(X[idx], y[idx], ROUGH_ROUNDS, seed=1000 * seed + t)
        f = (y - models.predict(rough, X)) ** 2
        alphas.append(float(f.mean()) / opt)
        np.maximum(s, f / f.sum() + 1.0 / n, out=s)
    return s, alphas, time.perf_counter() - t0
