"""Shared pieces of the dynamics experiments: configurations, folds and simple baselines."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import PROC, Config
from .score_features import BASE, FEATS, MARKS, STRUCT


def config(name, seed=0, **kw):
    """Velocity-only model with every score feature, 128 notes, past and future."""
    c = dict(feats=FEATS, ctx=128, causal=False, targets=("dv",), loss_weights=(1.,), data_tag="_rich",
             epochs=40, patience=8, seed=seed)
    c.update(kw)
    c.setdefault("batch", 512 * 32 // c["ctx"])          # same notes per step whatever the window
    return Config(name, **c)


def folds(group, notes, k=5):
    """Whole composition groups to k folds of similar size, largest first."""
    size = pd.Series(notes).groupby(np.asarray(group)).sum().sort_values(ascending=False, kind="stable")
    load, out = np.zeros(k), {}
    for g, n in size.items():
        i = int(load.argmin())
        out[g] = i
        load[i] += n
    return out


def load():
    a = dict(np.load(PROC / "score_rich.npz"))
    d = pd.read_csv(PROC / "score_index.csv")
    return a, d, np.repeat(np.arange(len(d)), np.diff(a["offsets"]))


def simple_baselines(a, tr, te, seed=0, boost=True) -> dict[str, np.ndarray]:
    """Velocity predictions for notes te, fitted on notes tr only."""
    y, pitch = a["dv"][tr].astype(float), a["pitch"].astype(int)
    mad = lambda k: lookup(k[tr], y, k[te])
    lev = np.where(a["has_level"] > 0, a["level"].astype(int), 9) + 10
    b = np.minimum((a["phi"] * 48).round().astype(int), 47)
    out = {"none": np.zeros(len(te)), "octave_position": mad(b * 11 + pitch // 12), "marking_only": mad(lev),
           "marking_octave": mad(lev * 11 + pitch // 12)}
    X = np.stack([a[f] for f in FEATS] + [np.sin(pitch * np.pi / 6), np.cos(pitch * np.pi / 6)], 1).astype(np.float32)
    m, s = X[tr].mean(0), X[tr].std(0) + 1e-6
    A = np.c_[(X - m) / s, np.ones(len(X))].astype(np.float64)
    out["linear"] = A[te] @ np.linalg.solve(A[tr].T @ A[tr] + 10 * np.eye(A.shape[1]), A[tr].T @ y)
    if boost:
        from sklearn.ensemble import HistGradientBoostingRegressor
        out["boosted_trees"] = HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, learning_rate=.05, max_leaf_nodes=31,
                                                             min_samples_leaf=200, random_state=seed).fit(X[tr], y).predict(X[te])
    return out


def lookup(ktr, y, kte, least=50):
    g = pd.Series(y).groupby(ktr)
    t = g.median()[g.size() >= least]
    return t.reindex(kte).fillna(float(np.median(y))).to_numpy()


def context(a, off) -> np.ndarray:
    """Score context for the trees: neighbouring notes and local averages, never crossing performances."""
    cols = []
    src = {k: a[k].astype(np.float32) for k in ("height", "rtop", "log_dur", "dens", "gnext", "size")}
    perf = np.repeat(np.arange(len(off) - 1), np.diff(off))
    for k in ("height", "log_dur", "gnext"):
        s = pd.Series(src[k]).groupby(perf)
        cols += [s.shift(i).to_numpy(np.float32) - src[k] for i in (-4, -2, -1, 1, 2, 4)]
    for k in src:
        for w in (16, 64):
            m = pd.Series(src[k]).groupby(perf).rolling(2 * w + 1, center=True, min_periods=1).mean().to_numpy(np.float32)
            cols.append(m - src[k] if k == "height" else m)
        g = pd.Series(src[k]).groupby(perf).transform("mean").to_numpy(np.float32)
        cols.append(src[k] - g)
    return np.stack(cols, 1)


def tree_inputs(a, feats=FEATS, ctx=True):
    p = a["pitch"].astype(int)
    X = [np.stack([a[f] for f in feats], 1), np.stack([np.sin(p * np.pi / 6), np.cos(p * np.pi / 6), p], 1)]
    return np.concatenate(X + ([context(a, a["offsets"])] if ctx else []), 1).astype(np.float32)


def fit_trees(X, y, **kw):
    from sklearn.ensemble import HistGradientBoostingRegressor
    c = dict(loss="absolute_error", max_iter=300, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=200, random_state=0)
    return HistGradientBoostingRegressor(**{**c, **kw}).fit(X, y)
