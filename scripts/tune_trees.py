"""Cross-validate tree variants on the folds of tune_dynamics.py. Usage: tune_trees.py FOLD"""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from groove.dynamics import BASE, FEATS, MARKS, STRUCT, fit_trees, tree_inputs
from tune_dynamics import OUT, save, setting

GRID = {"trees_orig": (BASE, False, {}), "trees_orig+marks": (BASE + MARKS, False, {}), "trees_structure": (BASE + STRUCT, False, {}),
        "trees_context_nomarks": (BASE + STRUCT, True, {}), "trees_context": (FEATS, True, {}),
        "trees_context_slow": (FEATS, True, dict(max_iter=600, learning_rate=.03, min_samples_leaf=1000, max_features=.3)),
        "trees_context_small": (FEATS, True, dict(max_leaf_nodes=12, min_samples_leaf=1000, max_features=.3)),
        "trees_context_large": (FEATS, True, dict(max_leaf_nodes=80, min_samples_leaf=1000, max_features=.3))}
f = int(sys.argv[1])
a, d, perf, split = setting(f)
for k in ('ref_s', 'p_on', 'p_off', 'vel', 'vel_hist', 'ioi', 'dt'): a.pop(k)      # unused; saves memory
tr, te = np.flatnonzero(np.isin(split, ["train", "val"])[perf]), np.flatnonzero((split == "eval")[perf])
for name, (feats, ctx, kw) in GRID.items():
    if (OUT / f"{name}_f{f}.json").exists(): continue
    t = time.time()
    X = tree_inputs(a, feats, ctx)
    Xe, X = X[te], X[tr]
    p = fit_trees(X, a["dv"][tr], **kw).predict(Xe)
    del X, Xe
    np.save(OUT.parents[1] / f"runs/cv_{name}_f{f}.npy", p.astype(np.float32))
    save(name, f, a, d, perf, split, te, p, {"seconds": time.time() - t})
    print(name, f, round(time.time() - t), "s", flush=True)
