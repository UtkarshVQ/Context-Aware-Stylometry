"""Last tuning step: transformer seed averaging and a plain average with the trees. Usage: tune_blend.py SHARD/OF | --report"""
import subprocess, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from groove.dynamics import config
from groove.engine import ROOT, Runner, Store
from tune_dynamics import GRID, save, setting

if sys.argv[1] == "--report":
    for f in range(5):
        a, d, perf, split = setting(f)
        te = np.flatnonzero((split == "eval")[perf])
        T = np.load(ROOT / f"runs/cv_trees_context_large_f{f}.npy")
        P = [np.load(ROOT / f"runs/blend_f{f}_s{s}.npy") for s in range(3)]
        for name, p in {"ctx64_3seeds": np.mean(P, 0), "blend_trees_1seed": (T + P[0]) / 2, "blend_trees_3seeds": (T + np.mean(P, 0)) / 2}.items():
            save(name, f, a, d, perf, split, te, p, {})
elif "/" in sys.argv[1]:
    k, n = map(int, sys.argv[1].split("/"))
    for j in range(15):
        if j % n == k and not (ROOT / f"runs/blend_f{j % 5}_s{j // 5}.npy").exists():
            subprocess.run([sys.executable, __file__, str(j % 5), str(j // 5)], check=True)
else:
    f, s = int(sys.argv[1]), int(sys.argv[2])
    a, d, perf, split = setting(f)
    c = config("blend", seed=100 * s + f, **GRID["full_ctx64"])
    _, o, pr = Runner(c, Store(c, a, split, d.group.to_numpy())).fit(score=("eval",))
    assert np.array_equal(pr["eval"][0], np.flatnonzero((split == "eval")[perf]))
    np.save(ROOT / f"runs/blend_f{f}_s{s}.npy", pr["eval"][1][:, 0])
