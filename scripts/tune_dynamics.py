"""Five-fold cross-validation over the train and validation compositions. The test set takes no part:
its velocities are blanked before anything is fitted. Usage: tune_dynamics.py SHARD/OF | NAME FOLD | --simple FOLD | --report
"""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from groove.dynamics import BASE, FEATS, MARKS, STRUCT, config, folds, load, simple_baselines
from groove.engine import ROOT, Runner, Store

OUT = ROOT / "results/dynamics_cv"
GRID = {
    "orig": dict(feats=BASE, ctx=32, causal=True), "orig_wide": dict(feats=BASE),
    "orig+marks": dict(feats=BASE + MARKS), "orig+structure": dict(feats=BASE + STRUCT), "full": {},
    "full_causal": dict(causal=False, ctx=32), "full_ctx64": dict(ctx=64), "full_ctx256": dict(ctx=256),
    "full_drop30": dict(drop=.3), "full_small": dict(d=64), "full_small_drop30": dict(d=64, drop=.3), "full_lr1e-3": dict(lr=1e-3),
    "full_wd0.1_drop30": dict(drop=.3, wd=.1), "full_lstm": dict(model="lstm"), "orig+marks_lstm": dict(model="lstm", feats=BASE + MARKS),
}
GRID["full_ctx32"] = GRID.pop("full_causal")


def setting(fold):
    a, d, perf = load()
    dev = (d.split0 != "test").to_numpy()
    a["dv"] = np.where(dev[perf], a["dv"], np.nan)
    n = np.diff(a["offsets"])
    F = d.group.map(folds(d.group[dev], n[dev]))
    split = np.where(~dev, "untouched", np.where(F == fold, "eval", "train")).astype("U9")
    gr = np.unique(d.group[split == "train"]); np.random.default_rng(fold).shuffle(gr)
    stop, tot = [], 0                                   # about 12% of the notes, whole groups, for early stopping
    for g in gr:
        k = n[(d.group == g).to_numpy() & (split == "train")].sum()
        if tot + k <= .15 * n[split == "train"].sum(): stop.append(g); tot += k
    split[(split == "train") & d.group.isin(stop).to_numpy()] = "val"
    return a, d, perf, split


def save(name, fold, a, d, perf, split, i, p, extra):
    e, e0 = np.abs(a["dv"][i] - p), np.abs(a["dv"][i])
    assert set(d.split0[np.unique(perf[i])]) <= {"train", "val"} and np.isfinite(e).all()
    s = pd.DataFrame({"perf": perf[i], "e": e, "e0": e0}).groupby("perf").agg(n=("e", "size"), e=("e", "sum"), e0=("e0", "sum")).reset_index()
    (OUT / f"{name}_f{fold}.json").write_text(json.dumps({"name": name, "fold": fold, **extra, "perf": s.to_dict("list")}, default=float))


def report():
    R = [json.loads(f.read_text()) for f in OUT.glob("*.json")]
    d = pd.concat([pd.DataFrame(r["perf"]).assign(name=r["name"], fold=r["fold"]) for r in R])
    g = d.groupby("name")
    t = pd.DataFrame({"folds": g.fold.nunique(), "mae": g.e.sum() / g.n.sum(), "none": g.e0.sum() / g.n.sum()})
    t["gain_pct"] = 100 * (1 - t.mae / t.none)
    f = d.groupby(["name", "fold"])[["e", "e0"]].sum(); f = (100 * (1 - f.e / f.e0)).unstack().round(1)
    m = d.assign(m=d.e / d.n, m0=d.e0 / d.n).groupby("name")[["m", "m0"]].mean()
    t["gain_equal_perf"] = 100 * (1 - m.m / m.m0)
    print(t.join(f).sort_values("mae").round(2).to_string())


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    arg = sys.argv[1] if len(sys.argv) > 1 else "0/1"
    if arg == "--report": sys.exit(report())
    if arg == "--simple":
        f = int(sys.argv[2]); a, d, perf, split = setting(f)
        tr, te = np.flatnonzero(np.isin(split, ["train", "val"])[perf]), np.flatnonzero((split == "eval")[perf])
        for k, p in simple_baselines(a, tr, te).items(): save(k, f, a, d, perf, split, te, p, {})
        sys.exit()
    if "/" in arg:                                      # one fresh process per run, so memory never builds up
        k, n = map(int, arg.split("/"))
        for j, (f, name) in enumerate((f, name) for f in range(5) for name in GRID):
            if j % n == k and not (OUT / f"{name}_f{f}.json").exists():
                subprocess.run([sys.executable, "-u", __file__, name, str(f)], check=True)
    else:
        name, f = arg, int(sys.argv[2])
        a, d, perf, split = setting(f)
        c = config(name, seed=f, **GRID[name]); t = time.time()
        _, o, pr = Runner(c, Store(c, a, split, d.group.to_numpy())).fit(score=("eval",))
        i, p = pr["eval"]
        np.save(ROOT / f"runs/cv_{name}_f{f}.npy", p[:, 0])
        save(name, f, a, d, perf, split, i, p[:, 0], {k: o[k] for k in ("best_epoch", "epochs_run", "params", "seconds")})
        print(name, f, o["best_epoch"], round(time.time() - t), "s", flush=True)
