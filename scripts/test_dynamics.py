"""The single test-set evaluation of the dynamics model (docs/PROTOCOL.md). Refuses to run twice."""
import json, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from groove.dynamics import BASE, FEATS, STRUCT, config, fit_trees, load, simple_baselines, tree_inputs
from groove.engine import ROOT, Runner, Store, cluster_bootstrap

OUT = ROOT / "results/dynamics_test.json"
TREES = dict(max_leaf_nodes=80, min_samples_leaf=1000, max_features=.3)


def pianists(d, perf, a, i, shrink=.94):               # shrink: fitted on train pieces in pianist_agreement.py
    who = d.midi_performance.str.extract(r"([^/]+)\.mid$")[0].str.replace(r"\d.*", "", regex=True).to_numpy()
    f = pd.DataFrame({"piece": d.folder.to_numpy()[perf[i]], "on": np.round(a["s_on"][i], 3), "pitch": a["pitch"][i], "who": who[perf[i]], "y": a["dv"][i]})
    k = ["piece", "on", "pitch"]
    w = f.groupby(k + ["who"]).y.mean().rename("w").reset_index()
    t = w.groupby(k).w.agg(["sum", "size"]).reset_index()
    h = f.merge(w, on=k + ["who"], how="left").merge(t, on=k, how="left")
    return np.where(h["size"] >= 3, shrink * (h["sum"] - h.w) / (h["size"] - 1).clip(lower=1), np.nan)


def main():
    if OUT.exists(): sys.exit(f"{OUT.name} exists: the test set has already been scored.")
    a, d, perf = load()
    split = d.split0.to_numpy(str)
    tr, te = (np.flatnonzero((split == s)[perf]) for s in ("train", "test"))
    b = simple_baselines(a, tr, te, boost=False)
    P = {k: [b[k]] for k in ("none", "octave_position", "marking_only", "marking_octave", "linear")}
    P["original_transformer"] = [np.load(ROOT / f"runs/transformer_s{s}_test.npy")[:, 1] for s in range(5)]
    for name, feats in (("trees_no_markings", BASE + STRUCT), ("trees", FEATS)):
        X = tree_inputs(a, feats); Xe, X = X[te], X[tr]
        M = [fit_trees(X, a["dv"][tr], random_state=s, **TREES) for s in range(5)]
        P[name] = [m.predict(Xe) for m in M]
        if name == "trees": joblib.dump(M[0], ROOT / "models/dynamics_trees_s0.joblib", compress=3)
        print(name, "fitted", flush=True)
        del X, Xe
    P["transformer_all_features"] = []
    for s in range(5):
        c = config("dyn", seed=s, ctx=64)
        _, _, pr = Runner(c, Store(c, a, split, d.group.to_numpy())).fit(score=("test",))
        assert np.array_equal(pr["test"][0], te)
        P["transformer_all_features"].append(pr["test"][1][:, 0])
        print("transformer seed", s, flush=True); torch.cuda.empty_cache()
    P["trees_plus_transformer"] = [(x + z) / 2 for x, z in zip(P["trees"], P["transformer_all_features"])]
    y, g = a["dv"][te], d.group.to_numpy()[perf[te]]
    E = {k: np.mean([np.abs(y - p) for p in v], 0) for k, v in P.items()}
    marked = pd.Series(a["has_level"][te]).groupby(perf[te]).transform("max").to_numpy() > 0
    h = pianists(d, perf, a, te); multi = np.isfinite(h)
    R = {"notes": len(te), "groups": len(np.unique(g)), "performances": len(np.unique(perf[te])), "methods": {}}
    ci = lambda e, m=slice(None): cluster_bootstrap(e[m][:, None], g[m])[:, 0].tolist()
    for k, v in P.items():
        q = [np.abs(y - p).mean() for p in v]
        R["methods"][k] = {"mae": np.mean(q), "sd": np.std(q, ddof=1) if len(q) > 1 else None, "gain_pct": 100 * (1 - E[k].mean() / E["none"].mean()),
                           "r": np.mean([np.corrcoef(y, p)[0, 1] for p in v]) if k != "none" else 0, "sd_ratio": np.mean([p.std() for p in v]) / y.std(),
                           "trees_minus_this": [(E["trees"] - E[k]).mean(), *ci(E["trees"] - E[k])], "minus_none": [(E[k] - E["none"]).mean(), *ci(E[k] - E["none"])]}
    for nm, m in (("with_written_dynamics", marked), ("without_written_dynamics", ~marked), ("three_plus_pianists", multi)):
        R[nm] = {"notes": int(m.sum()), "performances": len(np.unique(perf[te][m])), "groups": len(np.unique(g[m])),
                 "gain_pct": {k: 100 * (1 - e[m].mean() / E["none"][m].mean()) for k, e in E.items()}}
    R["three_plus_pianists"]["gain_pct"]["other_pianists"] = 100 * (1 - np.abs(y - h)[multi].mean() / E["none"][multi].mean())
    per = pd.DataFrame({"p": perf[te], "g": g, **{k: e for k, e in E.items()}}).groupby("p").mean()
    R["performances_improved"] = {"vs_none": int((per.trees < per.none).sum()), "vs_original": int((per.trees < per.original_transformer).sum())}
    M = R["methods"]
    R["works"] = bool(M["original_transformer"]["trees_minus_this"][2] < 0 and M["marking_octave"]["trees_minus_this"][2] < 0)
    np.savez_compressed(ROOT / "runs/dynamics_test_preds.npz", te=te, **{k: v[0] for k, v in P.items()})
    OUT.write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps(R, indent=1, default=float))


if __name__ == "__main__":
    main()
