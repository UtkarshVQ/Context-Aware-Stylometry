"""How predictable is a performance from OTHER pianists playing the same score?

Exploratory, run after the main results. Uses train and validation pieces only; the test set is never read.
For each piece with 3+ pianists, one performance is predicted by the mean of the others, times a shrinkage
factor fitted on the train pieces. This is a lower bound on what a score-only model could reach.
Writes results/pianist_agreement.json.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from groove.engine import PROC, ROOT, Config, Runner

d = pd.read_csv(PROC / "score_index.csv")
d["who"] = d.midi_performance.str.extract(r"([^/]+)\.mid$")[0].str.replace(r"\d.*", "", regex=True)
use = d.split0.isin(["train", "val"])
ck = torch.load(ROOT / "models/groove_transformer_score_s0.pt", weights_only=False, map_location="cpu")
R = Runner(Config("transformer"))
from groove.engine import make_model
m = make_model(R.cfg).to(R.dev); m.load_state_dict(ck["state"])
q, i = R.predict(m, R.win("val"))
pred = np.full((len(R.s.y), 2), np.nan)
pred[i.cpu().numpy()] = q.cpu().numpy() * R.stats["ys"] + R.stats["ym"]
a, off = R.s.a, R.s.off

notes, onsets, beats = [], [], []
for p in np.flatnonzero(use):
    s = slice(off[p], off[p + 1])
    f = pd.DataFrame({"on": np.round(a["s_on"][s], 3), "pitch": a["pitch"][s], "dt": a["dt"][s] * 1e3, "dv": a["dv"][s],
                      "ref": a["ref_s"][s], "mt": pred[s, 0] * 1e3, "mv": pred[s, 1]})
    f = f.groupby(["on", "pitch"], as_index=False).mean()
    g = f.groupby("on")
    n = g.dt.transform("size")
    for c in ("dt", "dv", "mt", "mv"):
        f[c + "_on"] = g[c].transform("mean"); f[c + "_in"] = np.where(n > 1, f[c] - f[c + "_on"], np.nan)
    f["perf"], f["piece"], f["who"], f["split"] = p, d.folder[p], d.who[p], d.split0[p]
    notes.append(f)
    onsets.append(f.drop_duplicates("on"))
    u = g.ref.first()
    b = np.arange(np.ceil(u.index[0]), np.floor(u.index[-1]) + 1)
    if len(b) > 8:
        t = np.log(np.clip(np.diff(np.interp(b, u.index, u.values)), .02, 20))
        beats.append(pd.DataFrame({"on": b[:-1], "pitch": 0, "tempo": 100 * (t - np.median(t)), "perf": p,
                                   "piece": d.folder[p], "who": d.who[p], "split": d.split0[p]}))
notes, onsets, beats = map(pd.concat, (notes, onsets, beats))

def consensus(f, c):
    """Mean of the other pianists (a pianist's own repeats are left out); needs 2+ others."""
    f = f[f[c].notna()]
    k = ["piece", "on", "pitch"]
    w = f.groupby(k + ["who"])[c].mean().rename("w").reset_index()
    t = w.groupby(k).w.agg(["sum", "size"]).reset_index()
    f = f.merge(w, on=k + ["who"]).merge(t, on=k)
    f = f[f["size"] >= 3]
    return f.assign(o=(f["sum"] - f.w) / (f["size"] - 1))

def gain_interval(e, e0, g, n=2000):
    """95% interval for the % error reduction, resampling whole composition groups."""
    u, i = np.unique(g, return_inverse=True)
    a, b = np.bincount(i, e), np.bincount(i, e0)
    r = np.random.default_rng(0).integers(0, len(u), (n, len(u)))
    return np.percentile(100 * (1 - a[r].sum(1) / b[r].sum(1)), [2.5, 97.5]).tolist()

out = {}
print(f"{'target':34s} split pieces perfs      n   none consensus  gain%    r | model gain%    r")
for name, f, c, mc in (("timing, all notes (ms)", notes, "dt", "mt"), ("timing, whole chord (ms)", onsets, "dt_on", "mt_on"),
                       ("timing, within chord (ms)", notes, "dt_in", "mt_in"), ("velocity, all notes", notes, "dv", "mv"),
                       ("velocity, whole chord", onsets, "dv_on", "mv_on"), ("velocity, within chord", notes, "dv_in", "mv_in"),
                       ("tempo per beat (%)", beats, "tempo", None)):
    f = consensus(f, c)
    tr = f[f.split == "train"]
    grid = np.linspace(0, 1.2, 61)
    k = grid[np.argmin([(tr[c] - g * tr.o).abs().mean() for g in grid])]
    for sp, h in f.groupby("split"):
        y, o = h[c], k * h.o
        r = {"pieces": h.piece.nunique(), "performances": h.perf.nunique(), "n": len(h), "none": y.abs().mean(),
             "consensus": (y - o).abs().mean(), "r": np.corrcoef(y, h.o)[0, 1], "shrink": k,
             "per_piece_r": [round(np.corrcoef(z[c], z.o)[0, 1], 3) for _, z in h.groupby("piece")]}
        r["gain_pct"] = 100 * (1 - r["consensus"] / r["none"])
        g = d.group.to_numpy()[h.perf]
        r["groups"], r["gain_ci"] = len(np.unique(g)), gain_interval((y - o).abs(), y.abs(), g)
        txt = ""
        if sp == "val" and mc:
            r["model"] = (y - h[mc]).abs().mean(); r["model_r"] = np.corrcoef(y, h[mc])[0, 1]
            r["model_gain_pct"] = 100 * (1 - r["model"] / r["none"])
            r["model_gain_ci"] = gain_interval((y - h[mc]).abs(), y.abs(), g)
            txt = f"{r['model']:6.2f} {r['model_gain_pct']:5.1f} {r['model_r']:5.2f}"
        out[f"{name} | {sp}"] = r
        print(f"{name:34s} {sp:5s} {r['pieces']:4d} {r['performances']:5d} {r['n']:8d} {r['none']:6.2f} {r['consensus']:8.2f} {r['gain_pct']:6.1f} {r['r']:5.2f} | {txt}  median piece r {np.median(r['per_piece_r']):.2f}")
(ROOT / "results/pianist_agreement.json").write_text(json.dumps(out, indent=1, default=float))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
INK, MUTE, GRID, BLUE = "#191919", "#666666", "#e7e7e7", "#257de0"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.edgecolor": GRID, "xtick.color": MUTE, "axes.labelcolor": MUTE})
fig, ax = plt.subplots(figsize=(8.6, 3.5))
rows = [("Loudness of each note", "velocity, all notes"), ("Timing of each note", "timing, all notes (ms)"), ("Tempo of each beat", "tempo per beat (%)")]
for y, (lab, k) in zip((2, 1, 0), rows):
    r = out[k + " | val"]
    for v, ci, c, dy, w in ((r["gain_pct"], r["gain_ci"], "#8a8a8a", .17, "other pianists"), (r.get("model_gain_pct"), r.get("model_gain_ci"), BLUE, -.17, "this model")):
        if v is None:
            ax.text(1, y + dy, "not modelled", va="center", fontsize=9, color=MUTE)
            continue
        ax.barh(y + dy, v, .28, color=c)
        ax.plot(ci, [y + dy] * 2, color=INK, lw=1.2)
        ax.text(max(ci[1], v) + 1, y + dy, f"{v:.0f}%" if v > 2 else f"{v:.1f}%", va="center", fontsize=9.5)
ax.set_yticks([2, 1, 0], [q[0] for q in rows]); ax.tick_params(length=0); ax.set_xlim(0, 75); ax.set_ylim(-.45, 2.45); ax.set_axisbelow(True); ax.grid(axis="x", color=GRID)
for q in ("top", "right", "left"): ax.spines[q].set_visible(False)
ax.set_xlabel("Error reduction against no humanisation (%)")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#8a8a8a"), plt.Rectangle((0, 0), 1, 1, color=BLUE)],
          labels=["Average of other pianists", "GrooveTransformer, original inputs"], frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(.42, 1), ncols=2)
v = out["velocity, all notes | val"]
fig.text(.01, .01, f"{v['pieces']} validation pieces, {v['performances']} performances. Lines: 95% interval over {v['groups']} composition groups.", fontsize=8.5, color=MUTE)
fig.tight_layout(rect=(0, .05, 1, 1)); fig.savefig(ROOT / "results/figures/pianist_gap.png", dpi=160)
