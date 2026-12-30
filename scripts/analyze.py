"""Aggregate finished runs into results/summary.json, tables and figures.

Nothing is selected here: every run in results/runs is reported.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from groove.engine import Config, Store, baselines, cluster_bootstrap, metrics  # noqa: E402

RES, FIG = ROOT / "results", ROOT / "results/figures"
KEYS = ("timing_mae", "velocity_mae", "timing_r", "velocity_r", "timing_sd_ratio", "velocity_sd_ratio")
LABEL = {"none": "No humanisation", "random": "Random humanise (Gaussian)", "avg_global": "Average offset (global)",
         "avg_beat_position": "Average offset by beat position", "median_position_octave": "Median by position and octave",
         "lstm": "Small LSTM", "transformer": "GrooveTransformer"}
MAIN = list(LABEL)


def load():
    runs = defaultdict(dict)
    for f in sorted((RES / "runs").glob("*.json")):
        d = json.loads(f.read_text())
        runs[d["config"]["name"]][d["config"]["seed"]] = d
    return runs


def agg(ds):
    out = {k: [float(np.mean([d["test"][k] for d in ds])), float(np.std([d["test"][k] for d in ds], ddof=1)) if len(ds) > 1 else None]
           for k in KEYS}
    return {**out, "seeds": len(ds), "params": ds[0]["params"], "best_epochs": [d["best_epoch"] for d in ds]}


def compare(track, prefix, seeds=5):
    """All methods on identical test notes, with composition-bootstrap intervals."""
    s = Store(Config("x", track))
    te = s.notes("test")
    y, g = s.y[te], s.group[s.perf[te]]
    scale = np.array([1e3, 1.0])
    err, rows = {}, {}
    for k, p in baselines(s).items():
        err[k], rows[k] = np.abs(y - p) * scale, {m: [v, None] for m, v in metrics(y, p).items()}
    for m in ("lstm", "transformer"):
        P = [np.load(ROOT / f"runs/{prefix}{m}_s{i}_test.npy") for i in range(seeds)]
        M = [metrics(y, p) for p in P]
        rows[m] = {k: [float(np.mean([q[k] for q in M])), float(np.std([q[k] for q in M], ddof=1))] for k in KEYS}
        err[m] = np.mean([np.abs(y - p) for p in P], 0) * scale
    for k in rows:
        lo, hi = cluster_bootstrap(err[k], g)
        rows[k]["ci"] = {"timing": [lo[0], hi[0]], "velocity": [lo[1], hi[1]]}
        for name, e in (("transformer_minus_this", err["transformer"] - err[k]), ("minus_none", err[k] - err["none"])):
            lo, hi = cluster_bootstrap(e, g)
            d = e.mean(0)
            rows[k][name] = {"timing": [float(d[0]), lo[0], hi[0]], "velocity": [float(d[1]), lo[1], hi[1]]}
    return {"methods": rows, "test_notes": len(te), "test_groups": int(len(np.unique(g))),
            "test_performances": int((s.split == "test").sum())}, s


INK, MUTE, GRID, BLUE, BG = "#191919", "#666666", "#e7e7e7", "#257de0", "#ffffff"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTE,
                     "xtick.color": MUTE, "ytick.color": INK, "figure.facecolor": BG, "axes.facecolor": BG,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False})


def dots(ax, labels, x, lo, hi, ref=None, fmt="{:.2f}", hl=()):
    yy = np.arange(len(labels))[::-1]
    for i, y in enumerate(yy):
        if np.isnan(x[i]):
            continue
        c = BLUE if labels[i] in hl or not hl else "#9c9c9c"
        ax.plot([lo[i], hi[i]], [y, y], color=c, lw=2, solid_capstyle="round")
        ax.plot(x[i], y, "o", ms=8, color=c, mec=BG, mew=1.5)
        ax.annotate(fmt.format(x[i]), (x[i], y), (0, 8), textcoords="offset points", ha="center", fontsize=8.5, color=INK,
                    bbox=dict(fc=BG, ec="none", pad=.8), zorder=5)
    if ref is not None:
        ax.axvline(ref, color=MUTE, lw=1, ls=(0, (4, 3)))
    ax.set_yticks(yy, labels)
    ax.set_ylim(-.6, len(labels) - .3)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.set_axisbelow(True)


def fig_main(r, title, name):
    ks = [k for k in MAIN if k not in ("random", "none")]
    m = r["methods"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    for ax, t, u in zip(axs, ("timing", "velocity"), ("ms", "MIDI units")):
        d = [m[k]["minus_none"][t] for k in ks]
        dots(ax, [LABEL[k] for k in ks], *map(list, zip(*d)), 0, "{:+.2f}", hl=(LABEL["transformer"],))
        ax.set_xlabel(f"Change in {t} MAE ({u}); left = better")
        ax.set_title(f"No humanisation: {m['none'][t + '_mae'][0]:.2f} {u}", loc="left", fontsize=10, color=MUTE)
    fig.suptitle(title, x=.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(.01, .005, "Dashed line: no humanisation. Lines: 95% interval over compositions, paired on the same notes. "
             "Random humanisation is far worse and not shown.", fontsize=8.5, color=MUTE)
    fig.tight_layout(rect=(0, .04, 1, .98))
    fig.savefig(FIG / name, dpi=160)
    plt.close(fig)


def fig_ablation(ab):
    ks = list(ab)
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.6), sharey=True)
    for ax, t, u in zip(axs, ("timing", "velocity"), ("ms", "MIDI units")):
        d = [np.array(ab[k]["delta"][t]) for k in ks]
        show = [np.full(3, np.nan) if (k, t) == ("velocity_loss_only", "timing") else x for k, x in zip(ks, d)]
        dots(ax, [k.replace("_", " ") for k in ks], [x.mean() for x in show], [x.min() for x in show], [x.max() for x in show], 0, "{:+.2f}")
        ax.set_xlabel(f"Change in {t} MAE ({u}); right = worse")
    fig.suptitle("Ablations: change from the full GrooveTransformer", x=.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(.01, .005, "Dot: mean paired difference over 3 seeds. Line: range over seeds. Timing is not shown for velocity loss only (that output is untrained).", fontsize=8.5, color=MUTE)
    fig.tight_layout(rect=(0, .03, 1, .97))
    fig.savefig(FIG / "ablations.png", dpi=160)
    plt.close(fig)


def fig_targets(g, s):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, d, lim, t in ((axs[0], g.a["dt"], 25, "Grid target (the report's definition)"),
                          (axs[1], s.a["dt"], 200, "Score target (used here)")):
        ax.hist(d * 1e3, bins=np.arange(-15.625, 15.7, 3.125) if lim == 25 else np.linspace(-lim, lim, 81), density=True, color=BLUE)
        ax.set_title(t, loc="left", fontsize=10.5)
        ax.set_xlim(-lim, lim)
        ax.set_xlabel("Timing deviation (ms)")
        ax.set_yticks([])
    out = float((np.abs(s.a["dt"]) > .2).mean() * 100)
    fig.text(.01, .02, f"Left: flat, as rounding error is. Small steps come from MIDI tick size. Right: peaked; {out:.1f}% of notes fall outside the plot.", fontsize=8.5, color=MUTE)
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(FIG / "targets.png", dpi=160)
    plt.close(fig)


def table(r):
    out = ["| Method | Timing MAE (ms) | 95% interval | Timing r | Velocity MAE | 95% interval | Velocity r |", "|---|---|---|---|---|---|---|"]
    f = lambda v, n: f"{v[0]:.{n}f}" + (f" ± {v[1]:.{n}f}" if v[1] is not None else "")
    for k in MAIN:
        m = r["methods"][k]
        c = m["ci"]
        out.append(f"| {LABEL[k]} | {f(m['timing_mae'], 2)} | {c['timing'][0]:.2f} to {c['timing'][1]:.2f} | {f(m['timing_r'], 3)} | "
                   f"{f(m['velocity_mae'], 2)} | {c['velocity'][0]:.2f} to {c['velocity'][1]:.2f} | {f(m['velocity_r'], 3)} |")
    return "\n".join(out)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    runs = load()
    S = {}
    S["score"], ss = compare("score", "")
    S["grid"], gs = compare("grid", "grid_")
    base = runs["transformer"]
    skip = lambda k: k.startswith(("grid", "LEAKY", "curve")) or "split" in k or k in ("transformer", "lstm")
    S["ablations"] = {k: {**agg(list(v.values())), "delta": {t: [v[i]["test"][t + "_mae"] - base[i]["test"][t + "_mae"] for i in sorted(v)]
                                                          for t in ("timing", "velocity")}} for k, v in runs.items() if not skip(k)}
    S["checks"] = {k: agg(list(v.values())) for k, v in runs.items() if skip(k)}
    for sp in (1, 2, 3):
        s = Store(Config("x", split_seed=sp))
        te = s.notes("test")
        for k, p in baselines(s).items():
            S["checks"][f"{k}_split{sp}"] = {m: [v, None] for m, v in metrics(s.y[te], p).items()}
    for tag in ("_narrow", "_wide"):
        s = Store(Config("x", data_tag=tag))
        S["checks"][f"none{tag}"] = {m: [v, None] for m, v in metrics(s.y[s.notes("test")], np.zeros((len(s.notes("test")), 2))).items()}
    # the leaky random-window test set is a sample of ALL notes, so it needs its own reference
    S["checks"]["none_all_notes (reference for LEAKY_random_windows)"] = {m: [v, None] for m, v in metrics(ss.y, np.zeros_like(ss.y)).items()}
    # the centred-average leak also changes the velocity target, so it too needs its own reference
    s = Store(Config("x", "grid", targets=("dt", "dv_leaky")))
    te = s.notes("test")
    S["checks"]["none_centred_velocity (reference for grid_LEAKY_centred_velocity)"] = {m: [v, None] for m, v in metrics(s.y[te], np.zeros_like(s.y[te])).items()}
    S["compute"] = {"runs": sum(map(len, runs.values())), "gpu_hours": sum(d["seconds"] for v in runs.values() for d in v.values()) / 3600,
                    "peak_vram_mb": max(d["peak_vram_mb"] for v in runs.values() for d in v.values())}
    (RES / "summary.json").write_text(json.dumps(S, indent=1))
    fig_main(S["score"], "Score track: held-out compositions", "score_main.png")
    fig_main(S["grid"], "Grid track (the report's target): held-out compositions", "grid_main.png")
    fig_ablation(S["ablations"])
    fig_targets(gs, ss)
    rows = ["| Run | Timing MAE (ms) | Velocity MAE | Timing r | Velocity r | Seeds |", "|---|---|---|---|---|---|"]
    for k, v in {**S["ablations"], **S["checks"]}.items():
        q = lambda m, n: f"{v[m][0]:.{n}f}" + (f" ± {v[m][1]:.{n}f}" if v[m][1] is not None else "")
        rows.append(f"| {k} | {q('timing_mae', 2)} | {q('velocity_mae', 2)} | {q('timing_r', 3)} | {q('velocity_r', 3)} | {v.get('seeds', '-')} |")
    (RES / "TABLES.md").write_text("# Generated tables\n\nWritten by `scripts/analyze.py`. ± is the SD over seeds.\n\n## Score track\n\n" + table(S["score"])
                                   + "\n\n## Grid track\n\n" + table(S["grid"]) + "\n\n## Ablations and checks\n\n" + "\n".join(rows) + "\n", encoding="utf-8")
    print((RES / "TABLES.md").read_text(encoding="utf-8"))
    for t in ("score", "grid"):
        print(t, {k: S[t][k] for k in S[t] if k != "methods"})
        for k, v in S[t]["methods"].items():
            print(" transformer -", k, {a: np.round(b, 3).tolist() for a, b in v["transformer_minus_this"].items()}, "sd ratio", np.round([v["timing_sd_ratio"][0], v["velocity_sd_ratio"][0]], 2))
    print(S["compute"])


if __name__ == "__main__":
    main()
