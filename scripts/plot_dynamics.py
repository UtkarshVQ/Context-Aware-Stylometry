"""results/figures/dynamics_test.png from results/dynamics_test.json"""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = Path(__file__).resolve().parents[1] / "results"
r = json.loads((R / "dynamics_test.json").read_text()); m = r["methods"]; base = m["none"]["mae"]
rows = [("trees", "Boosted trees, score + markings"), ("transformer_all_features", "Transformer, same inputs"), ("linear", "Linear regression, same inputs"),
        ("trees_no_markings", "Boosted trees, no markings"), ("marking_octave", "Lookup: marking and octave"), ("original_transformer", "Original transformer"),
        ("marking_only", "Lookup: marking only"), ("octave_position", "Lookup: octave and beat position")]
rows.sort(key=lambda q: m[q[0]]["gain_pct"])
INK, MUTE, GRID, BLUE = "#191919", "#666666", "#e7e7e7", "#257de0"
fig, ax = plt.subplots(figsize=(8.6, 4.1))
for y, (k, lab) in enumerate(rows):
    lo, hi = [-100 * v / base for v in m[k]["minus_none"][1:]][::-1]
    ax.barh(y, m[k]["gain_pct"], .62, color=BLUE if k == "trees" else "#a8a8a8"); ax.plot([lo, hi], [y, y], color=INK, lw=1.2)
    ax.text(max(hi, m[k]["gain_pct"]) + .6, y, f"{m[k]['gain_pct']:.0f}%", va="center", fontsize=9.5, color=INK)
ax.set_yticks(range(len(rows)), [q[1] for q in rows], fontsize=9.5, color=INK); ax.tick_params(length=0, colors=MUTE); ax.tick_params(axis="y", colors=INK)
ax.set_xlim(0, 36); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID); ax.set_xlabel("Loudness error reduction against flat dynamics (%)", color=MUTE)
fig.text(.01, .01, f"{r['performances']} unseen test performances. Lines: 95% interval over {r['groups']} composition groups.", fontsize=8.5, color=MUTE)
fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(R / "figures/dynamics_test.png", dpi=160)
