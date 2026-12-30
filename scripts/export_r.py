"""Write the CSV files read by analysis/timing_eda.Rmd."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from groove.engine import Config, Store  # noqa: E402

rng, out = np.random.default_rng(0), []
for track in ("grid", "score"):
    s = Store(Config("x", track))
    i = np.sort(rng.choice(len(s.y), 30000, replace=False))
    out.append(pd.DataFrame({"track": track, "split": s.split[s.perf[i]], "composition_group": s.group[s.perf[i]],
                             "timing_ms": (s.a["dt"][i] * 1e3).round(3), "velocity_residual": s.a["dv"][i].round(3)}))
pd.concat(out).to_csv(ROOT / "analysis/note_sample.csv", index=False)
rows = []
for f in sorted((ROOT / "results/runs").glob("*.json")):
    d = json.loads(f.read_text())
    rows.append({"run": d["config"]["name"], "track": d["config"]["track"], "seed": d["config"]["seed"], **d["test"]})
S = json.loads((ROOT / "results/summary.json").read_text())
for t in ("score", "grid"):
    for k, v in S[t]["methods"].items():
        if k not in ("lstm", "transformer"):
            rows.append({"run": k, "track": t, "seed": "", **{m: x[0] for m, x in v.items() if m.startswith(("timing_", "velocity_"))}})
pd.DataFrame(rows).to_csv(ROOT / "analysis/runs.csv", index=False)
