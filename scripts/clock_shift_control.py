"""Is the grid-track target about the music, or about an arbitrary clock?

Shift every onset of the test performances by a constant (musically identical),
rebuild features and targets, and score the already trained grid model.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from groove.data import grid_frame, read_midi_notes  # noqa: E402
from groove.humanize import Humanizer  # noqa: E402

m = pd.read_csv(ROOT / "results/maestro_splits.csv")
files = m[m.split0 == "test"].midi_filename.iloc[::5]
raw = next((ROOT / "data/raw/maestro").glob("maestro*"))
h = Humanizer(ROOT / "runs/grid_transformer_s0.pt", "cuda")
base, out = None, {"files": len(files)}
for shift in (0.0, 0.005, 0.010, 0.015625):
    Y, P, T = [], [], []
    for f in files:
        n = read_midi_notes(raw / f)
        n[:, 0] += shift
        g = grid_frame(n)
        Y.append(g.dt.to_numpy())
        P.append(h(g, g.pitch)[:, 0])
        o = n[:, 0]                                   # targets in played order, to compare clocks note by note
        T.append(o - np.round(o / .03125) * .03125)
    y, p, t = (np.concatenate(v) * 1e3 for v in (Y, P, T))
    base = t if base is None else base
    out[f"shift_{shift * 1e3:g}ms"] = r = {"notes": len(y), "zero_mae": float(abs(y).mean()), "model_mae": float(abs(y - p).mean()),
        "model_r": float(np.corrcoef(y, p)[0, 1]), "mean_abs_change_in_target_ms": float(abs(t - base).mean())}
    print(shift, r)
(ROOT / "results/clock_shift.json").write_text(json.dumps(out, indent=1))
