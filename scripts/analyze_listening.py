"""Unblind and summarise ratings: python scripts/analyze_listening.py ratings_*.json"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def tidy(files, key):
    rows, seen = [], set()
    for f in files:
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        if not d.get("finished") or d["id"] in seen:
            print("skipped (unfinished or duplicate):", f)
            continue
        if d.get("earlier_tests"):
            print("skipped (answers had already been shown in that browser):", f)
            continue
        seen.add(d["id"])
        for t in d["trials"]:
            for c, r in t["ratings"].items():
                if c not in key or key[c]["trial"] != t["trial"]:
                    raise ValueError(f"{f}: clip {c} is not in the answer key (were clips re-rendered?)")
                rows.append((d["id"], d["experience"], t["trial"], key[c]["condition"], r))
    return pd.DataFrame(rows, columns=["listener", "experience", "trial", "condition", "rating"])


def read_js(path):
    return json.loads(Path(path).read_text(encoding="utf-8").split("=", 1)[1].strip(" ;\n"))


def summary(df, main="new_model", n=5000, seed=0):
    """Listener means; intervals resample listeners. Differences are paired."""
    m = df.pivot_table(index="listener", columns="condition", values="rating")
    r = np.random.default_rng(seed).integers(0, len(m), (n, len(m)))
    ci = lambda v: np.percentile(v[r].mean(1), [2.5, 97.5]).round(1).tolist() if len(v) > 1 else [None, None]
    means = {c: (round(m[c].mean(), 1), ci(m[c].to_numpy())) for c in m}
    diffs = {f"{main} - {c}": (round((m[main] - m[c]).mean(), 1), ci((m[main] - m[c]).to_numpy()))
             for c in m if c != main}
    return means, diffs


if __name__ == "__main__":
    files = [f for a in sys.argv[1:] for f in glob.glob(a)]
    if not files:
        sys.exit(__doc__)
    df = tidy(files, read_js(ROOT / "listening/reveal.js")["clips"])
    if df.empty:
        sys.exit("no finished tests found")
    print(df.listener.nunique(), "listeners")
    for part in summary(df):
        for k, (v, c) in part.items():
            print(f"{k:32s} {v:6}  95% interval {c}")
