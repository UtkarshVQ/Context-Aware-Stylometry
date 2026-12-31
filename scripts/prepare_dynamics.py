"""Build data/processed/score_rich.npz: the score track plus score-only features and markings."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from groove.data import ALTER, MATCH_RE, STEP
from groove.engine import PROC, ROOT
from groove.musicxml import read_score
from groove.score_features import MARKS, STRUCT, align_bars, features

ASAP = next((ROOT / "data/raw/asap").iterdir())


def one(job):
    folder, match, on, pitch, dur = job
    rows = []
    for l in (ASAP / match).read_text(encoding="utf-8", errors="replace").splitlines():
        m = MATCH_RE.match(l) if l.startswith("snote(") and "-note(" in l else None
        if m:
            p = int(m["pitch"]) if m["pitch"] else 12 * (int(m["poct"]) + 1) + STEP[m["pstep"].upper()] + ALTER[m["palt"]]
            rows.append((round(float(m["on"]), 3), p, int(m["bar"]), m["attr"]))
    r = pd.DataFrame(rows, columns=["on", "pitch", "bar", "attr"]).sort_values("on", kind="stable")
    b = r.groupby("on").bar.min()
    run = (b != b.shift()).cumsum()
    r["run"] = r.on.map(run)
    start = b.index.to_series().groupby(run).min().to_numpy()
    blen = np.r_[np.diff(start), np.median(np.diff(start))].clip(.25, 24)
    N, E, M = read_score(ASAP / folder / "xml_score.musicxml")
    groups = dict(list(N.groupby("m").pitch))
    path = align_bars([g.tolist() for _, g in r.groupby("run").pitch], [groups.get(i, []) for i in range(len(M))],
                      b.groupby(run).first(), M.number)
    ev = []
    for i, m in enumerate(path):                       # quarters -> score beats, clipped to the bar
        for off, k, v in E[E.m == m][["off", "kind", "value"]].itertuples(index=False):
            ev.append((round(start[i] + min(off * M.beat_type[m] / 4, blen[i]), 3), k, v))
    key = r.drop_duplicates(["on", "pitch"]).set_index(["on", "pitch"]).attr
    on = np.round(on.astype(float), 3)
    attr = key.reindex(pd.MultiIndex.from_arrays([on, pitch.astype(int)])).fillna("").to_numpy(str)
    hit = np.mean([len(set(g) & set(groups.get(m, []))) / len(set(g)) for (_, g), m in zip(r.groupby("run").pitch, path)])
    return features(on, pitch, dur, attr, start, blen, ev), hit


if __name__ == "__main__":
    a = dict(np.load(PROC / "score.npz")); off = a["offsets"]
    d = pd.read_csv(PROC / "score_index.csv")
    jobs = [(d.folder[p], d.match_file[p], *(a[k][off[p]:off[p + 1]] for k in ("s_on", "pitch", "s_dur"))) for p in range(len(d))]
    with ProcessPoolExecutor(8) as ex:
        out = list(ex.map(one, jobs, chunksize=4))
    F = pd.concat([o[0] for o in out], ignore_index=True)
    assert len(F) == len(a["dt"]) and np.isfinite(F.to_numpy()).all()
    a.update({c: F[c].to_numpy(np.float32) for c in STRUCT + MARKS})
    np.savez(PROC / "score_rich.npz", **a)
    h = pd.Series([o[1] for o in out], d.folder)
    print("notes of each bar found in its written measure:", h.describe()[["mean", "min"]].round(3).to_dict(), h[h < .95].round(2).to_dict())
    pf = np.repeat(np.arange(len(d)), np.diff(off))
    print("performances with dynamic levels, by split:", F.has_level.groupby(pf).max().groupby(d.split0).agg(["sum", "size"]).to_dict("index"))
