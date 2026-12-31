"""Score-only features for the dynamics model: metre, chord role, neighbours, articulation, markings.

Nothing here reads performed timing or velocity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BASE = ("phi", "log_dur", "log_spb")
STRUCT = ("barpos", "downbeat", "barlen", "size", "rtop", "rbot", "istop", "isbot", "height", "gprev", "gnext",
          "iprev", "inext", "overlap", "dens", "toend", "fromstart")
MARKS = ("stacc", "accent", "tenuto", "trill", "ferm", "level", "level_rel", "has_level", "next_level", "since_level",
         "sforz", "wedge", "wedge_age", "rit", "atempo")
FEATS = BASE + STRUCT + MARKS


def align_bars(bar_notes, measures, numbers_a, numbers_b, jump=1.5):
    """Best path of performed bars through written measures (repeats and odd numbering allowed)."""
    S = np.zeros((len(bar_notes), len(measures)))
    sets = [set(m) for m in measures]
    for i, a in enumerate(bar_notes):
        a = set(a)
        S[i] = [len(a & b) / max(1, len(a | b)) for b in sets]
    S += .05 * (np.asarray(numbers_a)[:, None] == np.asarray(numbers_b)[None])
    best, back = S[0].copy(), []
    for i in range(1, len(S)):
        step = np.r_[-np.inf, best[:-1]]
        j = int(best.argmax())
        use = step >= best[j] - jump
        back.append(np.where(use, np.arange(len(best)) - 1, j))
        best = np.where(use, step, best[j] - jump) + S[i]
    path = [int(best.argmax())]
    for b in back[::-1]:
        path.append(int(b[path[-1]]))
    return np.array(path[::-1])


def features(on, pitch, dur, attr, bar_start, bar_len, events) -> pd.DataFrame:
    """on, dur: score beats, sorted by (on, pitch). attr: articulation words per note.
    events: (beat, kind, value) already placed on the performed timeline."""
    on, pitch, dur = np.round(np.asarray(on, float), 3), np.asarray(pitch, int), np.asarray(dur, float)
    attr = np.asarray(attr, str)
    has = lambda *w: np.any([np.char.find(attr, x) >= 0 for x in w], axis=0)
    f = pd.DataFrame({"on": on, "pitch": pitch})
    j = np.clip(np.searchsorted(bar_start, on + 1e-3, "right") - 1, 0, None)
    f["barpos"] = np.clip((on - bar_start[j]) / bar_len[j], 0, 1)
    f["downbeat"], f["barlen"] = f.barpos < 1e-3, np.log(bar_len[j])
    g = f.groupby("on").pitch
    f["size"] = np.log(g.transform("size"))
    f["rtop"], f["rbot"] = (g.transform("max") - pitch) / 12, (pitch - g.transform("min")) / 12
    f["istop"], f["isbot"], f["height"] = f.rtop == 0, f.rbot == 0, pitch / 12
    u, inv = np.unique(on, return_inverse=True)
    d, top = np.diff(u), np.diff(g.max().to_numpy()) / 12
    gp, gn = np.clip(np.r_[1, d][inv], .02, 16), np.clip(np.r_[d, 4][inv], .02, 16)
    f["gprev"], f["gnext"], f["iprev"], f["inext"] = np.log(gp), np.log(gn), np.r_[0, top][inv], np.r_[top, 0][inv]
    f["overlap"] = np.log(np.clip(dur / gn, .05, 50))
    f["dens"] = np.log1p(np.searchsorted(on, on + 2, "right") - np.searchsorted(on, on - 2, "left"))
    f["toend"], f["fromstart"] = np.log1p(on[-1] - on), np.log1p(on - on[0])
    f["stacc"], f["accent"], f["tenuto"] = has("stacc"), has("accent"), has("tenuto")
    f["trill"], f["ferm"] = has("trill", "mordent", "turn"), pd.Series(has("fermata")).groupby(on).transform("max").to_numpy()

    def hold(kind, limit=np.inf):
        e = sorted((b, v) for b, k, v in events if k == kind)
        if not e:
            return np.zeros(len(on)), np.full(len(on), 99.), np.zeros(len(on))
        t, v = np.array([x[0] for x in e]), np.array([x[1] for x in e], float)
        i = np.searchsorted(t, on + 1e-3, "right") - 1
        age = np.where(i >= 0, on - t[np.clip(i, 0, None)], 99.)
        cur = np.where((i >= 0) & (age <= limit), v[np.clip(i, 0, None)], 0)
        nxt = np.where(i + 1 < len(t), v[np.clip(i + 1, None, len(t) - 1)], cur)
        near = np.where(i + 1 < len(t), t[np.clip(i + 1, None, len(t) - 1)] - on, 99.) <= 16
        return cur, age, np.where(near, nxt - cur, 0)

    f["level"], age, f["next_level"] = hold("level")
    f["has_level"], f["since_level"] = age < 99, np.log1p(np.clip(age, 0, 99))
    known = f.has_level.to_numpy()
    f["level_rel"] = np.where(known, f.level - (f.level[known].mean() if known.any() else 0), 0)
    f.loc[~known, "next_level"] = 0
    hit = np.array(sorted(b for b, k, _ in events if k == "sforz"))
    f["sforz"] = np.isin(np.round(on, 2), np.round(hit, 2)) if len(hit) else False
    f["wedge"], age, _ = hold("wedge", 32)
    f["wedge_age"] = np.where(f.wedge != 0, np.log1p(np.clip(age, 0, 32)), 0)
    f["rit"], f["atempo"] = hold("rit", 16)[0], hold("atempo", 4)[0]
    return f.drop(columns=["on", "pitch"]).astype(np.float32)
