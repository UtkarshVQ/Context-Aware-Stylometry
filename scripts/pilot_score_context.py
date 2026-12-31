"""Exploratory pilot: does richer score information make expression predictable?

Trains on split-0 train pieces (15% of their groups held back for early stopping) and evaluates on the
validation pieces. The test performances are never trained on, predicted or scored. Three arms, 3 seeds:
  baseline   the main model's inputs, 32 notes, past only
  structure  + bar position, chord role, neighbours, density, articulation; 128 notes, past and future
  markings   + dynamics, hairpins, rit./a tempo words from the MusicXML
Every arm also predicts local tempo. Writes results/pilot_score_context.json.
"""
import json, sys, re, time
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import groove.engine as E
from groove.data import MATCH_RE, STEP, ALTER

ASAP = next((E.ROOT / "data/raw/asap").iterdir())
D = pd.read_csv(E.PROC / "score_index.csv")
DYN = dict(ppp=-4, pp=-3, p=-2, mp=-1, mf=0, f=1, ff=2, fff=3, sf=1, fp=0, sfz=1, fz=1)
STRUCT = ["barpos", "downbeat", "barlen", "size", "rtop", "rbot", "istop", "isbot", "height", "gprev", "gnext", "iprev", "inext",
          "overlap", "dens", "toend", "fromstart", "stacc", "accent", "ferm", "trill", "tenuto"]
MARKS = ["dyn", "hasdyn", "wedge", "rit", "atempo", "since_dyn"]


def directions(xml):
    """[(measure number, fraction of the measure, kind, value)] from the first pass through a MusicXML score."""
    out = []
    for part in ET.parse(xml).getroot().iter("part"):
        div, beats = 1, 4.0
        for me in part.iter("measure"):
            t, length, here = 0, 0, []
            for el in me:
                if el.tag == "attributes":
                    div = int(el.findtext("divisions") or div)
                    if el.find("time/beats") is not None:
                        try: beats = 4 * int(el.findtext("time/beats")) / int(el.findtext("time/beat-type"))
                        except ValueError: pass
                elif el.tag == "note" and el.find("chord") is None: t += int(float(el.findtext("duration") or 0))
                elif el.tag == "forward": t += int(float(el.findtext("duration") or 0))
                elif el.tag == "backup": t -= int(float(el.findtext("duration") or 0))
                elif el.tag == "direction":
                    for ty in el.iter("direction-type"):
                        for c in ty:
                            if c.tag == "dynamics" and len(c) and c[0].tag in DYN: here.append((t, "dyn", DYN[c[0].tag]))
                            elif c.tag == "wedge": here.append((t, "wedge", {"crescendo": 1, "diminuendo": -1}.get(c.get("type"), 0)))
                            elif c.tag == "words" and c.text:
                                w = c.text.lower()
                                if re.search(r"\b(rit|rall|riten|ritard|slentando|smorz|calando|allarg)", w): here.append((t, "rit", 1))
                                elif re.search(r"tempo|allegro|adagio|andante|presto|lento|largo|vivace", w): here.append((t, "rit", 0)); here.append((t, "atempo", 1))
                                if re.search(r"cresc", w): here.append((t, "wedge", 1))
                                elif re.search(r"dim|decresc", w): here.append((t, "wedge", -1))
                length = max(length, t)
            n = re.sub(r"\D", "", me.get("number") or "") or "0"
            out += [(int(n), min(1, t / max(1, length)), k, v) for t, k, v in here]
    return out


def performance(p, a, s):
    rows = []
    for l in (ASAP / D.match_file[p]).read_text(encoding="utf-8", errors="replace").splitlines():
        m = MATCH_RE.match(l) if l.startswith("snote(") and "-note(" in l else None
        if m:
            pi = int(m["pitch"]) if m["pitch"] else 12 * (int(m["poct"]) + 1) + STEP[m["pstep"].upper()] + ALTER[m["palt"]]
            rows.append((round(float(m["on"]), 3), pi, int(m["bar"]), m["attr"]))
    r = pd.DataFrame(rows, columns=["on", "pitch", "bar", "attr"])
    b = r.groupby("on").bar.min()
    run = (b != b.shift()).cumsum()                         # repeats: each pass through a bar is its own run
    bars = pd.DataFrame({"start": b.index.to_series().groupby(run).min(), "bar": b.groupby(run).first()})
    bars["len"] = (bars.start.shift(-1) - bars.start).fillna(bars.start.diff().median()).clip(.25, 24)
    r = r.drop_duplicates(["on", "pitch"]).set_index(["on", "pitch"])
    on, pitch, dur = np.round(a["s_on"][s].astype(float), 3), a["pitch"][s].astype(int), a["s_dur"][s].astype(float)
    attr = r.attr.reindex(pd.MultiIndex.from_arrays([on, pitch])).fillna("").to_numpy(str)
    has = lambda w: np.char.find(attr, w) >= 0
    j = np.clip(np.searchsorted(bars.start.values, on + 1e-3, "right") - 1, 0, None)
    f = pd.DataFrame({"on": on, "pitch": pitch})
    f["barpos"] = np.clip((on - bars.start.values[j]) / bars.len.values[j], 0, 1); f["downbeat"] = f.barpos < 1e-3
    f["barlen"] = np.log(bars.len.values[j])
    g = f.groupby("on").pitch
    f["size"] = np.log(g.transform("size")); f["rtop"] = (g.transform("max") - pitch) / 12; f["rbot"] = (pitch - g.transform("min")) / 12
    f["istop"], f["isbot"], f["height"] = f.rtop == 0, f.rbot == 0, pitch / 12
    u, inv = np.unique(on, return_inverse=True)
    top = g.max().values
    d = np.diff(u); gp, gn = np.r_[1, d][inv], np.r_[d, 4][inv]
    f["gprev"], f["gnext"] = np.log(np.clip(gp, .02, 16)), np.log(np.clip(gn, .02, 16))
    f["iprev"], f["inext"] = np.r_[0, np.diff(top)][inv] / 12, np.r_[np.diff(top), 0][inv] / 12
    f["overlap"] = np.log(np.clip(dur / np.clip(gn, .02, 16), .05, 50))
    f["dens"] = np.log1p(np.searchsorted(on, on + 2, "right") - np.searchsorted(on, on - 2, "left"))
    f["toend"], f["fromstart"] = np.log1p(on[-1] - on), np.log1p(on - on[0])
    f["stacc"], f["accent"], f["tenuto"], f["trill"] = has("stacc"), has("accent"), has("tenuto"), has("trill") | has("mordent") | has("turn")
    f["ferm"] = pd.Series(has("fermata")).groupby(on).transform("max").values
    ev = {k: [] for k in ("dyn", "wedge", "rit", "atempo")}
    try:
        for n, fr, k, v in directions((ASAP / D.match_file[p]).parent / "xml_score.musicxml"):
            for _, q in bars[bars.bar == n].iterrows(): ev[k].append((q.start + fr * q.len, v))
    except (ET.ParseError, FileNotFoundError) as e:
        print("no markings:", D.folder[p], type(e).__name__)
    def hold(k, limit=1e9):
        e = sorted(ev[k])
        if not e: return np.zeros(len(on)), np.full(len(on), 99.)
        t, v = map(np.array, zip(*e)); i = np.searchsorted(t, on + 1e-3, "right") - 1
        age = np.where(i >= 0, on - t[np.clip(i, 0, None)], 99)
        return np.where((i >= 0) & (age <= limit), v[np.clip(i, 0, None)], 0), age
    f["dyn"], age = hold("dyn"); f["hasdyn"] = age < 99; f["since_dyn"] = np.log1p(np.clip(age, 0, 99))
    f["wedge"], f["rit"], f["atempo"] = hold("wedge", 16)[0], hold("rit", 12)[0], hold("atempo", 4)[0]
    # local tempo (target): log seconds per beat of the reference curve over one beat, minus the median
    x, y = u, a["ref_s"][s][np.unique(on, return_index=True)[1]]
    lo, hi = np.clip(on - .5, x[0], x[-1]), np.clip(on + .5, x[0], x[-1])
    sp = (np.interp(hi, x, y) - np.interp(lo, x, y)) / np.maximum(hi - lo, 1e-3)
    lt = np.log(np.clip(sp, .02, 20)); f["tempo"] = np.clip(lt - np.median(lt), -1.5, 1.5)
    f["perf"] = p
    return f


class PilotRunner(E.Runner):
    def win(self, split):                                   # the engine scores "test" after training: point it at val
        return super().win("eval" if split == "test" else split)


def consensus(f, c):
    k = ["piece", "on", "pitch"]
    w = f.groupby(k + ["who"])[c].mean().rename("w").reset_index()
    t = w.groupby(k).w.agg(["sum", "size"]).reset_index()
    h = f.merge(w, on=k + ["who"], how="left").merge(t, on=k, how="left")
    return np.where(h["size"] >= 3, (h["sum"] - h.w) / (h["size"] - 1).clip(lower=1), np.nan)


def main():
    t0 = time.time()
    a = dict(np.load(E.PROC / "score.npz")); off = a["offsets"]
    F = pd.concat([performance(p, a, slice(off[p], off[p + 1])) for p in range(len(D))], ignore_index=True)
    assert len(F) == len(a["dt"]) and np.isfinite(F.to_numpy(float)).all()
    for c in STRUCT + MARKS + ["tempo"]: a[c] = F[c].to_numpy(np.float32)
    split = D.split0.to_numpy(str).astype("U8")
    split[split == "val"] = "eval"
    gr = np.unique(D.group[split == "train"]); np.random.default_rng(0).shuffle(gr)
    split[(split == "train") & D.group.isin(gr[:max(1, round(.15 * len(gr)))]).to_numpy()] = "val"
    split[split == "test"] = "untouched"
    print(pd.Series(split).value_counts().to_dict(), "features", round(time.time() - t0), "s;",
          "performances with dynamics", int(F.groupby("perf").hasdyn.max().sum()), flush=True)
    base = ("phi", "log_dur", "log_spb")
    arms = {"baseline": dict(feats=base), "structure": dict(feats=base + tuple(STRUCT), ctx=128, causal=False, batch=128),
            "markings": dict(feats=base + tuple(STRUCT + MARKS), ctx=128, causal=False, batch=128)}
    orig = E.make_model
    def three(cfg):
        m = orig(cfg); m.head[-1] = nn.Linear(64, 3); return m
    E.make_model = three
    T = ("dt", "dv", "tempo"); scale = dict(dt=1e3, dv=1, tempo=100); res = {}
    for name, kw in arms.items():
        for seed in range(3):
            cfg = E.Config(name, seed=seed, targets=T, loss_weights=(1., 1., 1.), epochs=40, patience=8, **kw)
            r = PilotRunner(cfg, E.Store(cfg, a, split, D.group.to_numpy()))
            _, o, pr = r.fit()
            i, q = pr["test"]
            pf = r.s.perf[i]
            assert set(D.split0[np.unique(pf)]) == {"val"}
            f = pd.DataFrame({"piece": D.folder.to_numpy()[pf], "on": F.on.values[i], "pitch": F.pitch.values[i],
                              "who": D.midi_performance.str.extract(r"([^/]+)\.mid$")[0].str.replace(r"\d.*", "", regex=True).to_numpy()[pf]})
            d = {"best_epoch": o["best_epoch"], "seconds": o["seconds"]}
            for j, c in enumerate(T):
                y = r.s.y[i, j] * scale[c]; z = q[:, j] * scale[c]; f["y"] = y; h = consensus(f, "y"); ok = np.isfinite(h)
                e0, e = np.abs(y), np.abs(y - z); g = D.group.to_numpy()[pf]
                d[c] = {"none": e0.mean(), "mae": e.mean(), "gain_pct": 100 * (1 - e.mean() / e0.mean()), "r": np.corrcoef(y, z)[0, 1],
                        "ci_diff": E.cluster_bootstrap((e - e0)[:, None], g)[:, 0].tolist(),
                        "multi_gain_pct": 100 * (1 - e[ok].mean() / e0[ok].mean()),
                        "pianists_gain_pct": 100 * (1 - np.abs(y - h)[ok].mean() / e0[ok].mean())}
            res[f"{name}_s{seed}"] = d
            print(name, seed, "ep", d["best_epoch"], f"{d['seconds']:.0f}s", {c: {k: np.round(v, 2).tolist() for k, v in d[c].items()} for c in T}, flush=True)
    (E.ROOT / "results/pilot_score_context.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
