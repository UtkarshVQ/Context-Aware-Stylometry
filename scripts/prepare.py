"""Parse MAESTRO + (n)ASAP, build composition groups and splits, cache arrays."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from groove.data import grid_frame, parse_match, read_midi_notes, score_frame  # noqa: E402
from groove.splits import assign, build_groups, content_pairs, title_keys  # noqa: E402


def do_grid(p):
    return grid_frame(read_midi_notes(p))


def do_score(a):
    path, hw = a
    try:
        raw, _ = parse_match(path)
        f, meta = score_frame(raw, hw)
        return f, meta, None
    except Exception as e:  # recorded and reported, never silent
        return None, None, f"{type(e).__name__}: {e}"


def dt_stats(d):
    c = d - d.mean()
    return {"sd_ms": 1e3 * float(d.std()), "mean_ms": 1e3 * float(d.mean()), "zero_mae_ms": 1e3 * float(abs(d).mean()),
            "excess_kurtosis": float((c ** 4).mean() / d.var() ** 2 - 3)}


def stack(frames, drop=()):
    off = np.r_[0, np.cumsum([len(f) for f in frames])]
    return {**{c: np.concatenate([f[c].to_numpy() for f in frames]).astype(
        np.int16 if c == "pitch" else np.float64 if c in ("ref_s", "p_on", "p_off") else np.float32)
        for c in frames[0] if c not in drop}, "offsets": off}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data/raw"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    raw, out = Path(a.raw), ROOT / "data/processed"
    out.mkdir(parents=True, exist_ok=True)
    M = next((raw / "maestro").glob("maestro*"))
    A = next((raw / "asap").glob("asap*"))
    mae = pd.read_csv(M / "maestro-v3.0.0.csv").sort_values("midi_filename").reset_index(drop=True)
    asap = pd.read_csv(A / "metadata.csv")
    asap = asap[asap.maestro_midi_performance.notna()].copy()
    asap["midi_filename"] = asap.maestro_midi_performance.str.replace("{maestro}/", "", regex=False)
    log = {"maestro_files": len(mae), "asap_maestro_rows": len(asap)}
    idx = {f: i for i, f in enumerate(mae.midi_filename)}
    in_v3 = asap.midi_filename.isin(idx)
    log["asap_not_in_v3"] = int((~in_v3).sum())
    asap = asap[in_v3 & (asap.robust_note_alignment == 1) & asap.match_file.notna()]
    asap = asap.sort_values("midi_performance").reset_index(drop=True)
    log["asap_robust"] = len(asap)

    with ProcessPoolExecutor(a.workers) as ex:
        grid = list(ex.map(do_grid, [M / f for f in mae.midi_filename], chunksize=8))
        sc = {hw: list(ex.map(do_score, [(A / f, hw) for f in asap.match_file], chunksize=4))
              for hw in (1.5, 0.75, 3.0)}
    keys = [title_keys(c, t) for c, t in zip(mae.canonical_composer, mae.canonical_title)]
    meta_groups = build_groups(keys)
    for f, fn in zip(asap.folder, asap.midi_filename):
        keys[idx[fn]].add(f"asap|{f}")
    pairs = content_pairs([g.pitch.to_numpy() for g in grid])
    cross = [p for p in pairs if meta_groups[p[0]] != meta_groups[p[1]]]
    cross_set = set(cross)
    groups = build_groups(keys, pairs)
    n = np.array([len(g) for g in grid])
    ok = [i for i, r in enumerate(sc[1.5]) if r[0] is not None and len(r[0]) >= 64]
    log["score_failures"] = {asap.match_file[i]: r[2] for i, r in enumerate(sc[1.5]) if r[0] is None}
    log["score_too_short"] = int(sum(r[0] is not None and len(r[0]) < 64 for r in sc[1.5]))
    # balance on score-track notes first (the scarce resource)
    w = np.zeros(len(mae))
    for i in ok:
        w[idx[asap.midi_filename[i]]] += len(sc[1.5][i][0])
    has = np.isin(groups, np.unique(groups[w > 0]))
    mae["group"], mae["n_notes"] = groups, n
    for s in range(4):
        sp = np.empty(len(mae), object)
        sp[has] = assign(groups[has], w[has], s)
        sp[~has] = assign(groups[~has], n[~has].astype(float), s)
        mae[f"split{s}"] = sp
    np.savez(out / "grid.npz", **stack(grid))
    for hw, tag in ((1.5, ""), (0.75, "_narrow"), (3.0, "_wide")):
        np.savez(out / f"score{tag}.npz", **stack([sc[hw][i][0] for i in ok]))
    perf = asap.loc[ok, ["composer", "title", "folder", "midi_performance", "match_file", "midi_filename"]].reset_index(drop=True)
    perf = pd.concat([perf, pd.DataFrame([sc[1.5][i][1] for i in ok])], axis=1)
    perf = perf.merge(mae[["midi_filename", "group"] + [f"split{s}" for s in range(4)]], on="midi_filename", how="left")
    perf.to_csv(out / "score_index.csv", index=False)
    mae.drop(columns=["audio_filename"]).to_csv(ROOT / "results/maestro_splits.csv", index=False)
    log.update(
        distinct_titles=int(mae.groupby(["canonical_composer", "canonical_title"]).ngroups),
        groups_metadata_only=int(len(np.unique(meta_groups))), groups_final=int(len(np.unique(groups))),
        content_pairs=len(pairs), content_pairs_missed_by_metadata=len(cross),
        largest_group_files=int(pd.Series(groups).value_counts().iloc[0]),
        official_split_cross_pairs=int(sum(mae.split[a] != mae.split[b] for a, b in pairs)),
        our_split_cross_pairs=int(sum(mae.split0[a] != mae.split0[b] for a, b in pairs)),
        grid_notes={k: int(v) for k, v in mae.groupby("split0").n_notes.sum().items()},
        grid_files=mae.split0.value_counts().to_dict(),
        score_notes={k: int(v) for k, v in perf.groupby("split0").kept.sum().items()},
        score_perfs=perf.split0.value_counts().to_dict(),
        score_pieces=perf.groupby("split0").folder.nunique().to_dict(),
        score_groups=perf.groupby("split0").group.nunique().to_dict(),
        score_matched=int(perf.matched.sum()), score_kept=int(perf.kept.sum()),
        score_target_stats={hw: dt_stats(np.concatenate([sc[hw][i][0].dt for i in ok])) for hw in sc})
    (ROOT / "results/data_log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1)[:6000])
    ex = [{"a": f"{mae.canonical_composer[a]}: {mae.canonical_title[a]}", "b": f"{mae.canonical_composer[b]}: {mae.canonical_title[b]}",
           "shared": pairs[a, b], "official_split": f"{mae.split[a]}/{mae.split[b]}"} for a, b in pairs
          if mae.split[a] != mae.split[b] or (a, b) in cross_set]
    pd.DataFrame(ex).drop_duplicates(["a", "b"]).sort_values("shared", ascending=False).to_csv(ROOT / "results/content_links.csv", index=False)


if __name__ == "__main__":
    main()
