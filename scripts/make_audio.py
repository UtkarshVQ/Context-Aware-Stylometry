"""Render blind-test clips and named before/after samples from test compositions.

Every version of an excerpt shares notes, tempo curve, durations and pedal.
Only note timing and velocity differ. Excerpts are drawn at random (fixed seed),
not picked by ear. Needs a piano SoundFont, see README.
"""
import argparse
import json
import secrets
import shutil
import sys
from pathlib import Path

import mido
import numpy as np
import pandas as pd
import soundfile as sf
import tinysoundfont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from groove.engine import Config, Store, baselines  # noqa: E402

SR, SECONDS, N_EXCERPTS = 44100, 15.0, 8
CONDITIONS = ("none", "average", "lstm", "transformer", "human")


def pedal_events(path):
    m = mido.MidiFile(str(path))
    tempo = next((x.tempo for tr in m.tracks for x in tr if x.type == "set_tempo"), 500000)
    ev = []
    for tr in m.tracks:
        t = 0
        for x in tr:
            t += x.time
            if x.type == "control_change" and x.control == 64:
                ev.append((t * tempo / 1e6 / m.ticks_per_beat, x.value))
    return sorted(ev)


def sustain(on, off, pitch, pedal):
    """Note-off times with the sustain pedal applied (the synth ignores CC64).

    A note released while the pedal is down (>= 64) rings until the pedal
    lifts, or until the same key is struck again.
    """
    t = np.array([-np.inf] + [a for a, _ in pedal])
    down = np.array([False] + [v >= 64 for _, v in pedal])
    out = off.copy()
    for i, o in enumerate(off):
        k = np.searchsorted(t, o, side="right") - 1
        if down[k]:
            up = np.flatnonzero(~down[k:])
            out[i] = t[k + up[0]] if len(up) else np.inf
        later = on[(pitch == pitch[i]) & (on > on[i])]
        if len(later):
            out[i] = max(min(out[i], later.min()), min(o, later.min()))
    return out


def render(synth, sfid, on, dur, pitch, vel, pedal, t0):
    """Stereo float audio for SECONDS from t0, with a one-second fade-out."""
    synth.sounds_off()
    synth.program_select(0, sfid, 0, 0)
    pitch, ev = np.asarray(pitch), []
    off = sustain(on, on + np.maximum(dur, .03), pitch, pedal)
    for a, z, p, v in zip(on - t0, off - t0, pitch, vel):
        a = max(a, 0.0)
        ev += [(a, 2, int(p), int(np.clip(round(v), 1, 127))), (max(z, a + .01), 1, int(p), 0)]
    ev.sort()
    out, pos, n = [], 0, int(SECONDS * SR)
    for t, kind, a, b in ev:
        s = int(min(t, SECONDS) * SR)
        if s > pos:
            out.append(np.frombuffer(synth.generate(s - pos), np.float32).copy())
            pos = s
        if s >= n:
            break
        if kind == 1:
            synth.noteoff(0, a)
        else:
            synth.noteon(0, a, b)
    if pos < n:
        out.append(np.frombuffer(synth.generate(n - pos), np.float32).copy())
    x = np.concatenate(out).reshape(-1, 2)
    x[-SR:] *= np.linspace(1, 0, SR)[:, None] ** 2
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soundfont", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    font = a.soundfont or next((ROOT / "data/raw/sf").rglob("*.sf2"))
    s = Store(Config("x"))
    idx = pd.read_csv(ROOT / "data/processed/score_index.csv")
    asap = next((ROOT / "data/raw/asap").glob("asap*"))
    te = s.notes("test")
    row = np.full(len(s.perf), -1)
    row[te] = np.arange(len(te))
    off = {"none": np.zeros((len(te), 2)), "average": baselines(s)["avg_beat_position"], "human": s.y[te],
           "lstm": np.load(ROOT / "runs/lstm_s0_test.npy"), "transformer": np.load(ROOT / "runs/transformer_s0_test.npy")}
    rng = np.random.default_rng(a.seed)
    folders = rng.permutation(sorted(idx[idx.split0 == "test"].folder.unique()))
    clips, samples = ROOT / "listening/clips", ROOT / "audio/samples"
    for d in (clips, samples):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    synth = tinysoundfont.Synth(samplerate=SR, gain=-6)
    sfid = synth.sfload(str(font))
    trials, key, info = [], {}, []
    for folder in folders:
        if len(trials) == N_EXCERPTS:
            break
        p = int(rng.choice(np.flatnonzero((idx.folder == folder) & (idx.split0 == "test"))))
        i = np.arange(s.off[p], s.off[p + 1])
        ref = s.a["ref_s"][i]
        if ref[-1] - ref[0] < SECONDS + 5:
            continue
        for _ in range(50):
            t0 = rng.uniform(ref[0], ref[-1] - SECONDS)
            k = (ref >= t0) & (ref < t0 + SECONDS)
            if k.sum() >= 40 and np.diff(np.r_[t0, np.sort(ref[k]), t0 + SECONDS]).max() < 2.5:
                break
        else:
            continue
        j = i[k]
        t0 = float(ref[k].min()) - .25
        ped = pedal_events(asap / idx.midi_performance[p])
        n, opts = len(trials) + 1, []
        piece = f"{idx.composer[p]}: {idx.title[p].replace('_', ' ')}"
        for c in CONDITIONS:
            o = off[c][row[j]]
            x = render(synth, sfid, s.a["ref_s"][j] + o[:, 0], (s.a["p_off"] - s.a["p_on"])[j], s.pitch[j],
                       idx.mean_vel[p] + o[:, 1], ped, t0)
            x *= .06 / np.sqrt((x ** 2).mean())              # equal loudness, so volume gives nothing away
            x = np.clip(x, -1, 1)
            cid = secrets.token_hex(6)
            sf.write(clips / f"{cid}.mp3", x, SR, format="MP3", subtype="MPEG_LAYER_III")
            opts.append(cid)
            key[cid] = {"trial": n, "condition": c}
            if n <= 3 and c in ("none", "transformer", "human"):
                tag = {"none": "1_before_no_humanisation", "transformer": "2_after_groovetransformer", "human": "3_human_performance"}[c]
                sf.write(samples / f"excerpt{n}_{tag}.mp3", x, SR, format="MP3", subtype="MPEG_LAYER_III")
        trials.append({"trial": n, "clips": sorted(opts)})
        info.append({"trial": n, "piece": piece, "performance": idx.midi_performance[p], "start_s": round(t0, 2), "notes": len(j)})
        print(info[-1], flush=True)
    (ROOT / "listening/trials.js").write_text("window.TRIALS = " + json.dumps(trials) + ";\n")
    (ROOT / "listening/answer_key.json").write_text(json.dumps({"excerpts": info, "clips": key}, indent=1))


if __name__ == "__main__":
    main()
