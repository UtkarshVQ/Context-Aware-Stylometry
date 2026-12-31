"""Turn a MusicXML piano score into MIDI with predicted dynamics. Timing stays exactly as written."""
from __future__ import annotations

import mido
import numpy as np
import pandas as pd

from .musicxml import read_score
from .score_features import features


def score_inputs(path, bpm: float):
    """(notes, features) in the model's input format. Repeats are not unfolded. bpm counts the written beat."""
    N, E, M = read_score(path)
    if N.empty:
        raise ValueError("no pitched notes found in the score")
    scale = M.beat_type.to_numpy() / 4                        # quarters -> beats
    length = M.length.to_numpy() * scale
    start = np.r_[0, np.cumsum(length)[:-1]]
    if len(length) > 1 and length[0] < length[1] - 1e-6:
        start -= length[0]                                    # pickup bar: beat 0 is the first downbeat
    N["on"] = np.round(start[N.m] + N.off * scale[N.m], 3)
    N["beats"] = N.dur * scale[N.m]
    N = N[N.beats > 0].sort_values(["on", "pitch", "beats"], ascending=[True, True, False]).drop_duplicates(["on", "pitch"]).reset_index(drop=True)
    ev = [(round(start[m] + min(off * scale[m], length[m]), 3), k, v) for m, off, k, v in E.itertuples(index=False)]
    f = features(N.on, N.pitch, N.beats, N.attr, start, np.clip(length, .25, 24), ev)
    f["phi"] = np.round(N.on % 1.0, 4) % 1
    f["log_dur"], f["log_spb"] = np.log(N.beats), np.log(60 / bpm)
    f["pitch"] = N.pitch
    return N, f


def write_midi(path, on_s, dur_s, pitch, vel, tpb=480):
    """One piano track at 120 BPM, so ticks are plain time."""
    ev, t0 = [], min(0.0, float(np.min(on_s)))
    for a, d, p, v in zip(np.asarray(on_s) - t0, dur_s, pitch, vel):
        i, j = round(a * 2 * tpb), round((a + d) * 2 * tpb)
        ev += [(i, 1, int(p), int(np.clip(round(v), 1, 127))), (max(j, i + 1), 0, int(p), 0)]
    tr, t = mido.MidiTrack(), 0
    for tick, on, p, v in sorted(ev):
        tr.append(mido.Message("note_on" if on else "note_off", note=p, velocity=v, time=tick - t))
        t = tick
    m = mido.MidiFile(ticks_per_beat=tpb)
    m.tracks.append(tr)
    m.save(str(path))


def perform(score, out, predict, bpm=90.0, loudness=64.0, strength=1.0) -> int:
    """predict: features frame -> velocity offsets. Returns the number of notes."""
    N, f = score_inputs(score, bpm)
    dv = np.asarray(predict(f), float) * strength
    s = 60 / bpm
    write_midi(out, N.on.to_numpy() * s, N.beats.to_numpy() * s * .97, N.pitch, loudness + dv)
    return len(N)
