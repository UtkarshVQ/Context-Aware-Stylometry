"""Parsing and feature construction for the two tracks.

SCORE track (headline): MAESTRO performances with (n)ASAP score alignments.
  Inputs come only from the score; targets are the performer's deviation from
  a smooth tempo curve and from the performance's mean velocity.
GRID track (paper protocol): all MAESTRO, no score. The "beat" is the MIDI
  file's nominal 120 BPM clock and the target is the rounding residual to a
  31.25 ms (1/64-note) grid, which is what the paper's statistics imply.
"""
from __future__ import annotations

import re
from pathlib import Path

import mido
import numpy as np
import pandas as pd

GRID_S = 0.5 / 16      # 1/64 note at 120 BPM
BEAT_S = 0.5
VEL_WINDOW = 16        # past notes in the causal local velocity average
HALF_WIDTH = 1.5       # tempo-curve kernel half width, seconds at the median tempo
MAX_DEV_S = 0.5        # larger deviations are treated as alignment errors

NUM = r"-?\d+(?:\.\d+)?"
MATCH_RE = re.compile(
    rf"^snote\((?P<sid>[^,]+),\[(?P<step>[A-G]),(?P<alt>[^\]]*)\],(?P<oct>-?\d+),"
    rf"(?P<bar>-?\d+):(?P<beat>\d+),[^,]+,[^,]+,(?P<on>{NUM}),(?P<off>{NUM}),\[(?P<attr>[^\]]*)\]\)"
    # v1.x: id,midi_pitch,on,off,vel,ch,track   v5.0: id,[step,alter],octave,on,off,sound_off,vel
    rf"-note\([^,]+,(?:(?P<pitch>\d+),(?P<pon>\d+),(?P<poff>\d+),(?P<vel>\d+),"
    rf"|\[(?P<pstep>[A-Ga-g]),(?P<palt>[^\]]*)\],(?P<poct>-?\d+),(?P<pon5>\d+),(?P<poff5>\d+),\d+,(?P<vel5>\d+)\))")
STEP = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
ALTER = {"n": 0, "": 0, "#": 1, "b": -1, "##": 2, "x": 2, "bb": -2}
INFO_RE = re.compile(r"^info\((midiClockUnits|midiClockRate),(\d+)\)")


def read_midi_notes(path) -> np.ndarray:
    """Note array [onset_s, duration_s, pitch, velocity], sorted by onset, pitch."""
    mid = mido.MidiFile(str(path))
    tempi = [(m.tempo) for tr in mid.tracks for m in tr if m.type == "set_tempo"]
    if len(set(tempi)) > 1:
        raise ValueError(f"{path}: tempo changes are not expected in MAESTRO")
    sec = (tempi[0] if tempi else 500000) / 1e6 / mid.ticks_per_beat
    notes = []
    for tr in mid.tracks:
        t, active = 0, {}
        for m in tr:
            t += m.time
            if m.type == "note_on" and m.velocity > 0:
                active.setdefault((m.channel, m.note), []).append((t, m.velocity))
            elif m.type in ("note_off", "note_on"):
                q = active.get((m.channel, m.note))
                if q:
                    s, v = q.pop(0)
                    notes.append((s * sec, max(t - s, 1) * sec, m.note, v))
    a = np.array(notes, float).reshape(-1, 4)
    return a[np.lexsort((a[:, 2], a[:, 0]))]


def causal_mean(v: np.ndarray, k: int = VEL_WINDOW) -> np.ndarray:
    """Mean of the previous k values, never the current one. First note: 64."""
    c = np.r_[0.0, np.cumsum(v)]
    i = np.arange(len(v))
    lo = np.maximum(0, i - k)
    n = i - lo
    return np.where(n > 0, (c[i] - c[lo]) / np.maximum(n, 1), 64.0)


def centred_mean(v: np.ndarray, k: int = VEL_WINDOW) -> np.ndarray:
    """LEAKY centred average including the note itself (for the leakage demo)."""
    c = np.r_[0.0, np.cumsum(v)]
    i = np.arange(len(v))
    lo, hi = np.maximum(0, i - k // 2), np.minimum(len(v), i + k // 2 + 1)
    return (c[hi] - c[lo]) / (hi - lo)


def grid_frame(notes: np.ndarray, grid: float = GRID_S) -> pd.DataFrame:
    # Order by snapped time then pitch, as a quantised file would be. Keeping the
    # performed order within a grid cell would reveal which residual is smaller.
    cell = np.round(notes[:, 0] / grid)
    notes = notes[np.lexsort((notes[:, 2], cell))]
    on, dur, pitch, vel = notes.T
    snap = np.round(on / grid) * grid
    mu, muc = causal_mean(vel), centred_mean(vel)
    return pd.DataFrame({
        "pitch": pitch.astype(np.int16), "phi": np.round((snap % BEAT_S) / BEAT_S, 6) % 1,
        "phi_raw": (on % BEAT_S) / BEAT_S, "log_dur": np.log(dur), "vel_ctx": mu,
        "vel_ctx_leaky": muc, "dt": on - snap, "dv": vel - mu, "dv_leaky": vel - muc})


def parse_match(path) -> tuple[pd.DataFrame, dict]:
    """Matched score/performance notes from an (n)ASAP .match file."""
    info, rows = {"midiClockUnits": 480, "midiClockRate": 500000}, []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = INFO_RE.match(line)
        if m:
            info[m[1]] = int(m[2])
        elif line.startswith("snote(") and "-note(" in line:
            m = MATCH_RE.match(line)
            if m is None:
                raise ValueError(f"unparsed match line: {line[:120]}")
            pitch = int(m["pitch"]) if m["pitch"] else (
                12 * (int(m["poct"]) + 1) + STEP[m["pstep"].upper()] + ALTER[m["palt"]])
            rows.append((float(m["on"]), float(m["off"]) - float(m["on"]), pitch,
                         int(m["bar"]), int(m["pon"] or m["pon5"]), int(m["poff"] or m["poff5"]),
                         int(m["vel"] or m["vel5"]),
                         "grace" in m["attr"]))
    sec = info["midiClockRate"] / 1e6 / info["midiClockUnits"]
    df = pd.DataFrame(rows, columns=["s_on", "s_dur", "pitch", "bar", "p_on", "p_off", "vel", "grace"])
    df["p_on"] *= sec
    df["p_off"] *= sec
    return df, info


def tempo_curve(beat: np.ndarray, t: np.ndarray, half_width: float = HALF_WIDTH) -> np.ndarray:
    """Local-linear (tricube) fit of performed time against score beat.

    One point per distinct score onset, so big chords do not dominate. The
    kernel widens where fewer than 5 onsets fall inside it.
    """
    u, inv = np.unique(beat, return_inverse=True)
    y = np.bincount(inv, t) / np.bincount(inv)
    if len(u) < 5:
        raise ValueError("too few score onsets")
    raw_spb = float(np.median(np.diff(y) / np.diff(u)))
    half_width = half_width / max(raw_spb, 1e-2)          # seconds -> beats
    fit = np.empty(len(u))
    for i, x in enumerate(u):
        lo, hi = max(0, i - 200), min(len(u), i + 201)
        d = np.abs(u[lo:hi] - x)
        h = max(half_width, np.partition(d, 4)[4] * 1.01)
        w = np.clip(1 - (d / h) ** 3, 0, None) ** 3
        dx, yy = u[lo:hi] - x, y[lo:hi]
        s0, s1, s2 = w.sum(), (w * dx).sum(), (w * dx * dx).sum()
        b0, b1 = (w * yy).sum(), (w * dx * yy).sum()
        det = s0 * s2 - s1 * s1
        fit[i] = (s2 * b0 - s1 * b1) / det if det > 1e-9 else b0 / s0
    return fit[inv]


def score_frame(df: pd.DataFrame, half_width: float = HALF_WIDTH) -> tuple[pd.DataFrame, dict]:
    """Score-only features plus targets. Grace notes and gross misalignments drop."""
    n0 = len(df)
    df = df[(~df.grace) & (df.s_dur > 0)].sort_values(["s_on", "pitch"]).reset_index(drop=True)
    n1 = len(df)
    ref = tempo_curve(df.s_on.values, df.p_on.values, half_width)
    keep = np.abs(df.p_on.values - ref) <= MAX_DEV_S
    df = df[keep].reset_index(drop=True)
    ref = tempo_curve(df.s_on.values, df.p_on.values, half_width)
    keep = np.abs(df.p_on.values - ref) <= MAX_DEV_S
    df, ref = df[keep].reset_index(drop=True), ref[keep]
    b = df.s_on.values
    u, tu = np.unique(b, return_index=True)
    spb = float(np.median(np.diff(ref[tu]) / np.diff(u)))   # one tempo per performance
    vel = df.vel.values.astype(float)
    ioi = np.diff(b, prepend=b[0])
    out = pd.DataFrame({
        "pitch": df.pitch.astype(np.int16), "phi": np.round(b % 1.0, 4) % 1,
        "log_dur": np.log(df.s_dur.values), "log_spb": np.log(max(spb, 1e-2)),
        "ioi": np.log1p(np.clip(ioi, 0, 8)), "vel_hist": causal_mean(vel),
        "dt": df.p_on.values - ref, "dv": vel - vel.mean(),
        "s_on": b, "s_dur": df.s_dur.values, "ref_s": ref, "p_on": df.p_on.values,
        "p_off": df.p_off.values, "vel": vel})
    return out, {"matched": n0, "non_grace": n1, "kept": len(out), "spb": spb,
                 "mean_vel": float(vel.mean())}
