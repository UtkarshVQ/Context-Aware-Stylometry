"""Apply a trained score-track checkpoint to notes or to a quantised MIDI file."""
from __future__ import annotations

import mido
import numpy as np
import torch

from .engine import Config, geometry, make_model, windows


class Humanizer:
    def __init__(self, ckpt, device="cpu"):
        c = torch.load(ckpt, map_location=device, weights_only=True)
        self.cfg = Config(**c["config"])
        self.stats = {k: np.array(v) for k, v in c["stats"].items()}
        self.model = make_model(self.cfg).to(device).eval()
        self.model.load_state_dict(c["state"])
        self.dev = device

    @torch.no_grad()
    def __call__(self, feats: dict, pitch) -> np.ndarray:
        """feats: arrays in time order for ONE piece. Returns [seconds, velocity] offsets."""
        x = np.stack([np.asarray(feats[f], float) for f in self.cfg.feats], 1)
        x = torch.tensor((x - self.stats["xm"]) / self.stats["xs"], dtype=torch.float32, device=self.dev)
        p = torch.tensor(np.asarray(pitch, np.int64), device=self.dev)
        n, L = len(p), self.cfg.ctx
        st, lead = geometry(self.cfg)
        w = torch.tensor(windows(np.array([0, n]), [0], L, st, lead), device=self.dev)
        i = w[:, :1] + torch.arange(L, device=self.dev)
        ok = (i >= 0) & (i < n)
        i = torch.where(ok, i, 0)
        out = np.zeros((n, 2))
        for a in range(0, len(w), 512):
            j, k = i[a:a + 512], ok[a:a + 512]
            q = self.model(x[j], p[j], k)[:, lead:lead + st]
            m = k[:, lead:lead + st]
            out[j[:, lead:lead + st][m].cpu().numpy()] = q[m].cpu().numpy()
        return out * self.stats["ys"] + self.stats["ym"]


def humanize_midi(src, dst, model: Humanizer, timing=1.0, dynamics=1.0) -> int:
    """Shift and re-voice the notes of a quantised MIDI file; other events are kept.

    Returns the number of notes. The file's tempo map gives beat times; drums
    (channel 10) are left alone.
    """
    mid = mido.MidiFile(str(src))
    tpb = mid.ticks_per_beat
    tempo, sig = [(0, 500000)], [(0, 4)]
    tracks, notes = [], []
    for ti, tr in enumerate(mid.tracks):
        t, ev, active = 0, [], {}
        for m in tr:
            t += m.time
            ev.append([t, m])
            if m.type == "set_tempo":
                tempo.append((t, m.tempo))
            elif m.type == "time_signature":
                sig.append((t, m.denominator))
            elif m.type == "note_on" and m.velocity > 0 and m.channel != 9:
                active.setdefault((m.channel, m.note), []).append(len(ev) - 1)
            elif m.type in ("note_off", "note_on") and active.get((getattr(m, "channel", -1), getattr(m, "note", -1))):
                a = active[m.channel, m.note].pop(0)
                notes.append((ev[a][0], m.note, t, ti, a, len(ev) - 1))
        tracks.append(ev)
    if not notes:
        raise ValueError("no pitched notes found")
    notes.sort()
    tempo.sort(key=lambda v: v[0])
    sig.sort(key=lambda v: v[0])
    on = np.array([n[0] for n in notes])
    dur = np.array([max(n[2] - n[0], 1) for n in notes])
    last = lambda ch: np.array([v for _, v in ch])[np.searchsorted([t for t, _ in ch], on, side="right") - 1]
    us, den = last(tempo), last(sig)
    beat_ticks = tpb * 4 / den
    start = np.array([t for t, _ in sig])[np.searchsorted([t for t, _ in sig], on, side="right") - 1]
    spb = float(np.median(us / 1e6 * 4 / den))
    feats = {"phi": np.round(((on - start) / beat_ticks) % 1, 4) % 1, "log_dur": np.log(dur / beat_ticks),
             "log_spb": np.full(len(on), np.log(spb))}
    out = model(feats, [n[1] for n in notes])
    shift = np.round(out[:, 0] * timing / (us / 1e6 / tpb)).astype(int)
    free = {}
    for (a, pitch, b, ti, i, j), s, dv in zip(notes, shift, out[:, 1] * dynamics):
        m = tracks[ti][i][1]
        key = (ti, m.channel, pitch)
        na = max(0, a + int(s), free.get(key, 0))      # never overlap a repeated key
        nb = max(na + 1, b + int(s))
        free[key] = nb
        tracks[ti][i] = [na, m.copy(velocity=int(np.clip(round(m.velocity + dv), 1, 127)))]
        tracks[ti][j][0] = nb
    new = mido.MidiFile(type=mid.type, ticks_per_beat=tpb)
    for ev in tracks:
        end = [e for e in ev if e[1].type == "end_of_track"]
        body = [e for e in ev if e[1].type != "end_of_track"]
        # note-offs first at equal ticks, so repeated notes retrigger
        body.sort(key=lambda e: (e[0], not (e[1].type == "note_off" or (e[1].type == "note_on" and e[1].velocity == 0))
                                 if e[1].type.startswith("note") else -1))
        tr, t = mido.MidiTrack(), 0
        for tick, m in body:
            tr.append(m.copy(time=tick - t))
            t = tick
        tr.append(mido.MetaMessage("end_of_track", time=max(0, (end[0][0] if end else t) - t)))
        new.tracks.append(tr)
    new.save(str(dst))
    return len(notes)
