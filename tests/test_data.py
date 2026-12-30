import mido
import numpy as np
import pandas as pd
import pytest

from groove.data import (GRID_S, causal_mean, centred_mean, grid_frame, parse_match, read_midi_notes,
                         score_frame, tempo_curve)

V1 = "snote(n2-1,[C,n],4,1:1,1/8,1/8,0.5000,1.0000,[v2,staff1])-note(n0,60,480,1294,36,0,0)."
V5 = "snote(n8-1,[E,b],2,1:3,1/8,1/8,2.5,3.0,[])-note(n3,[E,b],2,3722,4525,4600,48)."


def test_causal_mean_excludes_current_and_future():
    v = np.array([10., 20, 30, 40])
    assert np.allclose(causal_mean(v, 2), [64, 10, 15, 25])
    w = v.copy()
    w[2:] = 99
    assert np.allclose(causal_mean(w, 2)[:3], causal_mean(v, 2)[:3])
    assert not np.allclose(centred_mean(w, 2)[:3], centred_mean(v, 2)[:3])


def test_grid_features_do_not_encode_target():
    on = np.sort(np.random.default_rng(0).uniform(0, 100, 5000))
    f = grid_frame(np.stack([on, np.full(5000, .1), np.full(5000, 60), np.full(5000, 64)], 1))
    assert f.dt.abs().max() <= GRID_S / 2 + 1e-9
    assert set(np.round(f.phi * 16, 4)) <= set(range(16))
    assert abs(np.corrcoef(f.phi, f.dt)[0, 1]) < .05
    # the raw beat position determines the target exactly: this is the leak
    r = f.phi_raw * .5
    assert np.allclose(r - np.round(r / GRID_S) * GRID_S, f.dt, atol=1e-6)


def test_grid_order_does_not_reveal_target():
    """Regression: notes sharing a cell must not be listed in performed order."""
    rng = np.random.default_rng(1)
    on = np.sort(np.repeat(np.arange(4000) * .125, 2) + rng.uniform(-.015, .015, 8000))
    f = grid_frame(np.stack([on, np.full(8000, .1), rng.integers(30, 90, 8000), np.full(8000, 64)], 1))
    a, b = f.dt.to_numpy()[::2], f.dt.to_numpy()[1::2]
    assert (f.phi.to_numpy()[::2] == f.phi.to_numpy()[1::2]).all()
    assert abs((b - a).mean()) < .001          # performed order would give about +10 ms


def test_both_match_formats(tmp_path):
    p = tmp_path / "a.match"
    p.write_text("info(midiClockUnits,480).\ninfo(midiClockRate,500000).\n" + V1 + "\n" + V5 + "\ninsertion-note(x).\n")
    d, _ = parse_match(p)
    assert d.pitch.tolist() == [60, 39] and d.vel.tolist() == [36, 48]
    assert np.allclose(d.p_on, [.5, 3722 / 960])


def test_bad_match_line_raises(tmp_path):
    p = tmp_path / "a.match"
    p.write_text("snote(garbage)-note(n0,1).\n")
    with pytest.raises(ValueError):
        parse_match(p)


def test_tempo_curve_recovers_steady_and_changing_tempo():
    b = np.arange(0, 100, .25)
    assert np.allclose(tempo_curve(b, 1 + .5 * b), 1 + .5 * b)
    t = .5 * b + .0005 * b ** 2
    assert np.abs(tempo_curve(b, t) - t).max() < .005


def test_score_features_ignore_performance():
    """Changing how it was played may change only targets and the one tempo scalar."""
    rng, b = np.random.default_rng(0), np.arange(0, 100, .25)
    def make(noise, vel):
        on = .5 * b + noise
        return pd.DataFrame(dict(s_on=b, s_dur=.25, pitch=60, bar=1, p_on=on, p_off=on + .1, vel=vel, grace=False))
    a, _ = score_frame(make(rng.normal(0, .01, 400), rng.integers(30, 90, 400)))
    c, _ = score_frame(make(rng.normal(0, .01, 400), rng.integers(30, 90, 400)))
    for k in ("pitch", "phi", "log_dur", "ioi"):
        assert np.array_equal(a[k], c[k])
    assert a.log_spb.nunique() == 1 and not np.allclose(a.dt, c.dt)
    assert abs(a.dv.mean()) < 1e-9


def test_midi_reader(tmp_path):
    m = mido.MidiFile(ticks_per_beat=480)
    m.tracks.append(mido.MidiTrack([mido.Message("note_on", note=60, velocity=70, time=480),
                                    mido.Message("note_on", note=60, velocity=0, time=240)]))
    m.save(tmp_path / "a.mid")
    assert np.allclose(read_midi_notes(tmp_path / "a.mid"), [[.5, .25, 60, 70]])


def test_match_agrees_with_performance_midi(processed):
    """Pitch, onset and velocity parsed from .match agree with the ASAP MIDI files."""
    idx = pd.read_csv(processed / "data/processed/score_index.csv")
    root = next((processed / "data/raw/asap").glob("asap*"))
    for r in idx.iloc[::60].itertuples():
        d, _ = parse_match(root / r.match_file)
        n = read_midi_notes(root / r.midi_performance)
        have = {(int(p), round(o, 2)): int(v) for o, _, p, v in n}
        hit = sum(any(have.get((p, round(o + e, 2))) == v for e in (0, .01, -.01))
                  for p, o, v in zip(d.pitch, d.p_on, d.vel))
        assert hit / len(d) > .99, (r.match_file, hit / len(d))
