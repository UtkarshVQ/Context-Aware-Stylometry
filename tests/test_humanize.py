import mido
import numpy as np
import pytest
import torch

from groove.engine import Config, Runner, Store
from groove.humanize import Humanizer, humanize_midi
from groove.model import GrooveTransformer


@pytest.fixture
def ckpt(tmp_path):
    from dataclasses import asdict
    torch.manual_seed(0)
    c = Config("t")
    torch.save({"config": asdict(c), "state": GrooveTransformer().state_dict(),
                "stats": dict(xm=[.4, -.5, -.6], xs=[.3, .8, .4], ym=[0., 0.], ys=[.06, 15.])}, tmp_path / "m.pt")
    return tmp_path / "m.pt"


def notes(path):
    out, t = [], 0
    for m in mido.MidiFile(path).tracks[0]:
        t += m.time
        if m.type == "note_on" and m.velocity:
            out.append((t, m.note, m.velocity))
    return out


def test_midi_round_trip(tmp_path, ckpt):
    m = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=600000), mido.Message("control_change", control=64, value=9)])
    for i in range(80):
        tr += [mido.Message("note_on", note=60 + i % 3, velocity=64), mido.Message("note_off", note=60 + i % 3, time=240)]
    m.tracks.append(tr)
    m.save(tmp_path / "a.mid")
    h = Humanizer(ckpt)
    assert humanize_midi(tmp_path / "a.mid", tmp_path / "b.mid", h) == 80
    a, b = notes(tmp_path / "a.mid"), notes(tmp_path / "b.mid")
    assert sorted(x[1] for x in a) == sorted(x[1] for x in b) and a != b
    assert all(1 <= v <= 127 for *_, v in b)
    kinds = [x.type for x in mido.MidiFile(tmp_path / "b.mid").tracks[0]]
    assert kinds.count("control_change") == 1 and kinds.count("note_off") == 80
    humanize_midi(tmp_path / "a.mid", tmp_path / "c.mid", h, 0, 0)
    assert notes(tmp_path / "c.mid") == a          # zero strength changes nothing


def test_inference_matches_evaluation(processed):
    """Saved test predictions equal those from the standalone inference path."""
    ck = processed / "runs/transformer_s0.pt"
    if not ck.exists():
        pytest.skip("no trained checkpoint")
    s = Store(Config("transformer"))
    te = s.notes("test")
    p = s.perf[te[0]]
    a, b = s.off[p], s.off[p + 1]
    q = Humanizer(ck)({f: s.a[f][a:b] for f in s.a if f != "offsets"}, s.pitch[a:b])
    ref = np.load(processed / "runs/transformer_s0_test.npy")[:b - a]
    assert np.abs(q[:, 0] - ref[:, 0]).max() < 2e-3 and np.abs(q[:, 1] - ref[:, 1]).max() < .5
