import mido
import numpy as np
import pandas as pd
import pytest

from groove.dynamics import folds, simple_baselines
from groove.musicxml import read_score
from groove.perform import perform, score_inputs
from groove.score_features import FEATS, align_bars, features

NOTE = "<note>{c}<pitch><step>{s}</step><octave>4</octave></pitch><duration>{d}</duration>{x}</note>"
DYN = "<direction><direction-type><dynamics><{}/></dynamics></direction-type></direction>"


@pytest.fixture
def score(tmp_path):
    n = lambda s, d=2, c="", x="": NOTE.format(s=s, d=d, c=c, x=x)
    bars = ["<attributes><divisions>2</divisions><time><beats>2</beats><beat-type>4</beat-type></time></attributes>" + DYN.format("p")
            + n("C") + n("D", x="<notations><articulations><staccato/></articulations></notations>"),
            DYN.format("f") + n("E") + n("G", c="<chord/>") + '<direction><direction-type><wedge type="diminuendo"/></direction-type></direction>' + n("F"),
            DYN.format("sfz") + n("C", 4, x='<tie type="start"/>') + "<backup><duration>4</duration></backup>" + n("A", 4),
            n("C", 4, x='<tie type="stop"/>')]
    xml = "<score-partwise><part id='P1'>" + "".join(f"<measure number='{i + 1}'>{b}</measure>" for i, b in enumerate(bars)) + "</part></score-partwise>"
    (tmp_path / "s.musicxml").write_text(xml)
    return tmp_path / "s.musicxml"


def test_reader_and_markings(score):
    N, E, M = read_score(score)
    assert len(N) == 7 and M.length.tolist() == [2, 2, 2, 2]
    assert N[N.pitch == 60].dur.tolist() == [1, 4]                       # the tie is one long note
    assert set(E.kind) == {"level", "sforz", "wedge"}
    n, f = score_inputs(score, 60)
    lev = dict(zip(zip(n.on, n.pitch), f.level))
    assert lev[0, 60] == -2 and lev[2, 64] == 1 == lev[4, 69]           # sfz is an accent, not a new level
    assert f.sforz[n.on == 4].all() and not f.sforz[n.on != 4].any()
    assert f.wedge[n.on == 3].tolist() == [-1] and f.wedge[n.on < 3].eq(0).all()
    assert f.stacc[n.pitch == 62].item() == 1 and f.istop[n.pitch == 64].item() == 0 and f.istop[n.pitch == 67].item() == 1
    assert set(FEATS) <= set(f)


def test_bars_follow_repeats_and_wrong_numbers():
    m = [[60, 64], [62, 65], [67, 71], [59, 72], [55, 77]]
    path = align_bars([m[i] for i in (0, 1, 2, 1, 2, 3, 4)], m, np.arange(7) + 30, np.arange(5))
    assert path.tolist() == [0, 1, 2, 1, 2, 3, 4]


def test_features_cannot_see_the_performance():
    import inspect
    assert set(inspect.signature(features).parameters) == {"on", "pitch", "dur", "attr", "bar_start", "bar_len", "events"}


def test_perform_keeps_time_and_varies_loudness(score, tmp_path):
    k = perform(score, tmp_path / "o.mid", lambda f: 10 * f.level, bpm=120, loudness=64)
    t, got = 0, []
    for m in mido.MidiFile(tmp_path / "o.mid").tracks[0]:
        t += m.time
        if m.type == "note_on":
            got.append((t, m.note, m.velocity))
    assert k == len(got) == 7 and got[0] == (0, 60, 44) and (960, 64, 74) in got


def test_command_line_tool(score, tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    run = lambda *a: subprocess.run([sys.executable, str(root / "scripts/perform_score.py"), str(score), *map(str, a)], capture_output=True, text=True)
    r = run(tmp_path / "o.mid")
    assert r.returncode == 0, r.stderr
    v = [m.velocity for m in mido.MidiFile(tmp_path / "o.mid").tracks[0] if m.type == "note_on"]
    assert len(v) == 7 and len(set(v)) > 1
    assert run(tmp_path / "f.mid", "--strength", 0).returncode == 0
    assert {m.velocity for m in mido.MidiFile(tmp_path / "f.mid").tracks[0] if m.type == "note_on"} == {64}


def test_folds_keep_groups_whole_and_balanced():
    g = np.repeat(np.arange(40), 3)
    f = folds(g, np.full(120, 100))
    assert set(f) == set(range(40)) and np.bincount([f[x] for x in g]).tolist() == [24] * 5


def test_baselines_never_read_held_out_targets(processed):
    from groove.dynamics import load
    try:
        a, d, perf = load()
    except FileNotFoundError:
        pytest.skip("run scripts/prepare_dynamics.py")
    tr = np.flatnonzero((d.split0 == "train").to_numpy()[perf])[:60000]
    te = np.flatnonzero((d.split0 == "test").to_numpy()[perf])[:2000]
    p = simple_baselines(a, tr, te, boost=False)
    a["dv"] = a["dv"].copy()
    a["dv"][te] = np.nan
    q = simple_baselines(a, tr, te, boost=False)
    assert all(np.array_equal(p[k], q[k]) for k in p)


def test_score_file_gives_the_training_features(processed):
    """The MusicXML path must build the same inputs as the training path (a piece without repeats)."""
    from groove.dynamics import load
    try:
        a, d, perf = load()
    except FileNotFoundError:
        pytest.skip("run scripts/prepare_dynamics.py")
    p = int(np.flatnonzero(d.folder == "Bach/Fugue/bwv_846")[0])
    i = np.flatnonzero(perf == p)
    n, f = score_inputs(next((processed / "data/raw/asap").iterdir()) / d.folder[p] / "xml_score.musicxml", 60)
    f["on"] = n.on
    m = pd.DataFrame({"on": np.round(a["s_on"][i].astype(float), 3), "pitch": a["pitch"][i], **{k: a[k][i] for k in FEATS}}).merge(f, on=["on", "pitch"], suffixes=("", "_x"))
    assert len(m) > .97 * len(i)
    for k in ("phi", "log_dur", "barpos", "height", "gnext", "istop", "stacc", "level"):
        assert (np.abs(m[k] - m[k + "_x"]) < .02).mean() > .95, k
