import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture(scope="module")
def piano(processed):
    f = next((processed / "data/raw/sf").rglob("*.sf2"), None)
    if f is None:
        pytest.skip("no soundfont")
    import tinysoundfont
    s = tinysoundfont.Synth(samplerate=44100, gain=-6)
    return s, s.sfload(str(f))


def test_render_timing_velocity_and_pedal(piano):
    from make_audio import SR, render
    one = lambda on, vel, ped=(): render(*piano, np.array([on]), np.array([.2]), [60], np.array([vel]), list(ped), 0.0)
    start = lambda x: np.flatnonzero(np.abs(x).max(1) > .1 * np.abs(x).max())[0] / SR
    a, b = one(1.0, 60), one(1.05, 60)
    assert a.shape == (15 * SR, 2)
    assert abs(start(b) - start(a) - .05) < .002
    e = lambda x, t: np.sqrt((x[int(t * SR):int((t + .5) * SR)] ** 2).mean())
    assert e(one(1.0, 100), 1) > 2 * e(a, 1)
    held = one(1.0, 60, [(0.5, 127), (4.0, 0)])
    assert e(held, 3) > 10 * e(a, 3) + 1e-4 and e(held, 6) < .1 * e(held, 3)


def test_listening_set_is_complete_and_blind(processed):
    d = processed / "listening"
    from analyze_listening import read_js
    from make_dynamics_audio import CONDITIONS
    key, trials = read_js(d / "reveal.js")["clips"], read_js(d / "trials.js")
    ids = [c for t in trials for c in t["clips"]]
    assert sorted(ids) == sorted(key) == sorted(p.stem for p in (d / "clips").glob("*.mp3"))
    for t in trials:
        assert sorted(key[c]["condition"] for c in t["clips"]) == sorted(CONDITIONS)
    page = (d / "index.html").read_text(encoding="utf-8") + (d / "trials.js").read_text()
    assert not any(w in page.lower() for w in ("transformer", "lookup", "boosted", "new_model"))
    assert '<script src="reveal.js"' not in page                  # loaded only after the last rating


def test_clips_have_equal_loudness_and_no_heavy_clipping(processed):
    import soundfile as sf
    x = [sf.read(p)[0] for p in (processed / "listening/clips").glob("*.mp3")]
    rms = np.array([np.sqrt((v ** 2).mean()) for v in x])
    assert rms.max() / rms.min() < 1.06
    assert max((np.abs(v) > .99).mean() for v in x) < 1e-4


def test_rating_analysis(tmp_path):
    from analyze_listening import summary, tidy
    conds = ["flat", "human", "new_model"]
    key = {f"c{t}{c}": {"trial": t, "condition": c} for t in (1, 2) for c in conds}
    for i in range(4):
        (tmp_path / f"{i}.json").write_text(json.dumps({"id": str(i), "experience": "some", "finished": "x", "trials": [
            {"trial": t, "ratings": {f"c{t}flat": 20 + i, f"c{t}human": 80 + i, f"c{t}new_model": 50 + i}} for t in (1, 2)]}))
    late = json.loads((tmp_path / "0.json").read_text()) | {"id": "late", "earlier_tests": 1}
    (tmp_path / "late.json").write_text(json.dumps(late))
    means, diffs = summary(tidy(sorted(tmp_path.glob("*.json")), key))
    assert means["human"][0] == 81.5 and diffs["new_model - flat"] == (30.0, [30.0, 30.0])
