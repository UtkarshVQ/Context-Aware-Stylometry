"""Clips for the dynamics model: the blind listening test, and named before / after / human samples.

Every version of an excerpt uses the pianist's own timing, durations and pedal, so only loudness differs.
Excerpts come from make_audio.py, which drew them at random before this model existed.
"""
import json
import secrets
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import tinysoundfont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_audio import ROOT, SECONDS, SR, pedal_events, render  # noqa: E402
from groove.dynamics import load  # noqa: E402

# condition: (array in dynamics_test_preds.npz, label shown after the test)
CONDITIONS = {"flat": ("none", "Flat: every note equally loud"), "lookup": ("marking_octave", "Simple lookup: written marking and pitch range"),
              "first_model": ("original_transformer", "First model: transformer without the written markings"),
              "new_model": ("trees", "New model: boosted trees that read the score"), "human": (None, "The pianist")}
SAMPLES = {"flat": "1_before_flat", "new_model": "2_after_predicted_dynamics", "human": "3_human_dynamics"}


def main():
    a, d, perf = load()
    z = np.load(ROOT / "runs/dynamics_test_preds.npz")
    dv = {"human": a["dv"]}
    for c, (k, _) in CONDITIONS.items():
        if k:
            dv[c] = np.full(len(perf), np.nan)
            dv[c][z["te"]] = z[k]
    clips, samples = ROOT / "listening/clips", ROOT / "audio/dynamics"
    shutil.rmtree(clips, ignore_errors=True)
    for p in (clips, samples):
        p.mkdir(parents=True, exist_ok=True)
    synth = tinysoundfont.Synth(samplerate=SR, gain=-6)
    sfid = synth.sfload(str(next((ROOT / "data/raw/sf").rglob("*.sf2"))))
    asap = next((ROOT / "data/raw/asap").glob("asap*"))
    trials, key = [], {}
    excerpts = json.loads((ROOT / "results/listening_excerpts.json").read_text())
    for e in excerpts:
        p = int(np.flatnonzero(d.midi_performance == e["performance"])[0])
        i, t0 = np.flatnonzero(perf == p), e["start_s"]
        j = i[(a["p_on"][i] >= t0) & (a["p_on"][i] < t0 + SECONDS)]
        ped, ids = pedal_events(asap / d.midi_performance[p]), []
        for c in CONDITIONS:
            assert np.isfinite(dv[c][j]).all()
            x = render(synth, sfid, a["p_on"][j], (a["p_off"] - a["p_on"])[j], a["pitch"][j], d.mean_vel[p] + dv[c][j], ped, t0)
            x = np.clip(x * .06 / np.sqrt((x ** 2).mean()), -1, 1)      # equal loudness, so volume gives nothing away
            cid = secrets.token_hex(6)
            out = [clips / f"{cid}.mp3"] + ([samples / f"excerpt{e['trial']}_{SAMPLES[c]}.mp3"] if e["trial"] <= 3 and c in SAMPLES else [])
            for f in out:
                sf.write(f, x, SR, format="MP3", subtype="MPEG_LAYER_III")
            ids.append(cid)
            key[cid] = {"trial": e["trial"], "condition": c}
        trials.append({"trial": e["trial"], "clips": sorted(ids)})
        print(e["piece"], len(j), "notes; r with the pianist", {c: round(float(np.corrcoef(dv[c][j], a["dv"][j])[0, 1]), 2) for c in CONDITIONS if c not in ("flat", "human")}, flush=True)
    m = json.loads((ROOT / "results/dynamics_test.json").read_text())
    reveal = {"clips": key, "pieces": {e["trial"]: e["piece"] for e in excerpts}, "labels": {c: v[1] for c, v in CONDITIONS.items()},
              "error": {c: round(m["methods"][k]["mae"], 2) if k else 0 for c, (k, _) in CONDITIONS.items()},
              "performances": m["performances"]}
    (ROOT / "listening/trials.js").write_text("window.TRIALS = " + json.dumps(trials) + ";\n")
    (ROOT / "listening/reveal.js").write_text("window.REVEAL = " + json.dumps(reveal, indent=1) + ";\n")


if __name__ == "__main__":
    main()
