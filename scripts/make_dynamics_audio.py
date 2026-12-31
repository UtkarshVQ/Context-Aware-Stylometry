"""Before / after / human clips for the dynamics model, on the first three listening-test excerpts.

All versions use the pianist's own timing, durations and pedal, so only loudness differs.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, tinysoundfont
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_audio import ROOT, SECONDS, SR, pedal_events, render
from groove.dynamics import load

a, d, perf = load()
z = np.load(ROOT / "runs/dynamics_test_preds.npz")
full = np.full(len(perf), np.nan); full[z["te"]] = z["trees"]
out = ROOT / "audio/dynamics"; out.mkdir(parents=True, exist_ok=True)
synth = tinysoundfont.Synth(samplerate=SR, gain=-6)
sfid = synth.sfload(str(next((ROOT / "data/raw/sf").rglob("*.sf2"))))
asap = next((ROOT / "data/raw/asap").glob("asap*"))
for e in json.loads((ROOT / "listening/answer_key.json").read_text())["excerpts"][:3]:
    p = int(np.flatnonzero(d.midi_performance == e["performance"])[0])
    i = np.flatnonzero(perf == p); t0 = e["start_s"]
    j = i[(a["p_on"][i] >= t0) & (a["p_on"][i] < t0 + SECONDS)]
    ped = pedal_events(asap / d.midi_performance[p])
    for name, dv in (("1_before_flat", np.zeros(len(j))), ("2_after_predicted_dynamics", full[j]), ("3_human_dynamics", a["dv"][j])):
        assert np.isfinite(dv).all()
        x = render(synth, sfid, a["p_on"][j], (a["p_off"] - a["p_on"])[j], a["pitch"][j], d.mean_vel[p] + dv, ped, t0)
        sf.write(out / f"excerpt{e['trial']}_{name}.mp3", np.clip(x * .06 / np.sqrt((x ** 2).mean()), -1, 1), SR, format="MP3", subtype="MPEG_LAYER_III")
    print(e["piece"], len(j), "notes; r with the pianist", round(np.corrcoef(full[j], a["dv"][j])[0, 1], 2))
