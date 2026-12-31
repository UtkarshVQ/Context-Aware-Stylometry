"""Give a MusicXML piano score believable dynamics: python scripts/perform_score.py score.musicxml out.mid

Timing stays exactly as written; only loudness is predicted. Repeats are not unfolded.
"""
import argparse, sys
from pathlib import Path
import joblib, numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from groove.dynamics import tree_inputs
from groove.perform import perform

ap = argparse.ArgumentParser()
ap.add_argument("score"); ap.add_argument("output")
ap.add_argument("--bpm", type=float, default=90, help="written beats per minute")
ap.add_argument("--loudness", type=float, default=64, help="average MIDI velocity")
ap.add_argument("--strength", type=float, default=1.0, help="0 = flat, 1 = as predicted, above 1 = exaggerated")
a = ap.parse_args()
if a.bpm <= 0: ap.error("--bpm must be positive")
if not a.score.lower().endswith((".xml", ".musicxml")): ap.error("needs an uncompressed .musicxml or .xml score")
model = joblib.load(ROOT / "models/dynamics_trees_s0.joblib")


def predict(f):
    d = {k: f[k].to_numpy() for k in f}
    d["offsets"] = np.array([0, len(f)])
    return model.predict(tree_inputs(d))


print(perform(a.score, a.output, predict, a.bpm, a.loudness, a.strength), "notes written to", a.output)
