"""Humanise a quantised piano MIDI file: python scripts/humanize.py in.mid out.mid"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from groove.humanize import Humanizer, humanize_midi  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("input")
ap.add_argument("output")
ap.add_argument("--checkpoint", default=str(ROOT / "models/groove_transformer_score_s0.pt"))
ap.add_argument("--timing", type=float, default=1.0, help="scale for timing offsets")
ap.add_argument("--dynamics", type=float, default=1.0, help="scale for velocity offsets")
a = ap.parse_args()
if Path(a.input).resolve() == Path(a.output).resolve():
    ap.error("output must differ from input")
print(humanize_midi(a.input, a.output, Humanizer(a.checkpoint), a.timing, a.dynamics), "notes written to", a.output)
