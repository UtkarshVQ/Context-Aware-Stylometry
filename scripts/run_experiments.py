"""Run (and resume) the experiment list. One JSON per run in results/runs."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from groove.engine import Config, Runner, Store  # noqa: E402

GRIDF = ("phi", "log_dur", "vel_ctx")


def suite(name):
    C, out = Config, []
    if name == "score_main":
        for s in range(5):
            out += [C("transformer", seed=s), C("lstm", model="lstm", seed=s)]
    elif name == "score_ablations":
        ab = {
            "no_beat_position": dict(feats=("log_dur", "log_spb")),
            "no_duration": dict(feats=("phi", "log_spb")),
            "no_tempo": dict(feats=("phi", "log_dur")),
            "no_pitch": dict(use_pitch=False),
            "no_position_encoding": dict(use_pos=False),
            "context_1": dict(ctx=1), "context_8": dict(ctx=8), "context_128": dict(ctx=128),
            "bidirectional": dict(causal=False),
            "timing_loss_only": dict(loss_weights=(1.0, 0.0)),
            "velocity_loss_only": dict(loss_weights=(0.0, 1.0)),
            "plus_note_spacing": dict(feats=("phi", "log_dur", "log_spb", "ioi")),
            "plus_played_velocity_history": dict(feats=("phi", "log_dur", "log_spb", "vel_hist")),
        }
        for s in range(3):
            out += [C(k, seed=s, **v) for k, v in ab.items()]
    elif name == "score_checks":
        for s in range(3):
            out.append(C("LEAKY_random_windows", seed=s, random_windows=True))
            for tag in ("_narrow", "_wide"):
                out.append(C("curve" + tag, seed=s, data_tag=tag))
        for sp in (1, 2, 3):
            for s in range(2):
                out += [C(f"transformer_split{sp}", seed=s, split_seed=sp),
                        C(f"lstm_split{sp}", model="lstm", seed=s, split_seed=sp)]
    elif name == "grid_main":
        for s in range(5):
            out += [C("grid_transformer", "grid", seed=s), C("grid_lstm", "grid", model="lstm", seed=s)]
    elif name == "grid_leaks":
        for s in range(3):
            out += [C("grid_LEAKY_raw_phi", "grid", seed=s, feats=("phi_raw", "log_dur", "vel_ctx"), epochs=10),
                    C("grid_LEAKY_centred_velocity", "grid", seed=s, feats=("phi", "log_dur", "vel_ctx_leaky"),
                      targets=("dt", "dv_leaky"), epochs=10)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suites", nargs="+")
    a = ap.parse_args()
    rd = ROOT / "results/runs"
    rd.mkdir(parents=True, exist_ok=True)
    (ROOT / "runs").mkdir(exist_ok=True)
    cache = {}
    for c in [c for n in a.suites for c in suite(n)]:
        f = rd / f"{c.name}_s{c.seed}.json"
        if f.exists():
            continue
        k = (c.track, c.data_tag, c.split_seed, c.feats, c.targets)
        if k not in cache:
            cache.clear()
            cache[k] = Store(c)
        m, out, pr = Runner(c, cache[k]).fit()
        if c.name in ("transformer", "lstm", "grid_transformer", "grid_lstm"):
            r = Runner(c, cache[k])
            torch.save({"config": out["config"], "stats": {n: v.tolist() for n, v in r.stats.items()},
                        "state": {n: v.cpu() for n, v in m.state_dict().items()}}, ROOT / f"runs/{c.name}_s{c.seed}.pt")
            np.save(ROOT / f"runs/{c.name}_s{c.seed}_test.npy", pr["test"][1])
        f.write_text(json.dumps(out, indent=1))
        t = out["test"]
        print(f"{c.name} s{c.seed} ep{out['best_epoch']}/{out['epochs_run']} dt {t['timing_mae']:.3f}ms r {t['timing_r']:.3f} "
              f"dv {t['velocity_mae']:.3f} r {t['velocity_r']:.3f} {out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
