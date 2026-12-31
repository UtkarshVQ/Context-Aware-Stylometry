# GrooveTransformer rebuild

Can a small neural network add human-like timing and dynamics to mechanical piano MIDI? This project rebuilds a
course report in PyTorch, using MAESTRO, and tests it on pieces the models never saw.

**Short answer:** on held-out pieces the model predicts some of a pianist's note-to-note loudness, and almost none of their
note-to-note timing.

![Change in error against no humanisation](results/figures/score_main.png)

| Method (60 test performances, 166,673 notes) | Timing MAE (ms) | Velocity MAE (MIDI units) |
|---|---|---|
| No humanisation | 44.02 | 13.15 |
| Average offset, global | 44.02 | 13.15 |
| Average offset by beat position | 44.25 | 13.25 |
| Small LSTM, 65,678 parameters | 44.07 ± 0.04 | 12.27 ± 0.17 |
| GrooveTransformer, 613,710 parameters | 43.99 ± 0.06 | 12.28 ± 0.14 |

± is the SD over 5 seeds. All tables: [results/TABLES.md](results/TABLES.md). Full discussion:
[docs/REPORT.md](docs/REPORT.md).

- **Timing:** no reliable gain over doing nothing (difference -0.02 ms, 95% interval -0.21 to 0.12).
- **Velocity:** 0.87 units better than doing nothing (interval 0.21 to 1.70). The transformer does not beat the LSTM here.
- **The original 7.55 ms** was measured on rounding error against an arbitrary clock, where doing nothing scores 7.8 ms.
  On a reconstruction of that target the transformer scores 7.07 ms and does beat the LSTM (7.38), but a control shows it is
  learning the clock, not expression.

- **Follow-up (validation pieces only):** pianists agree with each other on timing far more than this model captures. Adding the
  score's dynamics and tempo markings roughly doubled the velocity gain, from 10% to 22%
  ([details](docs/REPORT.md#follow-up-how-much-is-there-to-predict-exploratory)).

## Listen

- Before, after and human: [audio/samples/](audio/samples/)
- Blind test: open `listening/index.html` in a browser. To run it with other people, share the `listening` folder
  **without `answer_key.json`**. Then unblind the files they send back:

  `python scripts/analyze_listening.py "ratings_*.json"`

No listening test has been run yet, so nothing here shows how the output sounds to people.

## Humanise a MIDI file

```
python scripts/humanize.py quantised.mid humanised.mid --timing 1.0 --dynamics 1.0
```

## Reproduce

Tested on Windows 11, Python 3.11 and an RTX 3060 Ti (8 GB). Commands use the Windows venv path.

```
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe --index-strategy unsafe-best-match -r requirements.txt
```

Download and unpack into `data/raw/`:

| Folder | Source | SHA-256 of the archive |
|---|---|---|
| `maestro/` | [MAESTRO v3.0.0 MIDI](https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip) | `70470ee2...dde12c` |
| `asap/` | [(n)ASAP, commit 4097b45](https://codeload.github.com/CPJKU/asap-dataset/zip/4097b45757bed854818cf87e77b92323ebf90615) | `c34abb5c...bd1193` |
| `sf/` (audio only) | [Salamander Grand Piano SF2](https://freepats.zenvoid.org/Piano/acoustic-grand-piano.html) | |

```
python scripts/prepare.py                 # parse, group compositions, split (about 1 minute)
python scripts/run_experiments.py score_main score_ablations score_checks grid_main grid_leaks
python scripts/clock_shift_control.py
python scripts/analyze.py                 # tables and figures
python scripts/export_r.py                # CSVs for analysis/timing_eda.Rmd
python scripts/make_audio.py              # new clips and a new answer key
python -m pytest -q
```

Training took 3.8 GPU-hours for 87 runs, with at most 1605 MB of GPU memory. Finished runs are skipped, so it can be
stopped and restarted.

## Layout

| Path | Contents |
|---|---|
| `docs/PAPER_AUDIT.md` | what the original specifies, what is missing, errors, leakage risks |
| `docs/PROTOCOL.md` | choices fixed before training, and one dated amendment |
| `docs/REPORT.md` | results and why they differ from the original |
| `MODEL_CARD.md` | intended use, limits, licence |
| `groove/`, `scripts/`, `tests/` | code |
| `results/` | one JSON per run, tables, figures, split assignments |
| `analysis/timing_eda.Rmd` | R notebook (not yet run: R was not available) |
| `docs/original/` | the original report |

## Licences

MAESTRO and (n)ASAP are CC BY-NC-SA 4.0, so treat the model, clips and derived data as **non-commercial, share-alike**. The piano
sound is Salamander Grand Piano by Alexander Holm (CC BY 3.0), packaged by FreePats.
