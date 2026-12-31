# How much of a pianist's expression can be predicted from the score?

Two pianists playing the same piece never sound identical, but they are not random either. This project measures how much
of their loudness and timing is shared, how much of that a neural network can predict from the written notes, and how easily
such a result can go wrong.

It began as a check of my own course report, which claimed a timing error of 7.55 ms. **That number turned out to be meaningless**,
and finding out why led to a better question.

![Model against other pianists](results/figures/pianist_gap.png)

## What I found

1. **My earlier timing result was an artefact.** It measured each note's distance to an arbitrary 31 ms clock grid. Leaving every note
   alone scores 7.8 ms on that measure. Shifting the clock changes every "right answer" but none of the music, and the model scores the same.
2. **Expression is far from random.** The average of other pianists cuts loudness error by 50% and timing error by 31% on the same piece.
3. **From pitch, rhythm and one tempo, a model gets part of the loudness and almost none of the timing.** On pieces it never saw,
   it cuts loudness error by 7% and timing error by 0.1%, which is indistinguishable from zero. A small LSTM does as well as the transformer.
4. **Careless data splitting would have hidden this.** Mixing passages of the same pieces across training and test inflates the
   loudness gain from 7% to 35%.

Findings 1, 3 and 4 use held-out test pieces. Finding 2 and the chart use validation pieces with three or more pianists, where the
model's gains are 14% and 0.7%.

## Test results

| Method (60 test performances, 166,673 notes) | Timing MAE (ms) | Velocity MAE (MIDI units) |
|---|---|---|
| No humanisation | 44.02 | 13.15 |
| Average offset, global | 44.02 | 13.15 |
| Average offset by beat position | 44.25 | 13.25 |
| Median by position and octave | 44.02 | 12.74 |
| Small LSTM, 65,678 parameters | 44.07 ± 0.04 | 12.27 ± 0.17 |
| GrooveTransformer, 613,710 parameters | 43.99 ± 0.06 | 12.28 ± 0.14 |

MAE is the average error. ± is the SD over 5 seeds. The transformer's velocity gain is 0.87 units (95% interval 0.21 to 1.70); its
timing gain is 0.02 ms (interval -0.12 to 0.21).

More: [full report](docs/REPORT.md), [audit of the original](docs/PAPER_AUDIT.md), [all tables](results/TABLES.md).

**In progress:** a dynamics model that also reads the score's own markings (*p*, *f*, crescendo). In a validation pilot this raised the
loudness gain from 10% to 22%. It has not been scored on the test pieces yet.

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
uv venv --python 3.11 --python-preference only-managed .venv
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
python scripts/pianist_agreement.py       # how much pianists agree
python scripts/pilot_score_context.py     # score-markings pilot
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
