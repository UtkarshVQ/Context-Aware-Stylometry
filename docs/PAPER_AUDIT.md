# Audit of the original report and R demo

Written before any model was trained. Numbers marked *checked* were recomputed for this rebuild.

## What the report specifies

| Item | Value |
|---|---|
| Data | MAESTRO v3.0.0, 8 unnamed files, 56,760 notes, 7,092 windows |
| Inputs per note | beat position φ in [0,1), ln(duration), local velocity average μ_v, pitch-class embedding (12), octave embedding (11) |
| Targets | timing deviation Δt from the nearest grid point; velocity residual Δv |
| Model | causal transformer, 613,710 trainable parameters |
| Training | AdamW, up to 50 epochs, mixed precision, best epoch 13, stopped at 23 (so patience 10) |
| Normalisation | z-scores; Δt mean -0.6 ms, SD 9.0 ms; μ_v mean 66.42, SD 13.04 |
| Results | timing MAE 7.55 ms, velocity MAE 10.35, Pearson r (Δt) 0.0257 |

## What is missing

- The 8 file names, the split method, and whether the reported figures are validation or test.
- Grid resolution, tempo source and how beats were found.
- Window length and stride, width/depth/heads, dropout, learning rate, batch size, loss and target weighting.
- The μ_v window (size, centred or past-only, whether it includes the current note) and the exact Δv formula.
- Any baseline, any repeat seed, any uncertainty estimate, any listening test.
- The Python code, checkpoint and `outputs/midi_eda_sample.csv`. The R demo cannot run without that CSV.

Inferences (*checked*, not proof): with one concatenated note list, length 32 and stride 8 give exactly
7,092 windows. Several layouts give exactly 613,710 parameters; one is width 128, 3 layers,
feed-forward 512, 32 positions, which also fits a 32-note window. The rebuild uses that layout.

## Errors

1. **The timing target is a rounding artefact.** MAESTRO MIDI has no beats or score: every sampled file
   has one nominal 120 BPM tempo that is unrelated to the music (*checked*). Snapping onsets to a 1/64-note
   grid on that clock (31.25 ms) leaves a uniform residual with SD 9.03 ms and mean about 0 (*checked* on
   195k notes), matching the report's 9.00 ms. Its "human micro-timing" is where notes fall
   relative to an arbitrary clock.
2. **The figure contradicts the text.** The report calls the distribution a "leptokurtic bell curve". Its own
   figure is flat between about ±15.6 ms: a uniform distribution, with excess kurtosis -1.2 (*checked*).
3. **7.55 ms is close to doing nothing.** Always predicting zero scores 7.81 ms on this target (*checked*).
4. **The JND argument does not hold.** The target never exceeds 15.6 ms, so even doing nothing averages
   7.8 ms and "passes". MAE below a detection threshold does not show that output is
   "perceptually indistinguishable" from a human; that needs a listening test. Repp (1998) also studied specific
   musical contexts, so a fixed 10-20 ms threshold should not be treated as universal.
5. **Pearson r = 0.026 is read backwards.** It means almost no linear relation between prediction and
   target. It is not evidence of learning complex context.
6. **The R audit is circular.** It multiplies z-scores by the logged σ and adds μ, so it must return
   -0.60 and 9.00 ms whatever the data are.
7. **The R plot can hide data.** `xlim(-40, 40)` drops values outside the range before estimating density.
8. **"Independent note rows"**: notes in one performance are strongly dependent, and overlapping
   windows repeat them.
9. **Unsupported product claims**: "professional", "real-time" and "single-click" are not tested. Classical
   piano cannot support claims about swing or neo-soul.

## Leakage risks

| Risk | Status in the report | Handling here |
|---|---|---|
| Same piece in train and test | split unstated; 8 files | whole composition groups are split |
| Overlapping windows (stride 8) split at random | likely if windows were shuffled; unstated | split first, window second; effect measured |
| Windows crossing files | the 7,092 count is consistent with it | windows never cross performances |
| φ computed from the performed onset | unstated; would encode Δt exactly | φ uses the snapped or score onset; effect measured |
| Notes listed in performed order within a grid cell | unstated; reveals the sign of Δt | notes sorted by snapped time, then pitch (this rebuild made the mistake first; see PROTOCOL.md) |
| μ_v including the current or future notes | unstated; reveals v | past-only on the grid track, absent from the score track; effect measured |
| Normalisation fitted on all data | "population-level parameters" | train split only |
| Best epoch chosen on the reported set | unstated | validation selects, test is scored once |
| Same performer in train and test | not mentioned | **not controlled**; see limitations in the README |

## Consequence for the rebuild

Two tracks are reported:

- **Grid track** follows the report's implied definition on all of MAESTRO. It shows what that target can and cannot teach.
- **Score track** (headline) uses the MAESTRO performances that (n)ASAP aligns note by note to scores. Only
  score information goes in, so the model could run on quantised MIDI.

MAESTRO alone cannot support the score track; that is why the (n)ASAP annotations are added.
