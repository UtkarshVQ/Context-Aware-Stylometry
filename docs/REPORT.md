# How much of a pianist's expression can be predicted from the score?

## Summary

1. **The original 7.55 ms timing result is not evidence of human timing.** Its target is rounding error on an arbitrary clock, where doing
   nothing scores 7.8 ms.
2. **Pianists agree with each other a lot.** The average of other pianists cuts velocity error by 50%, timing error by 31% and tempo error by 59%.
3. **The model captures part of the loudness and almost no timing.** On held-out pieces velocity error falls from 13.15 to 12.28 MIDI units
   (difference 0.87, 95% interval 0.21 to 1.70). Timing is 43.99 against 44.02 ms (difference -0.02, interval -0.21 to 0.12).
4. **The transformer did not beat a small LSTM** on this task, despite nine times the parameters. It did on the reconstruction of the
   original target: 7.07 against 7.38 ms, and 7.67 against 8.19 velocity units.
5. **The split decides the headline.** Shuffling windows across pieces makes the same model look far better.

The question in the title was chosen after the main results were known. The test-set numbers were fixed before that and have not changed.

## How much is there to predict?

![Model against other pianists](../results/figures/pianist_gap.png)

Each performance was predicted from the average of at least two other pianists playing the same piece
([script](../scripts/pianist_agreement.py)). This part is exploratory and uses only training and validation pieces.

| Error reduction against doing nothing (95% interval) | Main model, seed 0 | Other pianists |
|---|---|---|
| Velocity | 14% (7 to 16) | 50% (37 to 54) |
| Note timing | 0.7% (0.2 to 2.7) | 31% (14 to 36) |
| Tempo per beat | not modelled | 59% (29 to 65) |

These are 9 validation pieces, 40 performances and only 7 composition groups, so the intervals are wide. The 41 training pieces with enough
pianists give similar agreement (44%, 30% and 63%). The agreement is not an accident of the method: pairing each note with the
wrong note removes it, no two recordings are near-duplicates, and it remains (r = 0.60) when deviations over 100 ms are dropped.

Other pianists know the piece and its performance tradition. Their agreement is a reference point, not a guaranteed target for
a model that sees only the score.

## Held-out results

![Main result](../results/figures/score_main.png)

Intervals resample the 13 test composition groups. Every table is in [TABLES.md](../results/TABLES.md).

## Why the numbers differ from the original

| | Original | Here, same kind of target | Here, score-aligned target |
|---|---|---|---|
| Timing MAE, model | 7.55 ms | 7.07 ± 0.01 ms | 43.99 ± 0.06 ms |
| Timing MAE, doing nothing | not reported (7.81 implied) | 7.82 ms | 44.02 ms |
| Timing correlation | 0.026 | 0.366 ± 0.002 | 0.076 ± 0.006 |
| Velocity MAE, model | 10.35 | 7.67 ± 0.02 | 12.28 ± 0.14 |
| Velocity MAE, doing nothing | not reported | 11.02 | 13.15 |
| Data | 8 files | all 1,276 files | 421 aligned performances |

These columns should not be ranked against each other. They measure different things:

- **Timing, 7.55 against 44 ms.** The original target cannot exceed 15.6 ms, because it is the distance to the nearest line of a
  31.25 ms grid. The score target measures real distance from a smooth tempo, which is often larger.
- **Velocity.** The grid track measures loudness against the average of the notes just played, which already follows the phrase. The
  score track uses one average for the whole performance, because quantised MIDI has no played loudness to follow.
- **The original is not exactly reproducible.** Its files, split, grid and code are not given. The grid track is a reconstruction that
  matches its statistics (SD 9.03 against 9.00 ms, and its flat histogram).

![The two timing targets](../results/figures/targets.png)

### The grid model learned the clock

On the reconstructed target the transformer beats doing nothing, by 0.75 ms. That is not evidence of learning
expression. As a control, every test onset was shifted by a constant. That changes nothing in the music, only where the clock lines fall.

| Shift | Average change in the target | Model MAE | Doing nothing |
|---|---|---|---|
| 0 ms | 0 ms | 7.06 ms | 7.81 ms |
| 5 ms | 8.1 ms | 7.04 ms | 7.81 ms |
| 10 ms | 13.5 ms | 7.02 ms | 7.81 ms |
| 15.6 ms | 15.6 ms | 7.05 ms | 7.81 ms |

The answers change almost completely and the score does not. The model is inferring where onsets sit between grid lines, probably
from regular rhythms and from chords split across two lines. (One in five test files, seed 0.)

![Grid track](../results/figures/grid_main.png)

The transformer's lead over the LSTM here comes with a caveat: the best epoch was at or near the 50-epoch limit in nearly every
grid run, and one LSTM seed lagged (7.71 ms), so longer training could change the gap.

## Leakage, measured

| Setup | Timing MAE (ms) | Its "doing nothing" | Velocity MAE | Its "doing nothing" |
|---|---|---|---|---|
| Score track, split by composition | 43.99 | 44.02 | 12.28 | 13.15 |
| Score track, **windows shuffled** | 30.30 | 34.41 | 8.48 | 13.06 |
| Grid track, clean | 7.07 | 7.82 | 7.67 | 11.02 |
| Grid track, **notes in played order** (1 seed) | 6.83 | 7.82 | 7.67 | 11.02 |
| Grid track, **exact beat position as input** | 3.27 | 7.82 | 8.46 | 11.02 |
| Grid track, **velocity average includes the note** | 7.29 | 7.82 | 7.00 | 9.62 |

With shuffled windows, other passages and other performances of a test piece are in training, and velocity error appears to drop 35% instead of 7%.
The original does not say how it split its data, so whether this affected it is unknown.

Giving the exact beat position more than halves the timing error, because the rounding error can be worked out from it. Including the note in its own
velocity average did **not** show a clear advantage: 27% below its own "doing nothing", against 30% for the clean run. That change
makes the target itself smaller, so raw errors look better without better prediction. The last two rows were trained for 10 epochs,
not 50, so they may understate what those leaks can do.

The played-order leak was a mistake in this rebuild. It was found because the first result was implausibly good, then fixed and kept as
an example ([PROTOCOL.md](PROTOCOL.md)).

## Ablations

![Ablations](../results/figures/ablations.png)

Three seeds each, so differences under about 0.2 velocity units are within noise.

- **Pitch matters most.** Without it, velocity MAE is 0.85 worse, which removes almost all of the gain.
- **Context helps a little.** Seeing only the current note costs 0.27. Going from 8 to 32 or 128 notes brings no clear gain.
- **Beat position, duration, tempo and position encoding** show no benefit. Removing the first three was slightly better on velocity.
- **Seeing future notes** (bidirectional) did not help.
- **Played velocity history** cuts velocity MAE by 2.79, the largest effect. It needs a real performance as input, so it is
  not available when humanising quantised MIDI. It suggests that following the phrase matters more than the local score.
- **Nothing improved timing** by more than 0.1 ms. (Training on velocity alone leaves the timing output untrained, so it gets worse.)

## Robustness

**Other composition splits** (2 seeds each):

| Split | Timing: none / LSTM / transformer | Velocity: none / LSTM / transformer |
|---|---|---|
| 0 (main) | 44.02 / 44.07 / 43.99 | 13.15 / 12.27 / 12.28 |
| 1 | 37.06 / 37.01 / 36.97 | 13.41 / 12.58 / 12.22 |
| 2 | 40.14 / 40.00 / 40.00 | 13.35 / 12.44 / 12.35 |
| 3 | 36.54 / 36.07 / 36.35 | 13.57 / 12.28 / 12.21 |

The velocity gain repeats in every split. The best timing gain is 1.3% (LSTM, split 3).

**Width of the tempo curve.** A narrower or wider curve moves the size of the timing target a lot but not the conclusion:

| Half width | None | Transformer |
|---|---|---|
| 0.75 s | 29.11 | 29.11 ± 0.03 |
| 1.5 s (main) | 44.02 | 43.99 |
| 3 s | 66.75 | 66.78 ± 0.09 |

## Pilot: does richer score information help? (exploratory)

Added on 2026-12-31, after the main results. It uses only training and validation pieces; the test set was not scored.

**Richer score information helps loudness a lot, and timing and tempo little** ([script](../scripts/pilot_score_context.py); 3 seeds, all 71 validation performances).

| Model inputs | Velocity gain | Timing gain (r) | Tempo gain (r) |
|---|---|---|---|
| Original inputs | 10.2 ± 1.7% | 0.6 ± 0.2% (0.08) | 3.3 ± 0.6% (0.28) |
| + bar position, chord role, neighbours, past and future | 13.8 ± 0.9% | 1.3 ± 0.3% (0.20) | -2.2 ± 2.0% (0.30) |
| + dynamics, hairpins, rit. and tempo words | 21.8 ± 1.5% | 1.4 ± 0.3% (0.24) | -0.7 ± 1.4% (0.33) |

These models hold back 15% of the training groups for early stopping and also learn tempo, so the first row differs from the main model.
The arms also differ in context length and direction, so the second row does not isolate the features. Validation results
need one confirmation on the test set, with the design fixed beforehand.

## Limits of this study

- MAE rewards safe averages, and there are many valid ways to play a piece. A model could sound human and score badly here, or the
  reverse. **The blind listening test is built but has not been run.**
- The features follow the original. Phrase marks, dynamics, articulation and chord or melody role are not used, so this does not show
  that timing is unpredictable in general.
- Compositions are separated between splits; performers are not.
- The grouping is cautious and sometimes joins different pieces that share figuration.
- Aligned scores cover only part of MAESTRO, 80% of them Bach, Chopin or Beethoven.

## Next steps, in order of likely value

1. Confirm the score-markings model on the test set once, with its design fixed first, then run the listening test on it.
2. Predict a distribution and sample from it, instead of a single average.
3. Model tempo with more pieces; the pilot suggests 43 training groups are too few, though that is untested.
4. Hold out performers as well as pieces.
