# Model cards

Two models are included. **Use the dynamics model** if you have sheet music.

# 1. Dynamics model

`models/dynamics_trees_s0.joblib`: gradient-boosted trees (scikit-learn 1.6.1), seed 0, chosen in advance.
A joblib file can run code when loaded, so only load copies you trust.

- **Input:** a MusicXML piano score. **Output:** a loudness (MIDI velocity) offset for each note. It does not change timing.
- **It reads:** pitch, rhythm, metre, chord role, neighbouring notes, dynamics, hairpins, accents, articulation, rit. and tempo words, and a tempo you give.
- **Trained on:** 290 performances, 777,401 notes, from MAESTRO aligned to scores by (n)ASAP.
- **On 60 unseen performances:** velocity error 10.12 against 13.15 for flat dynamics (23% lower), correlation 0.61. With no written dynamics in the
  score the gain is 14%.
- **Limits:** no listening test; cautious (62% of a pianist's variation); one average loudness per piece is supplied by the user; repeats are not
  unfolded; classical piano only; performers are not separated between training and test.
- **Licence:** non-commercial, share-alike, because of the training data.

# 2. GrooveTransformer (score track, seed 0)

`models/groove_transformer_score_s0.pt`. Seed 0 was chosen in advance, not because it scored best.

## What it does

For each note of a quantised piano piece, it predicts a timing offset (seconds) and a velocity offset (MIDI units).

- **Inputs:** position within the beat, score duration, one tempo for the piece, pitch class, octave. It sees the current note and
  up to 31 earlier ones.
- **Architecture:** causal transformer, width 128, 3 layers, 4 heads, 613,710 parameters.
- **Training data:** 290 MAESTRO performances aligned to scores by (n)ASAP, 777,401 notes, 43 composition groups.
- **Training:** L1 loss, AdamW, early stopping on validation. No hyperparameter search.

## Performance on unseen compositions

| | No humanisation | This model (5 seeds) |
|---|---|---|
| Timing MAE | 44.02 ms | 43.99 ± 0.06 ms |
| Timing correlation | 0 | 0.08 |
| Velocity MAE | 13.15 | 12.28 ± 0.14 |
| Velocity correlation | 0 | 0.37 |

The timing offsets are **not** a meaningful prediction of human timing. The velocity offsets carry some real information, mostly
from pitch. A 65,678-parameter LSTM does equally well.

## Intended use

Research, teaching, and a starting point for editing classical piano MIDI. Listen to the result before using it.

## Not suitable for

- Commercial use: the training data are CC BY-NC-SA 4.0.
- Claims that output is indistinguishable from a human. No listening test has been run.
- Drums, other instruments, or styles such as jazz, pop or hip-hop. None were tested.
- Imitating a particular performer.

## Limitations

- **Muted output:** L1 training favours safe averages. Predictions vary 8% as much as real timing and 57% as much as real velocity.
- **No tempo shaping:** targets are deviations from a smooth tempo curve, so rubato is outside its scope.
- **Dynamics are relative** to one overall level per piece; it does not plan crescendos.
- **Same performers** may appear in training and test. Only compositions are separated.
- **Small test set:** 13 composition groups. Results vary by piece, which the intervals reflect.
- **Alignment noise:** some "deviations" are rolled chords or alignment errors rather than expression.
- **Bias:** competition performances of mostly 18th- to early 20th-century European repertoire.

## Ethics

The model is trained on the work of competition pianists, whose playing was recorded for other purposes. Present it as an
editing aid, credit the datasets, and do not present its output as a human performance.
