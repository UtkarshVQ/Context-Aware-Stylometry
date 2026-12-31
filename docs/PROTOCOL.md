# Protocol, fixed before training

- **Split:** 70/15/15 by note count over composition groups, split seed 0. Groups join performances sharing a
  composer+title, a composer+catalogue number, an (n)ASAP folder, or at least 20 twelve-note pitch shingles.
- **Score-track targets:** Δt = performed onset minus a local-linear tempo curve (tricube, half width 1.5 s at the
  median tempo). Δv = velocity minus that performance's mean velocity. The tempo curve and mean velocity are
  given to every method: the task is note-level detail, not overall tempo or loudness.
- **Exclusions:** performances marked non-robust by (n)ASAP, grace notes, notes over 0.5 s from the curve.
- **Score-track inputs:** φ, ln(score duration), one tempo per performance (replaces μ_v, which quantised MIDI
  does not have), pitch class, octave.
- **Grid-track inputs:** snapped φ, ln(performed duration), past-only μ_v (16 notes), pitch class, octave.
  Δv = velocity minus μ_v.
- **Models:** GrooveTransformer (613,710 parameters) and a one-layer LSTM (hidden 96). Same inputs, windows, loss and optimiser.
- **Training:** L1 loss on z-scored targets, equal weights, AdamW, lr 3e-4, weight decay 0.01, batch 512, dropout 0.1,
  50 epochs, patience 10 on validation loss, bf16 autocast. No hyperparameter search.
- **Seeds:** 0-4 for main models, 0-2 for ablations. Three more composition splits check split luck.
- **Metrics:** note-level MAE in ms and MIDI units, Pearson r, SD of predictions relative to targets. 95% intervals
  resample whole composition groups.
- **Amendment (2026-12-31, after the first grid run):** that run reached 6.83 ms, implausibly good. Notes were listed
  in performed order, which reveals the sign of the rounding residual when notes share a grid cell. The grid track now
  orders notes by snapped time, then pitch. The leaky run is kept as `grid_LEAKY_played_order`. The score track never had this problem.
- The original 7.55 / 10.35 are never used as a target.

# Protocol for the dynamics model, fixed on 2026-12-31 before scoring it on the test set

- **Question:** do the score's own markings (dynamics, hairpins, accents, articulation) let a model predict loudness better on unseen pieces?
- **Target, test set and metric:** unchanged. Velocity minus the performance mean; split 0; 60 performances, 166,673 notes; note-level MAE.
- **Tuning:** five-fold cross-validation over whole composition groups in the train and validation sets only. 28 variants were
  compared, all listed by `scripts/tune_dynamics.py --report`. Test velocities were blanked while tuning.
- **Prior exposure:** the test pieces were scored in the first study with the original inputs. No model that reads markings has been scored on them.
- **Main model:** gradient-boosted trees, `trees_context_large`: every score feature plus neighbouring-note context, absolute-error loss,
  300 rounds, learning rate 0.05, 80 leaves, at least 1,000 notes per leaf, 30% of features per split. Chosen because it had the lowest
  cross-validated error of any single model (25.7% gain; best transformer 23.0%).
- **Fitting:** train split only, for every method. Neural models use the validation split for early stopping. Seeds 0-4.
- **Also reported, whatever they show:** no humanisation; the marking, marking-and-octave and position-and-octave lookups; linear regression;
  the original transformer; trees without markings; a transformer with every feature (64 notes); and its average with the trees.
- **It works if both hold on the test set:** the main model's MAE is below that of (1) the original transformer and (2) the marking-and-octave
  lookup, with 95% intervals over composition groups that exclude zero.
- **Planned breakdowns:** performances with and without written dynamics; the average of other pianists, on pieces with three or more.
- **Note added after the run:** the comparison listed above covers 32 entries including the simple baselines, not 28. Nothing else changed.
- **One scoring run.** `scripts/test_dynamics.py` stops if its result file exists.
