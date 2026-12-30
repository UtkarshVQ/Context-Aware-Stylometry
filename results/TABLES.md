# Generated tables

Written by `scripts/analyze.py`. ± is the SD over seeds.

## Score track

| Method | Timing MAE (ms) | 95% interval | Timing r | Velocity MAE | 95% interval | Velocity r |
|---|---|---|---|---|---|---|
| No humanisation | 44.02 | 32.12 to 52.82 | 0.000 | 13.15 | 11.24 to 14.84 | 0.000 |
| Random humanise (Gaussian) | 69.49 | 61.54 to 75.52 | 0.005 | 18.47 | 17.21 to 19.58 | -0.002 |
| Average offset (global) | 44.02 | 32.12 to 52.81 | 0.000 | 13.15 | 11.24 to 14.84 | 0.000 |
| Average offset by beat position | 44.25 | 32.18 to 53.18 | 0.005 | 13.25 | 11.28 to 15.03 | -0.028 |
| Median by position and octave | 44.02 | 32.02 to 52.83 | 0.016 | 12.74 | 10.73 to 14.45 | 0.231 |
| Small LSTM | 44.07 ± 0.04 | 32.16 to 52.77 | 0.094 ± 0.011 | 12.27 ± 0.17 | 10.74 to 13.48 | 0.368 ± 0.018 |
| GrooveTransformer | 43.99 ± 0.06 | 32.08 to 52.73 | 0.076 ± 0.006 | 12.28 ± 0.14 | 10.84 to 13.51 | 0.370 ± 0.011 |

## Grid track

| Method | Timing MAE (ms) | 95% interval | Timing r | Velocity MAE | 95% interval | Velocity r |
|---|---|---|---|---|---|---|
| No humanisation | 7.82 | 7.81 to 7.83 | 0.000 | 11.02 | 10.52 to 11.41 | 0.000 |
| Random humanise (Gaussian) | 10.38 | 10.36 to 10.39 | -0.001 | 16.05 | 15.69 to 16.33 | 0.000 |
| Average offset (global) | 7.82 | 7.81 to 7.83 | 0.000 | 11.02 | 10.52 to 11.41 | 0.000 |
| Average offset by beat position | 7.82 | 7.81 to 7.83 | -0.001 | 11.02 | 10.52 to 11.41 | -0.001 |
| Median by position and octave | 7.82 | 7.81 to 7.83 | 0.001 | 10.47 | 9.93 to 10.90 | 0.251 |
| Small LSTM | 7.38 ± 0.19 | 7.33 to 7.43 | 0.269 ± 0.072 | 8.19 ± 0.10 | 7.73 to 8.58 | 0.617 ± 0.014 |
| GrooveTransformer | 7.07 ± 0.01 | 7.00 to 7.13 | 0.366 ± 0.002 | 7.67 ± 0.02 | 7.31 to 7.99 | 0.681 ± 0.002 |

## Ablations and checks

| Run | Timing MAE (ms) | Velocity MAE | Timing r | Velocity r | Seeds |
|---|---|---|---|---|---|
| bidirectional | 44.00 ± 0.03 | 12.57 ± 0.12 | 0.057 ± 0.007 | 0.345 ± 0.011 | 3 |
| context_128 | 44.08 ± 0.06 | 12.52 ± 0.25 | 0.051 ± 0.006 | 0.343 ± 0.016 | 3 |
| context_1 | 44.08 ± 0.03 | 12.62 ± 0.08 | 0.038 ± 0.003 | 0.288 ± 0.012 | 3 |
| context_8 | 44.01 ± 0.03 | 12.32 ± 0.15 | 0.089 ± 0.006 | 0.362 ± 0.010 | 3 |
| no_beat_position | 43.98 ± 0.04 | 12.19 ± 0.11 | 0.070 ± 0.018 | 0.362 ± 0.023 | 3 |
| no_duration | 44.07 ± 0.06 | 12.17 ± 0.12 | 0.029 ± 0.011 | 0.358 ± 0.018 | 3 |
| no_pitch | 44.02 ± 0.02 | 13.20 ± 0.46 | 0.064 ± 0.019 | 0.140 ± 0.046 | 3 |
| no_position_encoding | 44.01 ± 0.07 | 12.34 ± 0.08 | 0.075 ± 0.007 | 0.368 ± 0.005 | 3 |
| no_tempo | 44.03 ± 0.03 | 12.24 ± 0.03 | 0.066 ± 0.005 | 0.366 ± 0.002 | 3 |
| plus_note_spacing | 44.04 ± 0.06 | 12.14 ± 0.02 | 0.066 ± 0.009 | 0.389 ± 0.003 | 3 |
| plus_played_velocity_history | 43.97 ± 0.03 | 9.56 ± 0.15 | 0.106 ± 0.004 | 0.658 ± 0.007 | 3 |
| timing_loss_only | 44.05 ± 0.06 | 13.28 ± 0.16 | 0.068 ± 0.026 | -0.046 ± 0.022 | 3 |
| velocity_loss_only | 48.92 ± 2.97 | 12.23 ± 0.13 | 0.007 ± 0.013 | 0.364 ± 0.018 | 3 |
| curve_narrow | 29.11 ± 0.03 | 12.30 ± 0.14 | 0.063 ± 0.008 | 0.366 ± 0.015 | 3 |
| curve_wide | 66.78 ± 0.09 | 12.12 ± 0.15 | 0.071 ± 0.004 | 0.374 ± 0.008 | 3 |
| grid_LEAKY_centred_velocity | 7.29 ± 0.01 | 7.00 ± 0.04 | 0.308 ± 0.002 | 0.651 ± 0.007 | 3 |
| grid_LEAKY_played_order | 6.83 | 7.67 | 0.426 | 0.680 | 1 |
| grid_LEAKY_raw_phi | 3.27 ± 0.64 | 8.46 ± 0.07 | 0.798 ± 0.054 | 0.602 ± 0.008 | 3 |
| grid_lstm | 7.38 ± 0.19 | 8.19 ± 0.10 | 0.269 ± 0.072 | 0.617 ± 0.014 | 5 |
| grid_transformer | 7.07 ± 0.01 | 7.67 ± 0.02 | 0.366 ± 0.002 | 0.681 ± 0.002 | 5 |
| LEAKY_random_windows | 30.30 ± 0.46 | 8.48 ± 0.04 | 0.474 ± 0.009 | 0.722 ± 0.004 | 3 |
| lstm | 44.07 ± 0.04 | 12.27 ± 0.17 | 0.094 ± 0.011 | 0.368 ± 0.018 | 5 |
| lstm_split1 | 37.01 ± 0.04 | 12.58 ± 0.03 | 0.075 ± 0.006 | 0.320 ± 0.016 | 2 |
| lstm_split2 | 40.00 ± 0.08 | 12.44 ± 0.08 | 0.117 ± 0.007 | 0.356 ± 0.012 | 2 |
| lstm_split3 | 36.07 ± 0.06 | 12.28 ± 0.15 | 0.182 ± 0.009 | 0.364 ± 0.027 | 2 |
| transformer | 43.99 ± 0.06 | 12.28 ± 0.14 | 0.076 ± 0.006 | 0.370 ± 0.011 | 5 |
| transformer_split1 | 36.97 ± 0.00 | 12.22 ± 0.05 | 0.064 ± 0.005 | 0.377 ± 0.011 | 2 |
| transformer_split2 | 40.00 ± 0.01 | 12.35 ± 0.04 | 0.102 ± 0.000 | 0.366 ± 0.001 | 2 |
| transformer_split3 | 36.35 ± 0.02 | 12.21 ± 0.21 | 0.103 ± 0.007 | 0.382 ± 0.031 | 2 |
| none_split1 | 37.06 | 13.41 | 0.000 | 0.000 | - |
| random_split1 | 65.23 | 18.74 | -0.003 | 0.001 | - |
| avg_global_split1 | 37.06 | 13.41 | 0.000 | 0.000 | - |
| avg_beat_position_split1 | 37.08 | 13.42 | 0.024 | 0.028 | - |
| median_position_octave_split1 | 36.98 | 12.64 | 0.040 | 0.312 | - |
| none_split2 | 40.14 | 13.35 | 0.000 | 0.000 | - |
| random_split2 | 66.77 | 18.51 | -0.001 | 0.005 | - |
| avg_global_split2 | 40.13 | 13.35 | 0.000 | 0.000 | - |
| avg_beat_position_split2 | 40.14 | 13.40 | 0.030 | -0.009 | - |
| median_position_octave_split2 | 40.09 | 12.79 | 0.036 | 0.257 | - |
| none_split3 | 36.54 | 13.57 | 0.000 | 0.000 | - |
| random_split3 | 65.12 | 18.67 | -0.001 | -0.001 | - |
| avg_global_split3 | 36.53 | 13.57 | 0.000 | 0.000 | - |
| avg_beat_position_split3 | 36.28 | 13.59 | 0.143 | 0.003 | - |
| median_position_octave_split3 | 36.31 | 12.76 | 0.129 | 0.298 | - |
| none_narrow | 29.11 | 13.17 | 0.000 | 0.000 | - |
| none_wide | 66.75 | 13.07 | 0.000 | 0.000 | - |
| none_all_notes (reference for LEAKY_random_windows) | 34.41 | 13.06 | 0.000 | 0.000 | - |
| none_centred_velocity (reference for grid_LEAKY_centred_velocity) | 7.82 | 9.62 | 0.000 | 0.000 | - |
