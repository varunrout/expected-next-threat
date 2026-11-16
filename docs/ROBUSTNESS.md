# How ENT degrades under worse tracking

Every number here comes from `docs/validation/robustness.json`, written by `scripts/robustness.py`
(3 seeds, 200 match-bootstrap resamples). Latency comes from `docs/fix_pass/latency.json`. Nothing was tuned
to these runs.

## Protocol

- Models are unchanged and out of fold: each match is scored only by models that never saw it.
- Only the tracking that is scored is degraded. Carrier frames are protected from degradation, and the
  evaluation is restricted to the frames that exist in the baseline, so every row scores the same frames.
- Metrics: next-receiver top-1, next-action log-loss, danger AUC for the 5 s horizon, and "added AUC": the AUC
  that ENT adds to a naive tracking-only model (95% interval from a match bootstrap).
- The baseline reproduces `docs/validation/validation.json` exactly (largest difference 0.0).

Baseline: receiver top-1 0.4858, action log-loss 0.7478, danger AUC 0.9298, added AUC +0.0100
(95% interval [0.0077, 0.0124]), over 157,412 frames.

## Results (mean of 3 seeds)

| Setting | Receiver top-1 | Action log-loss | Danger AUC | Added AUC [95% interval] |
|---|---|---|---|---|
| Baseline | 0.4858 | 0.7478 | 0.9298 | +0.0100 [0.0077, 0.0124] |
| Detected players only (extrapolated positions removed) | 0.4375 | 0.8098 | 0.9255 | +0.0073 [0.0055, 0.0096] |
| Noise 0.25 m | 0.4745 | 0.7677 | 0.9277 | +0.0079 [0.0060, 0.0098] |
| Noise 0.5 m | 0.4494 | 0.8012 | 0.9250 | +0.0064 [0.0045, 0.0081] |
| Noise 1.0 m | 0.3946 | 0.8733 | 0.9183 | +0.0043 [0.0030, 0.0057] |
| Noise 2.0 m | 0.3229 | 0.9987 | 0.9093 | +0.0023 [0.0014, 0.0032] |
| Dropout 10% of detected player-frames | 0.4535 | 0.7667 | 0.9288 | +0.0093 [0.0074, 0.0112] |
| Dropout 25% | 0.4060 | 0.8030 | 0.9276 | +0.0086 [0.0066, 0.0106] |
| Dropout 40% | 0.3551 | 0.8519 | 0.9262 | +0.0076 [0.0058, 0.0093] |
| Identity swaps, about 1% of frames | 0.4855 | 0.7481 | 0.9297 | +0.0100 [0.0079, 0.0122] |
| Identity swaps, about 5% of frames | 0.4848 | 0.7488 | 0.9296 | +0.0098 [0.0078, 0.0118] |

What this says:

- The receiver and action layers are the sensitive part. Receiver top-1 falls from 0.486 to 0.395 at 1 m of
  noise and 0.323 at 2 m. Removing every extrapolated position costs about five points of top-1.
- The danger AUC barely moves (0.930 to 0.918 at 1 m, 0.909 at 2 m), but the naive model degrades too, so the
  useful figure is the added AUC. It shrinks from +0.010 to +0.004 at 1 m and +0.002 at 2 m. At 2 m the
  interval is [0.0014, 0.0032], which is still above zero but very small.
- Swapping identities of teammates standing within 3 m changes almost nothing.
- Dropout hurts the receiver much more than the danger layer.

Caveat: the noise is synthetic, independent per frame and Gaussian. Real tracker error is correlated in
time and worse when players overlap, so these rows are a guide, not a forecast for any particular tracker.

## Natural detection rate

SkillCorner's own detection varies by match. Bucketed by the share of player-frames detected in the match:

| Detected share | Danger frames | Receiver top-1 | Danger AUC | Added AUC [95% interval] |
|---|---|---|---|---|
| under 40% | 14,009 | 0.4926 | 0.9635 | +0.0048 [0.0003, 0.0093] |
| 40 to 60% | 46,680 | 0.4962 | 0.9437 | +0.0101 [0.0066, 0.0148] |
| 60 to 80% | 60,010 | 0.4864 | 0.9185 | +0.0100 [0.0065, 0.0143] |
| over 80% | 32,619 | 0.4717 | 0.8982 | +0.0081 [0.0022, 0.0141] |

There is no monotonic penalty for low detection here. Matches differ in other ways (style, tempo), so this is
not a controlled comparison and should not be read as one.

## Inferred carrier

The annotated carrier (SkillCorner `player_possession` events) is replaced by
`src/expected_next_threat/carrier.py`: the nearest player within 1.5 m of the ball, switching only after
2 consecutive frames, using nothing from the future.

Against the annotated carrier, on 157,965 frames, the inferred carrier is:

| Same player | No carrier inferred | A teammate | An opponent |
|---|---|---|---|
| 73.8% | 22.7% | 0.7% | 2.8% |

Scoring only the 122,057 frames where a carrier is inferred:

| Carrier source | Receiver top-1 | Action log-loss | Danger AUC | Added AUC [95% interval] |
|---|---|---|---|---|
| Annotated, same frames | 0.4813 | 0.7473 | 0.9283 | +0.0099 [0.0075, 0.0123] |
| Inferred | 0.4671 | 0.7635 | 0.8879 | +0.0130 [0.0104, 0.0160] |

The inferred carrier loses 1.4 points of receiver top-1 and 0.016 of action log-loss, and the danger AUC
falls from 0.928 to 0.888. The naive model falls with it (0.918 to 0.893), which is why the added AUC does not
fall. Treat this as evidence that the engine runs without annotated carriers, not that it matches them: the
frame set is also selected by the detector, so it favours frames with a clear carrier. The 22.7% of frames
with no inferred carrier are not scored by this row at all.

## Not tested

- Team-possession ids are still taken from the events in every row above. A causal possession segmentation is
  not built or tested.
- Real broadcast-video tracking: no row here uses tracking from a video model, only perturbed SkillCorner data.
- Noise was applied to players only, not to the ball.

## Latency of the model code

Measured by `scripts/benchmark_latency.py` on one match (1996435, 8,145 carrier frames at 200 ms spacing),
single thread, on an Intel Core i7-1185G7 laptop (8 logical cores, 31.7 GB), Python 3.11.9, LightGBM 4.7.0.

| Mode | Result |
|---|---|
| Batch, whole match | 4.99 s, 0.61 ms per frame, 1,633 frames per second |
| One frame at a time (600 sampled frames, 12 rows of history) | median 48.1 ms, 95th percentile 65.5 ms, maximum 104.9 ms |

The per-frame outputs equal the batch outputs (largest absolute difference 0.0). The 48 ms median is inside
the 200 ms spacing of carrier frames, so the model code alone would keep up with a feed at that rate on this
machine. This excludes video capture, detection, tracking, homography and the feed itself, which are not
built here.
