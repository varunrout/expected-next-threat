# Shot recalibration: kept, and it failed one pre-registered test

The package ships an isotonic recalibration of P(shot). Before looking, the research record
([`research/nte_spec_shotcal.py`](https://github.com/varunrout/expected-next-threat/blob/research-archive/research/nte_spec_shotcal.py) on the `research-archive` branch) froze this rule: keep it only if shot ECE and the tail error (frames with
P(shot) of 0.5 or more) both fall, shot log-loss does not rise, and the danger and shot-in-5s AUC of ENT do not
fall by more than 0.001 (lower bound of the match-bootstrap interval above -0.001).

`scripts/shot_calibration_check.py` applies that rule to the out-of-fold scores
(`docs/validation/shot_calibration.json`, 157,412 frames, 1,576 shots).

| | Without | With recalibration |
|---|---|---|
| Shot ECE | 0.00357 | 0.00083 |
| Shot log-loss | 0.02700 | 0.02575 |
| Frames at P(shot) 0.5 or more | 638, mean p 0.657, observed 0.511 | 422, mean p 0.546, observed 0.493 |

| AUC change from recalibrating | Gain | 95% interval |
|---|---|---|
| Danger in 5 s | -0.0003 | [-0.0008, 0.0001] |
| Shot in 5 s | -0.0005 | [-0.0011, 0.0001] |

Three of the four rules pass (ECE down, tail closer, log-loss not up). The fourth fails: the lower bound for the
shot-in-5s AUC is -0.0011, just below the -0.001 limit, so the pre-registered verdict is "do not keep".

**Decision (Varun): kept on 6 Oct 2026, when the rule first failed at the line (-0.0010); kept again after the 15 Nov 2026 rerun (-0.0011).** The calibration gains are clear, the
AUC cost is at most 0.0005 and its interval includes zero, and the failure is by 0.0001 on one bound. This
overrides the pre-registered rule, and the override is stated here rather than hidden. Neither version changes
the conclusion that ENT adds AUC over a naive tracking-only model (+0.0100 with, +0.0103 without, for danger).
