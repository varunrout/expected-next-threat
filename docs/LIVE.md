# What "live" means here

ENT is **causal**: every output at frame `t` uses only tracking from frames up to `t`. It is **live-ready
given a live tracking and possession feed**. It is not a live system: it has no video component, it has never
been run on a live stream, and several of its inputs come from SkillCorner open-data files that are post-match
files there, with no documented live equivalent. This page separates the three cases.

| Causal now | Depends on post-match inputs | Would need building for a live broadcast feed |
|---|---|---|
| Every feature (positions and 0.5 s and 1 s movement of all players, passing lanes, nearest defenders, ball position) reads frames `t`, `t - 0.5 s`, `t - 1 s` only | Carrier identity at each frame (`carrier_slot`), from SkillCorner `player_possession` events | Player and ball detection in broadcast video |
| The receiver, action, carry and shot layers, and the xT and xG look-ups | Possession boundaries (`frame_start`, so `t_on_ball`) from the same events | Multi-object tracking with stable identity and team assignment |
| The danger layer's 2 s trend (ENT 1 s ago, 1 s change, 2 s maximum): past rows only | Team-possession ids (`tp`), stitched with `game_interruption_before` and `game_interruption_after` | Pitch homography for a moving, zooming camera, and handling of cuts and replays |
| Calibration maps and temperatures, fitted on other matches | Attack direction per period (`attacking_side`), fixed at kick-off | Players who are off screen: SkillCorner fills them, a live tracker has to |
| Proof: `tests/test_causality.py` blanks every tracking array after `t` and nulls `frame_end` and `end_type`, then asserts the outputs at `t` are identical (1e-9) on at least 20 frames, from at least three possessions, of a synthetic match and of one real match | Positions of undetected players, from `tracking_extrapolated.jsonl` (about 42% of player-frames are not detected) | A causal carrier detector (`carrier.py` is a baseline, see below) and a causal possession segmentation |
| | | A latency budget for the whole chain, and a calibration of ENT to the new tracker's error |

## What SkillCorner's own documentation says

Quoted from the open-data README at the pinned commit `4340d27`:

- "Broadcast tracking data is tracking data collected through computer vision and machine learning out of the broadcast video."
- "`{id}_tracking_extrapolated.jsonl` contains the tracking data (the players and the ball)."
- "is_detected: flag that mentions if the player is detected on the screen or extrapolated"
- "possession: dict with keys player_id and group which indicates which player/team (home or away team) are in possession" (a per-frame field in the tracking file that ENT does not read).
- "`{id}_dynamic_events.csv` contains our Game Intelligence's dynamic events file".

What the README does not say matters: it does not say whether the extrapolated positions use frames after the
one they fill, or whether the dynamic events and the possession field are available while the match is being
played. ENT cannot show either. Until SkillCorner confirms they are available live, treat extrapolated
positions, carrier identity and possession boundaries as batch products. The causality test covers ENT's own
code: it proves the engine does not look ahead of the tracking it is given, not that the tracking it is given
was itself produced without hindsight.

## Which of these have been measured

- **Without extrapolated positions** (every undetected position removed, only the carrier kept): see [ROBUSTNESS.md](ROBUSTNESS.md), row "Detected players only".
- **Without annotated carrier** (carrier inferred from positions by `src/expected_next_threat/carrier.py`: nearest player within 1.5 m of the ball, switching after 2 consecutive frames, nothing from the future): see [ROBUSTNESS.md](ROBUSTNESS.md), section "Inferred carrier".
- **Noise, dropout and identity swaps**: see [ROBUSTNESS.md](ROBUSTNESS.md).
- **Latency of the model code**: see [ROBUSTNESS.md](ROBUSTNESS.md), section "Latency of the model code".

Team-possession ids are still taken from the events in all of these runs, because the danger layer's trend
needs a possession to roll over. A causal possession segmentation (a new possession when the inferred carrier's
team changes) is not built or tested.
