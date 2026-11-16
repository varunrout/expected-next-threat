# Next Threat Engine kill test: run order

Set `SC_DATA` to `tracking-data/data/processed`. Outputs go to `analysis/nte_out/` (override with `NTE_OUT`).
Run in the cloud workspace or another machine with free disk: about 0.5 GB of intermediate parquet, and roughly 1.5 hours on 2 cores.
Needs pandas, pyarrow, numpy, scipy, scikit-learn, lightgbm and matplotlib.

1. `python nte_features.py 2`: candidate rows for open-play targeted passes, frozen 0.2 s before release.
2. `python nte_step1_receiver.py 2`: leave-one-match-out receiver model (distance, positions, engine), with top-1, log-loss, reliability, ECE and bootstrap CIs.
3. `python nte_step1_lagcheck.py`: the 0.2 s model scored at 0.5, 1 and 2 s before release.
4. `python nte_step1_live.py`: the live receiver model trained on every carrier frame, with calibration by time to release. It writes `nte_live_folds.json`.
5. `python nte_step2_live.py`: ENT and UD every 0.2 s through team possessions, plus the fixed xT grid. Each match is scored by a model that never saw it.
6. `python nte_step3_validity.py`: danger in the next 3 to 5 s, compared with ball location and ball xT and with naive tracking controls. Includes reach-time sensitivity and detection subsets.
7. `python nte_leadtime.py`: descriptive comparison of when ENT and ball xT cross a threshold.
8. `python nte_strips.py` and `python nte_reliability_plot.py`: figures.

Shared code is in `nte_common.py`. It handles loaders and possession stitching, and fits xT with a **fix to dat_audit.py**: the transition matrix is now normalised by all move attempts rather than successful moves only. `fit_xt(..., legacy=True)` reproduces the old grid.

## Full next-action engine (added 4 Oct, after the kill test)

9. `python nte_carry_check.py`: how much danger comes from carries v passes.
10. `python nte_scramble_test.py`: do the receiver probabilities carry the signal (shuffled-P control)?
11. `python nte_action_build.py`: carrier features and 1 s action labels (keep / pass / shot / other) for every carrier frame.
12. `python nte_action_model.py`: action model, carry destination model, expected carry value, ENT_full. Writes `nte_action_report.json`.
13. `python nte_action_validity.py`: full engine v pass-only ENT on the step-3 targets, against naive carry controls.
14. `python nte_action_decomp.py`: which part (pass timing, carry value, shot value) adds.

## Novel element A: Defused danger kill test (5 Oct, killed)

15. `python nte_defused_models.py`: refits and saves the fold models (receiver, action, carry) to `nte_defused_models.pkl`. About 15 minutes.
16. `python nte_defused_events.py`: finds sharp on-ball ENT drops and placebo pairs, and runs the counterfactual attribution (defenders v attackers v clock).
17. `python nte_defused_analysis.py`: pre-registered kill rules, match bootstraps and verdict. Writes `nte_defused_report.json`.

## Scenario Simulator kill test S1 (5 Oct)

Needs steps 1 to 15 above (the fold models in `nte_defused_models.pkl` and `nte_xt_grid.npy`). About 2.5 hours on 2 cores in total, most of it step 21.

18. `python nte_sim_drag.py`: drag volume. Dropping-off, coming-short, pulling-wide and half-space runs where a defender within 5 m at run start follows (at least 8 m along the run, within 45 degrees, still within 8 m of the runner at the end). Writes `nte_sim_drags.parquet` and `nte_sim_drag.json`.
19. `python nte_sim_frames.py`: player-frame table every 0.2 s in player possessions (positions, velocities, future 0.5 s and 1 s displacement, ball and carrier). Writes `nte_sim_pf.parquet` (about 70 MB).
20. `python nte_sim_movelib.py v2`: attacker movement library (stored in each player's heading frame) and the held-out realism check. `v1` reproduces the first version, which turned too sharply. Writes `nte_sim_movelib_v2.json` and `nte_sim_movelib_bank.parquet`.
21. `python nte_sim_defresp.py`: defender response model. Leave one match out, against frozen and constant-velocity baselines. Writes `nte_sim_defresp.json`, `nte_sim_defpred.parquet` and `nte_sim_defresp_models.pkl`. About 90 minutes.
22. `python nte_sim_defresp_ablate.py`: the same model with no future information, plus its response slope to the nearest attacker's movement.
23. `python nte_sim_followcheck.py`: for real follows, the predicted defender movement with the runner's real run against with the runner held still.
24. `python nte_sim_fidelity.py`, then `SIM_MODE=defcomp python nte_sim_fidelity.py`: ENT_full on simulated, constant-velocity and frozen defenders against the real frames. Writes `nte_sim_fidelity.json`.
25. `python nte_sim_dragvalue.py`: drag value (real minus ghost ENTx) and whether it comes before teammate danger. Writes `nte_sim_dragvalue.json`.
26. `python nte_sim_strips.py`: two follow-v-hold strips, `nte_sim_strip_1.png` and `_2.png`.

`nte_sim_engine.py` is the ENT_full scorer for synthetic frames (same engine as `nte_defused_events.py`, plus per-candidate terms).
