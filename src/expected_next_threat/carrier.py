"""A causal carrier detector: who has the ball, from tracking alone.

The engine's carrier normally comes from SkillCorner's player-possession events, which are written after
the match. This module infers the carrier from positions only, using nothing later than the current frame:
the nearest player to the ball within `radius` metres, with hysteresis (the carrier changes only after the
new candidate has been the nearest for `confirm` consecutive frames).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import FPS, Match

RADIUS = 1.5   # m
CONFIRM = 2    # consecutive frames before the carrier changes


def nearest_to_ball(M: Match, radius: float = RADIUS) -> np.ndarray:
    """Per frame: slot of the player nearest the ball if within `radius`, else -1. Ball or player gaps give -1."""
    d = np.hypot(M.X - M.BX[:, None], M.Y - M.BY[:, None])
    d = np.where(np.isnan(d), np.inf, d)
    k = d.argmin(1)
    return np.where(d[np.arange(len(k)), k] <= radius, k, -1)


def apply_hysteresis(cand: np.ndarray, confirm: int = CONFIRM) -> tuple[np.ndarray, np.ndarray]:
    """Causal smoothing of a per-frame candidate series (-1 = nobody).

    Returns (carrier, since): the carrier slot at each frame and the frame at which that carrier took over."""
    cur, pend, run = -1, -2, 0
    start = 0
    carrier = np.empty(len(cand), int); since = np.empty(len(cand), int)
    for t, c in enumerate(cand):
        if c == cur:
            pend, run = -2, 0
        else:
            run = run + 1 if c == pend else 1
            pend = c
            if run >= confirm:
                cur, start, pend, run = c, t - confirm + 1, -2, 0
        carrier[t], since[t] = cur, start
    return carrier, since


def infer_carriers(M: Match, radius: float = RADIUS, confirm: int = CONFIRM) -> tuple[np.ndarray, np.ndarray]:
    """Causal carrier slot per frame (-1 = nobody) and the frame at which that carrier took over."""
    return apply_hysteresis(nearest_to_ball(M, radius), confirm)


def attack_sign(match: Match, pp: pd.DataFrame) -> dict[tuple[int, int], float]:
    """(team_id, period) -> +1 if that team attacks left to right. Fixed at kick-off, so known in advance."""
    ppm = pp[pp.match_id == match.match_id]
    s = ppm.groupby(["team_id", "period"]).attacking_side.first()
    return {k: 1.0 if v == "left_to_right" else -1.0 for k, v in s.items()}


def inferred_carrier_frames(match: Match, pp: pd.DataFrame, C: pd.DataFrame, radius: float = RADIUS,
                            confirm: int = CONFIRM) -> tuple[pd.DataFrame, float]:
    """Re-label the annotated carrier frames C with the inferred carrier.

    Keeps C's frames, possession ids and outcome columns (so evaluation targets are unchanged) and replaces
    carrier_slot, team_id, sign and t_on_ball with values inferred from tracking. Frames where nobody is
    within `radius` of the ball are dropped. Returns (frames, agreement) where agreement is the share of
    annotated carrier frames given the same carrier (dropped frames count as disagreements)."""
    slots, since = infer_carriers(match, radius, confirm)
    f = C.frame.values.astype(int)
    inf = slots[f]
    agree = float(np.mean(inf == C.carrier_slot.values)) if len(C) else float("nan")
    keep = inf >= 0
    out = C[keep].reset_index(drop=True).copy()
    inf = inf[keep]
    out["carrier_slot"] = inf
    out["team_id"] = match.team[inf]
    period = np.ones(len(out), int)
    for p in match.periods:
        period[(out.frame.values >= p["start_frame"]) & (out.frame.values <= p["end_frame"])] = p["period"]
    sg = attack_sign(match, pp)
    out["sign"] = [sg.get((t, p), 1.0) for t, p in zip(out.team_id.values, period)]
    out["t_on_ball"] = (out.frame.values - since[out.frame.values.astype(int)]) / FPS
    return out, agree
