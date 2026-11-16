"""Next Threat Engine kill test: shared loaders.

- Team-possession stitching and SkillCorner-refitted xT (12 x 8) are lifted from dat_audit.py.
- Tracking is pivoted per match into dense arrays [frame, player] so features vectorise.
- Coordinates: dynamic events are attack-normalised; tracking/frames are raw and are
  flipped with the in-possession team's attacking_side (s = +1 left_to_right, -1 otherwise).
Set SC_DATA to the processed folder (default ../../tracking-data/data/processed).
"""
import os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

D = Path(os.environ.get("SC_DATA", "../../tracking-data/data/processed"))
OUT = Path(os.environ.get("NTE_OUT", Path(__file__).parent / "nte_out"))
OUT.mkdir(exist_ok=True, parents=True)
FPS = 10
NX, NY = 12, 8


def load_events():
    d = pd.read_parquet(D / "dynamic_events.parquet")
    matches = pd.read_parquet(D / "matches.parquet").set_index("match_id")
    players = pd.read_parquet(D / "players.parquet")
    return d, matches, players


def stitch_possessions(d):
    pp = d[d.event_type == "player_possession"].sort_values(["match_id", "period", "frame_start"]).copy()
    g = pp.groupby(["match_id", "period"])
    prev_team = g.team_id.shift(1)
    prev_int = g.game_interruption_after.shift(1)
    new = (pp.team_id != prev_team) | pp.game_interruption_before.notna() | prev_int.notna() | prev_team.isna()
    pp["tp"] = new.cumsum()
    pp["danger_ev"] = (pp.end_type == "shot") | pp.penalty_area_start.fillna(False) | pp.penalty_area_end.fillna(False)
    tp = pp.groupby("tp").agg(match_id=("match_id", "first"), period=("period", "first"), team_id=("team_id", "first"),
                              side=("attacking_side", "first"), f0=("frame_start", "min"), f1=("frame_end", "max"),
                              n_pp=("event_id", "size"), danger=("danger_ev", "max"),
                              phase=("team_in_possession_phase_type", "first"),
                              setpiece=("game_interruption_before", lambda s: s.notna().iloc[0]))
    return pp, tp


def _cell(x, y, L, W):
    cx = np.clip(((np.asarray(x) + L / 2) / L * NX).astype(int), 0, NX - 1)
    cy = np.clip(((np.asarray(y) + W / 2) / W * NY).astype(int), 0, NY - 1)
    return cx * NY + cy


def fit_xt(pp, matches, legacy=False):
    """Singh-style xT refitted on SkillCorner possessions (identical to dat_audit.py)."""
    pp = pp.join(matches[["pitch_length", "pitch_width"]], on="match_id")
    nxt = pp.groupby(["match_id", "period"]).shift(-1)
    L, W = pp.pitch_length.values, pp.pitch_width.values
    c_end = _cell(pp.x_end.values, pp.y_end.values, L, W)
    succ = (nxt.tp == pp.tp).values & (pp.end_type == "pass").values
    c_dest = _cell(nxt.x_start.fillna(0).values, nxt.y_start.fillna(0).values, L, W)
    is_shot = (pp.end_type == "shot").values
    is_goal = is_shot & pp.lead_to_goal.fillna(False).values.astype(bool)
    N = NX * NY
    cnt = np.bincount(c_end, minlength=N).astype(float)
    shot_n = np.bincount(c_end[is_shot], minlength=N).astype(float)
    T = np.zeros((N, N))
    np.add.at(T, (c_end[succ], c_dest[succ]), 1)
    c_start = _cell(pp.x_start.values, pp.y_start.values, L, W)
    carry_n = np.bincount(c_start, minlength=N).astype(float)
    np.add.at(T, (c_start, c_end), 1)
    tot = cnt + carry_n
    p_shot = np.divide(shot_n, tot, out=np.zeros(N), where=tot > 0)
    p_move = 1 - p_shot
    sx, sy = pp.x_end.values[is_shot], pp.y_end.values[is_shot]
    half = L[is_shot] / 2
    dist = np.hypot(half - sx, sy)
    ang = np.abs(np.arctan2(7.32 * (half - sx), (half - sx) ** 2 + sy ** 2 - (7.32 / 2) ** 2))
    lr = LogisticRegression().fit(np.c_[dist, ang], is_goal[is_shot])
    Lm, Wm = 105.0, 68.0
    cxs = (np.arange(NX) + .5) / NX * Lm - Lm / 2
    cys = (np.arange(NY) + .5) / NY * Wm - Wm / 2
    CX, CY = np.meshgrid(cxs, cys, indexing="ij")
    cd = np.hypot(Lm / 2 - CX.ravel(), CY.ravel())
    ca = np.abs(np.arctan2(7.32 * (Lm / 2 - CX.ravel()), (Lm / 2 - CX.ravel()) ** 2 + CY.ravel() ** 2 - 3.66 ** 2))
    p_goal = lr.predict_proba(np.c_[cd, ca])[:, 1]
    # Fix v dat_audit.py: normalise by ALL move attempts from the cell (passes of any outcome,
    # losses, clearances, carries), not by successful moves only. Otherwise failed moves are
    # treated as completions and xT flattens towards the goal-per-shot rate.
    moves = (tot - shot_n)[:, None] if not legacy else T.sum(1, keepdims=True)
    Tm = np.divide(T, moves, out=np.zeros_like(T), where=moves > 0)
    xt = np.zeros(N)
    for _ in range(50):
        xt = p_shot * p_goal + p_move * (Tm @ xt)
    return xt


def xt_at(xt, x, y, L, W):
    return xt[_cell(x, y, L, W)]


class MatchTrack:
    """Dense per-match tracking: X[f, k], Y[f, k], DET[f, k] for player slot k; ball arrays by frame."""

    def __init__(self, mid, players):
        tr = pd.read_parquet(D / "tracking" / f"match_id={mid}")
        fr = pd.read_parquet(D / "frames" / f"match_id={mid}")
        self.pids = np.sort(tr.player_id.unique())
        self.slot = {p: i for i, p in enumerate(self.pids)}
        nf = int(max(tr.frame.max(), fr.frame.max())) + 1
        K = len(self.pids)
        self.X = np.full((nf, K), np.nan, np.float32)
        self.Y = np.full((nf, K), np.nan, np.float32)
        self.DET = np.zeros((nf, K), bool)
        k = tr.player_id.map(self.slot).values
        f = tr.frame.values
        self.X[f, k] = tr.x.values
        self.Y[f, k] = tr.y.values
        self.DET[f, k] = tr.is_detected.values
        team = tr.groupby("player_id").team_id.first()
        self.team = team.reindex(self.pids).values
        pm = players[players.match_id == mid].set_index("player_id")
        self.gk = pm.is_gk.reindex(self.pids).fillna(False).values.astype(bool)
        self.BX = np.full(nf, np.nan, np.float32); self.BY = np.full(nf, np.nan, np.float32)
        self.BDET = np.zeros(nf, bool)
        self.BX[fr.frame.values] = fr.ball_x.values
        self.BY[fr.frame.values] = fr.ball_y.values
        self.BDET[fr.frame.values] = fr.ball_detected.fillna(False).values.astype(bool)
        self.nf = nf
