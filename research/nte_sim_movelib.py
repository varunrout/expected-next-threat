"""Scenario Simulator S1, step 2: attacker movement library and realism check.

Library: empirical bank of real 0.5 s and 1 s displacements of outfield attackers (incl. carrier),
binned by context, sampled by drawing a real displacement from the matching bin (nearest-neighbour
bank). Lateral components are stored "outward" (sign of y), so left and right mirror.
Context bins:
  role   carrier | near (<= 15 m from ball) | ahead (> 15 m, ahead of ball by > 5 m) | far
  zone   x band (6) x lateral band (central |y|<9, half-space < 20, wide)
  phase  build_up | create | finish | transition (transition, quick_break, direct) | other
  speed  current 1 s speed band: < 1, 1 to 3, 3 to 5, >= 5 m/s
  head   heading sector of current velocity: forward, back, outward, inward (none if speed < 1)
Back-off when a bin has fewer than 40 rows: drop phase, then zone x band, then zone entirely.
Check: 5 folds grouped by match. Library built on train matches; for held-out attacker frames we draw
S = 50 samples. Compared with held-out real runs:
  - distribution of 1 s distance, end speed (from the 0.5 to 1 s segment) and direction, by context,
    via KS statistic and Wasserstein-1 between one sampled draw per frame and the real values
  - PIT of the real distance within its 50 samples (uniform if calibrated)
  - energy score of the 2D 1 s displacement v an unconditional library and constant velocity
Writes nte_out/nte_sim_movelib.json and nte_out/nte_sim_movelib_bank.parquet (full-data bank for the simulator).
"""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from nte_common import OUT

rng = np.random.default_rng(3)
PH = {"build_up": "build_up", "create": "create", "finish": "finish", "transition": "transition", "quick_break": "transition", "direct": "transition"}
S = 50


def context(P):
    dball = np.hypot(P.x - P.bx, P.y - P.by)
    role = np.select([P.is_carrier, dball <= 15, P.x > P.bx + 5], ["carrier", "near", "ahead"], "far")
    xb = np.clip(((P.x + P.L / 2) / P.L * 6).astype(int), 0, 5)
    ay = np.abs(P.y)
    yb = np.select([ay < 9, ay < 20], [0, 1], 2)
    sp = np.hypot(P.vx, P.vy)
    spb = np.digitize(sp, [1, 3, 5])
    sgn = np.where(P.y >= 0, 1.0, -1.0)
    vout = P.vy * sgn
    head = np.where(sp < 1, "none", np.where(np.abs(P.vx) >= np.abs(vout), np.where(P.vx >= 0, "fwd", "back"), np.where(vout >= 0, "out", "in")))
    ph = P.phase.map(PH).fillna("other").values
    C = pd.DataFrame(dict(role=role, xb=xb, yb=yb, ph=ph, spb=spb, head=head), index=P.index)
    C["k0"] = C.role + "|" + C.xb.astype(str) + "|" + C.yb.astype(str) + "|" + C.ph + "|" + C.spb.astype(str) + "|" + C["head"]
    C["k1"] = C.role + "|" + C.xb.astype(str) + "|" + C.yb.astype(str) + "|" + C.spb.astype(str) + "|" + C["head"]
    C["k2"] = C.role + "|" + C.yb.astype(str) + "|" + C.spb.astype(str) + "|" + C["head"]
    C["k3"] = C.role + "|" + C.spb.astype(str) + "|" + C["head"]
    return C, sgn


ROT = (sys.argv[1] if len(sys.argv) > 1 else "v2") == "v2"


def heading(P, sgn):
    """Heading of the current 1 s velocity in the mirrored frame; 0 (attack direction) if speed < 1 m/s or v1."""
    th = np.arctan2((P.vy * sgn).values, P.vx.values)
    return np.where((np.hypot(P.vx, P.vy).values >= 1) & ROT, th, 0.0)


def rot(x, y, th):
    c, s = np.cos(th), np.sin(th)
    return x * c - y * s, x * s + y * c


def bank_of(P, C, sgn):
    th = heading(P, sgn)
    a, b = rot(P.dx.values, (P.dy * sgn).values, -th); a5, b5 = rot(P.dx5.values, (P.dy5 * sgn).values, -th)
    B = pd.DataFrame(dict(dx=a, dy=b, dx5=a5, dy5=b5), index=P.index)
    for k in ("k0", "k1", "k2", "k3"):
        B[k] = C[k].values
    return B


class Library:
    def __init__(self, B, nmin=40):
        self.B = B[["dx", "dy", "dx5", "dy5"]].values.astype(np.float32)
        self.idx = {}
        for lev in ("k0", "k1", "k2", "k3"):
            grp = B.groupby(lev).indices
            self.idx[lev] = {k: v for k, v in grp.items() if len(v) >= nmin or lev == "k3"}
        self.all = np.arange(len(B))

    def pool(self, row):
        for lev in ("k0", "k1", "k2", "k3"):
            v = self.idx[lev].get(row[lev])
            if v is not None:
                return v, lev
        return self.all, "all"

    def sample(self, C, n, rng, th=None):
        """Return array [len(C), n, 4] of sampled (dx, dy_out, dx5, dy5_out) and the back-off level used.
        Bank rows are stored in the mover's heading frame (v2); th rotates them back to each frame's heading."""
        out = np.empty((len(C), n, 4), np.float32); levs = []
        keys = C[["k0", "k1", "k2", "k3"]].to_dict("records")
        cache = {}
        for i, row in enumerate(keys):
            ck = row["k0"]
            if ck not in cache:
                cache[ck] = self.pool(row)
            v, lev = cache[ck]
            out[i] = self.B[v[rng.integers(0, len(v), n)]]
            levs.append(lev)
        if th is not None:
            t = th[:, None]
            out[..., 0], out[..., 1] = rot(out[..., 0], out[..., 1], t)
            out[..., 2], out[..., 3] = rot(out[..., 2], out[..., 3], t)
        return out, np.array(levs)


def energy(samples, real):
    """samples [n, S, 2], real [n, 2] -> energy score per row."""
    t1 = np.linalg.norm(samples - real[:, None, :], axis=2).mean(1)
    a = samples[:, : S // 2]; b = samples[:, S // 2: 2 * (S // 2)]
    t2 = np.linalg.norm(a - b, axis=2).mean(1)
    return t1 - 0.5 * t2


if __name__ == "__main__":
    P = pd.read_parquet(OUT / "nte_sim_pf.parquet")
    P = P[P.att & ~P.gk].reset_index(drop=True)
    C, sgn = context(P)
    B = bank_of(P, C, sgn)
    ms = np.sort(P.match_id.unique()); folds = np.array_split(rng.permutation(ms), 5)
    res = []
    for k, fm in enumerate(folds):
        te = P.match_id.isin(fm).values
        lib = Library(B[~te])
        glob = np.c_[P.dx.values[~te], (P.dy * sgn).values[~te]]
        TH = heading(P, sgn)
        ti = np.where(te)[0]; ti = rng.choice(ti, min(20000, len(ti)), replace=False)
        smp, lev = lib.sample(C.iloc[ti], S, rng, th=TH[ti])
        real = np.c_[P.dx.values[ti], (P.dy * sgn).values[ti], P.dx5.values[ti], (P.dy5 * sgn).values[ti]]
        g = glob[rng.integers(0, len(glob), (len(ti), S))]
        cv = np.c_[P.vx.values[ti], (P.vy.values * sgn)[ti]]
        R = C.iloc[ti][["role", "ph", "spb", "head", "xb", "yb"]].copy()
        R["fold"] = k; R["lev"] = lev; R["det"] = (P.det0 & P.det1).values[ti]
        R["r_dist"] = np.hypot(real[:, 0], real[:, 1]); R["s_dist"] = np.hypot(smp[:, 0, 0], smp[:, 0, 1])
        R["g_dist"] = np.hypot(g[:, 0, 0], g[:, 0, 1])
        R["r_speed"] = np.hypot(real[:, 0] - real[:, 2], real[:, 1] - real[:, 3]) * 2
        R["s_speed"] = np.hypot(smp[:, 0, 0] - smp[:, 0, 2], smp[:, 0, 1] - smp[:, 0, 3]) * 2
        R["g_speed"] = np.nan
        R["r_dir"] = np.arctan2(real[:, 1], real[:, 0]); R["s_dir"] = np.arctan2(smp[:, 0, 1], smp[:, 0, 0])
        R["g_dir"] = np.arctan2(g[:, 0, 1], g[:, 0, 0])
        vang = np.arctan2(cv[:, 1], cv[:, 0])
        wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
        R["r_turn"] = np.where(R.spb.values > 0, wrap(R.r_dir.values - vang), np.nan)
        R["s_turn"] = np.where(R.spb.values > 0, wrap(R.s_dir.values - vang), np.nan)
        R["cv_dist"] = np.hypot(cv[:, 0], cv[:, 1]); R["cv_dir"] = np.arctan2(cv[:, 1], cv[:, 0])
        R["pit"] = (np.hypot(smp[:, :, 0], smp[:, :, 1]) < R.r_dist.values[:, None]).mean(1)
        R["es_lib"] = energy(smp[:, :, :2], real[:, :2])
        R["es_glob"] = energy(g, real[:, :2])
        R["es_cv"] = np.linalg.norm(cv - real[:, :2], axis=1)
        res.append(R)
        print("fold", k, file=sys.stderr, flush=True)
    R = pd.concat(res, ignore_index=True)

    def cmp(g):
        o = dict(n=int(len(g)))
        for v in ("dist", "speed", "dir"):
            o[f"ks_{v}_lib"] = round(float(ks_2samp(g[f"r_{v}"], g[f"s_{v}"]).statistic), 3)
            o[f"w1_{v}_lib"] = round(float(wasserstein_distance(g[f"r_{v}"], g[f"s_{v}"])), 3)
            if v != "speed":
                o[f"ks_{v}_uncond"] = round(float(ks_2samp(g[f"r_{v}"], g[f"g_{v}"]).statistic), 3)
        gt = g[g.r_turn.notna()]
        if len(gt) > 50:
            o["ks_turn_lib"] = round(float(ks_2samp(gt.r_turn, gt.s_turn).statistic), 3)
            o["median_abs_turn_deg_real"] = round(float(np.degrees(gt.r_turn.abs().median())), 1)
            o["median_abs_turn_deg_lib"] = round(float(np.degrees(gt.s_turn.abs().median())), 1)
        o["ks_dist_cv"] = round(float(ks_2samp(g.r_dist, g.cv_dist).statistic), 3)
        o["ks_dir_cv"] = round(float(ks_2samp(g.r_dir, g.cv_dir).statistic), 3)
        o["median_dist_real"] = round(float(g.r_dist.median()), 2); o["median_dist_lib"] = round(float(g.s_dist.median()), 2)
        o["pit_ks_uniform"] = round(float(ks_2samp(g.pit, np.linspace(0, 1, 2001)).statistic), 3)
        o["energy_lib"] = round(float(g.es_lib.mean()), 3); o["energy_uncond"] = round(float(g.es_glob.mean()), 3)
        o["energy_cv"] = round(float(g.es_cv.mean()), 3)
        return o

    rep = dict(n_rows_bank=int(len(B)), n_eval=int(len(R)), backoff_levels=R.lev.value_counts(normalize=True).round(3).to_dict(),
               overall=cmp(R), detected_only=cmp(R[R.det]),
               by_role={k: cmp(g) for k, g in R.groupby("role")},
               by_phase={k: cmp(g) for k, g in R.groupby("ph")},
               by_speed_band={str(k): cmp(g) for k, g in R.groupby("spb")},
               by_role_speed={f"{a}|{b}": cmp(g) for (a, b), g in R.groupby(["role", "spb"]) if len(g) >= 300},
               worst_cells_ks_dist=sorted([(f"{a}|{b}|{c}", round(float(ks_2samp(g.r_dist, g.s_dist).statistic), 3), len(g))
                                           for (a, b, c), g in R.groupby(["role", "ph", "spb"]) if len(g) >= 300], key=lambda t: -t[1])[:8])
    # match bootstrap of the energy-score gain v constant velocity and v unconditional
    fm = R.assign(m=R.fold)  # folds as clusters are coarse; use frame-level row blocks per fold
    rep["energy_gain_v_cv"] = round(float((R.es_cv - R.es_lib).mean()), 3)
    rep["energy_gain_v_uncond"] = round(float((R.es_glob - R.es_lib).mean()), 3)
    rep["energy_gain_v_cv_by_fold"] = R.groupby("fold").apply(lambda g: round(float((g.es_cv - g.es_lib).mean()), 3)).to_dict()
    (OUT / f"nte_sim_movelib_{'v2' if ROT else 'v1'}.json").write_text(json.dumps(rep, indent=1, default=str))
    if ROT:
        B.assign(heading_rad=heading(P, sgn)).to_parquet(OUT / "nte_sim_movelib_bank.parquet")
    print(json.dumps({k: rep[k] for k in ("by_speed_band", "overall", "detected_only", "by_role", "energy_gain_v_cv", "energy_gain_v_uncond", "backoff_levels", "worst_cells_ks_dist", "energy_gain_v_cv_by_fold")}, indent=1, default=str))
