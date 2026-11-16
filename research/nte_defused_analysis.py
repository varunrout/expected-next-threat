"""Defused danger kill test, part 3: verdict against the pre-registered rules in nte_defused_events.py.
Match bootstrap (1000) for every interval. Associations only."""
import json, sys
import numpy as np, pandas as pd
from nte_common import OUT, FPS

R = pd.read_parquet(OUT / "nte_defused_attrib.parquet")
S = pd.read_parquet(OUT / "nte_action_scored.parquet", columns=["match_id", "frame", "tp", "tte", "ent_full"])
S["fe"] = S.frame + np.round(S.tte * FPS).astype(int)
T3 = pd.read_parquet(OUT / "nte_step3_frames.parquet", columns=["match_id", "frame", "any5", "shot5", "box5"])
rng = np.random.default_rng(5)
B = 1000
rep = {}


def boot(df, stat):
    ms = df.match_id.unique(); grp = {m: g for m, g in df.groupby("match_id")}
    est = stat(df); bs = []
    for _ in range(B):
        bs.append(stat(pd.concat([grp[m] for m in rng.choice(ms, len(ms))], ignore_index=True)))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(est=round(float(est), 4), ci95=[round(float(lo), 4), round(float(hi), 4)])


R1 = R[R.dt == "1s"].copy(); R6 = R[R.dt == "0.6s"].copy()
E = R1[R1.kind == "drop"].copy(); P = R1[R1.kind == "placebo"].copy()

# reimplementation check
rep["check_corr_E00_v_engine"] = round(float(np.corrcoef(R1.E00, R1.ent0)[0, 1]), 4)
rep["check_corr_E11_v_engine"] = round(float(np.corrcoef(R1.E11, R1.ent1)[0, 1]), 4)
rep["check_max_abs_diff_E00"] = round(float((R1.E00 - R1.ent0).abs().max()), 6)
rep["n_events"] = int(len(E)); rep["n_matches_with_events"] = int(E.match_id.nunique()); rep["n_placebo"] = int(len(P))
rep["n_events_ratio_le_05"] = int((E.ent1 / E.ent0 <= 0.5).sum())

# shares of the drop (ratio of sums)
for part in ("def_part", "att_part", "clock", "inter"):
    rep[f"share_{part}"] = boot(E, lambda g, p=part: g[p].sum() / g["drop"].sum())
rep["median_abs_inter_over_drop"] = round(float((E.inter.abs() / E["drop"].abs()).median()), 4)
# defender effect normalised by starting ENT: drops v placebo
E["def_rel"] = E.def_part / E.E00; P["def_rel"] = P.def_part / P.E00
E["att_rel"] = E.att_part / E.E00; P["att_rel"] = P.att_part / P.E00
both = pd.concat([E.assign(isdrop=1), P.assign(isdrop=0)], ignore_index=True)
rep["def_rel_drop_minus_placebo"] = boot(both, lambda g: g[g.isdrop == 1].def_rel.mean() - g[g.isdrop == 0].def_rel.mean())
rep["att_rel_drop_minus_placebo"] = boot(both, lambda g: g[g.isdrop == 1].att_rel.mean() - g[g.isdrop == 0].att_rel.mean())
rep["placebo_mean_def_rel"] = round(float(P.def_rel.mean()), 4); rep["placebo_mean_att_rel"] = round(float(P.att_rel.mean()), 4)
rep["drop_mean_def_rel"] = round(float(E.def_rel.mean()), 4); rep["drop_mean_att_rel"] = round(float(E.att_rel.mean()), 4)


def label(g):
    sd = g.def_part / g["drop"]; sa = g.att_part / g["drop"]
    return np.where(sd >= 0.6, "defender_led", np.where(sa >= 0.6, "attacker_led", "mixed"))


E["lead"] = label(E)
rep["lead_counts"] = E.lead.value_counts().to_dict()
# stability across window: same t0 at 0.6 s
E6 = R6[R6.kind == "drop"].set_index(["match_id", "frame"])
E6 = E6[E6["drop"] < 0]
j = E.set_index(["match_id", "frame"]).join(E6[["def_part", "att_part", "drop"]], rsuffix="_6", how="inner")
s1 = j.def_part / (j.def_part.abs() + j.att_part.abs()); s6 = j.def_part_6 / (j.def_part_6.abs() + j.att_part_6.abs())
rep["stability_0p6s"] = dict(n=int(len(j)), spearman_def_balance=round(float(pd.Series(s1).corr(pd.Series(s6), method="spearman")), 3),
                             same_dominant_side=round(float(((j.def_part < j.att_part) == (j.def_part_6 < j.att_part_6)).mean()), 3))

# which engine part fell, and pressure on the carrier
for lead in ("defender_led", "attacker_led", "mixed"):
    g = E[E.lead == lead]
    if len(g) == 0:
        continue
    dd = g["drop"].sum()
    rep[f"parts_{lead}"] = dict(n=int(len(g)), carry=round(float((g.E11_carry - g.E00_carry).sum() / dd), 3),
                                pas=round(float((g.E11_pas - g.E00_pas).sum() / dd), 3), shot=round(float((g.E11_shot - g.E00_shot).sum() / dd), 3),
                                median_d1_change_m=round(float((g.E11_d1 - g.E00_d1).median()), 2),
                                median_pmax_change=round(float((g.E11_pmax - g.E00_pmax).median()), 3),
                                median_pkeep_change=round(float((g.E11_p_keep - g.E00_p_keep).median()), 3))

# rebound within 2 s after t1 (same player possession)
Sk = S.set_index(["match_id", "frame"])
fe_of = S.set_index(["match_id", "frame"]).fe
reb = []; ended = []
for r in E.itertuples():
    fe = fe_of.get((r.match_id, r.frame))
    t1 = r.frame + FPS
    w = S[(S.match_id == r.match_id) & (S.fe == fe) & (S.frame > t1) & (S.frame <= t1 + 2 * FPS)]
    ended.append(len(w) == 0)
    reb.append(bool((w.ent_full >= 0.9 * r.ent0).any()))
E["rebound"] = reb; E["ended2s"] = ended
rep["rebound_share"] = boot(E, lambda g: g.rebound.mean())
rep["rebound_by_lead"] = E.groupby("lead").rebound.mean().round(3).to_dict()
rep["possession_ended_within_2s_after_t1"] = round(float(np.mean(ended)), 3)

# outcome: danger in 5 s from t1, events v non-drop high pairs matched on ENT(t0) decile
S1 = S[["match_id", "tp", "fe", "frame", "ent_full"]].copy(); S1["frame"] -= FPS
Pm = S.merge(S1, on=["match_id", "tp", "fe", "frame"], suffixes=("", "_1"))
q75 = float(S.ent_full.quantile(0.75))
hi = Pm[Pm.ent_full >= q75].copy(); hi["ratio"] = hi.ent_full_1 / hi.ent_full
hi["t1"] = hi.frame + FPS
hi = hi.merge(T3.rename(columns={"frame": "t1"}), on=["match_id", "t1"], how="inner")
hi["bin0"] = pd.qcut(hi.ent_full, 10, labels=False)
hi["isdrop"] = hi.set_index(["match_id", "frame"]).index.isin(E.set_index(["match_id", "frame"]).index).astype(int)
ctrl = hi[hi.ratio > 0.67]
lead_of = E.set_index(["match_id", "frame"]).lead
hi["lead"] = [lead_of.get((m, f), "") for m, f in zip(hi.match_id, hi.frame)]
rep["n_events_with_outcome"] = int(hi.isdrop.sum())


def matched_diff(df, y, sel=None):
    ev = df[df.isdrop == 1] if sel is None else df[(df.isdrop == 1) & (df.lead == sel)]
    co = df[(df.isdrop == 0) & (df.ratio > 0.67)]
    cm = co.groupby("bin0")[y].mean()
    return float((ev[y] - ev.bin0.map(cm)).mean())


for y in ("any5", "shot5", "box5"):
    rep[f"outcome_{y}_event_minus_ent0_matched"] = boot(hi, lambda g, y=y: matched_diff(g, y))
    rep[f"outcome_{y}_base_rate_controls"] = round(float(ctrl[y].mean()), 4)
for lead in ("defender_led", "attacker_led"):
    rep[f"outcome_any5_{lead}_minus_ent0_matched"] = boot(hi, lambda g, l=lead: matched_diff(g, "any5", l))
# matched on ENT(t1): does the drop history add anything beyond the current ENT?
allp = Pm.copy(); allp["t1"] = allp.frame + FPS
allp = allp.merge(T3.rename(columns={"frame": "t1"}), on=["match_id", "t1"], how="inner")
allp["bin1"] = pd.qcut(allp.ent_full_1, 20, labels=False, duplicates="drop")
allp["isdrop"] = allp.set_index(["match_id", "frame"]).index.isin(E.set_index(["match_id", "frame"]).index).astype(int)
allp["ratio"] = allp.ent_full_1 / allp.ent_full


def matched_diff1(df):
    ev = df[df.isdrop == 1]; co = df[(df.isdrop == 0) & (df.ratio > 0.67)]
    cm = co.groupby("bin1").any5.mean()
    return float((ev.any5 - ev.bin1.map(cm)).mean())


rep["outcome_any5_event_minus_ent1_matched"] = boot(allp, matched_diff1)

# verdict
k = {}
k["K1_events_ge_200"] = rep["n_events"] >= 200
k["K2_rebound_le_50pct"] = rep["rebound_share"]["est"] <= 0.5
k["K3_interaction_median_le_035"] = rep["median_abs_inter_over_drop"] <= 0.35
k["K4_def_share_ge_25pct_and_above_placebo"] = (rep["share_def_part"]["est"] >= 0.25) and (rep["def_rel_drop_minus_placebo"]["ci95"][1] < 0)
k["K5_danger_lower_than_ent0_matched"] = rep["outcome_any5_event_minus_ent0_matched"]["ci95"][1] < 0
rep["rules_passed"] = k
rep["verdict"] = "continue" if all(k.values()) else "kill: " + ", ".join(n for n, v in k.items() if not v)
E.to_parquet(OUT / "nte_defused_events_scored.parquet")
(OUT / "nte_defused_report.json").write_text(json.dumps(rep, indent=1, default=str))
print(json.dumps(rep, indent=1, default=str))
