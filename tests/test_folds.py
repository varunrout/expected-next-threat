"""Out-of-fold integrity: no match is scored by anything that saw it.

fit_engine is run with fake models that only record which matches they were fitted on, so the test needs
no data and no training.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from expected_next_threat import training
from expected_next_threat.data import MATCH_IDS


def test_real_folds_partition_the_matches():
    flat = [m for fm in training.FOLDS for m in fm]
    assert sorted(flat) == sorted(MATCH_IDS) and len(set(flat)) == len(flat) == 20


class FakeModel:
    fits = []

    def __init__(self, *a, **k):
        self.temperature = 1.0

    def fit(self, D, **k):
        FakeModel.fits.append((type(self).__name__, frozenset(D.match_id.unique())))
        return self


class FakeReceiver(FakeModel):
    def predict(self, Cf, groups):
        return np.zeros(len(Cf))


class FakeAction(FakeModel):
    def predict(self, F):
        return np.full((len(F), 4), 0.25)


class FakeCarry(FakeModel):
    def predict(self, F):
        z = np.zeros(len(F))
        return {"dx": (z, z + 1), "dy_out": (z, z + 1)}


class FakeEngine:
    scored = []

    def __init__(self, xt, xg, receiver, action, carry, shot_calibrator=None, danger=None):
        self.xt, self.xg = xt, xg

    def pass_layer(self, M, C):
        FakeEngine.scored.append((M.match_id, self.xt))     # which value map scores this match
        return pd.DataFrame(dict(ent=np.ones(len(C))))

    def carry_value(self, F, L, W):
        return np.zeros(len(F)), {}


def test_nothing_scores_a_match_it_was_fitted_on(monkeypatch):
    ids = tuple(range(1, 11))
    folds = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10))
    FakeModel.fits, FakeEngine.scored = [], []
    map_fits, stage2 = [], {}

    def prepare(match_ids, quiet):
        ms = {m: SimpleNamespace(match_id=m, pitch_length=105.0, pitch_width=68.0) for m in match_ids}
        return ms, pd.DataFrame(dict(match_id=list(match_ids))), ("xt", frozenset(match_ids)), "xg_all"

    def fit_value_maps(ms, pp, exclude=()):
        map_fits.append(frozenset(m for m in ms if m not in exclude))
        return ("xt", map_fits[-1]), "xg"

    def receiver_rows(M, pp):
        n = 6
        return pd.DataFrame(dict(match_id=M.match_id, frame_uid=M.match_id * 100 + np.arange(n), y=1, w=1.0))

    def carrier_frames(M, pp, drop_untracked=True):
        return pd.DataFrame(dict(frame=np.arange(6) * 2 + 10, carrier_slot=0, tp=1, team_id=1, sign=1.0, t_on_ball=0.0))

    def action_rows(M, C, agg, xt, xg):
        act = np.array(["keep", "pass", "shot", "other", "keep", "keep"])
        return pd.DataFrame(dict(match_id=M.match_id, frame=C.frame.values, tp=1, act=act, tte=1.0, ent=1.0, xg_here=0.1,
                                 dx=0.0, dy_out=0.0, y=pd.Series(act).map({c: i for i, c in enumerate(training.CLASSES)}).values))

    def fit_stage2(engine, oof, A, ms, pp, carriers, folds, log, xt_by_match, fold_models=None):
        stage2["oof"], stage2["xt_by_match"] = oof, xt_by_match
        fold_models["shot"], fold_models["danger"] = [None] * len(folds), [None] * len(folds)
        return engine, oof

    for name, obj in dict(prepare=prepare, fit_value_maps=fit_value_maps, receiver_rows=receiver_rows,
                          finish_receiver_rows=lambda C: C, carrier_frames=carrier_frames, action_rows=action_rows,
                          fit_stage2=fit_stage2, ReceiverModel=FakeReceiver, ActionModel=FakeAction, CarryModel=FakeCarry,
                          NextThreatEngine=FakeEngine).items():
        monkeypatch.setattr(training, name, obj)
    fit = training.fit_engine(match_ids=ids, folds=folds, log=lambda s: None, fold_value_maps=True)

    # 1. every match is in exactly one scoring fold, and the oof table covers them all
    assert sorted(stage2["oof"].match_id.unique()) == sorted(ids)
    assert sorted(m for fm in folds for m in fm) == sorted(ids)
    # 2. every fold-k model was fitted without fold k
    per_kind = {}
    for kind, seen in FakeModel.fits:
        per_kind.setdefault(kind, []).append(seen)
    assert set(per_kind) == {"FakeReceiver", "FakeAction", "FakeCarry"}
    for kind, fits in per_kind.items():
        # fit order in fit_engine: receiver folds then receiver all; action and carry all, then their folds
        fold_fits, final = (fits[:len(folds)], fits[-1]) if kind == "FakeReceiver" else (fits[1:], fits[0])
        assert len(fold_fits) == len(folds), kind
        for k, seen in enumerate(fold_fits):
            assert not seen & set(folds[k]), (kind, k)
            assert seen == set(ids) - set(folds[k]), (kind, k)
        assert final == frozenset(ids), kind          # the final model sees all matches
    # 3. the xT/xG maps that score fold k were fitted without fold k
    fold_map_fits = [s for s in map_fits if s != frozenset(ids)]
    assert len(fold_map_fits) == len(folds)
    for k, s in enumerate(fold_map_fits):
        assert not s & set(folds[k]) and s == set(ids) - set(folds[k])
    assert len(FakeEngine.scored) == len(ids)
    for m, tag in FakeEngine.scored:
        assert m not in tag[1], m                       # the map that built this match's pass layer excluded it
    for m, tag in stage2["xt_by_match"].items():
        assert m not in tag[1], m                       # and so did the map used for its ball and danger features
    assert set(fit.xt_by_match) == set(ids)
