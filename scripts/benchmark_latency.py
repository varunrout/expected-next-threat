"""Latency of the engine on one cached match, single-threaded.

    python scripts/benchmark_latency.py [match_id] [n_frames]

Two modes, both with OMP_NUM_THREADS=1:
  batch      predict_frames over every on-ball frame of the match at once
  per frame  what a live loop would do every 0.2 s: call predict_frames on the carrier's last 12 rows
             (2.2 s, the history the danger layer's trend features need) and keep the newest row.
             The newest row is checked against the batch output, so the two modes compute the same thing.

Times the model code only. Video decoding, detection, tracking and homography are not in the repo and not
in these numbers. Writes docs/fix_pass/latency.json.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

from expected_next_threat.data import FPS, load_match
from expected_next_threat.engine import NextThreatEngine
from expected_next_threat.possessions import carrier_frames, stitch_possessions

HISTORY = 12  # carrier rows kept per call: the current frame plus 11 earlier ones (2.2 s at 0.2 s steps)
COMPARE = ["p_keep", "p_pass", "p_shot", "p_other", "ent_full", "p_danger5"]


def cpu_name():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        return platform.processor() or "unknown"


def ram_gb():
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                        ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("tx", ctypes.c_ulonglong), ("ax", ctypes.c_ulonglong),
                        ("ae", ctypes.c_ulonglong)]
        m = MS(); m.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return round(m.tp / 2 ** 30, 1)
    except Exception:
        try:
            return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30, 1)
        except Exception:
            return None


def summary(ms):
    ms = np.asarray(ms)
    return dict(median_ms=round(float(np.median(ms)), 2), p95_ms=round(float(np.percentile(ms, 95)), 2),
                max_ms=round(float(ms.max()), 2))


def main(match_id=1996435, n_frames=600):
    match_id, n_frames = int(match_id), int(n_frames)
    engine = NextThreatEngine.pretrained()
    M = load_match(match_id)
    pp, _ = stitch_possessions(M.events)
    C = carrier_frames(M, pp).assign(match_id=M.match_id)
    n = len(C)

    engine.predict_frames(M, C.iloc[:200])           # warm up
    t0 = time.perf_counter()
    full = engine.predict_frames(M, C)
    batch_s = time.perf_counter() - t0

    idx = np.unique(np.linspace(HISTORY, n - 1, n_frames).astype(int))
    times, worst = [], 0.0
    for i in idx:
        W = C.iloc[i - HISTORY + 1:i + 1]
        t0 = time.perf_counter()
        out = engine.predict_frames(M, W)
        times.append((time.perf_counter() - t0) * 1000)
        # same frame, same tp history -> same numbers as the batch run
        a = out.iloc[-1][COMPARE].astype(float).values; b = full.iloc[i][COMPARE].astype(float).values
        worst = max(worst, float(np.nanmax(np.abs(a - b))) if np.isfinite(a).any() else 0.0)
    rep = dict(
        match_id=match_id, carrier_frames=int(n), carrier_frame_interval_ms=1000 * 2 // FPS, threads=1,
        batch=dict(total_s=round(batch_s, 2), ms_per_frame=round(1000 * batch_s / n, 3), frames_per_s=round(n / batch_s, 1)),
        per_frame=dict(history_rows=HISTORY, sampled_frames=int(len(idx)), **summary(times),
                       frames_per_s=round(1000 / float(np.median(times)), 1),
                       estimated_total_s_for_match=round(float(np.mean(times)) * n / 1000, 1),
                       max_abs_diff_vs_batch=worst),
        machine=dict(cpu=cpu_name(), logical_cores=os.cpu_count(), ram_gb=ram_gb(), os=platform.platform(), python=platform.python_version(),
                     packages={p: metadata.version(p) for p in ("numpy", "pandas", "lightgbm", "scikit-learn", "scipy")}))
    out_path = Path(__file__).resolve().parents[1] / "docs" / "fix_pass" / "latency.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))
    if len(sys.argv) > 3 and sys.argv[3] == "--profile":
        import cProfile, pstats
        W = C.iloc[n // 2 - HISTORY + 1:n // 2 + 1]
        pr = cProfile.Profile(); pr.enable()
        for _ in range(50):
            engine.predict_frames(M, W)
        pr.disable(); pstats.Stats(pr).sort_stats("cumulative").print_stats(15)


if __name__ == "__main__":
    main(*sys.argv[1:3])
