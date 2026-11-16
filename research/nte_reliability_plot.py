"""Reliability curves for the receiver models (from the saved step-1 reports)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nte_common import OUT

r02 = json.loads((OUT / "nte_step1_report_lag2.json").read_text())["models"]
rl = json.loads((OUT / "nte_step1_live_report.json").read_text())
fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
for ax, key, title in [(axs[0], "reliability_candidate", "Every candidate"), (axs[1], "reliability_top1", "Top choice (confidence)")]:
    ax.plot([0, 1], [0, 1], color="#bbb", lw=1)
    for lab, cur, col in [("0.2 s before release: engine", r02["full"][key], "#2a6f97"),
                          ("0.2 s: positions only", r02["pos"][key], "#90be6d"),
                          ("0.2 s: distance only", r02["dist"][key], "#999"),
                          ("live (all carrier frames), pass-weighted", rl["live"][key], "#d62828")]:
        ax.plot([c["mean_p"] for c in cur], [c["obs"] for c in cur], "o-", ms=3.5, lw=1.3, color=col, label=lab)
    ax.set_title(title, fontsize=10); ax.set_xlabel("predicted P(receiver)"); ax.set_ylabel("observed share")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
axs[0].legend(fontsize=7.5, loc="upper left")
e = r02["full"]; l = rl["live"]
fig.suptitle(f"Receiver model calibration, leave-match-out. Engine at 0.2 s: top-1 {e['top1']:.1%}, ECE {e['ece_candidate']:.3f} (candidate) / "
             f"{e['ece_top1_conf']:.3f} (top-1). Live: top-1 {l['top1']:.1%}, ECE {l['ece_candidate']:.3f} / {l['ece_top1_conf']:.3f}", fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "nte_reliability.png", dpi=130)
print(OUT / "nte_reliability.png")
