"""Plot the Kaggle step-1 shift results from results/kaggle_step1_summary.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
s = json.loads((ROOT / "results" / "kaggle_step1_summary.json").read_text())
TEXT, TEXT2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "axes.edgecolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
                     "axes.labelcolor": TEXT})
fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), sharex="col")
for col, kind, xlabel in [(0, "noise", "Gaussian noise σ (pixel scale 0-1)"), (1, "blur", "Gaussian blur σ (pixels)")]:
    rows = [r for r in s["shift_400_images_mc"] if r["corruption"] == kind]
    lv = [r["level"] for r in rows]
    ax = axes[0, col]
    ax.plot(lv, [r["accuracy"] for r in rows], color="#191919", lw=2, marker="o", ms=6, label="accuracy")
    ax.plot(lv, [1 - r["ece_15"] for r in rows], color="#666666", lw=2, ls="--", marker="o", ms=5, label="1 − ECE")
    ax.axhline(1 / 3, color="#ec4647", lw=1, ls=":")
    ax.text(lv[0], 1 / 3 + 0.02, "chance (3 classes)", ha="left", fontsize=8, color=TEXT2)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Gaussian {kind}", loc="left", fontsize=10.5, color=TEXT)
    ax = axes[1, col]
    ax.plot(lv, [r["mean_aleatoric"] for r in rows], color="#257de0", lw=2, marker="o", ms=6, label="aleatoric")
    ax.plot(lv, [r["mean_epistemic"] for r in rows], color="#f47230", lw=2, marker="o", ms=6, label="epistemic")
    ax.set_ylim(bottom=0)
    ax.set_xlabel(xlabel)
axes[0, 0].set_ylabel("accuracy / 1 − ECE")
axes[1, 0].set_ylabel("mean uncertainty (nats)")
axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
axes[1, 0].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle("Chest X-ray classifier under image corruption (MC dropout, T = 50, 400 test images)",
             x=0.01, ha="left", fontsize=11, color=TEXT)
fig.text(0.01, 0.005, "Kaggle run, 6 Dec 2026; values from results/kaggle_step1_summary.json.", fontsize=7.5, color=TEXT2)
fig.tight_layout(rect=(0, 0.02, 1, 0.96))
fig.savefig(ROOT / "results" / "kaggle_shift.png", dpi=200)
print("saved results/kaggle_shift.png")
