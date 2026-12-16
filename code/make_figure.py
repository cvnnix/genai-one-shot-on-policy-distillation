"""Redraws the paper's Figure 8 numbers (on-policy, math, step 300) as one figure."""
from pathlib import Path

import matplotlib.pyplot as plt

labels = ["1 query", "4 queries", "16 queries", "Full data\n(~17k)"]
coverage = [71.5, 79.8, 98.9, 100.0]    # state coverage, %
accuracy = [66.9, 69.9, 70.9, 70.8]     # avg validation accuracy, %
blue, ink, muted = "#257de0", "#191919", "#666666"

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, vals, title, ylim, base in [
    (axes[0], coverage, "State coverage (%)", (0, 110), 0),
    (axes[1], accuracy, "Avg. validation accuracy (%)", (57, 73), 57),
]:
    if base == 0:   # bars only when the axis starts at zero
        ax.bar(labels, vals, color=blue, width=0.55)
    else:           # a zoomed axis gets dots, not bars
        ax.plot(labels, vals, "o", color=blue, markersize=10); ax.set_xlim(-0.5, 3.5)
    for x, v in enumerate(vals):
        ax.text(x, v + (ylim[1] - ylim[0]) * 0.045, f"{v:.1f}", ha="center", color=ink, fontsize=10)
    ax.set_title(title, color=ink, fontsize=12, loc="left")
    ax.set_ylim(*ylim)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=muted)
    ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
axes[1].axhline(59.1, color=muted, ls=":", lw=1)
axes[1].text(-0.2, 59.5, "student before training: 59.1", ha="left", color=muted, fontsize=9)
fig.suptitle("A few diverse queries reach almost all states and match full-data OPD",
             color=ink, fontsize=13, x=0.01, ha="left")
fig.text(0.01, 0.01, "Data: Fu, He, Zuo et al. (2026), Fig. 7-8. Math, R1-Distill-1.5B student, step 300.",
         color=muted, fontsize=8)
fig.tight_layout(rect=(0, 0.04, 1, 0.94))
fig.savefig(Path(__file__).resolve().parent.parent / "assets" / "coverage_vs_accuracy.png", dpi=150)
