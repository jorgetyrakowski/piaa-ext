"""Report Fig. 5: gain of each step of the from-baseline ladder (test mAP, delta vs the previous row, 95% CI),
one small multiple per dataset, from results/final_report.json.

  python tools/fig_ladder.py  -> report/figs/ladder.pdf
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from piaa_ext.config import RESULTS, ROOT  # noqa: E402

R = json.load(open(os.path.join(RESULTS, "final_report.json")))
OUT = os.path.join(ROOT, "report", "figs", "ladder.pdf")
DSS = [("voc07", "VOC07"), ("voc12", "VOC12"), ("coco", "COCO"), ("nus", "NUS-WIDE")]
STEPS = [("text", "Text (prompts, descriptions)"), ("views", "Multi-scale crops"), ("full", "Full-frame crops"),
         ("bank", "Diverse bank + CS"), ("local", "Local [CLS]"), ("ens", "[CLS] ensemble"), ("head", "[CLS] head"),
         ("xi", "Cross-image"), ("es", "Evidence scaling")]
BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def main():
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 2.35), sharey=True)
    ys = list(range(len(STEPS)))[::-1]
    for ax, (ds, name) in zip(axs, DSS):
        L = R[ds]["ladder"]
        d = [L[g]["d_prev"] for g, _ in STEPS]
        lo = [L[g]["d_prev"] - L[g]["lo_prev"] for g, _ in STEPS]
        hi = [L[g]["hi_prev"] - L[g]["d_prev"] for g, _ in STEPS]
        ax.barh(ys, d, height=0.62, color=BLUE, edgecolor="white", linewidth=1.0, zorder=2)
        ax.errorbar(d, ys, xerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5, zorder=3)
        ax.axvline(0, color=INK2, lw=0.8, zorder=1)
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        top = sorted(range(len(d)), key=lambda i: -d[i])[:2]
        for i in top:  # selective direct labels: the two largest steps
            ax.text(max(d[i], 0) + (L[STEPS[i][0]]["hi_prev"] - d[i]) + 0.05 * max(d), ys[i], f"+{d[i]:.2f}",
                    va="center", fontsize=6.5, color=INK)
        b0, fin = L["B0"]["test"], L["es"]["test"]
        ax.set_title(f"{name}\n{b0:.2f} → {fin:.2f}", fontsize=7.5, color=INK)
        ax.set_xlim(min(0, min(d)) - 0.05, max(h + x for h, x in zip(hi, d)) * 1.35)
        ax.tick_params(axis="x", labelsize=6.5, colors=INK2, length=2)
        ax.tick_params(axis="y", length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    axs[0].set_yticks(ys)
    axs[0].set_yticklabels([s for _, s in STEPS], fontsize=7, color=INK)
    fig.supxlabel("test mAP gain over the previous step (95% CI)", fontsize=7, color=INK2, y=0.01)
    plt.tight_layout(pad=0.3, w_pad=0.6)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT.replace(".pdf", ".png"), dpi=200, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
