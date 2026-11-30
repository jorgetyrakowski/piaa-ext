"""Figure: PIAA sensitivity to the hidden fusion temperatures (Tc x Tp heatmaps, single-scale, upstream PVCL),
with the authors' per-dataset choice marked. Illustrative (test split); no selection is made from it.
  python -m explore.fig_temps -> results/fig_temps.png"""
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from explore.calib import load  # noqa: E402
from piaa_ext import aggregate as agg  # noqa: E402
from piaa_ext.metrics import ap_per_class  # noqa: E402

TCS, TPS = (5, 10, 20, 40, 80, 160), (50, 100, 200, 400, 800, 1600)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
for ax, ds, name in zip(axes, ("voc07", "coco", "nus"), ("VOC2007", "MS-COCO", "NUS-WIDE")):
    S, c, y = load(ds, "test")
    M = np.zeros((len(TCS), len(TPS)))
    for (i, Tc), (j, Tp) in itertools.product(enumerate(TCS), enumerate(TPS)):
        s = 0.9 * F.softmax(S["pmax"] * Tp, -1) + 0.1 * F.softmax(c * Tc, -1)
        M[i, j] = float(ap_per_class(s, y).nanmean())
    im = ax.imshow(M, cmap="viridis", aspect="auto")
    for (i, j) in itertools.product(range(len(TCS)), range(len(TPS))):
        ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7, color="w" if M[i, j] < M.max() - 2 else "k")
    t = agg.UPSTREAM_TEST_TEMPS[ds]
    ax.add_patch(plt.Rectangle((TPS.index(t["patch"]) - .5, TCS.index(t["cls"]) - .5), 1, 1, fill=False, ec="red", lw=2))
    ax.add_patch(plt.Rectangle((TPS.index(200) - .5, TCS.index(80) - .5), 1, 1, fill=False, ec="white", lw=1.5, ls="--"))
    ax.set_xticks(range(len(TPS)), TPS)
    ax.set_yticks(range(len(TCS)), TCS)
    ax.set_xlabel("Tp (patch softmax temperature)")
    ax.set_ylabel("Tc ([CLS] softmax temperature)")
    ax.set_title(f"{name}: mAP range {M.min():.1f}–{M.max():.1f}")
    plt.colorbar(im, ax=ax, fraction=0.046)
fig.suptitle("PIAA is highly sensitive to its (unreported) per-dataset temperatures. Red: authors' choice; dashed: VOC choice")
plt.tight_layout()
plt.savefig("results/fig_temps.png", dpi=120)
print("saved results/fig_temps.png")
