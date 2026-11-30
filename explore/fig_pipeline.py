"""Pipeline diagram (PNG for slides): PIAA (gray) vs our additions (orange).  python -m explore.fig_pipeline"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

fig, ax = plt.subplots(figsize=(15, 6.2))
ax.set_xlim(0, 15)
ax.set_ylim(0, 6.2)
ax.axis("off")
G, O = "#d9d9d9", "#ffbf80"


def box(x, y, w, h, text, c, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=c, ec="k", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12, lw=1))


box(0.2, 2.6, 1.6, 1.0, "Image\n(672 px)", G)
# patch branch
box(2.3, 4.3, 2.2, 1.2, "Multi-scale grid\n1×1+2×2+3×3+4×4\n= 30 crops of 224", O)
box(5.0, 4.3, 2.0, 1.2, "SC-CLIP B/16\n(dense features;\nbatch fix)", G)
box(7.5, 4.3, 2.1, 1.2, "PVCL (GDA)\nlabel-free bank;\nStage-II T chosen on train", G)
box(10.1, 4.3, 2.2, 1.2, "max per crop\n→ mean over scales\n(or global max)", O)
# cls branch
box(2.3, 1.0, 2.2, 1.6, "per-crop CLS (B/16)\n+ global CLS of\nL/14 · EVA02-L · SigLIP2", O)
box(5.0, 1.0, 2.0, 1.6, "cos(CLS, text)\nscene/single prompts\n(chosen on train)", O)
box(7.5, 1.0, 2.1, 1.6, "(global + max local)/2\nweighted average\nacross backbones", O)
# fusion
box(12.8, 2.6, 2.0, 1.0, "0.9·softmax(Tp·patch)\n+ 0.1·softmax(Tc·CLS)\nTp, Tc chosen on train", G, fs=8)
arrow(1.8, 3.3, 2.3, 4.9)
arrow(1.8, 2.9, 2.3, 1.8)
for x0, x1, y in ((4.5, 5.0, 4.9), (7.0, 7.5, 4.9), (9.6, 10.1, 4.9), (4.5, 5.0, 1.8), (7.0, 7.5, 1.8)):
    arrow(x0, y, x1, y)
arrow(12.3, 4.9, 13.4, 3.6)
arrow(9.6, 1.8, 13.4, 2.6)
ax.text(7.5, 6.0, "Patch branch (small objects): +1.1–1.4 VOC, +4–5 COCO", ha="center", fontsize=10, color="#b35900")
ax.text(5.5, 0.4, "CLS branch (global context): +0.7 VOC, +3.5 COCO, +2.1 NUS (ensemble)", ha="center", fontsize=10, color="#b35900")
ax.text(0.2, 5.55, "gray = original PIAA   ·   orange = our extensions (training-free)", fontsize=9)
plt.savefig("results/fig_pipeline.png", dpi=130, bbox_inches="tight")
print("saved results/fig_pipeline.png")
