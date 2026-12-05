"""Report Fig. 4: chosen examples with activation maps (results/gallery.json).

Columns = examples. Rows: image | CLIP ViT-B/16 [CLS] attention | PIAA patch scores for the map class (one 224 px
view of the centre square; hatched = never seen) | ours (max over the 60 crops, final bank and text of the dataset)
| predictions (top-k, k = number of true labels; green = correct).

  python tools/fig_gallery.py        -> report/figs/gallery.pdf (+ .png)
"""
import json
import os
import sys
import textwrap

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from piaa_ext.config import RESULTS, ROOT  # noqa: E402
from piaa_ext.data import classes_of, image_path  # noqa: E402
from piaa_ext.encoders import load_scclip, vclip  # noqa: E402
from piaa_ext.data import read_split  # noqa: E402
from tools.qual import GREEN, RED, centre_map, clip_attention, coco_boxes, hatch_outside, heads_for, load, maps, overlay  # noqa: E402

OUT = os.path.join(ROOT, "report", "figs", "gallery.pdf")


@torch.no_grad()
def main():
    picks = json.load(open(os.path.join(RESULTS, "gallery.json")))["examples"]
    model = load_scclip()
    cm, cpre = vclip.load("ViT-B/16", device="cuda")
    cm.eval()
    preds, heads, cols = {}, {}, []
    for e in picks:
        ds, i = e["dataset"], e["index"]
        if ds not in preds:
            preds[ds], heads[ds] = load(ds), heads_for(ds)
        s0, s1, y = preds[ds]
        names = classes_of(ds)
        k = int(y[i].sum())
        top0, top1 = s0[i].argsort(descending=True)[:k].tolist(), s1[i].argsort(descending=True)[:k].tolist()
        c = names.index(e["class"])
        img = Image.open(image_path(f"{ds}_test", i)).convert("RGB")
        mp, mo, geom = maps(model, img, heads[ds], c)
        ma = centre_map(clip_attention(cm, cpre, img), geom)
        box = []
        if ds == "coco" and not e["wrong"]:
            ids, _ = read_split("coco_test")
            iid = int(ids[i].split("_")[-1])
            bx, cat = coco_boxes([iid], [c])
            box = bx.get((iid, cat[c]), [])
        cols.append(dict(tag=e["title"], img=img, ma=ma, mp=mp, mo=mo, geom=geom, cls=e["class"], wrong=e["wrong"], box=box,
                         gt=[names[q] for q in torch.where(y[i])[0]], p0=[names[q] for q in top0], p1=[names[q] for q in top1]))
    draw(cols)


def draw(cols):
    n = len(cols)
    fig = plt.figure(figsize=(7.16, 6.3))
    rows = ["Image", "CLIP [CLS]\nattention", "PIAA", "Ours"]
    top, img_h, gap = 0.955, 0.155, 0.006
    left, wcol = 0.075, (1 - 0.075) / n
    for j, e in enumerate(cols):
        W, H = e["img"].size
        x0 = left + j * wcol
        fig.text(x0 + wcol / 2, top + 0.032, f"({chr(97 + j)}) {e['tag']}", ha="center", va="bottom", fontsize=5.9, weight="bold")
        fig.text(x0 + wcol / 2, top + 0.006, f"map: \u201c{e['cls']}\u201d" + (" (wrong)" if e["wrong"] else ""), ha="center",
                 va="bottom", fontsize=5.8, color=RED if e["wrong"] else "#191919")
        for r in range(4):
            ax = fig.add_axes([x0 + 0.003, top - (r + 1) * img_h - r * gap, wcol - 0.006, img_h])
            ax.set_anchor("C")
            ax.imshow(e["img"], extent=(0, W, H, 0))
            if r == 1:
                overlay(ax, e["img"], e["ma"]); hatch_outside(ax, e["img"], e["geom"])
            elif r == 2:
                overlay(ax, e["img"], e["mp"]); hatch_outside(ax, e["img"], e["geom"])
            elif r == 3:
                overlay(ax, e["img"], e["mo"])
            if r >= 2:
                for b in e["box"]:
                    ax.add_patch(mpatches.Rectangle((b[0], b[1]), b[2], b[3], fill=False, ec="#00e5ff", lw=0.7))
            ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_xticks([]); ax.set_yticks([])
            for sp_ in ax.spines.values():
                sp_.set_linewidth(0.4)
        # predictions
        yv = top - 4 * img_h - 3 * gap - 0.035
        gt = set(e["gt"])
        tl = textwrap.wrap("Truth: " + ", ".join(e["gt"]), 24)
        fig.text(x0 + 0.004, yv, "\n".join(tl), fontsize=5.4, va="top", linespacing=1.15)
        yv -= 0.012 + 0.021 * len(tl)
        for lab, ps in (("PIAA", e["p0"]), ("Ours", e["p1"])):
            fig.text(x0 + 0.004, yv, lab + ":", fontsize=5.6, va="top", weight="bold")
            yv -= 0.024
            for p in ps:
                fig.text(x0 + 0.012, yv, ("✓ " if p in gt else "✗ ") + p, fontsize=5.4, va="top", color=GREEN if p in gt else RED)
                yv -= 0.021
            yv -= 0.006
    for r, lab in enumerate(rows):
        fig.text(left - 0.006, top - (r + 0.5) * img_h - r * gap, lab, ha="right", va="center", fontsize=6.4, weight="bold")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=400, bbox_inches="tight", pad_inches=0.02)  # images inside the PDF are resampled at this dpi
    fig.savefig(OUT.replace(".pdf", ".png"), dpi=220, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
