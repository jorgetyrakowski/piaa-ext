"""Candidate sheets for choosing the qualitative examples: the top test images of each category by per-image
recall@k gain of ours over PIAA (ties by reciprocal-rank gain). One sheet per category with numbered panels.
Categories: A small object (COCO), B object outside the centre square (COCO), C NUS-WIDE, D VOC2007, E VOC2012,
F failures (COCO); `multi`: G/H several objects (COCO / VOC2007).

  python tools/fig_candidates.py [multi]      -> candidates/*.png, candidates/candidates.json
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from piaa_ext.config import DATA_ROOT, ROOT  # noqa: E402
from piaa_ext.data import SPLITS, classes_of, read_split  # noqa: E402
from tools.qual import GREEN, RED, coco_boxes, coco_info, image_min_sides, load, topk_sets, zoom_inset  # noqa: E402

OUT = os.path.join(ROOT, "candidates")
N = 12


def ranked(gain, tie, ok, n):
    score = torch.where(ok, gain * 100 + tie, torch.full_like(gain, -1e9))
    o = score.argsort(descending=True)[:n]
    return [int(i) for i in o if score[i] > -1e8]


def sheet(name, title, items, ds):
    cols = 4
    rows = (len(items) + cols - 1) // cols
    fig = plt.figure(figsize=(4 * cols, 4.6 * rows))
    for j, it in enumerate(items):
        ax = fig.add_axes([(j % cols) / cols + 0.01, 1 - ((j // cols) + 1) / rows + 0.42 / rows, 1 / cols - 0.02, 0.52 / rows])
        im = Image.open(it["path"]).convert("RGB")
        W, H = im.size
        ax.imshow(im); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_xticks([]); ax.set_yticks([])
        for b in it.get("box", []):
            ax.add_patch(mpatches.Rectangle((b[0], b[1]), b[2], b[3], fill=False, ec="#00e5ff", lw=2))
        if it.get("box"):
            zoom_inset(ax, im, max(it["box"], key=lambda b: b[2] * b[3]))
        if it.get("centre"):
            s = min(W, H)
            ax.add_patch(mpatches.Rectangle(((W - s) / 2, (H - s) / 2), s, s, fill=False, ec="white", lw=1.6, ls="--"))
        ax.set_title(f"{it['id']}" + (f"  (key: {it['key']})" if it.get("key") else ""), fontsize=13, weight="bold")
        tx = fig.add_axes([(j % cols) / cols + 0.01, 1 - ((j // cols) + 1) / rows + 0.01 / rows, 1 / cols - 0.02, 0.40 / rows])
        tx.axis("off")
        gt = set(it["gt"])
        tx.text(0, 0.98, "Truth: " + ", ".join(it["gt"]), fontsize=10, va="top", wrap=True)
        yv = 0.66
        for lab, ps in (("PIAA:", it["p0"]), ("Ours:", it["p1"])):
            tx.text(0, yv, lab, fontsize=10, va="top", weight="bold")
            xx = 0.16
            for p in ps:
                tx.text(xx, yv, ("✓ " if p in gt else "✗ ") + p, fontsize=10, va="top",
                            color=GREEN if p in gt else RED)
                xx += 0.035 + 0.021 * len(p)
            yv -= 0.3
    fig.suptitle(title, fontsize=16, weight="bold", y=1.0 + 0.1 / rows)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=80, bbox_inches="tight")
    plt.close(fig)


def main():
    out = {}
    # COCO categories
    s0, s1, y = load("coco")
    in0, r0, m0 = topk_sets(s0, y)
    in1, r1, m1 = topk_sets(s1, y)
    k = y.sum(1)
    rel, inside_c, mside = coco_info()
    rescued = in1 & ~in0 & y
    ok = (k >= 2) & (k <= 4) & (mside >= 400)
    g, t = r1 - r0, m1 - m0
    ids, _ = read_split("coco_test")
    names = classes_of("coco")
    cats = {"A_small": ("A. COCO, small object recovered (object 0.4-3% of the image)", rescued & (rel >= 0.004) & (rel <= 0.03), False),
            "B_border": ("B. COCO, object near the border, outside the centre square PIAA sees (dashed)", rescued & ~inside_c & (rel >= 0.004), True)}
    for key, (title, msk, centre) in cats.items():
        sel = ranked(g, t, ok & msk.any(1), N)
        keyc = []
        for i in sel:
            rk0, rk1 = s0[i].argsort(descending=True).argsort(), s1[i].argsort(descending=True).argsort()
            keyc.append(max(torch.where(msk[i])[0].tolist(), key=lambda c: int(rk0[c] - rk1[c])))
        boxes, cat = coco_boxes([int(ids[i].split("_")[-1]) for i in sel], keyc)
        items = []
        for j, (i, c) in enumerate(zip(sel, keyc)):
            items.append(dict(id=f"{key[0]}{j + 1}", idx=i, key=names[c], centre=centre,
                              path=os.path.join(DATA_ROOT, SPLITS["coco_test"][1], ids[i] + ".jpg"),
                              gt=[names[q] for q in torch.where(y[i])[0]], p0=[names[q] for q in s0[i].argsort(descending=True)[:int(k[i])]],
                              p1=[names[q] for q in s1[i].argsort(descending=True)[:int(k[i])]],
                              box=boxes.get((int(ids[i].split("_")[-1]), cat[c]), [])))
        sheet(key, title, items, "coco")
        out[key] = items
    # failures (COCO)
    sel = ranked(-g, -t, ok, 8)
    items = [dict(id=f"F{j + 1}", idx=i, path=os.path.join(DATA_ROOT, SPLITS["coco_test"][1], ids[i] + ".jpg"),
                  gt=[names[q] for q in torch.where(y[i])[0]], p0=[names[q] for q in s0[i].argsort(descending=True)[:int(k[i])]],
                  p1=[names[q] for q in s1[i].argsort(descending=True)[:int(k[i])]]) for j, i in enumerate(sel)]
    sheet("F_failure", "F. COCO, largest losses of ours (failure cases)", items, "coco")
    out["F_failure"] = items
    # NUS / VOC07 / VOC12
    for key, ds, title, ms in (("C_nus", "nus", "C. NUS-WIDE (scene concepts)", 150), ("D_voc07", "voc07", "D. VOC2007", 300),
                               ("E_voc12", "voc12", "E. VOC2012", 300)):
        a0, a1, yy = load(ds)
        q0, rr0, mm0 = topk_sets(a0, yy)
        q1, rr1, mm1 = topk_sets(a1, yy)
        kk = yy.sum(1)
        sel = ranked(rr1 - rr0, mm1 - mm0, (kk >= 2) & (kk <= 4) & (image_min_sides(ds) >= ms), N)
        idsd, _ = read_split(f"{ds}_test")
        nm = classes_of(ds)
        items = [dict(id=f"{key[0]}{j + 1}", idx=i, path=os.path.join(DATA_ROOT, SPLITS[f"{ds}_test"][1], idsd[i] + ".jpg"),
                      gt=[nm[q] for q in torch.where(yy[i])[0]], p0=[nm[q] for q in a0[i].argsort(descending=True)[:int(kk[i])]],
                      p1=[nm[q] for q in a1[i].argsort(descending=True)[:int(kk[i])]]) for j, i in enumerate(sel)]
        sheet(key, title, items, ds)
        out[key] = items
    json.dump(out, open(os.path.join(OUT, "candidates.json"), "w"), indent=1)
    print({k_: [it["id"] for it in v] for k_, v in out.items()})


def multi():
    """G/H: several objects. Images with 3-5 true labels where PIAA already gets at least one right (it sees the
    dominant object) and ours gains most in recall@k (COCO: shorter side >= 400 px; VOC2007: >= 300 px)."""
    out = json.load(open(os.path.join(OUT, "candidates.json")))
    for key, ds, title, ms in (("G_multi_coco", "coco", "G. COCO, several objects (3-5 labels): PIAA gets the dominant one", 400),
                               ("H_multi_voc07", "voc07", "H. VOC2007, several objects (3-5 labels)", 300)):
        a0, a1, yy = load(ds)
        q0, rr0, mm0 = topk_sets(a0, yy)
        q1, rr1, mm1 = topk_sets(a1, yy)
        kk = yy.sum(1)
        ok = (kk >= 3) & (kk <= 5) & (rr0 > 0) & (image_min_sides(ds) >= ms)
        sel = ranked(rr1 - rr0, mm1 - mm0, ok, N)
        idsd, _ = read_split(f"{ds}_test")
        nm = classes_of(ds)
        items = [dict(id=f"{key[0]}{j + 1}", idx=i, path=os.path.join(DATA_ROOT, SPLITS[f"{ds}_test"][1], idsd[i] + ".jpg"),
                      gt=[nm[q] for q in torch.where(yy[i])[0]], p0=[nm[q] for q in a0[i].argsort(descending=True)[:int(kk[i])]],
                      p1=[nm[q] for q in a1[i].argsort(descending=True)[:int(kk[i])]]) for j, i in enumerate(sel)]
        sheet(key, title, items, ds)
        out[key] = items
    json.dump(out, open(os.path.join(OUT, "candidates.json"), "w"), indent=1)
    print({k_: [it["id"] for it in out[k_]] for k_ in ("G_multi_coco", "H_multi_voc07")})


if __name__ == "__main__":
    multi() if sys.argv[1:] == ["multi"] else main()
