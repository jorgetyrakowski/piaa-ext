"""Qualitative figure: COCO test images where multi-scale helps a small-object class most.
Shows image | single-scale GDA map | multi-scale map (max over the crops covering each location) for that class.

  python -m explore.fig_maps  -> results/fig_maps_coco.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

from piaa_ext import aggregate as agg  # noqa: E402
from piaa_ext.datasets import COCO_CLASSES, DATA_ROOT, SPLITS, label_matrix, read_split  # noqa: E402
from piaa_ext.extract import CACHE, load_backbone, patch_features  # noqa: E402
from piaa_ext.multiscale import BIG, PRE  # noqa: E402

SMALL = ["knife", "fork", "spoon", "mouse", "cell phone", "bottle", "cup", "sports ball", "traffic light", "remote"]
GRIDS = (1, 2, 3)


@torch.no_grad()
def maps_for(model, W, b, img, c):
    x = PRE(img).unsqueeze(0).cuda()
    G = 42
    acc = torch.full((G, G), 0.0, device="cuda")
    single = None
    for g in GRIDS:
        s = BIG // g
        for i in range(g):
            for j in range(g):
                cr = x[:, :, i * s:(i + 1) * s, j * s:(j + 1) * s]
                cr = F.interpolate(cr, size=(224, 224), mode="bicubic", antialias=True) if s != 224 else cr
                f = patch_features(model, "scclip", cr, "cuda").half()
                p = F.softmax((f @ W + b).float() / agg.GDA_TEMP, -1)[0, :, c].view(1, 1, 14, 14)
                cell = G // g
                up = F.interpolate(p, size=(cell, cell), mode="bilinear")[0, 0]
                if g == 1:
                    single = up
                acc[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell] = torch.maximum(
                    acc[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell], up)
    return single.cpu().numpy(), acc.cpu().numpy()


def main(n=6, only=None, out="results/fig_maps_coco_auto6.png"):
    z = np.load(f"{CACHE}/ms/scclip/coco_test_K512_T0.01.npz")
    P = torch.from_numpy(z["pmax"]).float()
    y = label_matrix("coco_test").bool()
    ss = P[:, 0]
    ms = P.amax(1)
    ids, _ = read_split("coco_test")
    picks = []
    for name in (only or SMALL):
        c = COCO_CLASSES.index(name)
        pos = torch.where(y[:, c])[0]
        # rank among all images for class c (higher = better); pick the positive with the largest rank gain
        r_ss = ss[:, c].argsort().argsort().float()
        r_ms = ms[:, c].argsort().argsort().float()
        gain = (r_ms - r_ss)[pos]
        picks.append((float(gain.max()), int(pos[gain.argmax()]), c))
    picks = sorted(picks, reverse=True)[:n]
    clf = torch.load(f"{CACHE}/clf/scclip/coco_K512_T0.01.pt")
    W, b = clf["W"].cuda().half(), clf["b"].cuda().half()
    model = load_backbone("scclip", "cuda", batch_fix=True)
    import json
    ann = json.load(open(os.path.join(DATA_ROOT, "coco", "annotations", "instances_val2014.json")))
    cat_idx = {cid: k for k, cid in enumerate(sorted(x["id"] for x in ann["categories"]))}
    boxes = {}
    for a_ in ann["annotations"]:
        boxes.setdefault((a_["image_id"], cat_idx[a_["category_id"]]), []).append(a_["bbox"])
    fig, ax = plt.subplots(n, 3, figsize=(9, 3 * n))
    root = os.path.join(DATA_ROOT, SPLITS["coco_test"][1])
    for r, (gain, i, c) in enumerate(picks):
        img = Image.open(os.path.join(root, ids[i] + ".jpg")).convert("RGB")
        sm, mm = maps_for(model, W, b, img, c)
        shown = PRE.transforms[1](PRE.transforms[0](img))
        N = P.shape[0]
        ax[r, 0].imshow(shown)
        ax[r, 0].set_title(f"{COCO_CLASSES[c]}  (rank {int(N - ss[:, c].argsort().argsort()[i])}"
                           f" → {int(N - ms[:, c].argsort().argsort()[i])})", fontsize=9)
        vmax = float(max(sm.max(), mm.max()))
        vmin = float(min(sm.min(), mm.min()))
        ax[r, 1].imshow(sm, cmap="magma", vmin=vmin, vmax=vmax)
        ax[r, 1].set_title("single-scale", fontsize=9)
        ax[r, 2].imshow(mm, cmap="magma", vmin=vmin, vmax=vmax)
        # ground-truth boxes of class c, mapped to the 672 center-crop then to the 42x42 map / shown image
        w0, h0 = img.size
        sc = BIG / min(w0, h0)
        ox, oy = (w0 * sc - BIG) / 2, (h0 * sc - BIG) / 2
        for (bx, by, bw, bh) in boxes.get((int(ids[i].split("_")[-1]), c), []):
            x0, y0 = bx * sc - ox, by * sc - oy
            for a, k in ((ax[r, 0], shown.size[0] / BIG), (ax[r, 2], 42 / BIG)):
                a.add_patch(plt.Rectangle((x0 * k, y0 * k), bw * sc * k, bh * sc * k, fill=False, ec="cyan", lw=1.2))
        ax[r, 2].set_title(f"multi-scale (14 crops, max); shared scale 0-{vmax:.2f}", fontsize=9)
        for a in ax[r]:
            a.axis("off")
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    print("saved", out, [(COCO_CLASSES[c], ids[i]) for _, i, c in picks])


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:  # hand-picked subset (for the report): python -m explore.fig_maps cup bottle "cell phone" fork
        main(n=len(sys.argv) - 1, only=sys.argv[1:], out="results/fig_maps_coco.png")
    else:
        main()
