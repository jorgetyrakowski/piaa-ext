"""C1 (reviewers J6JJ / p6qp / cwBx): how pure is the PVCL patch bank? COCO train2014 instance boxes.

For each bank patch (image i, patch p, class c): (a) is c present in image i (image-level label)?
(b) does the patch centre fall inside a GT box of class c (in the 224 center-crop frame)?
Reported for Stage I (entropy top-K) and Stage II/III-kept patches, at the authors' COCO learn T (0.01).

  python -m explore.bank_purity coco
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from piaa_ext.datasets import COCO_CLASSES, DATA_ROOT, label_matrix, read_split
from piaa_ext.extract import CACHE
from piaa_ext.pvcl import TEXT_TEMP, param_estimation
from piaa_ext.run import UPSTREAM_LEARN_TEMP, load_feats


@torch.no_grad()
def stage1_with_index(feats, text, K, chunk=1024):
    C = text.shape[0]
    bf, bp, be, bi = [None] * C, [None] * C, [None] * C, [None] * C
    for s in range(0, feats.shape[0], chunk):
        x = torch.from_numpy(np.ascontiguousarray(feats[s:s + chunk])).cuda().float()
        n, P, D = x.shape
        gid = (torch.arange(n, device="cuda") + s).repeat_interleave(P) * P + torch.arange(P, device="cuda").repeat(n)
        x = x.reshape(-1, D)
        logits = x @ text.T
        probs = F.softmax(logits * TEXT_TEMP, -1)
        ent = -(probs * probs.clamp_min(1e-10).log()).sum(-1)
        pred = logits.argmax(-1)
        for c in pred.unique().tolist():
            m = pred == c
            f, p, e, g = x[m], probs[m], ent[m], gid[m]
            if bf[c] is not None:
                f, p, e, g = torch.cat([bf[c], f]), torch.cat([bp[c], p]), torch.cat([be[c], e]), torch.cat([bi[c], g])
            idx = torch.topk(e, min(K, e.shape[0]), largest=False).indices
            bf[c], bp[c], be[c], bi[c] = f[idx], p[idx], e[idx], g[idx]
    cls = [c for c in range(C) if bf[c] is not None]
    return (F.normalize(torch.cat([bf[c] for c in cls]), dim=-1), torch.cat([bp[c] for c in cls]),
            torch.cat([bi[c] for c in cls]))


def stage2_keep(vecs, probs, text, T):
    W, b, _ = param_estimation(vecs, probs.argmax(-1), probs, text)
    logits = vecs @ W + b
    q = F.softmax(logits * T, -1)
    pred = logits.argmax(-1)
    keep = torch.zeros_like(pred, dtype=torch.bool)
    for c in pred.unique().tolist():
        m = pred == c
        qc = q[m, c]
        keep[torch.where(m)[0][qc >= qc.mean() + qc.std()]] = True
    return keep, q.argmax(-1)


def boxes_train():
    ann = json.load(open(os.path.join(DATA_ROOT, "coco", "annotations", "instances_train2014.json")))
    cat_idx = {cid: k for k, cid in enumerate(sorted(x["id"] for x in ann["categories"]))}
    size = {im["id"]: (im["width"], im["height"]) for im in ann["images"]}
    B = {}
    for a in ann["annotations"]:
        B.setdefault((a["image_id"], cat_idx[a["category_id"]]), []).append(a["bbox"])
    return B, size


def inside(gid, cls, ids, B, size):
    """patch centre (224 center-crop of short-side-224 resize; 14x14 grid) inside a GT box of cls."""
    out = np.zeros(len(gid), dtype=bool)
    for k, (g, c) in enumerate(zip(gid.tolist(), cls.tolist())):
        i, p = divmod(g, 196)
        iid = int(ids[i].split("_")[-1])
        w, h = size[iid]
        sc = 224 / min(w, h)
        ox, oy = (w * sc - 224) / 2, (h * sc - 224) / 2
        r, q = divmod(p, 14)
        cx, cy = (q * 16 + 8 + ox) / sc, (r * 16 + 8 + oy) / sc  # back to original pixel coords
        for (bx, by, bw, bh) in B.get((iid, c), []):
            if bx <= cx <= bx + bw and by <= cy <= by + bh:
                out[k] = True
                break
    return out


def main(ds="coco"):
    text = torch.load(f"{CACHE}/text/{ds}.pt").cuda().float()
    feats = load_feats("scclip", f"{ds}_train")
    vecs, probs, gid = stage1_with_index(feats, text, 512)
    cls1 = probs.argmax(-1)
    keep, cls2 = stage2_keep(vecs, probs, text, UPSTREAM_LEARN_TEMP[ds])
    ids, _ = read_split(f"{ds}_train")
    Y = label_matrix(f"{ds}_train").bool().cuda()
    B, size = boxes_train()
    img = torch.div(gid, 196, rounding_mode="floor")
    present1 = Y[img, cls1].cpu().numpy()
    in1 = inside(gid.cpu(), cls1.cpu(), ids, B, size)
    k = keep.cpu().numpy()
    present2 = Y[img[keep], cls2[keep]].cpu().numpy()
    in2 = inside(gid[keep].cpu(), cls2[keep].cpu(), ids, B, size)
    C = text.shape[0]
    per = []
    for c in range(C):
        m1 = (cls1 == c).cpu().numpy()
        m2 = (cls2[keep] == c).cpu().numpy()
        per.append(dict(cls=COCO_CLASSES[c], n1=int(m1.sum()), present1=float(present1[m1].mean()) if m1.any() else None,
                        inbox1=float(in1[m1].mean()) if m1.any() else None, n2=int(m2.sum()),
                        present2=float(present2[m2].mean()) if m2.any() else None,
                        inbox2=float(in2[m2].mean()) if m2.any() else None))
    print(f"{ds} bank purity (patch-weighted): Stage I n={len(in1)} class-present={present1.mean():.3f} in-box={in1.mean():.3f} | "
          f"Stage II kept n={int(k.sum())} class-present={present2.mean():.3f} in-box={in2.mean():.3f}")
    good = [r for r in per if r["inbox1"] is not None]
    worst = sorted(good, key=lambda r: r["inbox1"])[:8]
    best = sorted(good, key=lambda r: -r["inbox1"])[:8]
    print("worst classes (Stage I in-box):", [(r["cls"], round(r["inbox1"], 2), round(r["present1"], 2)) for r in worst])
    print("best classes (Stage I in-box):", [(r["cls"], round(r["inbox1"], 2)) for r in best])
    print("mean over classes: Stage I in-box", round(np.mean([r["inbox1"] for r in good]), 3),
          "| Stage II in-box", round(np.mean([r["inbox2"] for r in per if r["inbox2"] is not None]), 3))
    json.dump(dict(per_class=per, stage1=dict(n=len(in1), present=float(present1.mean()), inbox=float(in1.mean())),
                   stage2=dict(n=int(k.sum()), present=float(present2.mean()), inbox=float(in2.mean()))),
              open(f"results/bank_purity_{ds}.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "coco")
