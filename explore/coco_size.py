"""COCO test: AP by object size. For class c, positives are split by the area of the LARGEST instance of c in
the image (COCO thresholds: small < 32^2, medium < 96^2, large); AP_size(c) uses those positives vs all
negatives of c (other positives excluded). Also per-class AP vs median relative area.

  python -m explore.coco_size
"""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from explore.ms_select import SC, ms_load, sp
from piaa_ext import aggregate as agg
from piaa_ext.datasets import COCO_CLASSES, DATA_ROOT, read_split
from piaa_ext.metrics import ap_per_class


def size_buckets():
    ann = json.load(open(os.path.join(DATA_ROOT, "coco", "annotations", "instances_val2014.json")))
    cat_ids = sorted(c["id"] for c in ann["categories"])
    cat_idx = {cid: i for i, cid in enumerate(cat_ids)}
    img = {im["id"]: (im["width"] * im["height"]) for im in ann["images"]}
    ids, _ = read_split("coco_test")
    row = {int(s.split("_")[-1]): r for r, s in enumerate(ids)}
    N, C = len(ids), len(cat_ids)
    amax = np.zeros((N, C), dtype=np.float64)  # largest instance area (pixels)
    rel = [[] for _ in range(C)]
    for a in ann["annotations"]:
        r = row.get(a["image_id"])
        if r is None:
            continue
        c = cat_idx[a["category_id"]]
        amax[r, c] = max(amax[r, c], a["area"])
        rel[c].append(a["area"] / img[a["image_id"]])
    return amax, np.array([np.median(x) if x else np.nan for x in rel])


def ap_subset(scores, y, mask):
    """AP per class with positives restricted to mask (negatives untouched); NaN if no positive."""
    s = scores.clone()
    yy = y.clone()
    drop = (y == 1) & ~mask
    s[drop] = -1e9  # dropped positives sink to the bottom and are labelled negative -> remove their effect:
    yy[drop] = 0
    # pushing them to -inf as negatives does not change precision at any positive above them
    return ap_per_class(s, yy)


def main():
    S, c, y, P, L = ms_load("coco", "test")
    t = agg.UPSTREAM_TEST_TEMPS["coco"]
    methods = {
        "PIAA upstream (tuned)": 0.9 * sp(S["pmax"], t["patch"]) + 0.1 * sp(c, t["cls"]),
        "PIAA single config": 0.9 * sp(S["pmax"], 200) + 0.1 * sp(c, 80),
        "MS frozen (mean_g)": 0.9 * sp(torch.stack([P[:, s].amax(1) for s in SC.values()]).mean(0), 100)
                              + 0.1 * sp((L[:, 0] + L[:, 1:].amax(1)) / 2, 40),
        "MS max14": 0.9 * sp(P.amax(1), 100) + 0.1 * sp((L[:, 0] + L[:, 1:].amax(1)) / 2, 40),
    }
    amax, med_rel = size_buckets()
    A = torch.from_numpy(amax).cuda()
    yv = y.cuda()
    buckets = {"small": (A > 0) & (A < 32 ** 2), "medium": (A >= 32 ** 2) & (A < 96 ** 2), "large": A >= 96 ** 2}
    assert int(((A > 0).int() != yv.int()).sum()) < 0.001 * A.numel(), "annotation/label mismatch"
    out = {}
    print(f"{'method':24s} {'mAP':>6s} {'small':>6s} {'medium':>6s} {'large':>6s}   class-terciles by median rel. area (small/med/large)")
    terc = np.nanquantile(med_rel, [1 / 3, 2 / 3])
    groups = [med_rel <= terc[0], (med_rel > terc[0]) & (med_rel <= terc[1]), med_rel > terc[1]]
    for name, s in methods.items():
        s = s.cuda()
        ap = ap_per_class(s, yv).cpu().numpy()
        r = dict(mAP=float(np.nanmean(ap)), ap=ap.tolist())
        for b, m in buckets.items():
            r[b] = float(np.nanmean(ap_subset(s, yv, m).cpu().numpy()))
        r["cls_terciles"] = [float(np.nanmean(ap[g])) for g in groups]
        out[name] = r
        print(f"{name:24s} {r['mAP']:6.2f} {r['small']:6.2f} {r['medium']:6.2f} {r['large']:6.2f}   "
              + " / ".join(f"{x:5.2f}" for x in r["cls_terciles"]))
    base, ms = np.array(out["PIAA upstream (tuned)"]["ap"]), np.array(out["MS frozen (mean_g)"]["ap"])
    d = ms - base
    order = np.argsort(-d)
    print("\nlargest per-class gains (MS frozen - upstream):", [(COCO_CLASSES[i], round(d[i], 1)) for i in order[:10]])
    print("largest per-class losses:", [(COCO_CLASSES[i], round(d[i], 1)) for i in order[-5:]])
    print("corr(gain, log median rel area) =", round(float(np.corrcoef(d, np.log(med_rel))[0, 1]), 3))
    for k in ("mouse", "spoon", "cup", "giraffe", "sports ball", "knife", "traffic light"):
        i = COCO_CLASSES.index(k)
        print(f"  {k:14s} upstream={base[i]:5.1f}  MS={ms[i]:5.1f}  median rel area={med_rel[i]:.4f}")
    json.dump(dict(methods=out, med_rel=med_rel.tolist()), open("results/coco_size.json", "w"))


if __name__ == "__main__":
    main()
