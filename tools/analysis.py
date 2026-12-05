"""Analyses on the saved test predictions ($PIAA_CACHE/preds_final, written by `python -m piaa_ext evaluate`).

  * COCO AP by object size (largest instance of the class; COCO thresholds), baseline -> crops -> full frame -> final
  * centre-crop blind spot (COCO): positives whose instances all have their box centre outside the centre square
  * per-class AP gains final vs baseline
  -> results/final_analysis.json

  python tools/analysis.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from piaa_ext.config import RESULTS  # noqa: E402
from piaa_ext.data import classes_of  # noqa: E402
from piaa_ext.metrics import ap_per_class  # noqa: E402
from tools.qual import PRED, ap_subset, coco_geometry  # noqa: E402

ROWS = [("B0", "B0"), ("+ crops", "ladder:views"), ("+ full frame", "ladder:full"), ("Final", "ladder:es"),
        ("Final w/o full frame", "loo:full")]


def m(x):
    return float(x.nanmean())


def main():
    out = {}
    d = torch.load(os.path.join(PRED, "coco.pt"))
    P, y = d["preds"], d["y"].int()
    amax, inside = coco_geometry()
    assert amax.shape == y.shape, (amax.shape, y.shape)
    pos = y == 1
    outside = pos & ~inside
    sizes = {"small": amax < 32 ** 2, "medium": (amax >= 32 ** 2) & (amax < 96 ** 2), "large": amax >= 96 ** 2}
    res = {"_outside_fraction": float(outside.sum() / pos.sum())}
    for name, key in ROWS:
        s = P[key].float()
        r = {"mAP": m(ap_per_class(s, y))}
        for k, msk in sizes.items():
            r[k] = m(ap_subset(s, y, msk))
        r["outside centre"] = m(ap_subset(s, y, ~inside))
        r["inside centre"] = m(ap_subset(s, y, inside))
        res[name] = r
        print(f"coco {name:22s} " + " ".join(f"{k} {v:.2f}" for k, v in r.items()), flush=True)
    print(f"coco positives outside the centre square: {100 * res['_outside_fraction']:.1f}%", flush=True)
    out["coco"] = res
    # per-class gains
    for ds in ("voc07", "voc12", "coco", "nus"):
        p = os.path.join(PRED, f"{ds}.pt")
        if not os.path.exists(p):
            continue
        d = torch.load(p)
        y = d["y"].int()
        a0, a1 = ap_per_class(d["preds"]["B0"].float(), y), ap_per_class(d["preds"]["ladder:es"].float(), y)
        g = (a1 - a0).tolist()
        names = classes_of(ds)
        order = np.argsort(g)
        out.setdefault("per_class", {})[ds] = dict(
            top=[(names[i], round(a0[i].item(), 1), round(a1[i].item(), 1)) for i in order[::-1][:8]],
            bottom=[(names[i], round(a0[i].item(), 1), round(a1[i].item(), 1)) for i in order[:5]],
            n_improved=int((np.array(g) > 0).sum()), n=len(g))
        print(ds, "improved", out["per_class"][ds]["n_improved"], "/", len(g), "top", out["per_class"][ds]["top"][:4],
              "bottom", out["per_class"][ds]["bottom"][:3], flush=True)
    json.dump(out, open(os.path.join(RESULTS, "final_analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
