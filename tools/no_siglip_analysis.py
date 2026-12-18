"""Analyses of A + B + C (abc_noxi) and A + B + C + similar images (abc), on the predictions saved by `python -m piaa_ext.no_siglip_scoring`:
COCO AP by object size and position, and per-class gains over B0, as in tools/analysis.py.

  python tools/no_siglip_analysis.py   -> results/no_siglip_scoring_analysis.json
The COCO val boxes are read from $PIAA_ANN/coco/annotations/instances_val2014.json (default: the data folder).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from piaa_ext.config import RESULTS  # noqa: E402
from piaa_ext.data import classes_of  # noqa: E402
from piaa_ext.metrics import ap_per_class  # noqa: E402
from piaa_ext.no_siglip_scoring import PRED  # noqa: E402
from tools import qual  # noqa: E402


def main():
    out = {"per_class": {}}
    for ds in ("voc07", "voc12", "coco", "nus"):
        p = os.path.join(PRED, f"{ds}.pt")
        if not os.path.exists(p):
            continue
        d = torch.load(p)
        y, P = d["y"].int(), {k: v.float() for k, v in d["preds"].items()}
        a0, a1 = ap_per_class(P["B0"], y), ap_per_class(P["abc_noxi"], y)
        g, names = a1 - a0, classes_of(ds)
        o = torch.argsort(g, descending=True).tolist()
        row = lambda i: (names[i], round(a0[i].item(), 1), round(a1[i].item(), 1))  # noqa: E731
        out["per_class"][ds] = dict(n=len(names), n_improved=int((g > 0).sum()), top=[row(i) for i in o[:8]],
                                    bottom=[row(i) for i in o[::-1][:5]])
        print(ds, out["per_class"][ds], flush=True)
        if ds == "coco":
            qual.DATA_ROOT = os.environ.get("PIAA_ANN", qual.DATA_ROOT)
            amax, inside = qual.coco_geometry()
            m = {"small": amax < 32 ** 2, "medium": (amax >= 32 ** 2) & (amax < 96 ** 2), "large": amax >= 96 ** 2,
                 "outside centre": ~inside, "inside centre": inside}
            out["coco"] = {}
            for k in ("B0", "a", "ab", "abc_noxi", "abc", "light_sig"):
                out["coco"][k] = {"mAP": float(ap_per_class(P[k], y).nanmean()),
                                  **{c: float(qual.ap_subset(P[k], y, v).nanmean()) for c, v in m.items()}}
                print("coco", k, {c: round(v, 2) for c, v in out["coco"][k].items()}, flush=True)
    with open(os.path.join(RESULTS, "no_siglip_scoring_analysis.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
