"""One configuration (Stage-II learn T, Tp, Tc) for ALL datasets, chosen on the pooled TRAIN splits.
Single-scale (cached pooled scores from explore/pooled_cache.py) + global [CLS].

  python -m explore.joint_cfg
"""
import itertools
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from piaa_ext.datasets import label_matrix
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
from piaa_ext.run import load_valid

DSS = ("voc07", "voc12", "coco", "nus")
LTS = (100.0, 0.1, 0.01)
TPS = (25, 50, 100, 200, 400, 800, 1600)
TCS = (10, 20, 40, 80)
AUTHORS = {"voc07": (100.0, 200, 80), "voc12": (100.0, 200, 80), "coco": (0.01, 400, 80), "nus": (500.0, 400, 10)}


def load(ds, split, lt):
    p = f"{CACHE}/pooled/{ds}_{split}_T{lt:g}.pt"
    pm = torch.load(p)["pmax"].cuda().float()
    text = torch.load(f"{CACHE}/text/{ds}.pt").cuda().float()
    c = torch.from_numpy(np.load(os.path.join(CACHE, "cls", f"{ds}_{split}.npy"))).cuda().float() @ text.T
    y = label_matrix(f"{ds}_{split}").cuda()
    v = load_valid(f"{ds}_{split}")
    if v is not None and not v.all():
        m = torch.from_numpy(v).cuda()
        pm, c, y = pm[m], c[m], y[m]
    return pm, c, y


def main():
    sp = lambda x, t: F.softmax(x * t, -1)  # noqa: E731
    R = {}
    for ds, lt in itertools.product(DSS, LTS):
        if not os.path.exists(f"{CACHE}/pooled/{ds}_train_T{lt:g}.pt"):
            continue
        for split in ("train", "test"):
            pm, c, y = load(ds, split, lt)
            for Tp, Tc in itertools.product(TPS, TCS):
                R[(ds, split, lt, Tp, Tc)] = float(ap_per_class(0.9 * sp(pm, Tp) + 0.1 * sp(c, Tc), y).nanmean())
    dss = [d for d in DSS if any(k[0] == d for k in R)]
    cfgs = list(itertools.product(LTS, TPS, TCS))
    cfgs = [k for k in cfgs if all((d, "train") + k in R for d in dss)]
    # pooled-train criterion: mean over datasets of (train mAP - best train mAP of that dataset) -> scale-free
    best_tr = {d: max(R[(d, "train") + k] for k in cfgs) for d in dss}
    score = {k: np.mean([R[(d, "train") + k] - best_tr[d] for d in dss]) for k in cfgs}
    joint = max(score, key=score.get)
    print("datasets:", dss)
    print("JOINT config (pooled train):", joint, f"mean regret on train={score[joint]:.2f}")
    print(f"{'':6s} {'joint(test)':>11s} {'own-train(test)':>15s} {'VOC07-train cfg':>15s}")
    voc = max(cfgs, key=lambda k: R[("voc07", "train") + k])
    out = {}
    for d in dss:
        own = max(cfgs, key=lambda k: R[(d, "train") + k])
        out[d] = dict(joint=R[(d, "test") + joint], own=R[(d, "test") + own], own_cfg=own, voc=R[(d, "test") + voc])
        print(f"{d:6s} {out[d]['joint']:11.2f} {out[d]['own']:15.2f} {out[d]['voc']:15.2f}   own={own}")
    print("VOC07-train config:", voc)
    json.dump(dict(joint=joint, voc=voc, rows=out), open("results/joint_cfg.json", "w"), indent=1)


if __name__ == "__main__":
    main()
