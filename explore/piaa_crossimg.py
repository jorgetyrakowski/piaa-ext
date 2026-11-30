"""I1 / I2 in isolation on upstream PIAA, with NO extra backbone: neighbours and prototypes use the B/16 CLIP
global embedding that PIAA already computes (cache/cls). Compared with the SigLIP2-embedding version
(results/final_v2.json) to separate the gain of the cross-image idea from the gain of a stronger embedding.

  python -m explore.piaa_crossimg voc07 voc12 coco nus
"""
import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from explore.calib import load
from explore.final_v2 import boot, stage_b, stage_c
from explore.graph_prop import knn, mAP
from piaa_ext import aggregate as agg
from piaa_ext.extract import CACHE
from piaa_ext.run import load_valid

sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731


def b16(ds, s):
    e = torch.from_numpy(np.load(os.path.join(CACHE, "cls", f"{ds}_{s}.npy"))).cuda().float()
    v = load_valid(f"{ds}_{s}")
    return F.normalize(e[torch.from_numpy(v).cuda()] if v is not None and not v.all() else e, dim=-1)


def main(dss):
    out = {}
    for ds in dss:
        U, Y = {}, {}
        for s in ("train", "test"):
            Sb, cb, Y[s] = load(ds, s); t = agg.UPSTREAM_TEST_TEMPS[ds]
            U[s] = 0.9 * sp(Sb["pmax"], t["patch"]) + 0.1 * sp(cb, t["cls"])
            del Sb
        E = {s: b16(ds, s) for s in Y}
        nn_tr, nn_te = knn(E["train"], E["train"], loo=True), knn(E["test"], E["train"], loo=False)
        rows = {"PIAA": (U, "")}
        rows["PIAA+B(b16)"] = stage_b(U, nn_tr, nn_te, Y)
        rows["PIAA+C(b16)"] = stage_c(U, E, Y)
        rows["PIAA+B+C(b16)"] = stage_c(stage_b(U, nn_tr, nn_te, Y)[0], E, Y)
        y, nb = Y["test"], (1000 if Y["test"].shape[0] < 10000 else 200)
        res = {}
        for name, (X, cfg) in rows.items():
            m, mr = mAP(X["test"], y), mAP(U["test"], y)
            lo, hi = boot(X["test"], U["test"], y, nb) if name != "PIAA" else (0.0, 0.0)
            res[name] = dict(train=mAP(X["train"], Y["train"]), test=m, delta=m - mr, lo=lo, hi=hi, cfg=str(cfg))
            print(f"{ds:6s} {name:14s} train={res[name]['train']:.2f} test={m:.2f} delta={m - mr:+.2f} [{lo:+.2f},{hi:+.2f}] {cfg}", flush=True)
        out[ds] = res
        json.dump(out, open("results/piaa_crossimg_b16.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
