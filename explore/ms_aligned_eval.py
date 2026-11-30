"""H1: LoCo-style spatially aligned multi-scale merge vs our per-crop max pooling.
Selection on VOC07 train (variant + temps), report test on the datasets given.

  python -m explore.ms_aligned_eval voc07 coco
"""
import itertools
import os
import sys

import numpy as np
import torch

from explore.ms_select import SC, ev, ms_load, sp
from piaa_ext.extract import CACHE
from piaa_ext.run import UPSTREAM_LEARN_TEMP


def load_al(ds, split, suffix=""):
    p = f"{CACHE}/ms/scclip/{ds}_{split}_K512_T{UPSTREAM_LEARN_TEMP[ds]:g}{suffix}_aligned.npz"
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {k: torch.from_numpy(z[k]).cuda().float() for k in z.files}


def variants(S, P, A):
    out = {"mean_g max_g": torch.stack([P[:, s].amax(1) for s in SC.values()]).mean(0), "max14": P.amax(1)}
    if A is not None:
        out.update({"aligned logit-avg": A["al_logit"], "aligned prob-avg": A["al_prob"],
                    "aligned logit-avg top4": A["al_logit_top4"],
                    "avg(aligned, mean_g)": (A["al_logit"] + out["mean_g max_g"]) / 2})
    return out


def table(ds, split):
    S, c, y, P, L = ms_load(ds, split)
    A = load_al(ds, split)
    cl = (L[:, 0] + L[:, 1:].amax(1)) / 2
    r = {}
    for name, p in variants(S, P, A).items():
        for Tp, Tc in itertools.product((50, 100, 200, 400), (20, 40, 80)):
            r[(name, Tp, Tc)] = ev(0.9 * sp(p, Tp) + 0.1 * sp(cl, Tc), y)
        r[(name, "patch-only", "")] = ev(p, y)
    return r


def main(dss):
    tr = table("voc07", "train")
    names = sorted({k[0] for k in tr})
    best = {n: max((k for k in tr if k[0] == n and k[1] != "patch-only"), key=tr.get) for n in names}
    for ds in dss:
        te = table(ds, "test")
        for n in names:
            k = best[n]
            if k in te:
                print(f"{ds:6s} {n:26s} cfg(VOC07 train)=Tp{k[1]},Tc{k[2]} train07={tr[k]:6.2f} test={te[k]:6.2f} "
                      f"patch-only={te[(n, 'patch-only', '')]:6.2f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
