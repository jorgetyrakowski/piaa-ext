"""Evaluate the final combination (piaa_ext/multiscale_final.py outputs).
Search space: text {single, scene} x Stage-II T {100, 0.1} x patch-agg x cls-agg x (Tp, Tc).
Protocols: (a) per-dataset config chosen on its TRAIN split, (b) one config chosen on VOC07 train.

  python -m explore.final_eval voc07 [coco nus voc12] [--grids 1234]
"""
import argparse
import itertools
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from piaa_ext.datasets import label_matrix
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
from piaa_ext.multiscale_final import LTS, TEXTS
from piaa_ext.run import load_valid

TPS, TCS = (50, 100, 200, 400, 800), (10, 20, 40, 80)


def scales(nv):
    out, k, g = {}, 0, 1
    while k < nv:
        out[g] = slice(k, k + g * g)
        k += g * g
        g += 1
    return out


def summaries(ds, split, grids):
    d = os.path.join(CACHE, "msf", f"{ds}_{split}_g{grids}{os.environ.get('PIAA_MSF_SUFFIX', '')}")
    v = load_valid(f"{ds}_{split}")
    m = None if v is None or v.all() else torch.from_numpy(v)
    out = {}
    for t in TEXTS:
        L = torch.from_numpy(np.load(os.path.join(d, f"cls_{t}.npy"))).float()
        if m is not None:
            L = L[m]
        out[("cls", t, "global")] = L[:, 0].cuda()
        out[("cls", t, "g+maxlocal")] = ((L[:, 0] + L[:, 1:].amax(1)) / 2).cuda()
        for lt in LTS:
            P = torch.from_numpy(np.load(os.path.join(d, f"pmax_{t}_T{lt:g}.npy"))).float()
            if m is not None:
                P = P[m]
            sc = scales(P.shape[1])
            out[("p", t, lt, "view0")] = P[:, 0].cuda()
            out[("p", t, lt, "mean_g")] = torch.stack([P[:, s].amax(1) for s in sc.values()]).mean(0).cuda()
            out[("p", t, lt, "max_all")] = P.amax(1).cuda()
            del P
        del L
    y = label_matrix(f"{ds}_{split}")
    return out, (y[m] if m is not None else y).cuda()


def grid(S, y):
    sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731
    R = {}
    for t, lt, pa, ca in itertools.product(TEXTS, LTS, ("view0", "mean_g", "max_all"), ("global", "g+maxlocal")):
        p, c = S[("p", t, lt, pa)], S[("cls", t, ca)]
        for Tp, Tc in itertools.product(TPS, TCS):
            R[(t, lt, pa, ca, Tp, Tc)] = float(ap_per_class(0.9 * sp(p, Tp) + 0.1 * sp(c, Tc), y).nanmean())
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--grids", default="1234")
    a = ap.parse_args()
    res = {}
    for ds in a.datasets:
        res[ds] = {s: grid(*summaries(ds, s, a.grids)) for s in ("train", "test")}
        print(f"[{ds}] evaluated {len(res[ds]['train'])} configs", flush=True)
    voc = max(res["voc07"]["train"], key=res["voc07"]["train"].get) if "voc07" in res else None
    rows = {}
    for ds in a.datasets:
        tr, te = res[ds]["train"], res[ds]["test"]
        own = max(tr, key=tr.get)
        base = (("single", 100.0, "view0", "global") + ((200, 80) if ds != "nus" else (400, 10)))
        rows[ds] = dict(own_cfg=own, own_test=te[own], own_train=tr[own], voc_cfg=voc, voc_test=te[voc] if voc else None)
        print(f"{ds:6s} OWN-TRAIN cfg={own} train={tr[own]:.2f} test={te[own]:.2f} | VOC07-train cfg test={te[voc] if voc else float('nan'):.2f}"
              f" | single-scale-like baseline {base} test={te.get(base, float('nan')):.2f}", flush=True)
        # ablation along each axis around the own config
        for i, name in enumerate(("text", "learnT", "patch-agg", "cls-agg")):
            alts = sorted({k[i] for k in tr})
            line = "  ".join(f"{v}={te[own[:i] + (v,) + own[i + 1:4] + max(((k[4], k[5]) for k in tr if k[:4] == own[:i] + (v,) + own[i + 1:4]), key=lambda tt: tr[own[:i] + (v,) + own[i + 1:4] + tt])]:.2f}" for v in alts)
            print(f"     vary {name:9s}: {line}")
    json.dump(dict(rows={d: {k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items()} for d, r in rows.items()}),
              open(f"results/final_eval_g{a.grids}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
