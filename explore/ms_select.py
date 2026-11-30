"""Multi-scale PIAA: choose ONE configuration on VOC07 *train* and freeze it for every dataset.
Also report the per-dataset train-selected config (uses that dataset's train labels, never test).

  python -m explore.ms_select voc07 voc12 coco nus
"""
import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from explore.calib import load
from piaa_ext import aggregate as agg
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
from piaa_ext.run import UPSTREAM_LEARN_TEMP
from piaa_ext.summ import summaries

SC = {1: slice(0, 1), 2: slice(1, 5), 3: slice(5, 14)}
ev = lambda x, y: float(ap_per_class(x, y).nanmean())  # noqa: E731
sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731


def ms_load(ds, split):
    S, c, y = load(ds, split)
    z = np.load(f"{CACHE}/ms/scclip/{ds}_{split}_K512_T{UPSTREAM_LEARN_TEMP[ds]:g}.npz")
    P, L = (torch.from_numpy(z[k]).cuda().float() for k in ("pmax", "cls"))
    v = summaries(ds, split)["valid"]
    if v is not None and not v.all():
        P, L = P[v.cuda()], L[v.cuda()]
    return S, c, y, P, L


PATCH = {
    "single-scale": lambda S, P: S["pmax"],
    "max14": lambda S, P: P.amax(1),
    "max 1+2x2": lambda S, P: P[:, :5].amax(1),
    "mean_g max_g": lambda S, P: torch.stack([P[:, s].amax(1) for s in SC.values()]).mean(0),
    "mean_g max_g (1,2)": lambda S, P: torch.stack([P[:, SC[g]].amax(1) for g in (1, 2)]).mean(0),
    "(global+maxlocal)/2": lambda S, P: (P[:, 0] + P[:, 1:].amax(1)) / 2,
}
CLS = {
    "global": lambda c, L: c,
    "(g+maxlocal)/2": lambda c, L: (L[:, 0] + L[:, 1:].amax(1)) / 2,
    "mean_g max_g": lambda c, L: torch.stack([L[:, s].amax(1) for s in SC.values()]).mean(0),
}
TPS, TCS = (100, 200, 400), (20, 40, 80)


def grid(S, c, P, L, y):
    out = {}
    for (pn, pf), (cn, cf) in itertools.product(PATCH.items(), CLS.items()):
        p, cl = pf(S, P), cf(c, L)
        for Tp, Tc in itertools.product(TPS, TCS):
            out[(pn, cn, Tp, Tc)] = ev(0.9 * sp(p, Tp) + 0.1 * sp(cl, Tc), y)
    return out


def main(dss):
    res = {}
    for ds in dss:
        te = ms_load(ds, "test")
        res[ds] = dict(test=grid(te[0], te[1], te[3], te[4], te[2]))
        if os.path.exists(f"{CACHE}/ms/scclip/{ds}_train_K512_T{UPSTREAM_LEARN_TEMP[ds]:g}.npz"):
            tr = ms_load(ds, "train")
            res[ds]["train"] = grid(tr[0], tr[1], tr[3], tr[4], tr[2])
        S, c, y = te[0], te[1], te[2]
        t = agg.UPSTREAM_TEST_TEMPS[ds]
        res[ds]["upstream_tuned"] = ev(0.9 * sp(S["pmax"], t["patch"]) + 0.1 * sp(c, t["cls"]), y)
    dev = res["voc07"]["train"]
    frozen = max(dev, key=dev.get)
    frozen_ss = max((k for k in dev if k[0] == "single-scale" and k[1] == "global"), key=dev.get)
    print("frozen config (VOC07 train):", frozen, f"train={dev[frozen]:.2f}")
    print("frozen single-scale config  :", frozen_ss)
    rows = []
    for ds in dss:
        r = res[ds]
        trg = r.get("train")
        if trg is None:  # no train split extracted yet: 'own' columns unavailable
            own = own_ss = None
        else:
            own = max(trg, key=trg.get)
            own_ss = max((k for k in trg if k[0] == "single-scale" and k[1] == "global"), key=trg.get)
        row = dict(ds=ds, upstream_tuned=r["upstream_tuned"], ss_frozen=r["test"][frozen_ss], ms_frozen=r["test"][frozen],
                   ss_own=r["test"][own_ss] if own_ss else float("nan"),
                   ms_own=r["test"][own] if own else float("nan"), own_cfg=own)
        rows.append(row)
        print(f"{ds:6s} upstream(tuned on ?)={row['upstream_tuned']:6.2f} | single-scale frozen={row['ss_frozen']:6.2f} "
              f"own-train={row['ss_own']:6.2f} | MULTI-SCALE frozen={row['ms_frozen']:6.2f} own-train={row['ms_own']:6.2f} {own}")
    # per-patch-variant at frozen cls/temps, for the ablation table
    print("\nablation (test, cls/temps of frozen config):")
    for pn in PATCH:
        k = (pn, frozen[1], frozen[2], frozen[3])
        print(f"  {pn:22s} " + " ".join(f"{ds}={res[ds]['test'][k]:6.2f}" for ds in dss))
    with open("results/ms_select.json", "w") as f:
        json.dump(dict(frozen=frozen, rows=rows,
                       grid={ds: {s: {"|".join(map(str, k)): v for k, v in res[ds][s].items()} for s in res[ds] if s in ("train", "test")}
                             for ds in dss}), f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
