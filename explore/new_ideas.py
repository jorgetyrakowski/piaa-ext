"""New individual ideas, each added ALONE to the same baseline B0 as explore/individual.py (PIAA single-scale,
batch-fixed, learn T and fusion temps chosen on train). Paired bootstrap vs B0.

N2  branch-level propagation: propagate the patch-branch scores (and/or the [CLS] cosines) over the k nearest
    unlabeled train images (B/16 embedding) BEFORE the fusion, instead of propagating the fused scores (I1).
N3  per-class prior correction from the unlabeled pool: before the softmax across classes, subtract beta * the
    class's mean score over the unlabeled train images (classes whose text matches background everywhere,
    e.g. sky / grass, are inflated in every image). Separate beta for the two branches.

  python -m explore.new_ideas voc07 voc12 coco nus
"""
import itertools
import json
import sys

import torch
import torch.nn.functional as F

from explore.final_eval import summaries
from explore.final_v2 import boot
from explore.graph_prop import knn, mAP, smooth
from explore.piaa_crossimg import b16
from piaa_ext.multiscale_final import LTS

sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731
TPS, TCS = (50, 100, 200, 400, 800), (10, 20, 40, 80)
KS, AS = (20, 50, 200), (0.0, 0.1, 0.2, 0.3, 0.5)
BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def fuse(p, c, Tp, Tc):
    return 0.9 * sp(p, Tp) + 0.1 * sp(c, Tc)


def best_temps(p, c, y):
    return max(itertools.product(TPS, TCS), key=lambda k: mAP(fuse(p, c, *k), y))


def main(dss):
    out = {}
    for ds in dss:
        S, Y = {}, {}
        for s in ("train", "test"):
            S[s], Y[s] = summaries(ds, s, "1234")
        # B0 (same selection as explore/individual.py)
        lt = max(LTS, key=lambda lt: max(mAP(fuse(S["train"][("p", "single", lt, "view0")], S["train"][("cls", "single", "global")], *k), Y["train"])
                                         for k in itertools.product(TPS, TCS)))
        P = {s: S[s][("p", "single", lt, "view0")] for s in Y}
        C = {s: S[s][("cls", "single", "global")] for s in Y}
        del S
        k0 = best_temps(P["train"], C["train"], Y["train"])
        B0 = {s: fuse(P[s], C[s], *k0) for s in Y}
        R = {"B0": (B0, str((lt,) + k0))}
        # N2: branch-level propagation (patch only / cls only / both), neighbours from the train pool
        E = {s: b16(ds, s) for s in Y}
        nn_tr, nn_te = knn(E["train"], E["train"], loo=True), knn(E["test"], E["train"], loo=False)

        def prop(X, k, a):
            return {"train": smooth(X["train"], X["train"], *nn_tr, k, a, 0.03), "test": smooth(X["test"], X["train"], *nn_te, k, a, 0.03)}

        for name, which in (("N2 propagate patch branch", "p"), ("N2 propagate [CLS] branch", "c"), ("N2 propagate both branches", "pc")):
            best, bk = -1, None
            for k, a in itertools.product(KS, AS):
                Pp = prop(P, k, a) if "p" in which else P
                Cp = prop(C, k, a) if "c" in which else C
                kt = best_temps(Pp["train"], Cp["train"], Y["train"])
                m = mAP(fuse(Pp["train"], Cp["train"], *kt), Y["train"])
                if m > best:
                    best, bk = m, (k, a, kt, {s: fuse(Pp[s], Cp[s], *kt) for s in Y})
            R[name] = (bk[3], str(bk[:3]))
        # N3: per-class prior correction (class means over the unlabeled train pool)
        mp, mc = P["train"].mean(0, keepdim=True), C["train"].mean(0, keepdim=True)
        best, bk = -1, None
        for bp, bc in itertools.product(BETAS, BETAS):
            Pc = {s: P[s] - bp * mp for s in Y}
            Cc = {s: C[s] - bc * mc for s in Y}
            kt = best_temps(Pc["train"], Cc["train"], Y["train"])
            m = mAP(fuse(Pc["train"], Cc["train"], *kt), Y["train"])
            if m > best:
                best, bk = m, ((bp, bc), kt, {s: fuse(Pc[s], Cc[s], *kt) for s in Y})
        R["N3 per-class prior correction"] = (bk[2], str(bk[:2]))
        y, nb = Y["test"], (1000 if Y["test"].shape[0] < 10000 else 200)
        b = mAP(B0["test"], y)
        res = {}
        for name, (X, cfg) in R.items():
            m = mAP(X["test"], y)
            lo, hi = boot(X["test"], B0["test"], y, nb) if name != "B0" else (0.0, 0.0)
            res[name] = dict(train=mAP(X["train"], Y["train"]), test=m, delta=m - b, lo=lo, hi=hi, cfg=cfg)
            print(f"{ds:6s} {name:30s} train={res[name]['train']:.2f} test={m:.2f} delta={m - b:+.2f} [{lo:+.2f},{hi:+.2f}]  {cfg}", flush=True)
        out[ds] = res
        json.dump(out, open("results/new_ideas.json", "w"), indent=1)
        del E, nn_tr, nn_te
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:])
