"""Unified table of INDIVIDUAL contributions: every idea added ALONE to the same PIAA baseline, same protocol.

Baseline B0 = PIAA single-scale (SC-CLIP B/16 with the batch fix; view 0 of the multi-scale cache, i.e. the 672 px
centre crop resized to 224), "a photo of a {}" text, B/16 global [CLS]; Stage-II learn T and (Tp, Tc) chosen on train.
Each row changes ONE thing, re-selects its own knobs on train, and is bootstrapped (paired, 95% CI) against B0.

  python -m explore.individual voc07 voc12 coco nus
"""
import itertools
import json
import sys

import torch
import torch.nn.functional as F

from explore.final_cls_ens import ext_cls
from explore.final_eval import summaries
from explore.final_v2 import W4, boot, stage_b, stage_c
from explore.graph_prop import knn, mAP
from explore.piaa_crossimg import b16
from piaa_ext.multiscale_final import LTS

sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731
TPS, TCS = (50, 100, 200, 400, 800), (10, 20, 40, 80)


def fuse(p, c, Tp, Tc):
    return 0.9 * sp(p, Tp) + 0.1 * sp(c, Tc)


def main(dss):
    out = {}
    for ds in dss:
        S, Y, EX = {}, {}, {}
        for s in ("train", "test"):
            S[s], Y[s] = summaries(ds, s, "1234")
            EX[s] = [ext_cls(ds, s, t) for t in ("L14", "EVAL14", "SIGLIP2")]

        def row(texts=("single",), pas=("view0",), cas=("global",), ens=False):
            def sc(s, k):
                t, lt, pa, ca, w, Tp, Tc = k
                return fuse(S[s][("p", t, lt, pa)], w[0] * S[s][("cls", t, ca)] + sum(wi * e for wi, e in zip(w[1:], EX[s])), Tp, Tc)
            keys = [(t, lt, pa, ca, w, Tp, Tc) for t, lt, pa, ca, Tp, Tc in itertools.product(texts, LTS, pas, cas, TPS, TCS)
                    for w in (W4 if ens else [(1, 0, 0, 0)])]
            k = max(keys, key=lambda k: mAP(sc("train", k), Y["train"]))
            return {s: sc(s, k) for s in ("train", "test")}, str(k)

        R = {}
        R["B0: PIAA (batch-fixed, temps chosen on train)"] = row()
        B0 = R["B0: PIAA (batch-fixed, temps chosen on train)"][0]
        R["+ multi-scale patches (30 crops)"] = row(pas=("view0", "mean_g", "max_all"))
        R["+ local [CLS] (B/16 on the crops)"] = row(cas=("global", "g+maxlocal"))
        R["+ prompt templates (single / scene)"] = row(texts=("single", "scene"))
        R["+ [CLS] ensemble (L/14, EVA02-L, SigLIP2)"] = row(ens=True)
        E = {s: b16(ds, s) for s in Y}
        nn_tr, nn_te = knn(E["train"], E["train"], loo=True), knn(E["test"], E["train"], loo=False)
        R["+ I1 k-NN propagation (B/16 embedding)"] = stage_b(B0, nn_tr, nn_te, Y)
        R["+ I2 global prototypes (B/16 embedding)"] = stage_c(B0, E, Y)
        R["+ I1 + I2 (B/16 embedding)"] = stage_c(stage_b(B0, nn_tr, nn_te, Y)[0], E, Y)
        y, nb = Y["test"], (1000 if Y["test"].shape[0] < 10000 else 200)
        b = mAP(B0["test"], y)
        res = {}
        for name, (X, cfg) in R.items():
            m = mAP(X["test"], y)
            lo, hi = boot(X["test"], B0["test"], y, nb) if not name.startswith("B0") else (0.0, 0.0)
            res[name] = dict(train=mAP(X["train"], Y["train"]), test=m, delta=m - b, lo=lo, hi=hi, cfg=str(cfg))
            print(f"{ds:6s} {name:46s} test={m:.2f} delta={m - b:+.2f} [{lo:+.2f},{hi:+.2f}]  {cfg}", flush=True)
        out[ds] = res
        json.dump(out, open("results/individual.json", "w"), indent=1)
        del S, E, nn_tr, nn_te
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:])
