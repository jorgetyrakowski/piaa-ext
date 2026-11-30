"""Final v2 (factorial) = current best + I5 (local SigLIP2 [CLS]) + I1 (inductive propagation over the unlabeled train pool)
+ I2 (global prototypes). Each stage is chosen on train (its "off" setting is in the grid, so a stage can be
switched off by the selection). Paired bootstrap (95% CI) of each stage vs the current best and vs upstream PIAA.

  python -m explore.final_v2 voc07 voc12 coco nus
"""
import ast
import itertools
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

from explore.calib import load
from explore.cls_siglip_local import siglip_views
from explore.final_cls_ens import ext_cls
from explore.final_eval import summaries
from explore.global_pvcl import classifier, raw_emb
from explore.graph_prop import emb, knn, mAP, smooth
from piaa_ext import aggregate as agg
from piaa_ext.metrics import ap_per_class

sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731
J, Jp = json.load(open("results/cls_siglip.json")), json.load(open("results/final_cls_ens.json"))
W4 = [(0.25, 0.25, 0.5, 0), (0, 0, 0.5, 0.5), (0.25, 0.25, 0.25, 0.25), (0.2, 0.2, 0.3, 0.3), (0, 0, 0, 1), (0.25, 0, 0.25, 0.5), (0, 0, 1, 0)]
TPS, TCS = (50, 100, 200, 400, 800), (10, 20, 40, 80)
SV_NAMES = ("cached", "local_c", "local_c3")
KS, AS, TAUS = (20, 50, 100, 200), (0.0, 0.1, 0.2, 0.3, 0.4, 0.5), (0.03, 1e9)
LAMS, TVS = (0.0, 0.05, 0.1, 0.2, 0.3), (2, 5, 10, 20)


def boot(s, base, y, nb):
    torch.manual_seed(0)
    N, d = y.shape[0], []
    for _ in range(nb):
        i = torch.randint(0, N, (N,), device="cuda")
        d.append(float(ap_per_class(s[i], y[i]).nanmean() - ap_per_class(base[i], y[i]).nanmean()))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def stage_b(X, nn_tr, nn_te, Y):
    kb = max(itertools.product(KS, AS, TAUS), key=lambda k: mAP(smooth(X["train"], X["train"], *nn_tr, *k), Y["train"]))
    return {"train": smooth(X["train"], X["train"], *nn_tr, *kb), "test": smooth(X["test"], X["train"], *nn_te, *kb)}, kb


def stage_c(X, Et, Y):
    f = classifier(Et["train"], X["train"], 256, "proto", None)
    V = {s: f(Et[s]) for s in Y}
    kc = max(itertools.product(LAMS, TVS), key=lambda k: mAP((1 - k[0]) * X["train"] + k[0] * sp(V["train"], k[1]), Y["train"]))
    return {s: (1 - kc[0]) * X[s] + kc[0] * sp(V[s], kc[1]) for s in Y}, kc


def main(dss):
    """Full 2^3 factorial over {A: local SigLIP2 CLS, B: propagation, C: global prototypes} on our pipeline, each
    subset with its own train-selected config, plus B and C applied to upstream PIAA (batch-fixed reproduction)."""
    out = {}
    for ds in dss:
        tx, lt, pa = Jp["rows"][ds]["own"][:3]
        w0, Tp0, Tc0 = ast.literal_eval(J[ds]["best"]["cfg"])
        P, C, SV, Y, cur = {}, {}, {}, {}, {}
        for s in ("train", "test"):
            S, Y[s] = summaries(ds, s, "1234")
            P[s] = S[("p", tx, float(lt), pa)]
            C[s] = [S[("cls", tx, "g+maxlocal")], ext_cls(ds, s, "L14"), ext_cls(ds, s, "EVAL14")]
            cs = ext_cls(ds, s, "SIGLIP2")
            SV[s] = {"cached": cs, **siglip_views(ds, s, cs)}
            cur[s] = 0.9 * sp(P[s], Tp0) + 0.1 * sp(sum(wi * ci for wi, ci in zip(w0, C[s] + [cs])), Tc0)
            del S
        fa = lambda s, n, w, Tp, Tc: 0.9 * sp(P[s], Tp) + 0.1 * sp(sum(wi * ci for wi, ci in zip(w, C[s] + [SV[s][n]])), Tc)  # noqa: E731
        ka = max(itertools.product(SV_NAMES, W4, TPS, TCS), key=lambda k: mAP(fa("train", *k), Y["train"]))
        A = {s: fa(s, *ka) for s in Y}
        E = {s: emb(ds, s, "SIGLIP2") for s in Y}
        nn_tr, nn_te = knn(E["train"], E["train"], loo=True), knn(E["test"], E["train"], loo=False)
        Et = {s: F.normalize(raw_emb(ds, s, "SIGLIP2"), dim=-1) for s in Y}
        rows, cfgs = {}, {}
        for a, b, c in itertools.product((0, 1), repeat=3):
            X, cf = (A if a else cur), {"A": str(ka) if a else "off"}
            if b:
                X, cf["B"] = stage_b(X, nn_tr, nn_te, Y)
            if c:
                X, cf["C"] = stage_c(X, Et, Y)
            rows["".join(n for n, on in zip("ABC", (a, b, c)) if on) or "current"] = X
            cfgs["".join(n for n, on in zip("ABC", (a, b, c)) if on) or "current"] = str(cf)
        # B and C on top of upstream PIAA (single-scale B/16, authors' temperatures)
        U = {}
        for s in Y:
            Sb, cb, _ = load(ds, s); t = agg.UPSTREAM_TEST_TEMPS[ds]
            U[s] = 0.9 * sp(Sb["pmax"], t["patch"]) + 0.1 * sp(cb, t["cls"])
            del Sb
        rows["PIAA"] = U
        rows["PIAA+B"], cfgs["PIAA+B"] = stage_b(U, nn_tr, nn_te, Y)
        rows["PIAA+C"], cfgs["PIAA+C"] = stage_c(U, Et, Y)
        rows["PIAA+B+C"], cfgs["PIAA+B+C"] = stage_c(stage_b(U, nn_tr, nn_te, Y)[0], Et, Y)
        y, nb = Y["test"], (1000 if Y["test"].shape[0] < 10000 else 200)
        res = {}
        for name, X in rows.items():
            ref = U if name.startswith("PIAA") else cur
            m, mr = mAP(X["test"], y), mAP(ref["test"], y)
            lo, hi = boot(X["test"], ref["test"], y, nb) if name not in ("current", "PIAA") else (0.0, 0.0)
            res[name] = dict(train=mAP(X["train"], Y["train"]), test=m, delta=m - mr, lo=lo, hi=hi, cfg=cfgs.get(name, ""))
            print(f"{ds:6s} {name:9s} train={res[name]['train']:.2f} test={m:.2f} delta vs "
                  f"{'PIAA' if name.startswith('PIAA') else 'current'}={m - mr:+.2f} [{lo:+.2f},{hi:+.2f}]  {cfgs.get(name, '')}", flush=True)
        out[ds] = res
        json.dump(out, open("results/final_v2.json", "w"), indent=1)
        del E, nn_tr, nn_te
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:])
