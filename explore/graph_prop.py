"""I1: label propagation across images (multi-label, ZLaP-style) on top of our final pipeline.

Each image's final per-class scores (multi-scale patches + [CLS] ensemble, per-dataset config chosen on train)
are smoothed with the scores of its k nearest images in a global embedding space (SigLIP2 / EVA02-L / B/16):
    s' = (1 - a) * s + a * sum_j w_j s_j,   w = softmax(sim / tau) over the k neighbours.
No labels are used by the propagation itself.

  inductive  : neighbours of a test image come from the unlabeled TRAIN pool (the same pool PVCL uses).
               Hyper-parameters are chosen on train with leave-one-out (the image itself is never a neighbour).
  transductive: neighbours come from the same split (test-test graph); chosen on the train-train graph.
                Also an iterative version (manifold ranking, F <- a*W F + (1-a)*s).

  python -m explore.graph_prop voc07 voc12 coco nus
"""
import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from explore.final_cls_ens import ext_cls
from explore.final_eval import summaries
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
from piaa_ext.run import load_valid

sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731
KS, AS, TAUS = (10, 20, 50, 100, 200), (0.1, 0.2, 0.3, 0.4, 0.5, 0.7), (0.01, 0.03, 1e9)
EMBS = ("SIGLIP2", "EVAL14", "B16", "SIG+EVA")


def best_cfg(ds):
    own = json.load(open("results/final_cls_ens.json"))["rows"][ds]["own"]
    w, Tp, Tc = eval(json.load(open("results/cls_siglip.json"))[ds]["best"]["cfg"])
    return own[0], float(own[1]), own[2], w, Tp, Tc


def final_scores(ds, s, cfg):
    tx, lt, pa, w, Tp, Tc = cfg
    S, y = summaries(ds, s, "1234")
    C = [S[("cls", tx, "g+maxlocal")], ext_cls(ds, s, "L14"), ext_cls(ds, s, "EVAL14"), ext_cls(ds, s, "SIGLIP2")]
    c = sum(wi * ci for wi, ci in zip(w, C))
    out = 0.9 * sp(S[("p", tx, lt, pa)], Tp) + 0.1 * sp(c, Tc)
    del S
    return out, y


def emb(ds, s, tag):
    if "+" in tag:  # concatenation of normalised embeddings (cosine = mean of the cosines)
        return F.normalize(torch.cat([emb(ds, s, t) for t in ("SIGLIP2", "EVAL14")], -1), dim=-1)
    d = "cls" if tag == "B16" else f"cls_{tag}"
    e = torch.from_numpy(np.load(os.path.join(CACHE, d, f"{ds}_{s}.npy"))).cuda().float()
    v = load_valid(f"{ds}_{s}")
    if v is not None and not v.all():
        e = e[torch.from_numpy(v).cuda()]
    return F.normalize(e, dim=-1)


@torch.no_grad()
def knn(q, k, loo, chunk=4096, kmax=max(KS)):
    """top-kmax cosine neighbours of q in k (rows). loo: q and k are the same set -> exclude self."""
    vals, idx = [], []
    for st in range(0, q.shape[0], chunk):
        sim = q[st:st + chunk] @ k.T
        if loo:
            r = torch.arange(st, min(st + chunk, q.shape[0]), device=q.device)
            sim[r - st, r] = -2
        t = sim.topk(kmax, -1)
        vals.append(t.values); idx.append(t.indices)
    return torch.cat(vals), torch.cat(idx)


def smooth(s_q, s_pool, vals, idx, k, a, tau):
    w = F.softmax(vals[:, :k] / tau, -1) if tau < 1e8 else torch.full_like(vals[:, :k], 1.0 / k)
    nb = torch.einsum("nk,nkc->nc", w, s_pool[idx[:, :k]])
    return (1 - a) * s_q + a * nb


def mrank(s, vals, idx, k, a, tau, iters=10):
    """Iterative propagation on a kNN graph of the same set (row-normalised weights, self excluded)."""
    w = F.softmax(vals[:, :k] / tau, -1) if tau < 1e8 else torch.full_like(vals[:, :k], 1.0 / k)
    f = s.clone()
    for _ in range(iters):
        f = a * torch.einsum("nk,nkc->nc", w, f[idx[:, :k]]) + (1 - a) * s
    return f


def mAP(s, y):
    return float(ap_per_class(s, y).nanmean())


def main(dss):
    out = {}
    for ds in dss:
        cfg = best_cfg(ds)
        s, y = {}, {}
        for sp_ in ("train", "test"):
            s[sp_], y[sp_] = final_scores(ds, sp_, cfg)
        base = {sp_: mAP(s[sp_], y[sp_]) for sp_ in s}
        print(f"\n{ds}: cfg={cfg} base train={base['train']:.2f} test={base['test']:.2f}", flush=True)
        R = {}
        for e in EMBS:
            E = {sp_: emb(ds, sp_, e) for sp_ in s}
            assert E["train"].shape[0] == s["train"].shape[0] and E["test"].shape[0] == s["test"].shape[0]
            nn_tr = knn(E["train"], E["train"], loo=True)  # train -> train (LOO): selection, inductive & transductive
            nn_te = knn(E["test"], E["train"], loo=False)  # test -> train pool: inductive
            nn_tt = knn(E["test"], E["test"], loo=True)  # test -> test: transductive
            for k, a, tau in itertools.product(KS, AS, TAUS):
                R[("ind", e, k, a, tau, "train")] = mAP(smooth(s["train"], s["train"], *nn_tr, k, a, tau), y["train"])
                R[("ind", e, k, a, tau, "test")] = mAP(smooth(s["test"], s["train"], *nn_te, k, a, tau), y["test"])
                R[("tra", e, k, a, tau, "train")] = R[("ind", e, k, a, tau, "train")]
                R[("tra", e, k, a, tau, "test")] = mAP(smooth(s["test"], s["test"], *nn_tt, k, a, tau), y["test"])
                R[("mr", e, k, a, tau, "train")] = mAP(mrank(s["train"], *nn_tr, k, a, tau), y["train"])
                R[("mr", e, k, a, tau, "test")] = mAP(mrank(s["test"], *nn_tt, k, a, tau), y["test"])
            for mode in ("ind", "tra", "mr"):
                b = max(itertools.product(KS, AS, TAUS), key=lambda t: R[(mode, e) + t + ("train",)])
                print(f"  {mode:3s} emb={e:7s} best-on-train k={b[0]} a={b[1]} tau={b[2]:g}: "
                      f"train={R[(mode, e) + b + ('train',)]:.2f} test={R[(mode, e) + b + ('test',)]:.2f}", flush=True)
            del E, nn_tr, nn_te, nn_tt
            torch.cuda.empty_cache()
        res = {"base": base, "cfg": str(cfg)}
        for mode in ("ind", "tra", "mr"):
            b = max(itertools.product(EMBS, KS, AS, TAUS), key=lambda t: R[(mode,) + t + ("train",)])
            res[mode] = dict(cfg=str(b), train=R[(mode,) + b + ("train",)], test=R[(mode,) + b + ("test",)])
            print(f"  BEST {mode}: {b} train={res[mode]['train']:.2f} test={res[mode]['test']:.2f} "
                  f"(base test {base['test']:.2f})", flush=True)
        res["grid"] = {"|".join(map(str, k)): v for k, v in R.items()}
        out[ds] = res
        json.dump(out, open("results/graph_prop.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
