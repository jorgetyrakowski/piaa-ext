"""I2: global PVCL. PIAA's core idea (close the modality gap with a visual classifier learned from the UNLABELED
train pool) applied to the global image embedding instead of the patches.

Per class c, the bank is the top-K unlabeled train images by a label-free score (either the zero-shot cosine of
that backbone, or our final pipeline score). A visual classifier is fitted on the bank:
  proto : v_c(x) = cos(x, mu_c)                         (Tip-Adapter-like class prototype)
  lda   : shared-covariance GDA over the banks (piaa_ext.pvcl.param_estimation, trace shrinkage)
Embeddings are optionally centred by the train mean before normalisation.
New score: (1 - lam) * final + lam * softmax(Tv * v); lam = 0 reproduces the current best exactly.
Everything (bank source, K, classifier, centring, lam, Tv) is chosen on train labels.

  python -m explore.global_pvcl voc07 voc12 coco nus
"""
import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from explore.graph_prop import best_cfg, final_scores, mAP
from piaa_ext.extract import CACHE
from piaa_ext.pvcl import param_estimation
from piaa_ext.run import load_valid

sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731
KS, LAMS, TVS = (16, 64, 256, 1024), (0.05, 0.1, 0.2, 0.3, 0.5), (5, 10, 20, 50, 100, 200)
TAGS = ("SIGLIP2", "EVAL14") if not os.environ.get("GPVCL_FAST") else ("SIGLIP2",)
KS = KS if not os.environ.get("GPVCL_FAST") else (64, 256)


def raw_emb(ds, s, tag):
    e = torch.from_numpy(np.load(os.path.join(CACHE, f"cls_{tag}", f"{ds}_{s}.npy"))).cuda().float()
    v = load_valid(f"{ds}_{s}")
    return e[torch.from_numpy(v).cuda()] if v is not None and not v.all() else e


def classifier(Etr, src, K, kind, text):
    """src [N,C] label-free scores on train used to build the per-class banks."""
    C = src.shape[1]
    K = min(K, Etr.shape[0] // 2)
    idx = src.topk(K, 0).indices  # [K, C]
    if kind == "proto":
        mu = F.normalize(Etr[idx].mean(0), dim=-1)  # [C, D]
        return lambda E: E @ mu.T
    vecs = Etr[idx.T.reshape(-1)]
    lab = torch.arange(C, device=Etr.device).repeat_interleave(K)
    W, b, _ = param_estimation(vecs, lab, F.one_hot(lab, C).float(), text)
    return lambda E: E @ W + b


def main(dss):
    out = {}
    for ds in dss:
        cfg = best_cfg(ds)
        s, y = {}, {}
        for p in ("train", "test"):
            s[p], y[p] = final_scores(ds, p, cfg)
        base = {p: mAP(s[p], y[p]) for p in s}
        print(f"\n{ds}: base train={base['train']:.2f} test={base['test']:.2f}", flush=True)
        R, vis_only = {}, {}
        for tag, cen in itertools.product(TAGS, (False, True)):
            text = F.normalize(torch.load(f"{CACHE}/text/{ds}_{tag}.pt").cuda().float(), dim=-1)
            E = {p: raw_emb(ds, p, tag) for p in s}
            m = E["train"].mean(0) if cen else 0
            E = {p: F.normalize(F.normalize(e, dim=-1) - m, dim=-1) for p, e in E.items()}
            zs = F.normalize(raw_emb(ds, "train", tag), dim=-1) @ text.T  # zero-shot cosine on train
            for src_name, src in (("zs", zs), ("final", s["train"])):
                for K, kind in itertools.product(KS, ("proto", "lda")):
                    f = classifier(E["train"], src, K, kind, text)
                    v = {p: f(E[p]) for p in s}
                    key = (tag, cen, src_name, K, kind)
                    vis_only[key] = {p: mAP(v[p], y[p]) for p in s}
                    for lam, Tv in itertools.product(LAMS, TVS):
                        for p in s:
                            R[key + (lam, Tv, p)] = mAP((1 - lam) * s[p] + lam * sp(v[p], Tv), y[p])
                    b = max(itertools.product(LAMS, TVS), key=lambda t: R[key + t + ("train",)])
                    print(f"  {tag:7s} cen={cen:d} bank={src_name:5s} K={K:4d} {kind:5s} visual-only test={vis_only[key]['test']:.2f}"
                          f" | fused lam={b[0]} Tv={b[1]}: train={R[key + b + ('train',)]:.2f} test={R[key + b + ('test',)]:.2f}",
                          flush=True)
            del E
        keys = {k[:-1] for k in R}
        b = max(keys, key=lambda k: R[k + ("train",)])
        res = dict(base=base, best=dict(cfg=str(b), train=R[b + ("train",)], test=R[b + ("test",)]),
                   visual_only={"|".join(map(str, k)): v for k, v in vis_only.items()})
        print(f"  BEST on train: {b} train={res['best']['train']:.2f} test={res['best']['test']:.2f} (base {base['test']:.2f})",
              flush=True)
        out[ds] = res
        json.dump(out, open("results/global_pvcl.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
