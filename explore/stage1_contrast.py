"""I3: contrastive Stage-I selection (teammates' idea 2) + a cross-model image-level consistency prior.

Stage I of PVCL keeps, per class, the K patches with the lowest text entropy among patches whose text argmax is
that class. Variants (single-scale SC-CLIP B/16 cache, Stage II/III unchanged at the authors' learn T):
  entropy      : the original rule (must reproduce the authors' numbers)
  margin       : rank by the contrastive margin top-1 - top-2 of the raw patch-text logits
  zrel         : class-relative ("contrastive class prior"): logits z-scored per class over ALL train patches,
                 assignment by argmax z, rank by the z-margin. Debiases classes whose text matches background.
  entropy@topM : original rule, but a patch may enter class c's bank only if c is among the top-M classes of
                 its image under the zero-shot SigLIP2 [CLS] (a stronger, independent, label-free image prior)
  margin@top3  : both
Reported: bank image-level purity on train (fraction of bank patches whose image has the class; uses train labels
for the diagnostic only), patch-only test mAP, and PIAA fusion with the B/16 [CLS] (fusion temps chosen on train).

  python -m explore.stage1_contrast voc07 coco nus
"""
import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from explore.global_pvcl import raw_emb
from explore.stage2_rank import TCS, TPS, pooled
from piaa_ext.datasets import label_matrix
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
from piaa_ext.pvcl import TEXT_TEMP, finish_pvcl, iter_chunks
from piaa_ext.run import UPSTREAM_LEARN_TEMP, load_feats, load_valid

sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731
VARIANTS = tuple(os.environ.get("S1_VARIANTS", "entropy,margin,zrel,entropy@top2,entropy@top3,entropy@top5,margin@top3").split(","))
PRIOR = os.environ.get("S1_PRIOR", "SIGLIP2")  # SIGLIP2 or ENS (SigLIP2 + EVA02-L zero-shot cosines, each z-scored)
OUT = os.environ.get("S1_OUT", "results/stage1_contrast.json")


class Acc:
    def __init__(self, C, K):
        self.K, self.f, self.p, self.e, self.i = K, [None] * C, [None] * C, [None] * C, [None] * C

    def update(self, x, probs, score, assign, img):
        for c in assign.unique().tolist():
            if c < 0:
                continue
            m = assign == c
            f, p, e, i = x[m], probs[m], score[m], img[m]
            if self.f[c] is not None:
                f, p, e, i = (torch.cat([a, b]) for a, b in ((self.f[c], f), (self.p[c], p), (self.e[c], e), (self.i[c], i)))
            idx = torch.topk(e, min(self.K, e.shape[0]), largest=False).indices
            self.f[c], self.p[c], self.e[c], self.i[c] = f[idx], p[idx], e[idx], i[idx]

    def bank(self):
        cls = [c for c in range(len(self.f)) if self.f[c] is not None]
        lab = torch.cat([torch.full((self.f[c].shape[0],), c, device="cuda") for c in cls])
        return (F.normalize(torch.cat([self.f[c] for c in cls]), dim=-1), torch.cat([self.p[c] for c in cls]),
                torch.cat([self.i[c] for c in cls]), lab)


@torch.no_grad()
def banks(ds, feats, valid, text, K=512):
    C = text.shape[0]
    # pass 0: per-class statistics of the patch-text logits over all train patches (for zrel)
    s1 = torch.zeros(C, device="cuda", dtype=torch.float64); s2 = s1.clone(); n = 0
    for _, x in iter_chunks(feats, 1024, "cuda", valid):
        lg = x.reshape(-1, x.shape[-1]) @ text.T
        s1 += lg.sum(0).double(); s2 += (lg.double() ** 2).sum(0); n += lg.shape[0]
    mu = (s1 / n).float(); sd = (s2 / n - (s1 / n) ** 2).sqrt().float()
    # image-level prior: top-M classes of each train image under zero-shot SigLIP2
    zs = 0
    for tag in (("SIGLIP2", "EVAL14") if PRIOR == "ENS" else (PRIOR,)):
        t2 = F.normalize(torch.load(f"{CACHE}/text/{ds}_{tag}.pt").cuda().float(), dim=-1)
        z0 = F.normalize(raw_emb(ds, "train", tag), dim=-1) @ t2.T
        zs = zs + (z0 - z0.mean(-1, keepdim=True)) / z0.std(-1, keepdim=True)
    rank = zs.argsort(-1, descending=True).argsort(-1)
    A = {v: Acc(C, K) for v in VARIANTS}
    off = 0
    for _, x in iter_chunks(feats, 1024, "cuda", valid):
        nb, P, D = x.shape
        img = (torch.arange(nb, device="cuda") + off).repeat_interleave(P); off += nb
        x = x.reshape(-1, D)
        lg = x @ text.T
        probs = F.softmax(lg * TEXT_TEMP, -1)
        ent = -(probs * probs.clamp_min(1e-10).log()).sum(-1)
        top2 = lg.topk(2, -1)
        pred, marg = top2.indices[:, 0], top2.values[:, 0] - top2.values[:, 1]
        z = (lg - mu) / sd
        zt = z.topk(2, -1)
        zpred, zmarg = zt.indices[:, 0], zt.values[:, 0] - zt.values[:, 1]
        zprobs = F.softmax(z * TEXT_TEMP * float(sd.mean()), -1)
        r = rank[img, pred]
        for v in VARIANTS:
            if v == "zrel":
                A[v].update(x, zprobs, -zmarg, zpred, img); continue
            score = ent if v.startswith("entropy") else -marg
            assign = pred
            if "@top" in v:
                assign = torch.where(r < int(v.split("@top")[1]), pred, torch.full_like(pred, -1))
            A[v].update(x, probs, score, assign, img)
    assert off == rank.shape[0], (off, rank.shape)
    return {v: a.bank() for v, a in A.items()}


def main(dss):
    out = {}
    for ds in dss:
        text = torch.load(f"{CACHE}/text/{ds}.pt").cuda().float()
        f = {s: load_feats("scclip", f"{ds}_{s}") for s in ("train", "test")}
        v = {s: load_valid(f"{ds}_{s}") for s in ("train", "test")}
        y = {s: label_matrix(f"{ds}_{s}").cuda() for s in f}
        m = {s: (torch.from_numpy(v[s]).cuda() if v[s] is not None and not v[s].all() else None) for s in f}
        y = {s: (y[s][m[s]] if m[s] is not None else y[s]) for s in f}
        cl = {}
        for s in f:
            c = torch.from_numpy(np.load(os.path.join(CACHE, "cls", f"{ds}_{s}.npy"))).cuda().float() @ text.T
            cl[s] = c[m[s]] if m[s] is not None else c
        B = banks(ds, f["train"], v["train"], text)
        res = {}
        for name, (vecs, probs, img, lab) in B.items():
            purity = float(y["train"][img, lab].float().mean())
            W, b = finish_pvcl(vecs, probs, text, UPSTREAM_LEARN_TEMP[ds])
            R = {}
            for s in ("train", "test"):
                pm = pooled(f[s], W, b)
                if m[s] is not None:
                    pm = pm[m[s]]
                R[(s, "patch")] = float(ap_per_class(pm, y[s]).nanmean())
                for Tp, Tc in itertools.product(TPS, TCS):
                    R[(s, Tp, Tc)] = float(ap_per_class(0.9 * sp(pm, Tp) + 0.1 * sp(cl[s], Tc), y[s]).nanmean())
            k = max(itertools.product(TPS, TCS), key=lambda t: R[("train",) + t])
            res[name] = dict(bank=int(vecs.shape[0]), img_purity=purity, patch_test=R[("test", "patch")],
                             train=R[("train",) + k], test=R[("test",) + k], temps=k)
            print(f"{ds} {name:13s} bank={vecs.shape[0]:6d} img-purity={purity:.3f} patch-only test={R[('test', 'patch')]:.2f}"
                  f" | PIAA train={R[('train',) + k]:.2f} test={R[('test',) + k]:.2f} temps={k}", flush=True)
        best = max(res, key=lambda n: res[n]["train"])
        print(f"{ds}: chosen on train -> {best}: test {res[best]['test']:.2f} (entropy/authors {res['entropy']['test']:.2f})", flush=True)
        out[ds] = dict(rows=res, chosen=best)
        json.dump(out, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
