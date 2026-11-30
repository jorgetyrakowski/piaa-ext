"""Teammate idea (context subtraction), independent re-check on our caches.

Every patch feature becomes normalize(x - beta * mean_patches(x)), both when building the PVCL bank (Stage I-III
on the unlabeled train pool) and at test time; the [CLS] branch is unchanged. beta = 0 is exactly upstream PIAA
(single-scale batch-fixed SC-CLIP cache, authors' Stage-II learn T). beta and the fusion temps are chosen on
train labels. Paired bootstrap vs beta = 0. Also reports the test-only variant (bank built on raw patches).

  python -m explore.context_sub voc07 voc12 coco nus
"""
import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from explore.final_v2 import boot
from explore.graph_prop import mAP
from explore.stage2_rank import TCS, TPS
from piaa_ext.datasets import label_matrix
from piaa_ext.extract import CACHE
from piaa_ext.pvcl import Stage1Accumulator, finish_pvcl, iter_chunks
from piaa_ext.run import UPSTREAM_LEARN_TEMP, load_feats, load_valid

sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731
BETAS = tuple(float(b) for b in os.environ.get("CS_BETAS", "0,0.1,0.2,0.3,0.4,0.5,0.7").split(","))
OUT = os.environ.get("CS_OUT", "results/context_sub.json")


def sub(x, beta):
    return x if beta == 0 else F.normalize(x - beta * x.mean(1, keepdim=True), dim=-1)


@torch.no_grad()
def pooled(feats, W, b, beta, valid, chunk=512):
    W16, b16, out = W.cuda().half(), b.cuda().half(), []
    for _, x in iter_chunks(feats, chunk, "cuda", valid):
        x = sub(x, beta).half()
        out.append(F.softmax((x @ W16 + b16).float() / 500, -1).amax(1))
    return torch.cat(out)


@torch.no_grad()
def bank(feats, text, beta, valid, K=512):
    acc = Stage1Accumulator(text, K)
    for _, x in iter_chunks(feats, 1024, "cuda", valid):
        acc.update(sub(x, beta).reshape(-1, x.shape[-1]))
    return acc.bank()


def main(dss):
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for ds in dss:
        text = torch.load(f"{CACHE}/text/{ds}.pt").cuda().float()
        f = {s: load_feats("scclip", f"{ds}_{s}") for s in ("train", "test")}
        v = {s: load_valid(f"{ds}_{s}") for s in f}
        m = {s: (torch.from_numpy(v[s]).cuda() if v[s] is not None and not v[s].all() else None) for s in f}
        Y = {s: label_matrix(f"{ds}_{s}").cuda() for s in f}
        Y = {s: (Y[s][m[s]] if m[s] is not None else Y[s]) for s in f}
        cl = {}
        for s in f:
            c = torch.from_numpy(np.load(os.path.join(CACHE, "cls", f"{ds}_{s}.npy"))).cuda().float()
            cl[s] = (c[m[s]] if m[s] is not None else c) @ text.T
        clf = {}
        for beta in BETAS:
            clf[beta] = finish_pvcl(*bank(f["train"], text, beta, v["train"]), text, UPSTREAM_LEARN_TEMP[ds])
        S = {}
        for name, bb, bt in [(f"both b={b:g}", b, b) for b in BETAS] + [(f"test-only b={b:g}", 0.0, b) for b in BETAS if b]:
            W, b_ = clf[bb]
            pm = {s: pooled(f[s], W, b_, bt, v[s]) for s in f}
            k = max(itertools.product(TPS, TCS), key=lambda k: mAP(0.9 * sp(pm["train"], k[0]) + 0.1 * sp(cl["train"], k[1]), Y["train"]))
            X = {s: 0.9 * sp(pm[s], k[0]) + 0.1 * sp(cl[s], k[1]) for s in f}
            S[name] = (X, mAP(pm["test"], Y["test"]), k)
            print(f"{ds:6s} {name:16s} patch-only={S[name][1]:.2f} | PIAA train={mAP(X['train'], Y['train']):.2f} test={mAP(X['test'], Y['test']):.2f}", flush=True)
            del pm
        base = S["both b=0"][0]
        nb = 1000 if Y["test"].shape[0] < 10000 else 200
        b0 = mAP(base["test"], Y["test"])
        res = {}
        for name, (X, patch, k) in S.items():
            mt = mAP(X["test"], Y["test"])
            lo, hi = boot(X["test"], base["test"], Y["test"], nb) if name != "both b=0" else (0.0, 0.0)
            res[name] = dict(train=mAP(X["train"], Y["train"]), test=mt, patch_test=patch, delta=mt - b0, lo=lo, hi=hi, temps=k)
        for fam in ("both", "test-only"):
            keys = [n for n in res if n.startswith(fam)]
            best = max(keys, key=lambda n: res[n]["train"])
            res[f"chosen {fam}"] = best
            r = res[best]
            print(f"{ds:6s} CHOSEN {fam:9s} {best:16s} test={r['test']:.2f} delta={r['delta']:+.2f} [{r['lo']:+.2f},{r['hi']:+.2f}]", flush=True)
        for n in res:
            if isinstance(res[n], dict) and n != "both b=0":
                print(f"{ds:6s}   {n:16s} delta={res[n]['delta']:+.2f} [{res[n]['lo']:+.2f},{res[n]['hi']:+.2f}]", flush=True)
        out[ds] = res
        json.dump(out, open(OUT, "w"), indent=1)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:])
