"""H13: gradient-free self-training of PVCL with IMAGE-LEVEL pseudo-labels (unlabeled train split).

Round r: score train images with PIAA(W_r) -> per class take the top-q images (pseudo-positives) -> inside them
collect the k patches with the highest GDA prob for that class (cap K per class) -> re-estimate GDA
(param_estimation, weights = GDA prob) -> W_{r+1}.  Single-scale, cached features. Temps re-selected on train.

  python -m explore.selftrain_pvcl voc07 [--q 0.03 --k 3 --rounds 2]
"""
import argparse
import itertools
import os

import numpy as np
import torch
import torch.nn.functional as F

from explore.prompts import pooled_gda
from piaa_ext import aggregate as agg
from piaa_ext.datasets import label_matrix
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
from piaa_ext.pvcl import param_estimation
from piaa_ext.run import UPSTREAM_LEARN_TEMP, load_feats, load_valid

sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731
TPS, TCS = (50, 100, 200, 400, 800), (10, 20, 40, 80)


def evaluate(W, b, ftr, fte, cl, y, v):
    out = {}
    for s, f in (("train", ftr), ("test", fte)):
        pm = pooled_gda(f, W, b)
        c, yy = cl[s], y[s]
        if v[s] is not None and not v[s].all():
            m = torch.from_numpy(v[s]).cuda()
            pm, c, yy = pm[m], c[m], yy[m]
        out[s] = {(Tp, Tc): float(ap_per_class(0.9 * sp(pm, Tp) + 0.1 * sp(c, Tc), yy).nanmean())
                  for Tp, Tc in itertools.product(TPS, TCS)}
        out[s]["patch"] = float(ap_per_class(pm, yy).nanmean())
    k = max((k for k in out["train"] if k != "patch"), key=out["train"].get)
    return out["train"][k], out["test"][k], k, out["test"]["patch"]


@torch.no_grad()
def collect_bank(feats, W, b, img_scores, q, k, K, chunk=512):
    """Per class: top-q images by img_scores; within them the k patches with highest GDA prob for c."""
    N, C = img_scores.shape
    thr = img_scores.quantile(1 - q, dim=0)  # [C]
    W16, b16 = W.cuda().half(), b.cuda().half()
    bank_f = [[] for _ in range(C)]
    bank_w = [[] for _ in range(C)]
    for s in range(0, N, chunk):
        x = torch.from_numpy(np.ascontiguousarray(feats[s:s + chunk])).cuda()  # fp16 [n,P,D]
        p = F.softmax((x @ W16 + b16).float() / agg.GDA_TEMP, -1)  # [n,P,C]
        sel = img_scores[s:s + chunk] >= thr  # [n,C]
        if not sel.any():
            continue
        top = p.topk(k, dim=1)  # values/indices [n,k,C]
        for c in torch.where(sel.any(0))[0].tolist():
            rows = torch.where(sel[:, c])[0]
            idx = top.indices[rows, :, c]  # [r,k]
            f = x[rows.unsqueeze(1), idx].reshape(-1, x.shape[-1]).float()
            bank_f[c].append(f)
            bank_w[c].append(top.values[rows, :, c].reshape(-1))
    vecs, labels, weights = [], [], []
    for c in range(C):
        if not bank_f[c]:
            continue
        f, w = torch.cat(bank_f[c]), torch.cat(bank_w[c])
        if f.shape[0] > K:
            keep = w.topk(K).indices
            f, w = f[keep], w[keep]
        vecs.append(F.normalize(f, dim=-1))
        labels.append(torch.full((f.shape[0],), c, device=f.device))
        oh = torch.zeros(f.shape[0], C, device=f.device)
        oh[:, c] = w
        weights.append(oh)
    return torch.cat(vecs), torch.cat(labels), torch.cat(weights)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--q", type=float, default=0.03)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--K", type=int, default=2048)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--mix", type=float, default=0.0, help="blend new W,b with original: (1-mix)*new + mix*orig")
    a = ap.parse_args()
    ds = a.dataset
    text = torch.load(f"{CACHE}/text/{ds}.pt").cuda().float()
    ftr, fte = load_feats("scclip", f"{ds}_train"), load_feats("scclip", f"{ds}_test")
    cl = {s: torch.from_numpy(np.load(os.path.join(CACHE, "cls", f"{ds}_{s}.npy"))).cuda().float() @ text.T
          for s in ("train", "test")}
    y = {s: label_matrix(f"{ds}_{s}").cuda() for s in ("train", "test")}
    v = {s: load_valid(f"{ds}_{s}") for s in ("train", "test")}
    clf = torch.load(f"{CACHE}/clf/scclip/{ds}_K512_T{UPSTREAM_LEARN_TEMP[ds]:g}.pt")
    W, b = clf["W"].cuda(), clf["b"].cuda()
    W0, b0 = W.clone(), b.clone()
    tr, te, k, po = evaluate(W, b, ftr, fte, cl, y, v)
    print(f"{ds} round 0 (PVCL): train={tr:.2f} test={te:.2f} temps={k} patch-only test={po:.2f}", flush=True)
    for r in range(1, a.rounds + 1):
        Tp, Tc = k
        pm = pooled_gda(ftr, W, b)
        s_img = 0.9 * sp(pm, Tp) + 0.1 * sp(cl["train"], Tc)
        vecs, labels, weights = collect_bank(ftr, W, b, s_img, a.q, a.k, a.K)
        Wn, bn, _ = param_estimation(vecs, labels, weights, text)
        W, b = (1 - a.mix) * Wn + a.mix * W0, (1 - a.mix) * bn + a.mix * b0
        tr, te, k, po = evaluate(W, b, ftr, fte, cl, y, v)
        print(f"{ds} round {r} (q={a.q}, k={a.k}, K={a.K}, mix={a.mix}, bank={vecs.shape[0]}): train={tr:.2f} test={te:.2f} "
              f"temps={k} patch-only test={po:.2f}", flush=True)


if __name__ == "__main__":
    main()
