"""Idea 3: temperature-free Stage II. Replace PVCL's purification (q >= mean+std of softmax(T * GDA logits), with a
hidden per-dataset T) by a rank rule: per predicted class, keep the top x% of Stage-I patches ranked by the GDA
logit MARGIN (top-1 minus top-2 logit, temperature-free); re-estimate the GDA with uniform weights.
Single-scale cached SC-CLIP features. Fusion temperatures chosen on train. Also reports the authors' Stage II and
which x a single shared value would pick (pooled-train regret).

  python -m explore.stage2_rank voc07 voc12 coco nus
"""
import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from piaa_ext.datasets import label_matrix
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
from piaa_ext.pvcl import finish_pvcl, param_estimation, stage1_bank
from piaa_ext.run import UPSTREAM_LEARN_TEMP, load_feats, load_valid

XS = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
TPS, TCS = (50, 100, 200, 400, 800, 1600), (10, 20, 40, 80)
sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731


@torch.no_grad()
def pooled(feats, W, b, chunk=512):
    W16, b16, out = W.cuda().half(), b.cuda().half(), []
    for s in range(0, feats.shape[0], chunk):
        x = torch.from_numpy(np.ascontiguousarray(feats[s:s + chunk])).cuda().half()
        out.append(F.softmax((x @ W16 + b16).float() / 500, -1).amax(1))
    return torch.cat(out)


def rank_stage2(vecs, probs, text, x):
    C = text.shape[0]
    W0, b0, _ = param_estimation(vecs, probs.argmax(-1), probs, text)
    lg = vecs @ W0 + b0
    top2 = lg.topk(2, -1)
    pred, margin = top2.indices[:, 0], top2.values[:, 0] - top2.values[:, 1]
    keep = torch.zeros_like(pred, dtype=torch.bool)
    for c in pred.unique().tolist():
        idx = torch.where(pred == c)[0]
        k = max(1, int(round(x * len(idx))))
        keep[idx[margin[idx].topk(k).indices]] = True
    lab = pred[keep]
    W, b, _ = param_estimation(vecs[keep], lab, F.one_hot(lab, C).float(), text)
    return W, b, float(keep.float().mean())


def main(dss):
    R, kept = {}, {}
    for ds in dss:
        text = torch.load(f"{CACHE}/text/{ds}.pt").cuda().float()
        f = {s: load_feats("scclip", f"{ds}_{s}") for s in ("train", "test")}
        v = {s: load_valid(f"{ds}_{s}") for s in ("train", "test")}
        cl = {s: torch.from_numpy(np.load(os.path.join(CACHE, "cls", f"{ds}_{s}.npy"))).cuda().float() @ text.T for s in f}
        y = {s: label_matrix(f"{ds}_{s}").cuda() for s in f}
        vecs, probs = stage1_bank(f["train"], text, 512, valid=v["train"])
        variants = {"authors": finish_pvcl(vecs, probs, text, UPSTREAM_LEARN_TEMP[ds])}
        for x in XS:
            W, b, kf = rank_stage2(vecs, probs, text, x)
            variants[f"rank{x:g}"] = (W, b)
            kept[(ds, x)] = kf
        for name, (W, b) in variants.items():
            for s in ("train", "test"):
                pm, c, yy = pooled(f[s], W, b), cl[s], y[s]
                if v[s] is not None and not v[s].all():
                    m = torch.from_numpy(v[s]).cuda()
                    pm, c, yy = pm[m], c[m], yy[m]
                R[(ds, name, s, "patch")] = float(ap_per_class(pm, yy).nanmean())
                for Tp, Tc in itertools.product(TPS, TCS):
                    R[(ds, name, s, Tp, Tc)] = float(ap_per_class(0.9 * sp(pm, Tp) + 0.1 * sp(c, Tc), yy).nanmean())
        print(f"\n{ds}: (fusion temps chosen on train per row)", flush=True)
        for name in variants:
            k = max(itertools.product(TPS, TCS), key=lambda t: R[(ds, name, "train") + t])
            extra = f" kept={kept[(ds, float(name[4:]))]:.0%}" if name.startswith("rank") else ""
            print(f"  {name:9s}{extra:11s} train={R[(ds, name, 'train') + k]:.2f} test={R[(ds, name, 'test') + k]:.2f} "
                  f"temps={k} patch-only test={R[(ds, name, 'test', 'patch')]:.2f}", flush=True)
    # one shared x for all datasets (pooled-train regret), fusion temps per dataset (chosen on train)
    best_k = {(ds, name): max(itertools.product(TPS, TCS), key=lambda t: R[(ds, name, "train") + t])
              for ds in dss for name in ["authors"] + [f"rank{x:g}" for x in XS]}
    tr = {(ds, n): R[(ds, n, "train") + best_k[(ds, n)]] for ds, n in best_k}
    te = {(ds, n): R[(ds, n, "test") + best_k[(ds, n)]] for ds, n in best_k}
    bestds = {ds: max(tr[(ds, f"rank{x:g}")] for x in XS) for ds in dss}
    xs = max(XS, key=lambda x: np.mean([tr[(ds, f"rank{x:g}")] - bestds[ds] for ds in dss]))
    print(f"\nShared x chosen on pooled train: {xs:g}")
    for ds in dss:
        print(f"  {ds:6s} authors' Stage II (per-dataset hidden T) test={te[(ds, 'authors')]:.2f} | rank x={xs:g} (shared) test={te[(ds, f'rank{xs:g}')]:.2f}")
    json.dump(dict(shared_x=xs, rows={f"{d}|{n}": [tr[(d, n)], te[(d, n)]] for d, n in tr},
                   kept={f"{d}|{x:g}": k for (d, x), k in kept.items()}), open("results/stage2_rank.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
