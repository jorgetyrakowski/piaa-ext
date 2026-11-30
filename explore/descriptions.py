"""N1: CuPL-style LLM-written class descriptions instead of "a photo of a {}" (explore/class_descriptions.py),
added ALONE to PIAA (single-scale SC-CLIP B/16 cache, authors' Stage-II learn T, fusion temps chosen on train).
The text enters PIAA in two places: PVCL (Stage-I assignment, GDA initial means) and the [CLS] branch.
Variants per place: single | desc (mean of the description embeddings) | mix (mean of both), 3 x 3 = 9 combinations.

  python -m explore.descriptions voc07 coco nus
"""
import itertools
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from explore.class_descriptions import D
from explore.final_v2 import boot
from explore.graph_prop import mAP
from explore.stage2_rank import TCS, TPS, pooled
from piaa_ext.backbones import clip as vclip
from piaa_ext.datasets import classes_of, label_matrix
from piaa_ext.extract import CACHE
from piaa_ext.pvcl import learn_pvcl
from piaa_ext.run import UPSTREAM_LEARN_TEMP, load_feats, load_valid

sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731


@torch.no_grad()
def embed(model, sentences):
    f = F.normalize(model.encode_text(vclip.tokenize(sentences).cuda()).float(), dim=-1)
    return F.normalize(f.mean(0), dim=-1)


def texts(ds):
    p = os.path.join(CACHE, "text", f"{ds}_desc.pt")
    names = classes_of(ds)
    missing = [c for c in names if c not in D]
    assert not missing, missing
    if not os.path.exists(p):
        m = vclip.load("ViT-B/16", device="cuda")[0].eval()
        single = torch.stack([embed(m, [f"a photo of a {c}"]) for c in names])
        desc = torch.stack([embed(m, D[c]) for c in names])
        torch.save(dict(single=single.cpu(), desc=desc.cpu()), p)
        del m
    T = {k: v.cuda().float() for k, v in torch.load(p).items()}
    T["mix"] = F.normalize(T["single"] + T["desc"], dim=-1)
    return T


def main(dss):
    out = {}
    for ds in dss:
        T = texts(ds)
        f = {s: load_feats("scclip", f"{ds}_{s}") for s in ("train", "test")}
        v = {s: load_valid(f"{ds}_{s}") for s in f}
        m = {s: (torch.from_numpy(v[s]).cuda() if v[s] is not None and not v[s].all() else None) for s in f}
        Y = {s: label_matrix(f"{ds}_{s}").cuda() for s in f}
        Y = {s: (Y[s][m[s]] if m[s] is not None else Y[s]) for s in f}
        cls = {}
        for s in f:
            c = torch.from_numpy(np.load(os.path.join(CACHE, "cls", f"{ds}_{s}.npy"))).cuda().float()
            cls[s] = c[m[s]] if m[s] is not None else c
        P = {}
        for tp in T:  # text used by PVCL
            W, b = learn_pvcl(f["train"], T[tp], K=512, temperature=UPSTREAM_LEARN_TEMP[ds], valid=v["train"])
            P[tp] = {}
            for s in f:
                pm = pooled(f[s], W, b)
                P[tp][s] = pm[m[s]] if m[s] is not None else pm
        res, S = {}, {}
        for tp, tc in itertools.product(T, T):
            C = {s: cls[s] @ T[tc].T for s in f}
            k = max(itertools.product(TPS, TCS), key=lambda k: mAP(0.9 * sp(P[tp]["train"], k[0]) + 0.1 * sp(C["train"], k[1]), Y["train"]))
            S[(tp, tc)] = {s: 0.9 * sp(P[tp][s], k[0]) + 0.1 * sp(C[s], k[1]) for s in f}
            res[f"{tp}|{tc}"] = dict(train=mAP(S[(tp, tc)]["train"], Y["train"]), test=mAP(S[(tp, tc)]["test"], Y["test"]),
                                     patch_test=mAP(P[tp]["test"], Y["test"]), cls_test=mAP(C["test"], Y["test"]), temps=k)
        base = S[("single", "single")]
        nb = 1000 if Y["test"].shape[0] < 10000 else 200
        best = max(res, key=lambda k: res[k]["train"])
        for key in list(res):
            tp, tc = key.split("|")
            lo, hi = boot(S[(tp, tc)]["test"], base["test"], Y["test"], nb) if key != "single|single" else (0.0, 0.0)
            r = res[key]; r.update(delta=r["test"] - res["single|single"]["test"], lo=lo, hi=hi)
            print(f"{ds:6s} PVCL-text={tp:6s} CLS-text={tc:6s} patch-only={r['patch_test']:.2f} cls-only={r['cls_test']:.2f} | "
                  f"PIAA train={r['train']:.2f} test={r['test']:.2f} delta={r['delta']:+.2f} [{lo:+.2f},{hi:+.2f}]"
                  f"{'  <- chosen on train' if key == best else ''}", flush=True)
        out[ds] = dict(rows=res, chosen=best)
        json.dump(out, open("results/descriptions.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
