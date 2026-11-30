"""N4: a larger unlabeled pool for PVCL. PIAA fits VOC's patch classifier on the 5k VOC train images only. Here the
Stage-I bank is built from VOC train + COCO train2014 (82k images, labels NOT used; COCO val2014 is not touched,
and VOC test images are not in COCO train2014). Single-scale SC-CLIP cache, authors' Stage-II learn T, fusion
temps chosen on VOC train. Paired bootstrap vs the VOC-only pool.

  python -m explore.bigger_pool voc07 voc12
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
from explore.stage2_rank import TCS, TPS, pooled
from piaa_ext.datasets import label_matrix
from piaa_ext.extract import CACHE
from piaa_ext.pvcl import Stage1Accumulator, finish_pvcl, iter_chunks
from piaa_ext.run import UPSTREAM_LEARN_TEMP, load_feats, load_valid

sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731
KS = (512, 1024, 2048)


def main(dss):
    out = {}
    for ds in dss:
        text = torch.load(f"{CACHE}/text/{ds}.pt").cuda().float()
        f = {s: load_feats("scclip", f"{ds}_{s}") for s in ("train", "test")}
        Y = {s: label_matrix(f"{ds}_{s}").cuda() for s in f}
        cl = {s: torch.from_numpy(np.load(os.path.join(CACHE, "cls", f"{ds}_{s}.npy"))).cuda().float() @ text.T for s in f}
        pools = {"own": [(f["train"], None)], "own+coco": [(f["train"], None), (load_feats("scclip", "coco_train"), None)]}
        S = {}
        for (pname, pool), K in itertools.product(pools.items(), KS):
            if pname == "own" and K != 512:
                continue
            acc = Stage1Accumulator(text, K)
            for feats, valid in pool:
                for _, x in iter_chunks(feats, 1024, "cuda", valid):
                    acc.update(x.reshape(-1, x.shape[-1]))
            vecs, probs = acc.bank()
            W, b = finish_pvcl(vecs, probs, text, UPSTREAM_LEARN_TEMP[ds])
            pm = {s: pooled(f[s], W, b) for s in f}
            k = max(itertools.product(TPS, TCS), key=lambda k: mAP(0.9 * sp(pm["train"], k[0]) + 0.1 * sp(cl["train"], k[1]), Y["train"]))
            S[(pname, K)] = ({s: 0.9 * sp(pm[s], k[0]) + 0.1 * sp(cl[s], k[1]) for s in f}, mAP(pm["test"], Y["test"]), k, int(vecs.shape[0]))
        base = S[("own", 512)][0]
        nb = 1000
        res = {}
        for key, (X, patch, k, n) in S.items():
            m, b0 = mAP(X["test"], Y["test"]), mAP(base["test"], Y["test"])
            lo, hi = boot(X["test"], base["test"], Y["test"], nb) if key != ("own", 512) else (0.0, 0.0)
            res[f"{key[0]}|K{key[1]}"] = dict(train=mAP(X["train"], Y["train"]), test=m, patch_test=patch, delta=m - b0, lo=lo, hi=hi, temps=k, bank=n)
            print(f"{ds:6s} pool={key[0]:9s} K={key[1]:5d} bank={n:6d} patch-only={patch:.2f} | PIAA train={res[f'{key[0]}|K{key[1]}']['train']:.2f} "
                  f"test={m:.2f} delta={m - b0:+.2f} [{lo:+.2f},{hi:+.2f}]", flush=True)
        out[ds] = res
        json.dump(out, open("results/bigger_pool.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
