"""Single-scale PIAA for an arbitrary cached dense backbone (PVCL learned on its train features).
Search: Stage-II learn T x GDA softmax T x (Tp,Tc), chosen on train; report test.

  python -m explore.backbone_eval --dataset voc07 --tag proxy                       # B/16 text + cls
  python -m explore.backbone_eval --dataset voc07 --tag L14_same --text _L14 --cls cls_L14
"""
import argparse
import itertools
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from piaa_ext.datasets import label_matrix
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
from piaa_ext.pvcl import learn_pvcl
from piaa_ext.run import UPSTREAM_LEARN_TEMP, load_valid

TPS, TCS = (50, 100, 200, 400, 800), (10, 20, 40, 80)


@torch.no_grad()
def pooled(feats, W, b, gda_temp, chunk=512):
    W16, b16, out = W.cuda().half(), b.cuda().half(), []
    for s in range(0, feats.shape[0], chunk):
        x = torch.from_numpy(np.ascontiguousarray(feats[s:s + chunk])).cuda().half()
        out.append(F.softmax((x @ W16 + b16).float() / gda_temp, -1).amax(1))
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--text", default="")
    ap.add_argument("--cls", default="cls")
    ap.add_argument("--cls-text", default=None, help="text suffix for the CLS branch (default: same as --text)")
    ap.add_argument("--lts", default=None, help="comma list of Stage-II temps")
    a = ap.parse_args()
    ds = a.dataset
    sp = lambda x, T: F.softmax(x * T, -1)  # noqa: E731
    text = torch.load(os.path.join(CACHE, "text", f"{ds}{a.text}.pt")).cuda().float()
    f = {s: np.load(os.path.join(CACHE, a.tag, f"{ds}_{s}.npy"), mmap_mode="r") for s in ("train", "test")}
    ctext = text if a.cls_text is None else torch.load(os.path.join(CACHE, "text", f"{ds}{a.cls_text}.pt")).cuda().float()
    cl = {s: torch.from_numpy(np.load(os.path.join(CACHE, a.cls, f"{ds}_{s}.npy"))).cuda().float() @ ctext.T
          for s in ("train", "test")}
    y = {s: label_matrix(f"{ds}_{s}").cuda() for s in ("train", "test")}
    v = {s: load_valid(f"{ds}_{s}") for s in ("train", "test")}
    rows = {}
    lts = [float(t) for t in a.lts.split(",")] if a.lts else sorted({UPSTREAM_LEARN_TEMP[ds], 100.0, 0.1})
    for lt in lts:
        W, b = learn_pvcl(f["train"], text, K=512, temperature=lt, valid=v["train"])
        for gt in (100.0, 500.0, 2000.0):
            R = {}
            for s in ("train", "test"):
                pm, c, yy = pooled(f[s], W, b, gt), cl[s], y[s]
                if v[s] is not None and not v[s].all():
                    m = torch.from_numpy(v[s]).cuda()
                    pm, c, yy = pm[m], c[m], yy[m]
                R[(s, "patch")] = float(ap_per_class(pm, yy).nanmean())
                for Tp, Tc in itertools.product(TPS, TCS):
                    R[(s, Tp, Tc)] = float(ap_per_class(0.9 * sp(pm, Tp) + 0.1 * sp(c, Tc), yy).nanmean())
            k = max(itertools.product(TPS, TCS), key=lambda t: R[("train",) + t])
            rows[(lt, gt)] = (R[("train",) + k], R[("test",) + k], k, R[("test", "patch")])
            print(f"{ds} [{a.tag}] learnT={lt:g} gdaT={gt:g}: PIAA train={rows[(lt, gt)][0]:.2f} test={rows[(lt, gt)][1]:.2f} "
                  f"temps={k} | patch-only test={rows[(lt, gt)][3]:.2f}", flush=True)
    best = max(rows, key=lambda k: rows[k][0])
    print(f"{ds} [{a.tag}] BEST on train: learnT={best[0]:g} gdaT={best[1]:g} -> test {rows[best][1]:.2f}")
    json.dump({f"{k[0]:g}|{k[1]:g}": v for k, v in rows.items()}, open(f"results/backbone_{ds}_{a.tag}{'_cls' + a.cls if a.cls != 'cls' or a.cls_text is not None else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
