"""Ensemble of two dense backbones (SC-CLIP B/16 + SC-CLIP L/14 scaled) at single scale:
p = w*pB + (1-w)*pL (pooled GDA probs), cls = v*cB + (1-v)*cL. All choices on train.
  python -m explore.backbone_ensemble voc07 coco"""
import itertools, os, sys, numpy as np, torch, torch.nn.functional as F
from explore.backbone_eval import pooled
from piaa_ext.datasets import label_matrix
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
from piaa_ext.pvcl import learn_pvcl
from piaa_ext.run import load_valid
sp = lambda x, T: F.softmax(x * T, -1)
CFG = {"voc07": dict(B=(100.0, 500.0), L=(100.0, 500.0)), "coco": dict(B=(0.1, 500.0), L=(0.1, 500.0))}
for ds in sys.argv[1:]:
    y = {s: label_matrix(f"{ds}_{s}").cuda() for s in ("train", "test")}
    v = {s: load_valid(f"{ds}_{s}") for s in ("train", "test")}
    P, Cl = {}, {}
    for name, tag, tsuf, cdir in (("B", "scclip", "", "cls"), ("L", "L14_scaled", "_L14", "cls_L14")):
        text = torch.load(os.path.join(CACHE, "text", f"{ds}{tsuf}.pt")).cuda().float()
        f = {s: np.load(os.path.join(CACHE, tag, f"{ds}_{s}.npy"), mmap_mode="r") for s in ("train", "test")}
        lt, gt = CFG[ds][name]
        W, b = learn_pvcl(f["train"], text, K=512, temperature=lt, valid=v["train"])
        for s in ("train", "test"):
            P[(name, s)] = pooled(f[s], W, b, gt)
            Cl[(name, s)] = torch.from_numpy(np.load(os.path.join(CACHE, cdir, f"{ds}_{s}.npy"))).cuda().float() @ text.T
    R = {}
    for s in ("train", "test"):
        for w, vv, Tp, Tc in itertools.product((0, 0.3, 0.5, 0.7, 1), (0, 0.5, 1), (100, 200, 400, 800, 1600), (10, 20, 40, 80)):
            p = w * P[("B", s)] + (1 - w) * P[("L", s)]
            c = vv * Cl[("B", s)] + (1 - vv) * Cl[("L", s)]
            R[(s, w, vv, Tp, Tc)] = float(ap_per_class(0.9 * sp(p, Tp) + 0.1 * sp(c, Tc), y[s]).nanmean())
    keys = {k[1:] for k in R}
    for w in (1, 0, 0.3, 0.5, 0.7):
        kk = max((k for k in keys if k[0] == w), key=lambda k: R[("train",) + k])
        print(f"{ds} w_B={w}: best cfg (v,Tp,Tc)={kk[1:]} train={R[('train',) + kk]:.2f} test={R[('test',) + kk]:.2f}", flush=True)
    best = max(keys, key=lambda k: R[("train",) + k])
    print(f"{ds} ENSEMBLE best on train: {best} -> test {R[('test',) + best]:.2f}")
