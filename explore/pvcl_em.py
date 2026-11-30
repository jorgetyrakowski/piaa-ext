"""H10: iterate PVCL Stage II/III (re-assign the Stage-I bank with the current GDA, purify, re-estimate) R rounds."""
import sys, torch, torch.nn.functional as F
from explore.prompts import pooled_gda
from piaa_ext.datasets import label_matrix
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
from piaa_ext.pvcl import param_estimation, stage1_bank
from piaa_ext.run import UPSTREAM_LEARN_TEMP, load_feats, load_valid
import numpy as np, os

def purify(vecs, W, b, T):
    logits = vecs @ W + b
    q = F.softmax(logits * T, -1); pred = logits.argmax(-1)
    keep = torch.zeros_like(pred, dtype=torch.bool)
    for c in pred.unique().tolist():
        m = pred == c; qc = q[m, c]
        keep[torch.where(m)[0][qc >= qc.mean() + qc.std()]] = True
    return keep, q

ds = sys.argv[1]; T = UPSTREAM_LEARN_TEMP[ds]
text = torch.load(f"{CACHE}/text/{ds}.pt").cuda().float()
ftr, fte = load_feats("scclip", f"{ds}_train"), load_feats("scclip", f"{ds}_test")
cls_te = torch.from_numpy(np.load(os.path.join(CACHE, "cls", f"{ds}_test.npy"))).cuda().float() @ text.T
cls_tr = torch.from_numpy(np.load(os.path.join(CACHE, "cls", f"{ds}_train.npy"))).cuda().float() @ text.T
ytr, yte = label_matrix(f"{ds}_train").cuda(), label_matrix(f"{ds}_test").cuda()
vecs, probs = stage1_bank(ftr, text, 512, valid=load_valid(f"{ds}_train"))
W, b, _ = param_estimation(vecs, probs.argmax(-1), probs, text)
sp = lambda x, t: F.softmax(x * t, -1)
for r in range(1, 6):
    for mode in ("purify",):
        keep, q = purify(vecs, W, b, T)
        W, b, _ = param_estimation(vecs[keep], q[keep].argmax(-1), q[keep], text)
    res = []
    for f, c, y in ((ftr, cls_tr, ytr), (fte, cls_te, yte)):
        pm = pooled_gda(f, W, b)
        res.append((float(ap_per_class(pm, y).nanmean()), float(ap_per_class(0.9 * sp(pm, 100) + 0.1 * sp(c, 40), y).nanmean())))
    print(f"{ds} round {r} (r=1 is upstream): kept={int(keep.sum())}  train patch={res[0][0]:.2f} PIAA={res[0][1]:.2f} | test patch={res[1][0]:.2f} PIAA={res[1][1]:.2f}", flush=True)
