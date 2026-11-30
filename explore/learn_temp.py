"""Stage-II learn temperature: authors use 100 (VOC), 0.01 (COCO), 500 (NUS); at 100/500 purification keeps ~100%.
Sweep T on train (selection) and report test, single-scale PIAA with frozen fusion temps."""
import sys, os, numpy as np, torch, torch.nn.functional as F
from explore.prompts import pooled_gda
from piaa_ext.datasets import label_matrix
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
from piaa_ext.pvcl import finish_pvcl, stage1_bank
from piaa_ext.run import load_feats, load_valid
ds = sys.argv[1]
text = torch.load(f"{CACHE}/text/{ds}.pt").cuda().float()
ftr, fte = load_feats("scclip", f"{ds}_train"), load_feats("scclip", f"{ds}_test")
cl = {s: torch.from_numpy(np.load(os.path.join(CACHE, "cls", f"{ds}_{s}.npy"))).cuda().float() @ text.T for s in ("train", "test")}
y = {s: label_matrix(f"{ds}_{s}").cuda() for s in ("train", "test")}
v = {s: load_valid(f"{ds}_{s}") for s in ("train", "test")}
vecs, probs = stage1_bank(ftr, text, 512, valid=v["train"])
sp = lambda x, t: F.softmax(x * t, -1)
for T in [float(t) for t in sys.argv[2:]]:
    W, b, info = finish_pvcl(vecs, probs, text, T, return_info=True)
    out = []
    for s, f in (("train", ftr), ("test", fte)):
        pm = pooled_gda(f, W, b); c, yy = cl[s], y[s]
        if v[s] is not None and not v[s].all():
            m = torch.from_numpy(v[s]).cuda(); pm, c, yy = pm[m], c[m], yy[m]
        out.append((float(ap_per_class(pm, yy).nanmean()), float(ap_per_class(0.9 * sp(pm, 100) + 0.1 * sp(c, 40), yy).nanmean())))
    print(f"{ds} learnT={T:g} kept={100*info['stage3']/info['stage1']:5.1f}% | train patch={out[0][0]:.2f} PIAA={out[0][1]:.2f} | test patch={out[1][0]:.2f} PIAA={out[1][1]:.2f}", flush=True)
