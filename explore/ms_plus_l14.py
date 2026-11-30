"""Final multi-scale B/16 (own-train cfg components) + single-scale L/14 patches/CLS ensemble; choices on train."""
import itertools, os, sys, numpy as np, torch, torch.nn.functional as F
from explore.backbone_eval import pooled
from explore.final_eval import summaries
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
from piaa_ext.pvcl import learn_pvcl
from piaa_ext.run import load_valid
sp = lambda x, T: F.softmax(x * T, -1)
LT = {"voc07": 100.0, "coco": 0.1}
for ds in sys.argv[1:]:
    text = torch.load(os.path.join(CACHE, "text", f"{ds}_L14.pt")).cuda().float()
    f = {s: np.load(os.path.join(CACHE, "L14_scaled", f"{ds}_{s}.npy"), mmap_mode="r") for s in ("train", "test")}
    W, b = learn_pvcl(f["train"], text, K=512, temperature=LT[ds], valid=load_valid(f"{ds}_train"))
    R = {}
    for s in ("train", "test"):
        S, y = summaries(ds, s, "1234")
        pL = pooled(f[s], W, b, 500.0)
        cL = torch.from_numpy(np.load(os.path.join(CACHE, "cls_L14", f"{ds}_{s}.npy"))).cuda().float() @ text.T
        for t, agg_ in itertools.product(("single", "scene"), ("mean_g", "max_all")):
            pB, cB = S[("p", t, LT[ds], agg_)], S[("cls", t, "g+maxlocal")]
            for w, v, Tp, Tc in itertools.product((1, 0.7, 0.5), (1, 0.5), (100, 200, 400), (10, 20, 40, 80)):
                R[(s, t, agg_, w, v, Tp, Tc)] = float(ap_per_class(0.9 * sp(w * pB + (1 - w) * pL, Tp) + 0.1 * sp(v * cB + (1 - v) * cL, Tc), y).nanmean())
        del S
    keys = {k[1:] for k in R}
    for w in (1, 0.7, 0.5):
        kk = max((k for k in keys if k[2] == w), key=lambda k: R[("train",) + k])
        print(f"{ds} w_msB16={w}: cfg={kk} train={R[('train',) + kk]:.2f} test={R[('test',) + kk]:.2f}", flush=True)
