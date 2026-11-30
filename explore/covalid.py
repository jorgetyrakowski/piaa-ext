"""Cross-branch co-validation: choose each branch's temperature with pseudo-labels from the OTHER branch,
computed on the unlabeled train split. Compare with the oracle (true-label) optimum."""
import os, sys, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from piaa_ext.exp_agg import patch_summaries
from piaa_ext.run import get_classifier, get_maps, cls_logits, UPSTREAM_LEARN_TEMP
from piaa_ext.datasets import label_matrix
from piaa_ext.metrics import ap_per_class
ds = sys.argv[1]; tag = "scclip"
lt = UPSTREAM_LEARN_TEMP[ds]; clf = get_classifier(ds, tag, 512, lt); nm = f"K512_T{lt:g}"
D = {}
for sp in ("train", "test"):
    S = patch_summaries(get_maps(ds, tag, f"{ds}_{sp}", nm, clf["W"], clf["b"]), ks=(1,))
    D[sp] = (S["max"], cls_logits(ds, f"{ds}_{sp}").cpu(), label_matrix(f"{ds}_{sp}"), S["frac"])
m = lambda s, y: float(ap_per_class(s, y).nanmean())
sm = lambda x, T: F.softmax(x * T, -1)
p, c, y, frac = D["train"]
Tcs = (5, 10, 20, 40, 80, 160); Tps = (50, 100, 200, 400, 800)
# pseudo-labels
def pl_frac(thr): return (frac >= thr).int()
def pl_topq(s, q):  # per class top-q fraction of images
    return (s >= s.quantile(1 - q, dim=0)).int()
PL = {"patch frac>=0.05": pl_frac(0.05), "patch frac>=0.1": pl_frac(0.1),
      "patch top5%": pl_topq(p, 0.05), "cls top5%": pl_topq(c, 0.05)}
print(f"[{ds}] CLS temperature Tc:", Tcs)
print("  true labels (train)      ", " ".join(f"{m(sm(c,T), y):6.2f}" for T in Tcs))
for k in ("patch frac>=0.05", "patch frac>=0.1", "patch top5%"):
    print(f"  PL {k:22s}", " ".join(f"{m(sm(c,T), PL[k]):6.2f}" for T in Tcs))
print(f"[{ds}] patch temperature Tp:", Tps)
print("  true labels (train)      ", " ".join(f"{m(sm(p,T), y):6.2f}" for T in Tps))
print(f"  PL {'cls top5%':22s}", " ".join(f"{m(sm(p,T), PL['cls top5%']):6.2f}" for T in Tps))
print(f"[{ds}] fused 0.9/0.1 on TRAIN true labels (rows Tc, cols Tp):")
for Tc in Tcs:
    print(f"  Tc={Tc:4d}", " ".join(f"{m(0.9*sm(p,Tp)+0.1*sm(c,Tc), y):6.2f}" for Tp in Tps))
