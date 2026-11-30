"""Exploration: how much do branch temperatures (per-image softmax sharpness) matter?"""
import os, sys, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from piaa_ext.exp_agg import patch_summaries
from piaa_ext.run import get_classifier, get_maps, cls_logits, UPSTREAM_LEARN_TEMP
from piaa_ext.datasets import label_matrix
from piaa_ext.metrics import ap_per_class
ds = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else "scclip"
lt = UPSTREAM_LEARN_TEMP[ds]; clf = get_classifier(ds, tag, 512, lt); nm = f"K512_T{lt:g}"
D = {}
for sp in ("train", "test"):
    S = patch_summaries(get_maps(ds, tag, f"{ds}_{sp}", nm, clf["W"], clf["b"]), ks=(1,))
    D[sp] = (S["max"], cls_logits(ds, f"{ds}_{sp}").cpu(), label_matrix(f"{ds}_{sp}"))
m = lambda s, y: float(ap_per_class(s, y).nanmean())
sm = lambda x, T: F.softmax(x * T, -1)
print("== CLS branch alone vs T_c (train / test)")
for T in (0, 10, 20, 40, 80, 160):
    print(f"  Tc={T:4d}", *[f"{m(sm(D[s][1], T) if T else D[s][1], D[s][2]):6.2f}" for s in ("train", "test")])
print("== patch branch alone vs T_p")
for T in (0, 50, 100, 200, 400, 800, 1600):
    print(f"  Tp={T:4d}", *[f"{m(sm(D[s][0], T) if T else D[s][0], D[s][2]):6.2f}" for s in ("train", "test")])
print("== fused 0.9/0.1 grid (test) rows Tc, cols Tp")
Tps = (100, 200, 400, 800)
print("        " + "".join(f"{t:8d}" for t in Tps))
for Tc in (10, 20, 40, 80, 160):
    row = [m(0.9 * sm(D['test'][0], Tp) + 0.1 * sm(D['test'][1], Tc), D['test'][2]) for Tp in Tps]
    print(f"  Tc={Tc:4d}" + "".join(f"{r:8.2f}" for r in row))
# scale of the raw scores (to relate T to score spread)
for s in ("test",):
    p, c, _ = D[s]
    print(f"== std across classes (mean over images): patch={p.std(1).mean():.4f} cls={c.std(1).mean():.4f}")
