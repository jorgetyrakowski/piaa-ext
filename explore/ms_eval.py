"""Evaluate multi-scale crop summaries with PIAA-style fusion (exploration; selection must use train)."""
import sys, numpy as np, torch, torch.nn.functional as F
from explore.calib import load
from piaa_ext import aggregate as agg
from piaa_ext.extract import CACHE
from piaa_ext.metrics import ap_per_class
from piaa_ext.run import UPSTREAM_LEARN_TEMP
ev = lambda x, y: float(ap_per_class(x, y).nanmean())
SC = {1: slice(0, 1), 2: slice(1, 5), 3: slice(5, 14)}
ds = sys.argv[1]; split = sys.argv[2] if len(sys.argv) > 2 else "test"
S, c, y = load(ds, split)
z = np.load(f"{CACHE}/ms/scclip/{ds}_{split}_K512_T{UPSTREAM_LEARN_TEMP[ds]:g}.npz")
P, Q, L = (torch.from_numpy(z[k]).cuda().float() for k in ("pmax", "ptext", "cls"))
sp = lambda x, T: F.softmax(x * T, -1)
fuse = lambda p, cl, Tp=200, Tc=80, a=0.9: a * sp(p, Tp) + (1 - a) * sp(cl, Tc)
t = agg.UPSTREAM_TEST_TEMPS[ds]
print(f"{ds} {split}: cached single-scale PIAA single-config={ev(fuse(S['pmax'], c), y):.2f}  tuned={ev(fuse(S['pmax'], c, t['patch'], t['cls']), y):.2f}")
print(f"  view0 (672->224) PIAA={ev(fuse(P[:,0], c), y):.2f}   patch-only cached={ev(S['pmax'],y):.2f} view0={ev(P[:,0],y):.2f}")
cands = {
  "max all 14": P.amax(1), "max 1+2x2": P[:, :5].amax(1), "max 2x2": P[:, SC[2]].amax(1), "max 3x3": P[:, SC[3]].amax(1),
  "mean_g max_g": torch.stack([P[:, s].amax(1) for s in SC.values()]).mean(0),
  "global+max local /2": (P[:, 0] + P[:, 1:].amax(1)) / 2,
}
for name, p in cands.items():
    row = " ".join(f"Tp={Tp}:{ev(fuse(p, c, Tp), y):6.2f}" for Tp in (100, 200, 400))
    print(f"  patch {name:22s} patch-only={ev(p, y):6.2f} | PIAA Tc=80 {row}")
Lc = {"cls global(cached)": c, "cls max 14": L.amax(1), "cls mean 14": L.mean(1), "cls (g + max local)/2": (L[:, 0] + L[:, 1:].amax(1)) / 2}
pbest = torch.stack([P[:, s].amax(1) for s in SC.values()]).mean(0)
for name, cl in Lc.items():
    print(f"  {name:24s} cls-only={ev(cl, y):6.2f} | PIAA w/ mean_g patch: " + " ".join(f"Tc={Tc}:{ev(fuse(pbest, cl, 200, Tc), y):6.2f}" for Tc in (20, 40, 80)))
