"""Paired bootstrap of the FINAL pipeline (own-train cfg and joint cfg) vs upstream PIAA (hidden per-dataset temps)."""
import json, sys, numpy as np, torch, torch.nn.functional as F
from explore.calib import load
from explore.final_eval import summaries
from explore.final_joint import get_grid
from piaa_ext import aggregate as agg
from piaa_ext.metrics import ap_per_class
sp = lambda x, T: F.softmax(x * T, -1)
joint = tuple(json.load(open("results/final_joint.json"))["joint"])
torch.manual_seed(0); out = {}
for ds in sys.argv[1:]:
    tr = get_grid(ds, "train"); own = max(tr, key=tr.get)
    S, y = summaries(ds, "test", "1234")
    Sb, cb, yb = load(ds, "test"); t = agg.UPSTREAM_TEST_TEMPS[ds]
    base = 0.9 * sp(Sb["pmax"], t["patch"]) + 0.1 * sp(cb, t["cls"])
    mk = lambda k: 0.9 * sp(S[("p", k[0], k[1], k[2])], k[4]) + 0.1 * sp(S[("cls", k[0], k[3])], k[5])
    nb = 1000 if y.shape[0] < 10000 else 200; N = y.shape[0]; out[ds] = {}
    for name, k in (("own-train", own), ("joint", joint)):
        s = mk(k); d = []
        for _ in range(nb):
            i = torch.randint(0, N, (N,), device="cuda")
            d.append(float(ap_per_class(s[i], y[i]).nanmean() - ap_per_class(base[i], y[i]).nanmean()))
        d = np.array(d); m = float(ap_per_class(s, y).nanmean()); mb = float(ap_per_class(base, y).nanmean())
        out[ds][name] = dict(cfg=list(k), mAP=m, base=mb, lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
        print(f"{ds:6s} {name:9s} mAP={m:.2f} vs upstream {mb:.2f}: delta={m-mb:+.2f} [{np.percentile(d,2.5):+.2f},{np.percentile(d,97.5):+.2f}] (B={nb})", flush=True)
json.dump(out, open(f"results/bootstrap_final_{'_'.join(sys.argv[1:])}.json", "w"), indent=1)
